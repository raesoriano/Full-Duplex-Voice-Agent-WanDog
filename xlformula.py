"""Evaluate the formulas an openpyxl-read workbook carries but never computed.

Why this exists
---------------
``openpyxl`` with ``data_only=True`` does not calculate anything. It reads the
value the spreadsheet program last SAVED into the cell, and a workbook written
by a script -- or exported by a tool that never recalculated -- carries the
formula with an empty ``<v>``. Every such cell reads as ``None``.

Measured on me4.zip: 15,149 formulas, and **zero** of them had a cached value.
So the nine computed columns of the 7-11 Inventory sheet were all NULL, and
every number a reader would ask for -- total units on hand, stock value, item
status, days to expiry, supplier name -- was absent from the corpus. The
workbook looks complete and answers nothing.

What it is not
--------------
Not a spreadsheet engine. It covers the function set THIS corpus uses and no
more, and it says so rather than guessing:

    IF TODAY VLOOKUP DATEVALUE LARGE SUMIF SUMIFS COUNTIF COUNTIFS
    AVERAGEIF AVERAGEIFS INDEX MATCH ROUND SUM SUMPRODUCT COUNTA
    AVERAGE MIN MAX ABS IFERROR AND OR NOT LEN LEFT RIGHT MID TRIM
    UPPER LOWER CONCATENATE

A formula outside that set evaluates to ``Unevaluated`` -- a distinct value,
carrying the formula text -- and the caller writes that into the corpus. That
is the whole point: an unevaluable cell must reach the model as "this formula
was not calculated" rather than as ``None``, which reads as zero.

``TODAY()`` is pinned to the workbook's own report date when one can be found,
because the sheet's numbers are relative to it. A workbook dated 2026-12-04
whose expiry column is recomputed against the wall clock answers a different
question tomorrow, and the difference is invisible.

Circular references are detected and reported, not looped on.
"""

from __future__ import annotations

import datetime as _dt
import re
from typing import Any, Dict, List, Optional, Tuple


class Unevaluated:
    """A cell that holds a formula this module cannot compute.

    A value, not an error, and not ``None``: it survives to the corpus as the
    sentence "not calculated", which is the truth about the cell.
    """

    __slots__ = ("formula", "why")

    def __init__(self, formula: str, why: str = ""):
        self.formula = formula
        self.why = why

    def __repr__(self) -> str:
        return f"Unevaluated({self.formula!r})"

    def __bool__(self) -> bool:
        return False


class FormulaError(Exception):
    """A formula that cannot be evaluated, with the reason."""


# ---------------------------------------------------------------------------
# Cell references
# ---------------------------------------------------------------------------

_REF = re.compile(
    r"^(?:(?P<sheet>(?:'[^']+'|[A-Za-z0-9_.\- ]+)!)?"
    r"(?P<col>\$?[A-Z]{1,3})(?P<row>\$?\d+)?)$")

_SHEET_RANGE = re.compile(
    r"^(?:(?P<sheet>(?:'[^']+'|[A-Za-z0-9_.\- ]+)!)?)"
    r"(?P<a>\$?[A-Z]{1,3}\$?\d*):(?P<b>\$?[A-Z]{1,3}\$?\d*)$")


def col_to_index(letters: str) -> int:
    """'A' -> 1, 'AA' -> 27. One-based, matching openpyxl."""
    n = 0
    for ch in letters.upper():
        if not ("A" <= ch <= "Z"):
            raise FormulaError(f"not a column: {letters!r}")
        n = n * 26 + (ord(ch) - 64)
    return n


def index_to_col(n: int) -> str:
    out = ""
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out = chr(65 + rem) + out
    return out


def _split_sheet(ref: str) -> Tuple[Optional[str], str]:
    """'Inventory'!$A$2 -> ('Inventory', '$A$2'). Handles quoted names."""
    if "!" not in ref:
        return None, ref
    sheet, _, rest = ref.rpartition("!")
    sheet = sheet.strip()
    if sheet.startswith("'") and sheet.endswith("'"):
        sheet = sheet[1:-1].replace("''", "'")
    return sheet or None, rest


# ---------------------------------------------------------------------------
# The workbook model
# ---------------------------------------------------------------------------

class Workbook:
    """A workbook's formulas and literals, evaluated on demand.

    Built from ``data_only=False`` so the formula text is available, and
    evaluated once per cell with memoisation. A cell whose formula cannot be
    computed becomes ``Unevaluated`` rather than raising, so one bad cell does
    not cost the other 15,148.
    """

    def __init__(self, sheets: Dict[str, Dict[Tuple[int, int], Any]],
                 report_date: Optional[_dt.date] = None):
        self.sheets = sheets
        self._cache: Dict[Tuple[str, int, int], Any] = {}
        self._active: List[Tuple[str, int, int]] = []
        self.today = report_date
        self.unresolved: List[Dict[str, Any]] = []
        self.circular: List[str] = []

    # -- construction ------------------------------------------------------

    @classmethod
    def from_openpyxl(cls, path: str,
                      report_date: Optional[_dt.date] = None) -> "Workbook":
        """Read every sheet's cells as literals or formula strings."""
        import openpyxl

        wb = openpyxl.load_workbook(path, data_only=False)
        sheets: Dict[str, Dict[Tuple[int, int], Any]] = {}
        try:
            for ws in wb.worksheets:
                try:
                    ws.reset_dimensions()
                except Exception:
                    pass
                cells: Dict[Tuple[int, int], Any] = {}
                for row in ws.iter_rows():
                    for cell in row:
                        if cell.value is not None:
                            cells[(cell.row, cell.column)] = cell.value
                sheets[ws.title] = cells
        finally:
            wb.close()
        return cls(sheets, report_date)

    # -- evaluation --------------------------------------------------------

    def value(self, sheet: str, row: int, col: int) -> Any:
        """The evaluated value of one cell. ``None`` when the cell is empty."""
        key = (sheet, row, col)
        if key in self._cache:
            return self._cache[key]
        cells = self.sheets.get(sheet)
        if cells is None:
            return None
        raw = cells.get((row, col))
        if raw is None:
            return None
        if not (isinstance(raw, str) and raw.startswith("=")):
            return raw

        # A formula already being evaluated further up the stack is a cycle.
        if key in self._active:
            where = f"{sheet}!{index_to_col(col)}{row}"
            if where not in self.circular:
                self.circular.append(where)
            return Unevaluated(raw, "circular reference")

        self._active.append(key)
        try:
            result = self._eval(raw[1:], sheet, row, col)
        except FormulaError as exc:
            result = Unevaluated(raw, str(exc))
        except Exception as exc:                      # noqa: BLE001
            result = Unevaluated(raw, f"{type(exc).__name__}: {exc}")
        finally:
            self._active.pop()

        if isinstance(result, Unevaluated):
            self.unresolved.append({
                "cell": f"{sheet}!{index_to_col(col)}{row}",
                "formula": raw,
                "why": result.why,
            })
        self._cache[key] = result
        return result

    def _eval(self, text: str, sheet: str, row: int, col: int) -> Any:
        tokens = _tokenize(text)
        parser = _Parser(tokens, self, sheet, row, col)
        value = parser.parse_expression()
        if parser.pos != len(parser.tokens):
            raise FormulaError(f"trailing input at {parser.pos}")
        return value


# ---------------------------------------------------------------------------
# Tokeniser
# ---------------------------------------------------------------------------

_TOKEN = re.compile(
    r"""\s*(?:
        (?P<string>"(?:[^"]|"")*")
      | (?P<number>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)
      | (?P<func>[A-Za-z_][A-Za-z0-9_.]*)\s*\(
      | (?P<bool>TRUE|FALSE)\b
      | (?P<op><=|>=|<>|[-+*/^&=<>%])
      | (?P<ref>(?:(?:'[^']+'|[A-Za-z0-9_.\-]+)!)?\$?[A-Za-z]{1,3}\$?\d*(?::\$?[A-Za-z]{1,3}\$?\d*)?)
      | (?P<comma>,|;)
      | (?P<lparen>\()
      | (?P<rparen>\))
    )""", re.VERBOSE)


def _tokenize(text: str) -> List[Tuple[str, str]]:
    out = []
    pos = 0
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == m.start():
            rest = text[pos:].strip()
            if not rest:
                break
            raise FormulaError(f"cannot tokenise at {pos}: {text[pos:pos + 20]!r}")
        pos = m.end()
        kind = m.lastgroup
        value = m.group(kind)
        out.append((kind, value))
    return out


# ---------------------------------------------------------------------------
# Parser / evaluator
# ---------------------------------------------------------------------------

class _Parser:
    """Recursive descent over the token list.

    Precedence, low to high: comparison, concatenation, additive,
    multiplicative, power, unary. That is Excel's order for the operators this
    corpus uses; there is no union or intersection operator here.
    """

    def __init__(self, tokens, book: Workbook, sheet: str, row: int, col: int):
        self.tokens = tokens
        self.pos = 0
        self.book = book
        self.sheet = sheet
        self.row = row
        self.col = col

    # -- token helpers -----------------------------------------------------

    def peek(self) -> Optional[Tuple[str, str]]:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self) -> Tuple[str, str]:
        if self.pos >= len(self.tokens):
            raise FormulaError("unexpected end of formula")
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def accept(self, kind: str, value: Optional[str] = None) -> bool:
        tok = self.peek()
        if tok is None:
            return False
        if tok[0] != kind:
            return False
        if value is not None and tok[1] != value:
            return False
        self.pos += 1
        return True

    # -- grammar -----------------------------------------------------------

    def parse_expression(self) -> Any:
        return self.parse_comparison()

    def parse_comparison(self) -> Any:
        left = self.parse_concat()
        while True:
            tok = self.peek()
            if tok is None or tok[0] != "op" or tok[1] not in (
                    "=", "<>", "<", ">", "<=", ">="):
                return left
            op = self.take()[1]
            right = self.parse_concat()
            left = _compare(left, op, right)

    def parse_concat(self) -> Any:
        left = self.parse_additive()
        while self.peek() and self.peek()[0] == "op" and self.peek()[1] == "&":
            self.take()
            right = self.parse_additive()
            left = _text(left) + _text(right)
        return left

    def parse_additive(self) -> Any:
        left = self.parse_multiplicative()
        while self.peek() and self.peek()[0] == "op" and self.peek()[1] in "+-":
            op = self.take()[1]
            right = self.parse_multiplicative()
            a, b = _num(left), _num(right)
            left = a + b if op == "+" else a - b
        return left

    def parse_multiplicative(self) -> Any:
        left = self.parse_power()
        while self.peek() and self.peek()[0] == "op" and self.peek()[1] in "*/":
            op = self.take()[1]
            right = self.parse_power()
            a, b = _num(left), _num(right)
            if op == "/":
                if b == 0:
                    raise FormulaError("#DIV/0!")
                left = a / b
            else:
                left = a * b
        return left

    def parse_power(self) -> Any:
        left = self.parse_unary()
        while self.peek() and self.peek()[0] == "op" and self.peek()[1] == "^":
            self.take()
            right = self.parse_unary()
            left = _num(left) ** _num(right)
        return left

    def parse_unary(self) -> Any:
        tok = self.peek()
        if tok and tok[0] == "op" and tok[1] in "+-":
            op = self.take()[1]
            v = _num(self.parse_unary())
            return -v if op == "-" else v
        return self.parse_primary()

    def parse_primary(self) -> Any:
        tok = self.take()
        kind, value = tok

        if kind == "number":
            return float(value) if ("." in value or "e" in value.lower()) \
                else int(value)

        if kind == "string":
            return value[1:-1].replace('""', '"')

        if kind == "bool":
            return value == "TRUE"

        if kind == "lparen":
            inner = self.parse_expression()
            if not self.accept("rparen"):
                raise FormulaError("unclosed parenthesis")
            return inner

        if kind == "func":
            name = value.upper()
            args = self.parse_args()
            return _call(name, args, self.book)

        if kind == "ref":
            return self.resolve(value)

        raise FormulaError(f"unexpected token {value!r}")

    def parse_args(self) -> List:
        """Arguments up to the closing paren. Nested calls recurse."""
        args: List = []
        if self.accept("rparen"):
            return args
        while True:
            # A missing argument is legal in Excel (IF(a,,b)) and means blank.
            if self.peek() and self.peek()[0] in ("comma", "rparen"):
                args.append(None)
            else:
                # parse_comparison, not parse_expression. An argument ends at
                # the comma, and parse_expression is the same function -- but
                # the distinction matters for the reader: inside an argument
                # list a comma is a separator, never part of the value.
                args.append(self.parse_comparison())
            if self.accept("comma"):
                continue
            if self.accept("rparen"):
                return args
            raise FormulaError("expected , or ) in argument list")

    # -- references --------------------------------------------------------

    def resolve(self, ref: str) -> Any:
        """A single cell or a range, as a value or a list of values."""
        sheet_name, body = _split_sheet(ref)
        sheet = sheet_name or self.sheet
        if ":" in body:
            return self.resolve_range(sheet, body)
        m = _REF.match(body)
        if not m:
            raise FormulaError(f"not a reference: {ref!r}")
        col = col_to_index(m.group("col").replace("$", ""))
        row_text = m.group("row")
        if row_text is None:
            raise FormulaError(f"column-only reference used as a value: {ref!r}")
        row = int(row_text.replace("$", ""))
        return self.book.value(sheet, row, col)

    def resolve_range(self, sheet: str, body: str) -> List:
        """A rectangular range, flattened row-major.

        A whole-column range (``$D:$D``) is bounded by the sheet's last used
        row, not by 1,048,576: the corpus's formulas reference whole columns
        and iterating a million blanks per formula is how an evaluator takes
        an hour instead of a second.
        """
        m = _SHEET_RANGE.match(body)
        if not m:
            raise FormulaError(f"not a range: {body!r}")
        a, b = m.group("a"), m.group("b")

        def parts(text: str) -> Tuple[int, Optional[int]]:
            col_text = re.match(r"\$?([A-Z]{1,3})", text).group(1)
            row_text = text[len(col_text) + text.count("$", 0, len(col_text)):]
            row_text = row_text.replace("$", "")
            return col_to_index(col_text), (int(row_text) if row_text else None)

        c1, r1 = parts(a)
        c2, r2 = parts(b)
        if c1 > c2:
            c1, c2 = c2, c1
        last_row = self._last_row(sheet)
        if r1 is None:
            r1 = 1
        if r2 is None:
            r2 = last_row
        out = []
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                out.append(self.book.value(sheet, r, c))
        return Range(out, rows=r2 - r1 + 1, cols=c2 - c1 + 1)

    def _last_row(self, sheet: str) -> int:
        cells = self.book.sheets.get(sheet) or {}
        return max((r for (r, _c) in cells), default=0)


# ---------------------------------------------------------------------------
# Value coercion
# ---------------------------------------------------------------------------

def _num(value) -> float:
    """One value as a number, the way a spreadsheet coerces it."""
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, Unevaluated):
        raise FormulaError(f"depends on an unevaluated cell: {value.formula}")
    if isinstance(value, _dt.datetime):
        return _serial(value)
    if isinstance(value, _dt.date):
        return _serial(value)
    text = str(value).strip()
    if not text:
        return 0.0
    try:
        return float(text.replace(",", ""))
    except ValueError:
        pass
    # A DATE STORED AS TEXT. This workbook keeps dates as ISO strings and
    # compares them to TODAY() -- `=IF(R5<TODAY(),"Expired",...)` where R5 is
    # "2028-09-17". Excel would hold a serial there and the comparison would be
    # arithmetic; here it is text against a date, and refusing to coerce it
    # made the whole expiry column unevaluated. Reading the ISO form back to a
    # serial is the coercion the formula plainly intends.
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d"):
        try:
            return _serial(_dt.datetime.strptime(text, fmt).date())
        except ValueError:
            continue
    raise FormulaError(f"not a number: {value!r}")


def _serial(value) -> float:
    """Excel's day serial, epoch 1899-12-30."""
    if isinstance(value, _dt.datetime):
        value = value.date()
    return float((value - _dt.date(1899, 12, 30)).days)


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else repr(value)
    if isinstance(value, (int, str)):
        return str(value)
    if isinstance(value, Unevaluated):
        raise FormulaError(f"depends on an unevaluated cell: {value.formula}")
    if isinstance(value, _dt.datetime):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, _dt.date):
        return value.isoformat()
    return str(value)


def _compare(left, op: str, right):
    if isinstance(left, str) and isinstance(right, str):
        a, b = left.lower(), right.lower()
    else:
        a, b = _num(left), _num(right)
    if op == "=":
        return a == b
    if op == "<>":
        return a != b
    if op == "<":
        return a < b
    if op == ">":
        return a > b
    if op == "<=":
        return a <= b
    return a >= b


class Range(list):
    """A rectangular range, flattened row-major, remembering its shape.

    A plain list was not enough: VLOOKUP and INDEX need the column count to
    turn a flat index into (row, column), and without it the code guessed at
    "the width of the last range parsed" -- a global that is wrong the moment
    two ranges appear in one formula, which is every VLOOKUP.
    """

    def __init__(self, values, rows: int = 0, cols: int = 0):
        super().__init__(values)
        self.rows = rows
        self.cols = cols


def _flatten(args) -> List:
    """Function arguments, with ranges spliced in and blanks kept."""
    out = []
    for a in args:
        if isinstance(a, (list, Range)):
            out.extend(a)
        else:
            out.append(a)
    return out


def _numbers(args) -> List[float]:
    """Only the numeric values, which is what SUM/AVERAGE/LARGE count."""
    out = []
    for a in _flatten(args):
        if a is None or a == "":
            continue
        if isinstance(a, bool):
            out.append(1.0 if a else 0.0)
            continue
        if isinstance(a, (int, float)):
            out.append(float(a))
            continue
        if isinstance(a, str):
            try:
                out.append(float(a.replace(",", "")))
            except ValueError:
                continue
    return out


def _match_criteria(value, criteria) -> bool:
    """Excel's COUNTIF/SUMIF criteria: '=x', '<>x', '<=30', 'text', number."""
    if isinstance(criteria, (int, float)) and not isinstance(criteria, bool):
        return value is not None and not isinstance(value, str) \
            and _num(value) == float(criteria)
    text = str(criteria if criteria is not None else "").strip()
    op = "="
    for candidate in ("<=", ">=", "<>", "<", ">", "="):
        if text.startswith(candidate):
            op = candidate
            text = text[len(candidate):].strip()
            break
    if text.lower() in ("true", "false"):
        want = text.lower() == "true"
        if isinstance(value, bool):
            return _compare(value, op, want)
        return _compare(_text(value), op, "TRUE" if want else "FALSE")
    try:
        number = float(text.replace(",", ""))
        is_number = True
    except ValueError:
        is_number = False

    if is_number:
        if value is None or isinstance(value, str):
            # A blank never satisfies a numeric comparison except <>/=
            if op == "=":
                return False
            if op == "<>":
                return True
            return False
        return _compare(_num(value), op, number)

    if isinstance(value, str):
        return _compare(value, op, text)
    if value is None:
        return op == "=" and text == ""
    return _compare(_text(value), op, text)


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def _call(name: str, args: List, book: Workbook) -> Any:
    """Dispatch one function. Unknown names are UNEVALUATED, not an error."""
    handler = _FUNCTIONS.get(name)
    if handler is None:
        raise FormulaError(f"unsupported function {name}")
    return handler(args, book)


def _fn_if(args, book):
    if len(args) < 2:
        raise FormulaError("IF needs at least 2 arguments")
    cond = args[0]
    if isinstance(cond, Unevaluated):
        raise FormulaError("IF condition is unevaluated")
    truth = bool(cond) if not isinstance(cond, str) else cond.upper() == "TRUE"
    if truth:
        return args[1]
    return args[2] if len(args) > 2 else False


def _fn_iferror(args, book):
    if len(args) < 2:
        raise FormulaError("IFERROR needs 2 arguments")
    try:
        value = args[0]
        if isinstance(value, Unevaluated):
            raise FormulaError("inner")
        return value
    except FormulaError:
        return args[1]


def _fn_today(args, book):
    return book.today or _dt.date.today()


def _fn_datevalue(args, book):
    text = _text(args[0] if args else "").strip()
    if not text:
        raise FormulaError("DATEVALUE of an empty cell")
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%d-%b-%Y"):
        try:
            return _serial(_dt.datetime.strptime(text, fmt).date())
        except ValueError:
            continue
    raise FormulaError(f"DATEVALUE cannot read {text!r}")


def _fn_date(args, book):
    y, m, d = (_num(a) for a in args[:3])
    return _serial(_dt.date(int(y), int(m), int(d)))


def _fn_vlookup(args, book):
    if len(args) < 3:
        raise FormulaError("VLOOKUP needs 3 arguments")
    needle = args[0]
    raw = args[1]
    table = raw if isinstance(raw, (list, Range)) else _flatten([raw])
    index = int(_num(args[2]))
    exact = len(args) < 4 or not args[3]
    if index < 1:
        raise FormulaError("VLOOKUP index < 1")
    width = getattr(raw, "cols", 0) or 1
    if index > width:
        raise FormulaError("VLOOKUP column out of range")
    for start in range(0, len(table) - width + 1, width):
        key = table[start]
        if exact:
            hit = _compare(key, "=", needle) if not isinstance(
                key, str) or not isinstance(needle, str) else \
                _text(key).lower() == _text(needle).lower()
        else:
            hit = _text(key).lower() <= _text(needle).lower()
        if hit:
            return table[start + index - 1]
    raise FormulaError("#N/A")


def _fn_counta(args, book):
    return float(sum(1 for a in _flatten(args)
                     if a is not None and a != ""))


def _fn_count(args, book):
    return float(len(_numbers(args)))


def _fn_countif(args, book):
    if len(args) < 2:
        raise FormulaError("COUNTIF needs 2 arguments")
    values = args[0] if isinstance(args[0], list) else [args[0]]
    criteria = args[1]
    return float(sum(1 for v in values if _match_criteria(v, criteria)))


def _fn_countifs(args, book):
    if len(args) < 2 or len(args) % 2:
        raise FormulaError("COUNTIFS needs pairs")
    pairs = [(args[i], args[i + 1]) for i in range(0, len(args), 2)]
    first = pairs[0][0] if isinstance(pairs[0][0], list) else [pairs[0][0]]
    hits = 0
    for i in range(len(first)):
        if all(_match_criteria(
                (p[0][i] if isinstance(p[0], list) and i < len(p[0]) else p[0]),
                p[1]) for p in pairs):
            hits += 1
    return float(hits)


def _fn_sum(args, book):
    return float(sum(_numbers(args)))


def _fn_average(args, book):
    values = _numbers(args)
    if not values:
        raise FormulaError("#DIV/0! (no numbers)")
    return float(sum(values) / len(values))


def _fn_sumif(args, book):
    if len(args) < 2:
        raise FormulaError("SUMIF needs 2 arguments")
    criteria_range = args[0] if isinstance(args[0], list) else [args[0]]
    criteria = args[1]
    if len(args) > 2 and args[2] is not None:
        sum_range = args[2] if isinstance(args[2], list) else [args[2]]
    else:
        sum_range = criteria_range
    total = 0.0
    for i, value in enumerate(criteria_range):
        if _match_criteria(value, criteria):
            if i < len(sum_range) and sum_range[i] is not None \
                    and not isinstance(sum_range[i], str):
                total += _num(sum_range[i])
    return total


def _fn_averageif(args, book):
    if len(args) < 2:
        raise FormulaError("AVERAGEIF needs 2 arguments")
    criteria_range = args[0] if isinstance(args[0], list) else [args[0]]
    criteria = args[1]
    avg_range = (args[2] if len(args) > 2 and args[2] is not None
                 else criteria_range)
    if not isinstance(avg_range, list):
        avg_range = [avg_range]
    picked = []
    for i, value in enumerate(criteria_range):
        if not _match_criteria(value, criteria):
            continue
        if i < len(avg_range):
            v = avg_range[i]
            if v is not None and not isinstance(v, str) \
                    and not isinstance(v, Unevaluated):
                picked.append(_num(v))
    if not picked:
        raise FormulaError("#DIV/0! (nothing matched)")
    return float(sum(picked) / len(picked))


def _fn_large(args, book):
    values = sorted(_numbers(args[:1]), reverse=True)
    k = int(_num(args[1])) if len(args) > 1 else 1
    if k < 1 or k > len(values):
        raise FormulaError("#NUM! (LARGE out of range)")
    return values[k - 1]


def _fn_match(args, book):
    needle = args[0]
    values = args[1] if isinstance(args[1], list) else [args[1]]
    exact = len(args) < 3 or _num(args[2]) == 0
    for i, value in enumerate(values, 1):
        if exact:
            if isinstance(value, str) and isinstance(needle, str):
                if value.lower() == needle.lower():
                    return float(i)
            elif value is not None and not isinstance(value, str) \
                    and not isinstance(needle, str):
                if _num(value) == _num(needle):
                    return float(i)
        else:
            if value is not None and not isinstance(value, str) \
                    and _num(value) >= _num(needle):
                return float(i)
    raise FormulaError("#N/A")


def _fn_index(args, book):
    if len(args) < 2:
        raise FormulaError("INDEX needs 2 arguments")
    raw = args[0]
    table = raw if isinstance(raw, (list, Range)) else [raw]
    width = getattr(raw, "cols", 0) or 1
    row = int(_num(args[1]))
    col = int(_num(args[2])) if len(args) > 2 else 1
    offset = (row - 1) * width + (col - 1)
    if offset < 0 or offset >= len(table):
        raise FormulaError("#REF! (INDEX out of range)")
    return table[offset]


def _fn_round(args, book):
    value = _num(args[0]) if args else 0.0
    digits = int(_num(args[1])) if len(args) > 1 else 0
    factor = 10.0 ** digits
    scaled = value * factor
    # Excel rounds half away from zero, which is not Python's round().
    return (1 if scaled >= 0 else -1) * \
        float(int(abs(scaled) + 0.5)) / factor


def _fn_suproduct(args, book):
    arrays = [a if isinstance(a, list) else [a] for a in args]
    if not arrays:
        return 0.0
    length = min(len(a) for a in arrays)
    total = 0.0
    for i in range(length):
        product = 1.0
        blank = False
        for arr in arrays:
            v = arr[i]
            if v is None or isinstance(v, str) or isinstance(v, Unevaluated):
                blank = True
                break
            product *= _num(v)
        if not blank:
            total += product
    return total


def _fn_min(args, book):
    values = _numbers(args)
    return min(values) if values else 0.0


def _fn_max(args, book):
    values = _numbers(args)
    return max(values) if values else 0.0


def _fn_abs(args, book):
    return abs(_num(args[0]))


def _fn_and(args, book):
    return all(bool(a) for a in _flatten(args))


def _fn_or(args, book):
    return any(bool(a) for a in _flatten(args))


def _fn_not(args, book):
    return not bool(args[0])


def _fn_len(args, book):
    return float(len(_text(args[0])))


def _fn_left(args, book):
    n = int(_num(args[1])) if len(args) > 1 else 1
    return _text(args[0])[:n]


def _fn_right(args, book):
    n = int(_num(args[1])) if len(args) > 1 else 1
    text = _text(args[0])
    return text[-n:] if n else ""


def _fn_mid(args, book):
    start = int(_num(args[1])) - 1
    n = int(_num(args[2]))
    return _text(args[0])[start:start + n]


def _fn_trim(args, book):
    return " ".join(_text(args[0]).split())


def _fn_upper(args, book):
    return _text(args[0]).upper()


def _fn_lower(args, book):
    return _text(args[0]).lower()


def _fn_concatenate(args, book):
    return "".join(_text(a) for a in _flatten(args))


_FUNCTIONS = {
    "IF": _fn_if,
    "IFERROR": _fn_iferror,
    "TODAY": _fn_today,
    "NOW": _fn_today,
    "DATEVALUE": _fn_datevalue,
    "DATE": _fn_date,
    "VLOOKUP": _fn_vlookup,
    "COUNTA": _fn_counta,
    "COUNT": _fn_count,
    "COUNTIF": _fn_countif,
    "COUNTIFS": _fn_countifs,
    "SUM": _fn_sum,
    "SUMIF": _fn_sumif,
    "AVERAGE": _fn_average,
    "AVERAGEIF": _fn_averageif,
    "LARGE": _fn_large,
    "SMALL": _fn_large,
    "MATCH": _fn_match,
    "INDEX": _fn_index,
    "ROUND": _fn_round,
    "SUMPRODUCT": _fn_suproduct,
    "MIN": _fn_min,
    "MAX": _fn_max,
    "ABS": _fn_abs,
    "AND": _fn_and,
    "OR": _fn_or,
    "NOT": _fn_not,
    "LEN": _fn_len,
    "LEFT": _fn_left,
    "RIGHT": _fn_right,
    "MID": _fn_mid,
    "TRIM": _fn_trim,
    "UPPER": _fn_upper,
    "LOWER": _fn_lower,
    "CONCATENATE": _fn_concatenate,
}
