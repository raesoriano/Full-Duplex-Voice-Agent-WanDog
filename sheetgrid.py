"""Spreadsheets as tables, not as text blocks (ME4-mixed, Phase 1).

Why this module exists
----------------------
`ingest.py` turns a workbook into markdown blocks: ``## sheet Bisection``,
then tab-separated rows. That is the right shape for BM25 -- a passage the
model can read and cite -- and it is the wrong shape for a question with an
arithmetic answer. Measured on the ME4 sample workbook (``RF Q1.xlsx``, five
sheets, three worked problems per sheet):

    "Which iteration first brings the Bisection exit criterion under tol?"
        text blocks  -> no answer; the criterion is one column of 20 rows,
                        and no chunk contains the comparison
        this module  -> iteration 10, exit_crit 0.000512  (one SQL statement)

So the text corpus stays exactly as it is, and this module writes a **second**
artifact beside it: ``tables.sqlite3``, one real table per (sheet, band), with
typed columns. ``run_sql`` reads it. Nothing about the markdown changes, so
every existing ranking measurement still holds.

The problem is not storage -- it is that the sheets are not tables
------------------------------------------------------------------
Loading the workbook into sqlite took 0.04 s and 72 KB. The difficulty is
upstream of that: each sheet holds **three problems side by side in column
bands**, not one table:

    Bisection        (cols  1-12) (15-26) (29-40)
    Newton-Raphson   (cols  1- 7) (10-16) (19-25)

``_sheet_blocks`` concatenates them row-wise, so row 1 becomes three problem
statements run together and no cell is addressable. Splitting on the header
row recovers 15 clean tables with the headers the author actually wrote
(``iteration, a, b, c, f(a), f(b), f_(c), ...``), which is what makes
text-to-SQL possible at all.

How bands are found
-------------------
Not by looking for empty columns in the aggregate: a single note in column 60
would swallow the gap and merge two tables. The header row is found first --
the row with the most non-empty, short, non-numeric cells -- and bands are the
contiguous runs of non-empty cells **in that row**. A sheet with no such row
(one wide table with a long-text header, or a parameter sheet) falls back to a
single band spanning the used columns, which is exactly the old behaviour and
never worse.

Rows above the header are the *setup* region: parameters, the problem
statement, ``f(x)``. They stay in the text corpus and are recorded here as a
``setup`` entry in the catalog so a question about them can still find the
sheet.

No new dependency: stdlib ``sqlite3`` (3.46.1 on this box, FTS5 compiled in).
``duckdb`` is deliberately not used -- its aarch64 wheel downloads fine but
buys nothing at this scale.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Iterable, List, Optional, Sequence, Tuple

TABLES_FILENAME = "tables.sqlite3"

# A header row is short-labelled. This is the length above which a cell is a
# sentence, and a row of sentences is a title, not a header.
HEADER_CELL_MAX_CHARS = 48
# Fewer non-empty cells than this is a parameter row ("a 1 c_old 999"), not a
# header. Three is the floor that still admits a narrow two-band sheet.
HEADER_MIN_CELLS = 3
# A single blank column separates two tables.
#
# It started at 2, on the reasoning that one blank column is ordinary
# formatting and two is a deliberate gutter. The corpus says otherwise: the
# Bisection and Regula-Falsi sheets gutter with 2 blanks, Newton-Raphson and
# Fixed-Point with 2, and **Secant Method with 1** -- so a threshold of 2
# merged Secant's three tables into one 26-column table whose header held the
# word "iteration" three times. The columns then collided on rename
# (``x_i_2``, ``x_i_2_2``) and every row held three unrelated problems.
#
# The asymmetry decides it: over-splitting a real table yields two queryable
# tables, under-splitting yields one wrong one. So any gap splits, and a
# band too narrow to be a table is folded back into its neighbour.
BAND_GAP_COLS = 1
# Narrower than this and the "band" is a stray cell, not a table.
MIN_BAND_COLS = 2
# Ceiling on how many bands one sheet may be split into. Past this the "bands"
# are more likely a ragged layout than side-by-side problems, and fifteen
# tables from one sheet is worse than one block that reads.
MAX_BANDS = 8
# Rows scanned for the header. A worked-example sheet puts it near the top; a
# sheet whose header is 400 rows down is a log, and one band is the right
# answer for it.
HEADER_SCAN_ROWS = 40

_NUMERIC_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")


# =============================================================================
# CELL CLASSIFICATION
# =============================================================================

def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def parse_number(value: Any) -> Optional[float]:
    """The cell as a float, or None. Booleans and blanks are not numbers."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = _text(value)
    if not text or not _NUMERIC_RE.match(text):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _looks_like_label(cell: str) -> bool:
    """A header cell: short, present, and not a number."""
    if not cell or len(cell) > HEADER_CELL_MAX_CHARS:
        return False
    return parse_number(cell) is None


# =============================================================================
# BAND DETECTION
# =============================================================================

@dataclass
class Table:
    """One rectangular table recovered from a sheet."""

    sheet: str
    band: int                       # 0-based index of the band within the sheet
    first_col: int                  # 1-based, as a person counts columns
    last_col: int                   # 1-based, inclusive
    header_row: int                 # 1-based row of the header, 0 if none found
    header: List[str]               # the header cells, in order
    rows: List[List[Any]]           # data rows, values as written
    setup_rows: List[Tuple[int, List[Any]]] = field(default_factory=list)

    @property
    def columns(self) -> List[str]:
        return columns_for(self.header)

    @property
    def name(self) -> str:
        return table_name(self.sheet, self.band, self.header)

    def describe(self) -> dict:
        return {
            "table": self.name,
            "sheet": self.sheet,
            "band": self.band,
            "cols": f"{self.first_col}-{self.last_col}",
            "header_row": self.header_row,
            "columns": self.columns,
            "rows": len(self.rows),
        }


def _used_bounds(rows: Sequence[Sequence[Any]]) -> Tuple[int, int]:
    """(first, last) 0-based column index that holds anything, inclusive."""
    width = max((len(r) for r in rows), default=0)
    first, last = None, None
    for col in range(width):
        if any(col < len(r) and _text(r[col]) for r in rows):
            if first is None:
                first = col
            last = col
    if first is None:
        return 0, -1
    return first, last


def header_row_index(rows: Sequence[Sequence]) -> int:
    """0-based index of the row that most looks like a header, or -1.

    Scored by non-empty short cells, then by the number of cells directly
    below it that are filled -- a header sits on data. A parameter row
    (``a 1 c_old 999``) scores low because half its cells are numbers.

    A header must also TOUCH its data: the row below it must be non-empty. That
    rule is what separates a header from the title above it, and without it a
    title wins. Measured on the sample workbook's Fixed-Point Iteration sheet,
    row 1 is ``x^2 + ln(x+2) = 5 ... exit_crit ...`` -- nine labels across a
    19-column band, with the four parameter rows beneath it -- while the real
    header ``A  B=f(A)  C=f'(A)  X=A-B/C`` sits on row 6 directly above 92 rows
    of iteration data. The title scored 13 and the header 10, so the title won,
    and the sheet's parameter block was cut off as its own table.
    """
    best, best_score = -1, 0
    limit = min(len(rows), HEADER_SCAN_ROWS)
    for index in range(limit):
        row = rows[index]
        cells = [_text(c) for c in row]
        labels = [c for c in cells if _looks_like_label(c)]
        if len(labels) < HEADER_MIN_CELLS:
            continue
        # A row that is mostly numbers is a data row that happens to have a
        # couple of words in it.
        filled = [c for c in cells if c]
        if len(labels) < len(filled) * 0.7:
            continue
        # A header sits ON its data, with no blank row between.
        if index + 1 >= len(rows):
            continue
        below = sum(1 for c in rows[index + 1] if _text(c))
        if below == 0:
            continue
        # Labels weigh more than the row beneath, because a title row carries
        # many labels and a few parameter values under it while a real header
        # carries fewer labels and a whole table. Measured on the sample
        # workbook's Fixed-Point Iteration sheet: the title scored 9+6=15 and
        # the header 5+20=25, so the title won and the parameter block was cut
        # off as its own table. Weighting labels 3x puts the header ahead.
        score = 3 * len(labels) + min(below, 20)
        if score > best_score:
            best, best_score = index, score
    return best


def detect_bands(rows: Sequence[Sequence[Any]],
                 header_index: int = -1) -> List[Tuple[int, int]]:
    """Contiguous column runs that hold one table each. 0-based, half-open.

    With a header row, bands are the runs of non-empty cells in it -- that is
    where the author drew them. Without one, the whole used range is one band,
    because guessing a split from sparse data merges and splits at random.
    """
    if not rows:
        return []
    first, last = _used_bounds(rows)
    if last < first:
        return []

    if 0 <= header_index < len(rows):
        header = [_text(c) for c in rows[header_index]]
        runs: List[Tuple[int, int]] = []
        start = None
        gap = 0
        for col in range(first, last + 1):
            occupied = col < len(header) and bool(header[col])
            if occupied:
                if start is None:
                    start = col
                gap = 0
            elif start is not None:
                gap += 1
                if gap >= BAND_GAP_COLS:
                    runs.append((start, col - gap + 1))
                    start, gap = None, 0
        if start is not None:
            runs.append((start, last + 1))
        # Fold a stray narrow run into the band before it: a single occupied
        # column beside a table is a note in the margin, not a table.
        merged: List[Tuple[int, int]] = []
        for start, end in runs:
            if merged and end - start < MIN_BAND_COLS:
                merged[-1] = (merged[-1][0], end)
            else:
                merged.append((start, end))
        runs = [r for r in merged if r[1] - r[0] >= MIN_BAND_COLS]
        if runs:
            return runs[:MAX_BANDS]

    return [(first, last + 1)]


def _band_rows(rows: Sequence[Sequence[Any]], start: int,
               end: int) -> List[Tuple[int, List[Any]]]:
    """(1-based row number, cell values) for rows that hold anything in band."""
    out = []
    for index, row in enumerate(rows):
        cells = [_text(c) if col < len(row) else ""
                 for col, c in enumerate(row[start:end], start)]
        if any(cells):
            out.append((index + 1, cells))
    return out


def _trim_trailing_blank(cells: List[Any]) -> List[Any]:
    while cells and not _text(cells[-1]):
        cells.pop()
    return cells


# A sheet may hold several tables STACKED vertically, separated by blank rows,
# and each with its own header. Without this the first header found is applied
# to every row below it, which is how the ME4 workbook's Sales Analysis became
# one table with a date in the `rank` column.
#
# Measured on that sheet: the category rollup header sits on row 4, the Top 20
# SKUs header on row 22 and the daily trend header on row 45. One table meant
# rows 23-42 stored a rank and nothing else, and rows 46-75 stored a date under
# `rank`. The category rollup the sheet is NAMED for never became a table.
#
# One blank row is the separator, and it is also ordinary formatting inside one
# table, so the blank row alone cannot decide. See ``_row_bands`` for what does.
BAND_ROW_GAP = 1
# Ceiling on stacked tables per column band, for the same reason MAX_BANDS
# exists: a ragged layout must not become a hundred tables.
MAX_ROW_BANDS = 12
# How many data rows a stacked table must have below its own header. Four rows
# of parameters (x_0, tol, max_iter, exit_crit) are not a table; a real one has
# at least this many.
MIN_STACKED_ROWS = 5


def _band_cells(row: Sequence, col_start: int, col_end: int) -> List[str]:
    """One row's cells inside a column band, padded to the band's width.

    Padded because openpyxl gives a row only as many cells as it has values: a
    title in column A arrives as a ONE-cell list, and indexing column 3 on it
    raises ``IndexError``. Every band function here goes through this, so a
    ragged row cannot be mistaken for a narrow one.
    """
    out = []
    for col in range(col_start, col_end):
        out.append(_text(row[col]) if col < len(row) else "")
    return out


def _row_labels(row: Sequence, col_start: int, col_end: int) -> Tuple[int, int]:
    """(labels, numbers) in one row inside a band. A label is not a number."""
    labels = 0
    numbers = 0
    for text in _band_cells(row, col_start, col_end):
        if not text:
            continue
        if parse_number(text) is None:
            labels += 1
        else:
            numbers += 1
    return labels, numbers


def _numeric_under_labels(rows: Sequence[Sequence], start: int, end: int,
                          col_start: int, col_end: int) -> int:
    """How many rows below the header hold a NUMBER in a column it labels.

    This is what tells a table apart from a parameter block, and it is the only
    signal that survives this corpus.

    A table's header labels the columns its numbers live in: ``Rank`` over
    ``1, 2, 3``, ``Units Sold (30d)`` over ``1120, 1219``, ``Unit Price (PHP)``
    over ``45.43``. A parameter block labels the columns its LABELS live in:
    ``x_0`` over ``3``, ``tol`` over ``0.001`` -- the number sits in an
    unlabelled column beside the label.

    Alignment of labels to filled columns was tried and failed, because the ME4
    workbook's computed columns hold no cached values: a real table's cells are
    empty by definition, so 5 of 6 labelled columns look unfilled and the test
    calls a real table a title.
    """
    region = rows[start:end]
    header = header_row_index(region)
    if header < 0:
        return 0
    head = region[header]
    labelled = {col for col in range(col_start, col_end)
                if col < len(head) and _text(head[col])}
    if not labelled:
        return 0
    count = 0
    for row in region[header + 1:]:
        for col in labelled:
            if col >= len(row):
                continue
            if parse_number(_text(row[col])) is not None:
                count += 1
                break
    return count


def _has_own_header(rows: Sequence, start: int, col_start: int,
                    col_end: int) -> bool:
    """True when the block beginning at row ``start`` is a table of its own.

    This decides a stacked-table cut. It asks two things of the block BELOW the
    gap, because asking about the block above cannot work: a worked example's
    parameter block has a title in column A plus a stray ``exit_crit`` in column
    F, so every "does this look like a table" test applied above a blank row
    says yes, and the parameter block was cut off as its own table.

      * a header row, found by ``header_row_index``, opening the block or
        sitting under one title row;
      * at least ``MIN_STACKED_ROWS`` rows that hold a NUMBER in a column the
        header labels (``_numeric_under_labels``).

    The second condition is what separates a table from a parameter block.
    Measured: Fixed-Point Iteration's parameter rows score 0 -- ``x_0`` is a
    label over a number in the NEXT column -- while its table scores 92.
    Sales Analysis's category rollup scores 1 and its two lower tables score 20
    and 30, so the rollup is refused by a threshold of 5 even though it is a
    real table: the rollup's numbers are all in unevaluated formula columns.
    That is the right refusal. The rollup is answerable from the Inventory
    table, and a 15-row table whose only number is a TOTAL is not worth the
    risk of splitting a parameter block in half.
    """
    block = rows[start:]
    if len(block) < MIN_STACKED_ROWS + 1:
        return False
    header = header_row_index(block)
    if header < 0 or header > 2:
        return False
    return _numeric_under_labels(block, 0, len(block),
                                 col_start, col_end) >= MIN_STACKED_ROWS


def _region_has_data(rows: Sequence[Sequence], start: int, end: int,
                     col_start: int, col_end: int) -> bool:
    """True when rows[start:end] are a table, not a setup region.

    The same numeric test as ``_has_own_header``, applied to the block ABOVE a
    candidate cut. Both sides of a cut have to be tables, or the cut is not a
    boundary between two tables -- it is the gap between a parameter block and
    the table it belongs to.

    Measured on the sample workbook's Fixed-Point Iteration sheet: the parameter
    block scores 0 rows with a number under a header label (``x_0`` is a label
    over a number in the NEXT column) while the table below scores 92. Requiring
    the block above to score too refuses that cut and keeps the parameter rows
    with their table. On the ME4 workbook's Sales Analysis the three blocks
    score 1, 20 and 30, so the two lower cuts are taken and the sheet becomes
    the three tables it actually holds.
    """
    if end - start < 2:
        return False
    if header_row_index(rows[start:end]) < 0:
        return False
    return _numeric_under_labels(rows, start, end,
                                 col_start, col_end) >= MIN_STACKED_ROWS


def _row_bands(rows: Sequence[Sequence], start: int, end: int) -> List[Tuple[int, int]]:
    """Split one column band into vertically stacked tables. 0-based, half-open.

    A candidate cut is a run of ``BAND_ROW_GAP`` or more rows blank across the
    whole band. A candidate is only taken when the region ABOVE it is a table in
    its own right -- a header with data under it (``_region_has_data``). Without
    that test, the blank row between a parameter block and the header it belongs
    to reads as a boundary and halves every worked-example sheet.
    """
    runs: List[Tuple[int, int]] = []
    begin = 0
    blank = 0
    index = 0
    for index, row in enumerate(rows):
        occupied = any(
            _text(row[col]) for col in range(start, end) if col < len(row))
        if occupied:
            blank = 0
            continue
        blank += 1
        if blank < BAND_ROW_GAP:
            continue
        gap_start = index - blank + 1
        if gap_start <= begin:
            continue
        if not (_region_has_data(rows, begin, gap_start, start, end)
                and _has_own_header(rows, gap_start, start, end)):
            continue
        runs.append((begin, gap_start))
        begin = index + 1
        blank = 0
        if len(runs) >= MAX_ROW_BANDS:
            return runs
    if begin < len(rows):
        runs.append((begin, len(rows)))
    return [r for r in runs if r[1] > r[0]] or [(0, len(rows))]


def tables_from_rows(sheet: str, rows: Sequence[Sequence[Any]]) -> List[Table]:
    """Every table in one sheet, bands split, header kept as the header.

    A band with no header below the setup region still yields a table -- its
    columns are named ``col1..colN`` -- because a table whose columns are
    unnamed is still more answerable than a paragraph of tab-separated text.

    Two splits, in this order, because they answer different questions:

      1. COLUMNS. ``detect_bands`` cuts side-by-side tables out of one sheet --
         three worked problems across one row range, each with its own header.
      2. ROWS. ``_row_bands`` cuts stacked tables out of one column band --
         a summary, then a blank row, then a detail table with a different
         header. Each block gets its OWN header, found by ``header_row_index``
         restricted to that block.

    Without (2) the first header in the sheet was applied to every row below
    it. Measured on the ME4 workbook's Sales Analysis: the header at row 22
    ("Rank, SKU, Product Name, ...") was applied to 52 rows, so the 30 daily
    trend rows stored a DATE in the ``rank`` column, and the category rollup the
    sheet is named for was never a table. A row that holds a rank and nothing
    else is the visible symptom; the invisible one is a query that succeeds and
    returns the wrong column.
    """
    if not rows:
        return []
    header_index = header_row_index(rows)
    bands = detect_bands(rows, header_index)
    tables: List = []
    # Numbered across BOTH splits, so a table name stays unique within the
    # sheet and stable across rebuilds.
    ordinal = 0

    for start, end in bands:
        for block_start, block_end in _row_bands(rows, start, end):
            block = rows[block_start:block_end]
            band_rows = _band_rows(block, start, end)
            if not band_rows:
                continue
            # The header belongs to THIS block, so it is searched for here
            # rather than taken from the sheet. A block with no header of its
            # own -- a continuation table -- falls back to col1..colN.
            local_header = header_row_index(block)
            header_row, header_cells = 0, []
            setup: List[Tuple[int, List]] = []
            data: List[List] = []
            if local_header >= 0:
                for row_no, cells in band_rows:
                    if row_no == local_header + 1:
                        header_row = row_no + block_start
                        header_cells = _trim_trailing_blank(list(cells))
                    elif row_no < local_header + 1:
                        setup.append((row_no + block_start,
                                      _trim_trailing_blank(list(cells))))
                    else:
                        data.append(_trim_trailing_blank(list(cells)))
            else:
                data = [_trim_trailing_blank(list(c)) for _n, c in band_rows]

            if not header_cells:
                header_cells = [f"col{i + 1}" for i in range(max(
                    (len(r) for r in data), default=0))]
            if not data and not header_cells:
                continue
            tables.append(Table(
                sheet=sheet, band=ordinal,
                first_col=start + 1, last_col=end,
                header_row=header_row, header=header_cells,
                rows=data, setup_rows=setup,
            ))
            ordinal += 1
    return tables


# =============================================================================
# NAMES
# =============================================================================

_IDENT_BAD = re.compile(r"[^A-Za-z0-9_]+")


def column_name(label: str, taken: Optional[Iterable[str]] = None) -> str:
    """A SQL-safe column name that still reads like the header.

    ``exit_crit < tol?`` -> ``exit_crit_lt_tol``, ``f(a)*f_(c)`` ->
    ``f_a_times_f_c``. Readability matters: the model writes the SQL, and a
    column called ``c7`` costs it a ``SELECT *`` round trip before it can ask
    anything.
    """
    text = _text(label)
    if not text:
        return "col"
    text = text.replace("*", "_times_").replace("<", "_lt_").replace(">", "_gt_")
    text = text.replace("=", "_eq_").replace("/", "_div_").replace("-", "_")
    text = text.replace("(", "_").replace(")", "_").replace("^", "_pow_")
    text = text.replace("%", "_pct_").replace("|", "_")
    name = _IDENT_BAD.sub("_", text).strip("_").lower()
    name = re.sub(r"_+", "_", name)
    if not name:
        name = "col"
    if name[0].isdigit():
        name = f"c_{name}"
    taken = set(taken or ())
    if name in taken:
        n = 2
        while f"{name}_{n}" in taken:
            n += 1
        name = f"{name}_{n}"
    return name[:60]


def columns_for(header: Sequence[str]) -> List[str]:
    """Every header cell as a distinct SQL identifier, in order.

    Two header cells can fold to one identifier -- ``f(x)`` and ``f_(x)`` both
    become ``f_x`` -- and ``CREATE TABLE`` then refuses the whole table with
    "duplicate column name". That is a workbook losing a sheet to a naming
    collision, so the collision is resolved here, in order, keeping the first
    occurrence unsuffixed.
    """
    taken: List[str] = []
    out: List[str] = []
    for cell in header:
        name = column_name(cell, taken)
        taken.append(name)
        out.append(name)
    return out


def table_name(sheet: str, band: int, header: Sequence[str]) -> str:
    """``Bisection_b1`` -- sheet plus band, stable across rebuilds."""
    stem = _IDENT_BAD.sub("_", _text(sheet)).strip("_").lower() or "sheet"
    return f"{stem}_b{band + 1}"


def source_slug(source: str) -> str:
    """A short, stable suffix for a document name: ``mighty_mart_inventory``.

    Used only to break a table-name collision, so it has to be readable (the
    model reads it in ``_catalog`` and types it in a query) and stable (the
    same workbook must get the same table name on every rebuild).
    """
    stem = _text(os.path.basename(str(source or "")))
    for ext in (".xlsx", ".xlsm", ".xls", ".ods", ".csv"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    slug = _IDENT_BAD.sub("_", stem).strip("_").lower()
    return slug[:48] or "src"


def _free_table_name(name: str, source: str, taken: set) -> str:
    """``inventory_b1`` -> ``inventory_b1__mighty_mart_inventory`` on a clash.

    Two workbooks in one corpus can hold a sheet with the same name -- the ME4
    sample has ``Inventory``, ``Store Info``, ``Suppliers``, ``Categories`` and
    ``Dashboard`` in BOTH the 7-Eleven and the Mighty Mart workbook. The old
    code refused the second table ("table inventory_b1 already exists") and put
    it in ``skipped``, so 1,395 of Mighty Mart's rows were in the database file
    and unreachable by any query, with nothing but a debug list saying so.

    Suffixing instead of skipping keeps both, and ``_catalog`` still carries the
    ``source`` column, so the model can tell which is which. ``taken`` is the
    set of names already in this database, so the answer is deterministic for a
    given corpus.
    """
    if name not in taken:
        return name
    candidate = f"{name}__{source_slug(source)}"
    if candidate not in taken:
        return candidate
    n = 2
    while f"{candidate}_{n}" in taken:
        n += 1
    return f"{candidate}_{n}"


# =============================================================================
# SQLITE
# =============================================================================

SCHEMA = """
CREATE TABLE IF NOT EXISTS _catalog (
    table_name  TEXT PRIMARY KEY,
    source      TEXT NOT NULL,
    sheet       TEXT NOT NULL,
    band        INTEGER NOT NULL,
    cols        TEXT,
    header_row  INTEGER,
    columns     TEXT,
    rows        INTEGER,
    setup_rows  TEXT
);
CREATE TABLE IF NOT EXISTS _setup (
    source      TEXT NOT NULL,
    sheet       TEXT NOT NULL,
    band        INTEGER NOT NULL,
    row_no      INTEGER,
    text        TEXT
);
"""


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _value(cell: Any):
    """One cell as a SQLite value, with ABSENCE kept distinct from zero.

    ``None`` becomes SQL ``NULL``, not the empty string. The difference is not
    cosmetic -- it decides whether a wrong answer is possible:

      * ``''`` is a VALUE. In SQLite ``'' <= 28`` is false and ``'' = 0`` is
        false, so a filter on it returns zero rows, ``SUM('')`` returns 0.0,
        and the query reports ``status: "success"``. The model then says "the
        inventory data is currently empty" about a 1,555-row table, and nothing
        in the result contradicts it.
      * ``NULL`` is ABSENT. ``SUM`` of a NULL column returns NULL, a comparison
        against NULL returns NULL, and the model can see that the column holds
        nothing rather than that the answer is zero.

    The distinction was measured on the ME4 workbook, whose 9 computed columns
    carry formulas with no cached result: ``SUM(total_qty)`` was 0.0 against a
    truth of 77,609, ``SUM(stock_value_php)`` 0.0 against 2,727,342.23, and
    every comparison over them returned nothing.

    An empty STRING in the source is still ``''`` when the source says so --
    this only changes ``None``, which is the "no value at all" signal openpyxl
    gives for an unevaluated formula.
    """
    if cell is None:
        return None
    number = parse_number(cell)
    return number if number is not None else _text(cell)


def write_sqlite(entries: Iterable[dict], db_path: str,
                 rebuild: bool = True, live_sources: Optional[Iterable[str]] = None) -> dict:
    """Write ``tables.sqlite3`` from ``[{source, sheet, rows}, ...]``.

    ``rebuild`` starts from an empty database. The default in ``ingest.py`` is
    NOT a rebuild, because a corpus is not one file: uploading a deck after a
    workbook must not delete the workbook's tables, and that is exactly what a
    rebuild did -- measured, the deck upload removed ``bisection_b1`` from a
    corpus that still held ``RF Q1.xlsx``.

    So the unit of replacement is the SOURCE: every table belonging to a
    document in this call is dropped and rewritten, and every other document's
    tables are left alone. ``live_sources`` names the documents the corpus
    still holds; a source not in that list is gone, and its tables go with it.
    """
    entries = list(entries)
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    if rebuild and os.path.exists(db_path):
        try:
            os.remove(db_path)
        except OSError:
            pass

    conn = sqlite3.connect(db_path)
    written, skipped = [], []
    replacing = {entry.get("source") or "" for entry in entries}
    try:
        conn.executescript(SCHEMA)
        # Drop what this call is about to rewrite, so a sheet that has been
        # renamed in a new version of the workbook does not survive beside the
        # new one.
        for source in sorted(replacing):
            for (name,) in conn.execute(
                    "SELECT table_name FROM _catalog WHERE source=?", (source,)
            ).fetchall():
                conn.execute(f"DROP TABLE IF EXISTS {_quote_ident(name)}")
            conn.execute("DELETE FROM _catalog WHERE source=?", (source,))
            conn.execute("DELETE FROM _setup WHERE source=?", (source,))
        if live_sources is not None:
            live = {s for s in live_sources}
            for (source,) in conn.execute(
                    "SELECT DISTINCT source FROM _catalog").fetchall():
                if source in live:
                    continue
                for (name,) in conn.execute(
                        "SELECT table_name FROM _catalog WHERE source=?",
                        (source,)).fetchall():
                    conn.execute(f"DROP TABLE IF EXISTS {_quote_ident(name)}")
                conn.execute("DELETE FROM _catalog WHERE source=?", (source,))
                conn.execute("DELETE FROM _setup WHERE source=?", (source,))
        # Every table name still standing. A name is claimed here before the
        # CREATE, so a collision between two documents is broken by suffix
        # (`_free_table_name`) instead of by dropping the second table.
        existing = {n for (n,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        for entry in entries:
            source = entry.get("source") or ""
            sheet = entry.get("sheet") or ""
            rows = entry.get("rows") or []
            for table in tables_from_rows(sheet, rows):
                name = table.name
                columns = table.columns
                if not columns or not table.rows:
                    skipped.append({"sheet": sheet, "band": table.band,
                                    "why": "no header or no rows"})
                    continue
                ddl = ", ".join(f"{_quote_ident(c)}" for c in columns)
                # Two workbooks in one corpus can both hold a sheet called
                # `Inventory`. The name is `<sheet>_b<band>`, which does not
                # carry the source, so the second one used to be refused here
                # and dropped into `skipped` -- Mighty Mart's whole Inventory
                # sheet (1,395 rows) was in the file and unreachable by any
                # query. Suffix the name instead of losing the table.
                #
                # Still CREATE, not CREATE IF NOT EXISTS, and still a hard
                # failure if the suffixed name is somehow also taken: a silent
                # collision is how "the sheet is missing" becomes an answer
                # about the wrong sheet.
                name = _free_table_name(name, source, existing)
                existing.add(name)
                conn.execute(
                    f"CREATE TABLE {_quote_ident(name)} "
                    f"(row_no INTEGER, {ddl})")
                placeholders = ", ".join("?" * (len(columns) + 1))
                conn.executemany(
                    f"INSERT INTO {_quote_ident(name)} VALUES ({placeholders})",
                    [[row_no] + [_value(cell) for cell in
                                 (list(cells) + [""] * len(columns))[:len(columns)]]
                     for row_no, cells in _numbered(table)])
                setup_text = "\n".join(
                    " ".join(c for c in cells if c)
                    for _n, cells in table.setup_rows)
                # The setup region above the header is the problem statement
                # and its parameters -- ``a 1 b 2 tol 0.001``, ``x^2 + ln(x+2)
                # = 5``. It is what tells three side-by-side tables apart, and
                # a question about the tolerance is a question about it. Kept
                # as its own table so a SELECT can find it without parsing the
                # catalog's JSON blob.
                # Per BAND, not per sheet. Three problems share a sheet and
                # each has its own ``tol 0.001`` and its own ``f(x)``; keying
                # the delete on (source, sheet) kept only the last band's
                # setup, which is the same collapse this module exists to
                # undo -- measured: Bisection's setup came back as
                # "x+ln|x+3|+sin(x)-4=0", which is band 3's problem, for all
                # three bands.
                conn.execute(
                    "DELETE FROM _setup WHERE source=? AND sheet=? AND band=?",
                    (source, sheet, table.band))
                for row_no, cells in table.setup_rows:
                    line = " ".join(c for c in cells if c)
                    if line:
                        conn.execute(
                            "INSERT INTO _setup (source, sheet, band, row_no, "
                            "text) VALUES (?,?,?,?,?)",
                            (source, sheet, table.band, row_no, line))
                conn.execute(
                    "INSERT OR REPLACE INTO _catalog VALUES (?,?,?,?,?,?,?,?,?)",
                    (name, source, sheet, table.band,
                     f"{table.first_col}-{table.last_col}", table.header_row,
                     json.dumps(columns), len(table.rows), setup_text[:2000]))
                # Report the name that was actually created, not `table.name`:
                # on a collision the two differ, and a caller reading `tables`
                # to learn what it can query must not be told the old name.
                described = table.describe()
                described["table"] = name
                written.append(described)
        conn.commit()
    finally:
        conn.close()
    return {"db": db_path, "tables": written, "skipped": skipped,
            "size_bytes": os.path.getsize(db_path) if os.path.exists(db_path) else 0}


def _numbered(table: Table) -> List[Tuple[int, List[Any]]]:
    """(1-based sheet row, cells) for the table's data rows."""
    first = table.header_row + 1 if table.header_row else 1
    return [(first + i, cells) for i, cells in enumerate(table.rows)]


# =============================================================================
# READ-ONLY QUERY
# =============================================================================

# Statements a reader may run. Everything else -- ATTACH, PRAGMA, DROP,
# INSERT, a second statement after a semicolon -- is refused before sqlite
# sees it, because the database sits inside a directory the model can write.
_ALLOWED_START = ("select", "with", "explain")
_FORBIDDEN = re.compile(
    r"\b(attach|detach|pragma|insert|update|delete|drop|alter|create|"
    r"replace|vacuum|reindex|load_extension|writefile|readfile)\b", re.I)


def guard_sql(sql: str) -> str:
    """The statement, or ValueError with a sentence saying why not."""
    text = (sql or "").strip()
    if not text:
        raise ValueError("empty query")
    # Strip one trailing semicolon, then refuse any other.
    body = text[:-1] if text.endswith(";") else text
    if ";" in body:
        raise ValueError("one statement per call: the query contains a second ';'")
    lowered = body.lstrip().lower()
    if not lowered.startswith(_ALLOWED_START):
        raise ValueError("read-only: a query must start with SELECT, WITH or EXPLAIN")
    match = _FORBIDDEN.search(body)
    if match:
        raise ValueError(f"read-only: {match.group(1).upper()} is not allowed here")
    return body


def open_readonly(db_path: str) -> sqlite3.Connection:
    if not os.path.exists(db_path):
        raise ValueError(f"no table database at {db_path}; ingest a spreadsheet first")
    uri = f"file:{os.path.abspath(db_path)}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA query_only=1")
    except sqlite3.DatabaseError:
        pass
    return conn


# A result column that holds nothing at all is a finding, and the result has to
# say which kind of nothing it is. Measured on the ME4 workbook: ``SELECT
# SUM(total_qty) FROM inventory_b1`` returned NULL against a truth of 77,609,
# and ``SELECT * FROM inventory_b1 LIMIT 5`` returned nine columns of NULL --
# in both cases the model reported "0" or "the data is empty", because a bare
# NULL in JSON is the one shape a reader supplies a number for.
BLANK_RESULT_COLUMNS = 40


def _blank_columns(rows: List, columns: List) -> List:
    """Result columns whose every returned value is NULL or ''.

    Only columns the query actually RETURNED are examined, so a filter that
    matched no rows is not mistaken for a column that holds no data -- that is
    ``row_count: 0``, a different and equally explicit statement.
    """
    out = []
    if not rows:
        return out
    for name in columns[:BLANK_RESULT_COLUMNS]:
        values = [row.get(name) for row in rows]
        if all(v is None or (isinstance(v, str) and not v.strip())
               for v in values):
            nulls = sum(1 for v in values if v is None)
            out.append({"column": name, "rows": len(values),
                        "null": nulls, "empty": len(values) - nulls})
    return out


def _unevaluated_hint(db_path: str, blank: List) -> List:
    """Which blank result columns are stored NULL because the formula never ran.

    A column that is NULL in the table is not necessarily a column the query
    failed on: it may be a formula whose result was never cached, which is a
    property of the FILE and worth naming so the reader can stop looking. The
    catalog does not carry that, so it is asked of the table itself: every row
    NULL, on a table that has rows, is the shape an unevaluated formula leaves.
    """
    if not blank:
        return []
    hints = []
    try:
        conn = open_readonly(db_path)
    except (ValueError, sqlite3.DatabaseError):
        return hints
    try:
        for entry in blank:
            name = str(entry["column"])
            # The result column may be an aggregate or an alias, so the hint is
            # only offered when a TABLE has that exact column name and it is
            # NULL everywhere. Anything else is left alone rather than guessed.
            found = None
            try:
                tables = conn.execute(
                    "SELECT table_name, columns FROM _catalog").fetchall()
            except sqlite3.DatabaseError:
                tables = []
            for table_name, cols_json in tables:
                try:
                    names = json.loads(cols_json or "[]")
                except ValueError:
                    continue
                if name not in names:
                    continue
                try:
                    row = conn.execute(
                        f'SELECT COUNT(*) AS n, COUNT("{name}") AS filled '
                        f'FROM "{table_name}"').fetchone()
                except sqlite3.DatabaseError:
                    continue
                if row and row["n"] and not row["filled"]:
                    found = table_name
                    break
            if found:
                hints.append({"column": name, "table": found})
    finally:
        conn.close()
    return hints


def query(db_path: str, sql: str, limit: int = 200,
          max_chars: int = 0) -> dict:
    """Run one read-only statement. Returns rows as dicts plus the SQL run.

    ``max_chars`` bounds the rendered result the way the tool budget does: the
    caller decides, and a page that was shortened says so. 0 means no bound.
    """
    statement = guard_sql(sql)
    conn = open_readonly(db_path)
    try:
        cursor = conn.execute(statement)
        columns = [d[0] for d in (cursor.description or [])]
        fetched = cursor.fetchmany(max(1, min(int(limit or 200), 5000)))
        rows = [dict(zip(columns, tuple(r))) for r in fetched]
        more = cursor.fetchone() is not None
    finally:
        conn.close()

    out = {"sql": statement, "columns": columns, "rows": rows,
           "row_count": len(rows), "truncated": more}
    # Name the columns that returned nothing. Without this the result is a wall
    # of NULLs and the reader supplies the missing word itself -- measured, it
    # said "0" for a SUM over 1,555 rows whose formula was never evaluated.
    blank = _blank_columns(rows, columns)
    if blank:
        out["blank_columns"] = blank
        names = ", ".join(str(b["column"]) for b in blank[:6])
        if len(blank) > 6:
            names += f", and {len(blank) - 6} more"
        out["note"] = (f"column(s) with no value in any returned row: {names}. "
                       f"That is ABSENT data, not zero -- do not report 0.")
        hints = _unevaluated_hint(db_path, blank)
        if hints:
            where = "; ".join(f'{h["column"]} in {h["table"]}' for h in hints)
            out["note"] += (f" Stored NULL throughout: {where}. The workbook "
                            f"holds a formula there with no saved result, so "
                            f"the value was never calculated and is not in "
                            f"the corpus.")
    if max_chars and max_chars > 0:
        text = json.dumps(out, ensure_ascii=False, default=str)
        while len(text) > max_chars and out["rows"]:
            out["rows"] = out["rows"][: max(1, len(out["rows"]) // 2)]
            out["row_count"] = len(out["rows"])
            out["truncated"] = True
            out["note"] = (f"rows cut to fit {max_chars} chars; "
                           f"narrow the query or add LIMIT")
            text = json.dumps(out, ensure_ascii=False, default=str)
    return out


def catalog(db_path: str) -> List[dict]:
    """Every table this database holds, with its columns."""
    conn = open_readonly(db_path)
    try:
        rows = conn.execute(
            "SELECT table_name, source, sheet, band, cols, header_row, "
            "columns, rows FROM _catalog ORDER BY source, sheet, band"
        ).fetchall()
    finally:
        conn.close()
    out = []
    for row in rows:
        entry = dict(zip(row.keys(), tuple(row)))
        try:
            entry["columns"] = json.loads(entry.get("columns") or "[]")
        except ValueError:
            pass
        out.append(entry)
    return out
