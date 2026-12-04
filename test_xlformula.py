"""The formula evaluator: what it computes, and what it refuses to invent.

The defect this covers was measured on me4.zip: 15,149 formulas, ZERO cached
values, so nine computed columns of the Inventory sheet were NULL. The workbook
looked complete and answered nothing -- `SUM(total_qty)` was NULL against a
truth of 77,609.

The tests are in three groups:

  1. CORRECTNESS on hand-built formulas, where the expected value is arithmetic
     and not a matter of opinion.
  2. THE REAL WORKBOOK, against the KPIs its own Dashboard sheet computes. Those
     are the author's own numbers, so agreement is evidence and not a tautology.
  3. HONESTY: a formula the evaluator cannot compute must come back as
     Unevaluated, never as 0 or None. A blank reads as zero; a stated refusal
     does not.

Run: ./.venv/bin/python test_xlformula.py
"""

from __future__ import annotations

import datetime as dt
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import xlformula as xl                                    # noqa: E402

FAILED = []


def check(name: str, ok: bool, detail="") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if not ok else ""))
    if not ok:
        FAILED.append(name)


def build(sheets: dict, report: dt.date | None = None) -> xl.Workbook:
    """A Workbook from {sheet: {(row, col): value}} -- no file needed."""
    return xl.Workbook(sheets, report_date=report)


# ---------------------------------------------------------------------------
# 1. Arithmetic and the function set
# ---------------------------------------------------------------------------
def test_arithmetic() -> None:
    print("\n1. arithmetic, precedence and coercion")
    b = build({"S": {
        (1, 1): 2, (1, 2): 3,
        (2, 1): "=A1+B1*2",          # 2 + 6 = 8, not 10
        (3, 1): "=(A1+B1)*2",        # 10
        (4, 1): "=A1^B1",            # 8
        (5, 1): "=-A1+B1",           # 1
        (6, 1): '="a"&"b"',          # ab
        (7, 1): "=A1/B1",            # 0.666...
        (8, 1): "=A1&\"-\"&B1",      # 2-3
    }})
    check("precedence: A1+B1*2 is 8", b.value("S", 2, 1) == 8, b.value("S", 2, 1))
    check("parentheses: (A1+B1)*2 is 10", b.value("S", 3, 1) == 10, b.value("S", 3, 1))
    check("power: A1^B1 is 8", b.value("S", 4, 1) == 8, b.value("S", 4, 1))
    check("unary minus: -A1+B1 is 1", b.value("S", 5, 1) == 1, b.value("S", 5, 1))
    check("concatenation: a&b is ab", b.value("S", 6, 1) == "ab", b.value("S", 6, 1))
    check("division: A1/B1 is 2/3", abs(b.value("S", 7, 1) - 2 / 3) < 1e-9,
          b.value("S", 7, 1))
    check("a number concatenates as text",
          b.value("S", 8, 1) == "2-3", b.value("S", 8, 1))


def test_comparisons() -> None:
    print("\n2. comparisons, including the <= that broke the parser")
    b = build({"S": {
        (1, 1): 5, (1, 2): 3,
        (2, 1): "=A1>B1", (3, 1): "=A1<=B1", (4, 1): "=A1<>B1",
        (5, 1): "=A1=B1", (6, 1): "=A1>=B1",
    }})
    check("5>3 is TRUE", b.value("S", 2, 1) is True, b.value("S", 2, 1))
    check("5<=3 is FALSE", b.value("S", 3, 1) is False, b.value("S", 3, 1))
    check("5<>3 is TRUE", b.value("S", 4, 1) is True, b.value("S", 4, 1))
    check("5=3 is FALSE", b.value("S", 5, 1) is False, b.value("S", 5, 1))
    check("5>=3 is TRUE", b.value("S", 6, 1) is True, b.value("S", 6, 1))


def test_lookup_and_aggregate() -> None:
    print("\n3. VLOOKUP, INDEX/MATCH, SUMIF, COUNTIFS")
    b = build({
        "Data": {
            (1, 1): "SUP-001", (1, 2): "Alpha", (1, 3): 4.5,
            (2, 1): "SUP-002", (2, 2): "Beta", (2, 3): 2.0,
            (3, 1): "SUP-003", (3, 2): "Gamma", (3, 3): 9.0,
            (4, 1): "Beverages", (4, 2): 10,
            (5, 1): "Beverages", (5, 2): 20,
            (6, 1): "Snacks", (6, 2): 5,
        },
        "S": {
            (1, 1): "SUP-002",
            (1, 2): '=VLOOKUP(A1,Data!$A$1:$C$3,2,FALSE)',
            (2, 1): '=VLOOKUP("SUP-003",Data!$A$1:$C$3,3,FALSE)',
            (3, 1): '=SUMIF(Data!$A$4:$A$6,"Beverages",Data!$B$4:$B$6)',
            (4, 1): '=COUNTIF(Data!$A$4:$A$6,"Beverages")',
            (5, 1): '=LARGE(Data!$B$4:$B$6,1)',
            (6, 1): '=INDEX(Data!$B$1:$B$3,MATCH("SUP-003",Data!$A$1:$A$3,0))',
        },
    })
    check("VLOOKUP returns the 2nd column", b.value("S", 1, 2) == "Beta",
          b.value("S", 1, 2))
    check("VLOOKUP returns the 3rd column", b.value("S", 2, 1) == 9.0,
          b.value("S", 2, 1))
    check("SUMIF adds only the match", b.value("S", 3, 1) == 30,
          b.value("S", 3, 1))
    check("COUNTIF counts the match", b.value("S", 4, 1) == 2,
          b.value("S", 4, 1))
    check("LARGE takes the maximum", b.value("S", 5, 1) == 20,
          b.value("S", 5, 1))
    check("INDEX/MATCH finds by key", b.value("S", 6, 1) == "Gamma",
          b.value("S", 6, 1))


def test_dates_and_if() -> None:
    print("\n4. TODAY, DATEVALUE, and the expiry ladder")
    b = build({"S": {
        (1, 1): "2026-12-20",        # 16 days after the report date
        (2, 1): "=DATEVALUE(A1)-TODAY()",
        (3, 1): '=IF(A2<=7,"Critical",IF(A2<=30,"Soon","OK"))',
        (4, 1): "2026-01-01",        # already expired
        (5, 1): "=DATEVALUE(A4)-TODAY()",
        (6, 1): '=IF(A5<0,"Expired","OK")',
    }}, report=dt.date(2026, 12, 4))
    check("DATEVALUE-TODAY is 16 days", b.value("S", 2, 1) == 16,
          b.value("S", 2, 1))
    check("the ladder says Soon", b.value("S", 3, 1) == "Soon",
          b.value("S", 3, 1))
    check("a past date is negative", b.value("S", 5, 1) < 0, b.value("S", 5, 1))
    check("and reads Expired", b.value("S", 6, 1) == "Expired",
          b.value("S", 6, 1))


def test_today_is_pinned() -> None:
    print("\n5. TODAY is the workbook's report date, not the wall clock")
    # The corpus is dated 2026-12-04. A formula recomputed against today's real
    # date answers a different question, and the difference is invisible.
    pinned = build({"S": {(1, 1): "=TODAY()"}}, report=dt.date(2026, 12, 4))
    got = pinned.value("S", 1, 1)
    # A DATE, not a serial. Excel holds 46360 and formats it; the corpus is
    # text, where "2026-12-04" is a date a reader can check and 46360 is a
    # number they have to decode. Arithmetic still works because _num()
    # converts a date back to its serial wherever a formula needs one -- which
    # is what DATEVALUE(A1)-TODAY() above relies on.
    check("TODAY() is the pinned report date", got == dt.date(2026, 12, 4), got)
    check("and it renders as a date, not a serial",
          xl._text(got) == "2026-12-04", xl._text(got))
    # The same value still subtracts like a serial.
    diff = build({"S": {(1, 1): "=TODAY()-DATEVALUE(\"2026-11-04\")"}},
                 report=dt.date(2026, 12, 4))
    check("but it still subtracts as a serial", diff.value("S", 1, 1) == 30,
          diff.value("S", 1, 1))


# ---------------------------------------------------------------------------
# 2. The real workbook, against its own Dashboard
# ---------------------------------------------------------------------------
ME4 = (HERE.parent / "me4zip-test" / "orig" / "me4"
       / "7-11_Store_Inventory_v2_no_circular_refs.xlsx")


def test_real_workbook() -> None:
    print("\n6. the ME4 workbook against the KPIs its Dashboard computes")
    if not ME4.exists():
        print(f"  SKIP  {ME4} is not present")
        return
    b = xl.Workbook.from_openpyxl(str(ME4), report_date=dt.date(2026, 12, 4))
    # The Dashboard's own formulas: SUM over the whole column, computed by the
    # evaluator from the Inventory rows.
    units = b.value("Dashboard", 6, 2)      # =SUM(Inventory!$M:$M)
    value = b.value("Dashboard", 7, 2)      # =SUM(Inventory!$P:$P)
    expired = b.value("Dashboard", 13, 2)   # =COUNTIF(Inventory!$T:$T,"Expired")
    critical = b.value("Dashboard", 14, 2)  # =COUNTIF(...,"Critical")
    check("Total Units on Hand is 77,609", units == 77609, units)
    check("Total Stock Value is 2,727,742.23", abs(value - 2727742.23) < 0.01,
          value)
    check("Expired SKUs is 66", expired == 66, expired)
    check("Expiring <=7d is 247", critical == 247, critical)

    # Every formula in the file, evaluated once: a workbook this size must
    # finish, or an ingest that uses it never returns.
    total = unresolved = 0
    for sheet, cells in b.sheets.items():
        for (row, col), raw in cells.items():
            if isinstance(raw, str) and raw.startswith("="):
                total += 1
                if isinstance(b.value(sheet, row, col), xl.Unevaluated):
                    unresolved += 1
    check("all 15,013 formulas evaluate", total == 15013, total)
    # 25 cells are `=IF(W=0,"N/A",M/W)` with W=0: a genuine #DIV/0!, and the
    # evaluator is right to leave them Unevaluated rather than invent 0.
    check("only the genuine #DIV/0! cells are unresolved", unresolved == 25,
          unresolved)


# ---------------------------------------------------------------------------
# 3. Honesty: what it must refuse to invent
# ---------------------------------------------------------------------------
def test_unsupported_is_unevaluated() -> None:
    print("\n7. a formula it cannot compute is UNEVALUATED, not zero")
    b = build({"S": {(1, 1): 1, (2, 1): "=A1*2",
                     (3, 1): "=WEBSERVICE(A1)", (4, 1): "=A1/0"}})
    check("a supported formula computes", b.value("S", 2, 1) == 2,
          b.value("S", 2, 1))
    unknown = b.value("S", 3, 1)
    check("an unknown function is Unevaluated",
          isinstance(unknown, xl.Unevaluated), type(unknown).__name__)
    check("and it carries the formula text",
          "WEBSERVICE" in getattr(unknown, "formula", ""),
          getattr(unknown, "formula", ""))
    divide = b.value("S", 4, 1)
    check("a divide by zero is Unevaluated, not 0",
          isinstance(divide, xl.Unevaluated), type(divide).__name__)
    check("and the reason is #DIV/0!",
          "#DIV/0!" in getattr(divide, "why", ""), getattr(divide, "why", ""))
    # The distinction that matters: Unevaluated is NOT falsy-zero and NOT None.
    check("Unevaluated is not None", unknown is not None, unknown)
    check("and does not equal 0", unknown != 0, unknown)


def test_circular_is_detected() -> None:
    print("\n8. a circular reference is reported, not looped on")
    b = build({"S": {(1, 1): "=B1", (1, 2): "=A1"}})
    value = b.value("S", 1, 1)
    check("a cycle yields Unevaluated", isinstance(value, xl.Unevaluated),
          type(value).__name__)
    check("and the cycle is recorded", bool(b.circular), b.circular)


def test_cached_values_are_not_second_guessed() -> None:
    print("\n9. a value the file already holds is left alone")
    # _overlay_value only fills cells the read found empty. This is the rule
    # that keeps the evaluator from overwriting a spreadsheet's own answer.
    import ingest
    overlay = {(1, 1): 99.0}
    check("an empty cell takes the computed value",
          ingest._overlay_value(overlay, 1, 1, None) == 99.0,
          ingest._overlay_value(overlay, 1, 1, None))
    check("a cached value is kept",
          ingest._overlay_value(overlay, 1, 1, 5) == 5,
          ingest._overlay_value(overlay, 1, 1, 5))
    check("an empty string is treated as empty",
          ingest._overlay_value(overlay, 1, 1, "") == 99.0,
          ingest._overlay_value(overlay, 1, 1, ""))


def test_ingest_writes_the_values() -> None:
    print("\n10. the computed value reaches the corpus, not just the evaluator")
    import ingest
    with tempfile.TemporaryDirectory() as td:
        from openpyxl import Workbook
        path = Path(td) / "calc.xlsx"
        wb = Workbook()
        ws = wb.active
        ws.title = "Data"
        ws["A1"] = "Report Date"
        ws["B1"] = "2026-12-04"
        ws["A2"] = 7
        ws["B2"] = 3
        calc = wb.create_sheet("Calc")
        calc["A1"] = "=Data!A2+Data!B2"
        calc["A2"] = "=Data!A2*Data!B2"
        calc["A3"] = "=A1/A2"
        wb.save(str(path))

        doc = ingest.ingest_file(str(path), caption=False)
        body = "\n".join(text for _loc, text in doc.blocks)
        check("the sum is in the text", "10" in body, body[:300])
        check("the product is in the text", "21" in body, body[:300])
        # 10/21 = 0.476..., which is neither 0 nor blank.
        check("the quotient is in the text", "0.476" in body, body[:300])
        check("the report date was found",
              doc.meta.get("report_date") == "2026-12-04",
              doc.meta.get("report_date"))
        check("the formula count is recorded",
              doc.meta.get("formulas_total") == 3, doc.meta.get("formulas_total"))


def main() -> int:
    test_arithmetic()
    test_comparisons()
    test_lookup_and_aggregate()
    test_dates_and_if()
    test_today_is_pinned()
    test_real_workbook()
    test_unsupported_is_unevaluated()
    test_circular_is_detected()
    test_cached_values_are_not_second_guessed()
    test_ingest_writes_the_values()
    print()
    if FAILED:
        print(f"FAILED: {len(FAILED)} -- " + ", ".join(FAILED))
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
