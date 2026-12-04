"""Do the caps still cost an answer, and is a same-named sheet still reachable?

Three defects this file exists to keep fixed. All three were measured on the
ME4 sample zip (``me4.zip``: two workbooks, six documents, 0.8 MB).

1. ``ingest.MAX_DOC_CHARS`` WAS 200,000 AND THE WORKBOOK IS 351,668 CHARS.
   The 7-Eleven workbook holds 10 sheets. The cap was applied per document in
   reading order, so the corpus held sheet "Inventory" and then stopped: the
   markdown had 3 of 10 sheet headings and the seven sheets after Inventory --
   Categories, Suppliers, Deliveries, Sales Analysis, Reorder Report, Cycle
   Count, Field Guide -- were not searchable. Asked "which category earns the
   most", the agent correctly said the files did not say. The cap said it was
   capping, in a refusal nobody reads.

2. ``MCP_MODEL_RESULT_CHARS`` WAS 8,000 AND A run_sql PAGE IS NOT A SEARCH PAGE.
   `tables.query` shrinks a result to fit the budget by halving the rows. The
   Inventory table is 35 columns wide, so 200 rows of it are ~90,000 chars and
   the page came back as 3 rows -- of a 1,555-row table, with `truncated: true`
   the only signal. The model answered about the other 1,552 from those 3.

3. A TABLE NAME DID NOT CARRY ITS SOURCE, SO THE SECOND WORKBOOK WAS DROPPED.
   Both workbooks have a sheet called ``Inventory`` (and Store Info, Suppliers,
   Categories, Dashboard). `table_name` is ``<sheet>_b<band>``, so the second
   ``inventory_b1`` collided with the first, `write_sqlite` refused it and put
   it in `skipped`, and Mighty Mart's 1,395 rows sat in the database file
   unreachable by any query. The old code's comment called the refusal a
   feature ("a name collision must be visible"); visible to whom is the
   question -- it went to a debug list, not to the model.

The fourth check is a guard rather than a fix: the caps must still BITE on a
genuinely oversized input, or "raised" would have become "removed" and a 200 MB
CSV would become an index of itself.

Offline: no model, no MCP server, no network.
Run: .venv/bin/python test_caps.py
"""
from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
from pathlib import Path

import config
import ingest
import sheetgrid


def check(label: str, ok: bool, detail="") -> bool:
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  ({detail})" if detail else ""))
    return bool(ok)


def _rows(sheet_name: str, n: int, width: int = 3) -> list:
    rows = [[f"h{i}" for i in range(width)]]
    for r in range(n):
        rows.append([f"{sheet_name}-{r}" for _ in range(width)])
    return rows


# --------------------------------------------------------------- 1. the caps
def test_caps_are_large_enough() -> bool:
    print("\n[1] the per-document caps clear the ME4 corpus")
    ok = check(f"MAX_DOC_CHARS = {ingest.MAX_DOC_CHARS:,}",
               ingest.MAX_DOC_CHARS >= 351_668,
               "must clear the 7-Eleven workbook's 351,668 chars")
    ok &= check(f"MAX_SHEET_ROWS = {ingest.MAX_SHEET_ROWS:,}",
                ingest.MAX_SHEET_ROWS >= 1_556,
                "must clear the Inventory sheet's 1,556 rows")
    ok &= check(f"MCP_MODEL_RESULT_CHARS = {config.MCP_MODEL_RESULT_CHARS:,}",
                config.MCP_MODEL_RESULT_CHARS >= 32_000,
                "a run_sql page must hold more than 3 rows of a 35-column table")
    ok &= check("run_sql has its own, larger ceiling",
                config.result_chars_for("run_sql") >= 100_000,
                config.result_chars_for("run_sql"))
    ok &= check("read_document keeps its own ceiling",
                config.result_chars_for("read_document") >= 48_000,
                config.result_chars_for("read_document"))
    return ok


def test_the_cap_still_bites() -> bool:
    """Raised is not removed: an oversized document is still capped, and says so."""
    print("\n[2] a document past the cap is still cut, and still reports it")
    with tempfile.TemporaryDirectory() as td:
        big = Path(td) / "big.txt"
        big.write_text("x" * (ingest.MAX_DOC_CHARS + 5_000), encoding="utf-8")
        doc = ingest.ingest_file(str(big), caption=False)
        ok = check("the text is capped",
                   doc.total_chars() <= ingest.MAX_DOC_CHARS, doc.total_chars())
        ok &= check("and the refusal says so",
                    any("capped" in r for r in doc.refusals), doc.refusals)
    return ok


# -------------------------------------------------- 2. a same-named sheet
def test_a_second_workbook_keeps_its_tables() -> bool:
    print("\n[3] two documents with a sheet of the same name both stay queryable")
    with tempfile.TemporaryDirectory() as td:
        db = os.path.join(td, "tables.sqlite3")
        entries = [
            {"source": "7-11_Store_Inventory.xlsx", "sheet": "Inventory",
             "rows": _rows("seven", 40)},
            {"source": "Mighty_Mart_Inventory.xlsx", "sheet": "Inventory",
             "rows": _rows("mighty", 25)},
        ]
        result = sheetgrid.write_sqlite(entries, db, rebuild=True)
        written = {t["table"]: t["rows"] for t in result["tables"]}
        ok = check("both tables were written", len(written) == 2, written)
        ok &= check("the first keeps its plain name",
                    written.get("inventory_b1") == 40, written)
        ok &= check("the second is suffixed with its source",
                    written.get("inventory_b1__mighty_mart_inventory") == 25,
                    written)
        ok &= check("nothing was silently skipped",
                    not [s for s in result.get("skipped", [])
                          if "already exists" in str(s.get("why"))],
                    result.get("skipped"))

        conn = sqlite3.connect(db)
        try:
            seven = conn.execute(
                "SELECT COUNT(*) FROM inventory_b1").fetchone()[0]
            mighty = conn.execute(
                "SELECT COUNT(*) FROM inventory_b1__mighty_mart_inventory"
            ).fetchone()[0]
            sources = {r[0] for r in conn.execute(
                "SELECT DISTINCT source FROM _catalog")}
        finally:
            conn.close()
        ok &= check("a query reaches the first workbook's rows", seven == 40, seven)
        ok &= check("a query reaches the second workbook's rows", mighty == 25, mighty)
        ok &= check("_catalog names both sources", len(sources) == 2, sources)
    return ok


def test_the_suffix_is_stable() -> bool:
    """The same corpus must produce the same table names on every rebuild."""
    print("\n[4] the suffixed name is the same on a rebuild")
    with tempfile.TemporaryDirectory() as td:
        db = os.path.join(td, "tables.sqlite3")
        entries = [
            {"source": "a.xlsx", "sheet": "Inventory", "rows": _rows("a", 5)},
            {"source": "b.xlsx", "sheet": "Inventory", "rows": _rows("b", 5)},
        ]
        first = {t["table"] for t in sheetgrid.write_sqlite(entries, db)["tables"]}
        second = {t["table"] for t in sheetgrid.write_sqlite(entries, db)["tables"]}
        ok = check("the same names come back", first == second, (first, second))
        ok &= check("and they are the suffixed pair",
                    first == {"inventory_b1", "inventory_b1__b"}, sorted(first))
    return ok


def test_slug_is_readable() -> bool:
    print("\n[5] the suffix is something a person can type in a query")
    ok = check("a workbook name becomes a slug",
               sheetgrid.source_slug("Mighty_Mart_Inventory.xlsx")
               == "mighty_mart_inventory",
               sheetgrid.source_slug("Mighty_Mart_Inventory.xlsx"))
    ok &= check("a name with spaces and brackets still slugs",
               sheetgrid.source_slug("RF Q1 (copy).xlsx") == "rf_q1_copy",
               sheetgrid.source_slug("RF Q1 (copy).xlsx"))
    ok &= check("a name with no stem falls back",
               bool(sheetgrid.source_slug("")), sheetgrid.source_slug(""))
    return ok


def main() -> int:
    print(f"ingest.MAX_DOC_CHARS      {ingest.MAX_DOC_CHARS:,}")
    print(f"ingest.MAX_SHEET_ROWS     {ingest.MAX_SHEET_ROWS:,}")
    print(f"config.MCP_MODEL_RESULT_CHARS  {config.MCP_MODEL_RESULT_CHARS:,}")
    ok = True
    ok &= test_caps_are_large_enough()
    ok &= test_the_cap_still_bites()
    ok &= test_a_second_workbook_keeps_its_tables()
    ok &= test_the_suffix_is_stable()
    ok &= test_slug_is_readable()
    print(f"\n{'ALL PASS' if ok else 'FAILURES'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
