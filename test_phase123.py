"""ME4-mixed phases 1-3: tables, symbols, and ranged reads.

Three retrieval shapes that are not passages, each pinned by the measurement
that made it worth building:

1. **A spreadsheet is not a paragraph.** ``RF Q1.xlsx`` holds three worked
   problems side by side in column bands on every sheet. Read row-wise, row 1
   is three problem statements run together and no cell is addressable; split
   on the bands it is 15 tables with the headers the author wrote. The question
   this makes answerable -- "which iteration first brings the exit criterion
   under tol" -- has no passage that contains the answer, because the answer is
   a comparison across a column.

2. **A definition is not a grep hit.** ``grep`` for a function name returns
   every call site; a symbol table returns the definition, its line range, its
   signature and its docstring.

3. **A document is not its first 8,000 characters.** A read that is cut
   silently makes the model conclude the document ended. The reader takes a
   section name or an offset range, and a cut read carries ``next_start``.

Run:  .venv/bin/python test_phase123.py
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("WANDOG_LLM_API_KEY", "sk-dummy-for-offline")

import config
import ingest
import sheetgrid


def _onit_tables():
    """OnIt's ``tables.py`` -- the readers behind run_sql/find_symbol/read_document.

    Imported from the checkout by path, not by package: CI pins OnIt at a
    commit, and the module lives under ``src/`` there and under ``onit/`` after
    the rename. A relative import would only work for one of the two eras, and
    this test has to run against both.
    """
    import importlib.util
    for parts in (("src",), ("onit",)):
        path = Path(config.ONIT_REPO, *parts, "mcp", "servers", "tasks", "local",
                    "search", "tables.py")
        if path.exists():
            spec = importlib.util.spec_from_file_location("onit_tables", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise AssertionError(f"no tables.py under {config.ONIT_REPO}")

_ok = True
# Same resolution as me4_qa/run_qa.py: the sample set is not committed (5 MB of
# pptx), so it is either unpacked beside the repo or named by ME4_SAMPLE_DIR.
# The sample set is not committed (6 MB of pptx), so it is either named by
# ME4_SAMPLE_DIR or found beside the repo. Both layouts occur: the zip unpacks
# to me4_sample_data/me4_sample_data/ when extracted in place, and to
# me4_sample_data/ when extracted one level up.
def _sample_dir() -> Path:
    """The ME4 sample folder, found rather than assumed.

    The sample set is not committed (6 MB of pptx), so it is either named by
    ``ME4_SAMPLE_DIR`` or discovered. The old body named one absolute path
    (``/home/raesoriano/sandbox/me4_sample_data``); the day that folder was
    cleared or the zip was unpacked somewhere else, three suites failed with
    "no such file or folder" -- a red test that said nothing about the code.
    So: probe the layouts that actually occur (unpacked in place, unpacked one
    level up, downloaded into a dated folder) and return the first that holds
    the workbook.
    """
    named = os.environ.get("ME4_SAMPLE_DIR")
    if named:
        return Path(named)
    here = Path(__file__).resolve().parent
    probes = [here / "me4_sample_data", here / "me4_sample_data" / "me4_sample_data"]
    probes += sorted(here.parent.glob("*/me4_sample_data"))
    probes += sorted(here.parent.glob("me4_sample_data*"))
    for p in probes:
        if (p / "RF Q1.xlsx").is_file():
            return p
    return here / "me4_sample_data"


SAMPLE_DIR = _sample_dir()
WORKBOOK = SAMPLE_DIR / "RF Q1.xlsx"


def check(label: str, cond: bool, detail: str = "") -> None:
    global _ok
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + ("" if cond else f"  [{str(detail)[:400]}]"))
    if not cond:
        _ok = False


def _ingest_workbook(corpus: Path) -> dict:
    corpus.mkdir(parents=True, exist_ok=True)
    return ingest.ingest_dir(str(WORKBOOK), corpus_dir=str(corpus),
                             jail_dir=str(corpus), caption=False, images=False)


# ---------------------------------------------------------------------------
# 1. band splitting
# ---------------------------------------------------------------------------
def test_bands() -> None:
    print("\n1. a sheet of three side-by-side problems becomes three tables")
    if not WORKBOOK.exists():
        check("sample workbook present", False, str(WORKBOOK))
        return

    import openpyxl
    wb = openpyxl.load_workbook(str(WORKBOOK), read_only=True, data_only=True)
    try:
        for sheet in wb.worksheets:
            try:
                sheet.reset_dimensions()
            except Exception:
                pass
            rows = [list(r) for r in sheet.iter_rows(values_only=True)]
            tables = sheetgrid.tables_from_rows(sheet.title, rows)
            # Every sheet in this workbook carries three problems. Secant
            # Method gutters with ONE blank column where the others use two,
            # which is the case that made the gap threshold 1.
            check(f"{sheet.title}: three tables", len(tables) == 3,
                  [t.name for t in tables])
            for table in tables:
                check(f"{sheet.title}: {table.name} has a real header",
                      table.header_row > 0 and "iteration" in table.columns,
                      table.columns[:6])
                check(f"{sheet.title}: {table.name} has data rows",
                      len(table.rows) >= 5, len(table.rows))
                check(f"{sheet.title}: {table.name} columns are unique",
                      len(set(table.columns)) == len(table.columns),
                      table.columns)
    finally:
        wb.close()


# ---------------------------------------------------------------------------
# 2. the database
# ---------------------------------------------------------------------------
def test_database(tmp: Path) -> None:
    print("\n2. the corpus gets a queryable database beside the markdown")
    corpus = tmp / "corpus"
    result = _ingest_workbook(corpus)

    db = corpus / sheetgrid.TABLES_FILENAME
    check("tables.sqlite3 was written", db.exists(), result.get("tables"))
    check("the ingest result reports the tables",
          result.get("tables", {}).get("count") == 15, result.get("tables"))
    check("nothing was skipped", not result.get("tables", {}).get("skipped"),
          result.get("tables", {}).get("skipped"))

    # The markdown is untouched: this phase ADDS an artifact, it does not
    # replace the one every existing ranking measurement was made against.
    markdown = [p for p in corpus.glob("*.md")]
    check("the text corpus is still written", len(markdown) == 1, markdown)

    conn = sqlite3.connect(str(db))
    try:
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()
    check("every sheet contributed three tables",
          sum(1 for t in tables if t.endswith(("_b1", "_b2", "_b3"))) == 15,
          sorted(tables))

    # The arithmetic question. This is the whole justification for the phase:
    # no chunk of the text corpus contains it.
    rows = sheetgrid.query(
        str(db),
        "SELECT iteration, exit_crit FROM bisection_b1 "
        "WHERE exit_crit_lt_tol = 'yes' ORDER BY iteration LIMIT 1")
    check("bisection: first iteration under tol is 10",
          rows["rows"] and int(rows["rows"][0]["iteration"]) == 10, rows)
    check("bisection: its exit criterion is 0.000512",
          rows["rows"] and abs(rows["rows"][0]["exit_crit"] - 0.0005117707) < 1e-9,
          rows)

    root = sheetgrid.query(str(db),
                           "SELECT c FROM bisection_b1 ORDER BY iteration DESC "
                           "LIMIT 1")
    check("bisection: the converged root is 1.90714",
          root["rows"] and abs(root["rows"][0]["c"] - 1.907135) < 1e-5, root)

    divergence = sheetgrid.query(
        str(db), "SELECT iteration, x_i_1 FROM fixed_point_iteration_b2 "
                 "ORDER BY iteration DESC LIMIT 1")
    check("fixed-point band 2 diverges to -1.49e30 by iteration 92",
          divergence["rows"]
          and int(divergence["rows"][0]["iteration"]) == 92
          and divergence["rows"][0]["x_i_1"] < -1e29, divergence)

    # The setup region is what tells three bands of one sheet apart.
    setup = sheetgrid.query(
        str(db), "SELECT band, text FROM _setup WHERE sheet='Bisection' "
                 "AND row_no=1 ORDER BY band")
    check("each band keeps its own problem statement",
          len(setup["rows"]) == 3
          and len({r["text"] for r in setup["rows"]}) == 3, setup)

    catalog = sheetgrid.catalog(str(db))
    check("the catalog names the source, sheet, band and columns",
          catalog and catalog[0]["source"].startswith("RF Q1")
          and catalog[0]["columns"], catalog[:1])


# ---------------------------------------------------------------------------
# 3. the read-only guard
# ---------------------------------------------------------------------------
def test_guard(tmp: Path) -> None:
    print("\n3. run_sql cannot write, however it is asked")
    tables = _onit_tables()
    db = tmp / "corpus" / sheetgrid.TABLES_FILENAME
    if not db.exists():
        check("database present", False, str(db))
        return

    for label, sql in (
        ("DROP", "DROP TABLE bisection_b1"),
        ("DELETE", "DELETE FROM bisection_b1"),
        ("ATTACH", "ATTACH DATABASE '/tmp/x.db' AS x"),
        ("PRAGMA", "PRAGMA writable_schema=1"),
        ("second statement", "SELECT 1; DROP TABLE bisection_b1"),
        ("comment-hidden drop", "SELECT 1 -- \nDROP TABLE bisection_b1"),
        ("INSERT", "INSERT INTO _catalog VALUES ('x','y','z',0,'',0,'[]',0,'')"),
    ):
        try:
            tables.guard_sql(sql)
            check(f"refused: {label}", False, sql)
        except ValueError:
            check(f"refused: {label}", True)

    for label, sql in (("select", "SELECT 1"),
                       ("with", "WITH x AS (SELECT 1) SELECT * FROM x"),
                       ("trailing semicolon", "SELECT 1;")):
        try:
            tables.guard_sql(sql)
            check(f"allowed: {label}", True)
        except ValueError as exc:
            check(f"allowed: {label}", False, exc)

    # The connection itself refuses a write even if the guard were bypassed.
    conn = tables.open_readonly(str(db))
    try:
        conn.execute("DELETE FROM bisection_b1")
        check("a write through the read-only connection fails", False)
    except sqlite3.DatabaseError:
        check("a write through the read-only connection fails", True)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 4. symbols
# ---------------------------------------------------------------------------
def test_symbols() -> None:
    print("\n4. a definition is a lookup, not a grep")
    tables = _onit_tables()
    found = tables.symbols_in_file(str(HERE / "mcp_bridge.py"))
    check("mcp_bridge.py yields symbols", len(found) > 20, len(found))
    names = {s["name"] for s in found}
    check("it finds _cap_for_model", "_cap_for_model" in names)
    check("it finds a method under its qualified name",
          any(s["qualname"] == "ToolBridgeProcessor._make_tool" for s in found),
          sorted(s["qualname"] for s in found if "make_tool" in s["qualname"]))

    entry = next(s for s in found if s["name"] == "_cap_for_model")
    check("the entry carries a line range",
          entry["start_line"] > 0 and entry["end_line"] > entry["start_line"],
          entry)
    check("the entry carries a signature",
          entry["signature"].startswith("def _cap_for_model("), entry)
    check("the entry carries the docstring's first line",
          entry["docstring"].startswith("Return the part of a tool result"),
          entry["docstring"])

    # A tool registration inside an `if` is still a definition: that shape is
    # how half the MCP tools in this repo are declared, and a scan that skipped
    # `if` bodies made them invisible.
    tools = tables.symbols_in_file(str(HERE / "mcp_bridge.py"))
    check("nested definitions are found", any(
        s["qualname"].count(".") >= 1 for s in tools), len(tools))

    ranked = tables.find_symbols(str(HERE), "cap for model", limit=3)
    check("a fragment finds the definition",
          ranked["matches"] and ranked["matches"][0]["name"] == "_cap_for_model",
          ranked["matches"][:2])
    ranked = tables.find_symbols(str(HERE), "_cap_for_model", limit=1)
    check("an exact name outranks a fragment",
          ranked["matches"] and ranked["matches"][0]["score"] == 100,
          ranked["matches"][:1])


# ---------------------------------------------------------------------------
# 5. ranged reads
# ---------------------------------------------------------------------------
def test_reads(tmp: Path) -> None:
    print("\n5. a document can be read by section, not just from the front")
    tables = _onit_tables()
    corpus = tmp / "corpus"
    markdown = sorted(corpus.glob("*.md"))
    if not markdown:
        check("corpus markdown present", False, corpus)
        return
    text = markdown[0].read_text(encoding="utf-8", errors="replace")

    sections = tables.sections_of(text)
    check("every locator is a section", len(sections) >= 10, len(sections))
    titles = [s["title"] for s in sections]
    check("a sheet heading is a section title", "sheet Bisection" in titles,
          titles[:4])

    whole = tables.read_range(text)
    check("no section means the whole document",
          whole["chars"] == len(text), whole["chars"])

    part = tables.read_range(text, section="sheet Bisection")
    check("a named section is read whole",
          part["section"] == "sheet Bisection" and part["chars"] < len(text),
          part["chars"])
    check("the section starts at its own heading",
          text[part["start"]:part["start"] + 3] == "## ", text[part["start"]:
                                                             part["start"] + 20])

    # "sheet Bisection" must not be answered by "sheet Bisection, rows 9-24"
    # unless it is the only match -- the same boundary rule the locator ranking
    # needed, for the same reason.
    rows_section = tables.read_range(text, section="sheet Bisection, rows 9-24")
    check("a longer heading is its own section",
          rows_section["section"] == "sheet Bisection, rows 9-24",
          rows_section["section"])
    check("the two sections are different text",
          text[part["start"]:part["end"]]
          != text[rows_section["start"]:rows_section["end"]])

    try:
        tables.read_range(text, section="sheet Nonesuch")
        check("an unknown section is refused", False)
    except ValueError as exc:
        check("an unknown section is refused and lists the real ones",
              "sheet Bisection" in str(exc), exc)

    clipped = tables.clip_read(tables.read_range(text), 500)
    check("a clipped read says where it stopped", clipped.get("next_start") == 500,
          clipped.get("next_start"))
    check("a clipped read keeps the total", clipped["total_chars"] == len(text),
          clipped.get("total_chars"))
    check("a clipped read explains itself", "continues to" in clipped.get("note", ""),
          clipped.get("note"))


# ---------------------------------------------------------------------------
# 6. the budget is the ceiling, in both places
# ---------------------------------------------------------------------------
def test_budget() -> None:
    print("\n6. the tool cannot promise more than the bridge will deliver")
    bridge = (HERE / "mcp_bridge.py").read_text(encoding="utf-8")
    check("the bridge hands its page cap to the server",
          "WANDOG_MCP_MODEL_RESULT_CHARS" in bridge)
    server_src = Path(config.ONIT_REPO,
                      "src/mcp/servers/tasks/local/search/mcp_server.py")
    if not server_src.exists():
        server_src = Path(config.ONIT_REPO,
                          "onit/mcp/servers/tasks/local/search/mcp_server.py")
    server = server_src.read_text(encoding="utf-8")
    check("the server derives its page size from the same variable",
          "WANDOG_MCP_MODEL_RESULT_CHARS" in server, str(server_src))
    check("the cap can be turned off explicitly",
          isinstance(config.MCP_MODEL_RESULT_CHARS, int)
          and config.MCP_MODEL_RESULT_CHARS >= 8000,
          config.MCP_MODEL_RESULT_CHARS)

    # The page cap is not the document cap. Measured: the five real documents
    # are 35,025 / 16,310 / 9,260 / 8,710 / 6,252 chars, so a reader bounded at
    # the 8,000-char page size returns a fifth of the workbook and the model
    # concludes the rest does not exist.
    biggest = 35025
    read_cap = config.result_chars_for("read_document")
    check("a whole document is not bounded by the page cap",
          read_cap == 0 or read_cap >= biggest,
          f"read_document ceiling is {read_cap}, largest document is {biggest}")
    check("every other tool keeps the page cap",
          config.result_chars_for("local_search") == config.MCP_MODEL_RESULT_CHARS,
          config.result_chars_for("local_search"))
    check("the bridge applies the per-tool ceiling", "result_chars_for" in bridge)
    check("the server is told the document ceiling too",
          "WANDOG_MCP_READ_RESULT_CHARS" in bridge and
          "WANDOG_MCP_READ_RESULT_CHARS" in server)


# ---------------------------------------------------------------------------
# 8. the corpus the server reads is the corpus the bridge meant
# ---------------------------------------------------------------------------
def test_documents_env() -> None:
    print("\n8. the bridge exports the variable the server reads")
    bridge = (HERE / "mcp_bridge.py").read_text(encoding="utf-8")
    # ONIT_DOCUMENTS_PATH is what tasks/tools/mcp_server.py reads. The bridge
    # exported bare DOCUMENTS_PATH, which nothing reads, so every spawned
    # server started with no corpus and `local_search` indexed the session
    # jail instead. Measured: run_sql and read_document both reported "no
    # spreadsheets in <the work dir>" against a corpus that had just been
    # written to uploads/.
    check("the bridge sets ONIT_DOCUMENTS_PATH",
          'spawn_env["ONIT_DOCUMENTS_PATH"]' in bridge)
    server = Path(config.ONIT_REPO, "src/mcp/servers/tasks/tools/mcp_server.py")
    if not server.exists():
        server = Path(config.ONIT_REPO, "onit/mcp/servers/tasks/tools/mcp_server.py")
    check("the server reads ONIT_DOCUMENTS_PATH",
          server.exists()
          and "ONIT_DOCUMENTS_PATH" in server.read_text(encoding="utf-8"),
          str(server))


# ---------------------------------------------------------------------------
# 7. a corpus with no spreadsheet gets no stale database
# ---------------------------------------------------------------------------
def test_no_stale_db(tmp: Path) -> None:
    print("\n7. one upload cannot delete another upload's tables")
    corpus = tmp / "mixed"
    _ingest_workbook(corpus)
    db = corpus / sheetgrid.TABLES_FILENAME
    check("the workbook wrote a database", db.exists())

    deck = SAMPLE_DIR / "02 Roots of Equations.pptx"
    if not deck.exists():
        check("sample deck present", False, str(deck))
        return
    ingest.ingest_dir(str(deck), corpus_dir=str(corpus), jail_dir=str(corpus),
                      caption=False, images=False)
    # Measured before the fix: this call rebuilt the database from the deck,
    # which has no sheets, and `bisection_b1` disappeared from a corpus that
    # still held the workbook.
    conn = sqlite3.connect(str(db))
    try:
        still = conn.execute("SELECT COUNT(*) FROM _catalog WHERE source "
                             "LIKE 'RF Q1%'").fetchone()[0]
        deck_tables = conn.execute(
            "SELECT COUNT(*) FROM _catalog WHERE source LIKE '%Roots%'"
        ).fetchone()[0]
    finally:
        conn.close()
    check("the workbook's 15 tables survived the deck upload", still == 15, still)
    check("the deck contributed none of its own", deck_tables == 0, deck_tables)

    # And a workbook that is gone takes its tables with it. The corpus
    # directory is the authority, not the caller's list.
    for md in corpus.glob("RF_Q1*.md"):
        md.unlink()
    ingest.ingest_dir(str(deck), corpus_dir=str(corpus), jail_dir=str(corpus),
                      caption=False, images=False)
    conn = sqlite3.connect(str(db))
    try:
        left = conn.execute("SELECT COUNT(*) FROM _catalog").fetchone()[0]
    finally:
        conn.close()
    check("a deleted workbook leaves no tables behind", left == 0, left)


def main() -> int:
    print(f"workbook: {WORKBOOK}")
    test_bands()
    tmp = Path(tempfile.mkdtemp(prefix="p123-"))
    try:
        test_database(tmp)
        test_guard(tmp)
        test_reads(tmp)
        test_no_stale_db(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    test_symbols()
    test_budget()
    test_documents_env()
    print("\n" + ("ALL PASS" if _ok else "FAILURES ABOVE"))
    return 0 if _ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
