"""The ME4 corpus's real numbers, as assertions (Phase F of the zip rebuild).

Why this file exists
--------------------
Every other test in this repo checks that a mechanism works. This one checks
that the ANSWERS are right, which is a different property: `run_sql` can return
`status: success` with a wrong count, and the verifier cannot catch it because
a passage cannot be counted. So each assertion here is a fact with a source in
the document, and a regression in extraction or in a relation view shows up as
a wrong number rather than as a green test.

The numbers come from the documents' own summary lines, not from this code:

    51 courses / 152 units      curriculum page 1, "Total Units 152 units"
    38 prerequisite edges       the semester tables' Pre-requisite column
    88 branches / 48 in Luzon   branch directory, island summary TOTAL row
    13 chairs / 22 positions    org chart, 22 drawn boxes

If one of these changes, the document changed -- which is the point.

Run: .venv/bin/python test_me4_relations.py
     (or `pytest test_me4_relations.py`)
"""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import graphlite                                          # noqa: E402
import relations                                          # noqa: E402

# The archive is not committed: it is test input, and it is large. The test
# skips loudly rather than failing when it is absent, because a checkout
# without the fixture is not a broken build.
ARCHIVE = os.environ.get(
    "WANDOG_ME4_ZIP",
    os.path.join(os.path.dirname(HERE), "me4.zip"))

_PASS = 0
_FAIL = 0


def check(label: str, got, want) -> None:
    global _PASS, _FAIL
    if got == want:
        _PASS += 1
        print(f"  PASS  {label}  ({got})")
    else:
        _FAIL += 1
        print(f"  FAIL  {label}  got {got!r}, want {want!r}")


_CORPUS: str = ""


def build_corpus() -> str:
    """Ingest the archive once and return the corpus directory.

    Cached, because an ingest of this archive takes ~2 minutes (the captioning
    and the formula re-read dominate) and every assertion below reads the SAME
    database. Re-ingesting per test made the file take 13 minutes, which is the
    difference between a test that gets run and one that gets skipped.
    """
    global _CORPUS
    if _CORPUS:
        return _CORPUS
    import ingest

    _CORPUS = tempfile.mkdtemp(prefix="me4rel_")
    ingest.ingest_dir(ARCHIVE, corpus_dir=_CORPUS)
    return _CORPUS


def test_phase_a_tables_are_queryable() -> None:
    """Phase A: the DOCX and PDFs reach `tables.sqlite3`, not just the xlsx."""
    print("\n=== PHASE A: every document with a table is queryable ===")
    corpus = build_corpus()
    db = os.path.join(corpus, "tables.sqlite3")
    conn = sqlite3.connect(db)
    try:
        sources = {s for (s,) in conn.execute(
            "SELECT DISTINCT source FROM _catalog").fetchall()}
    finally:
        conn.close()
    # Two workbooks + one docx + two PDFs. The org chart has no ruled table --
    # it is boxes, and it lands in org_position instead.
    check("documents with tables", len(sources), 5)
    check("the branch directory is among them",
          any("Branch_Directory" in s for s in sources), True)
    check("the curriculum is among them",
          any("Curriculum" in s for s in sources), True)


def test_phase_a_counts_match_the_documents() -> None:
    """Phase A: the numbers the documents state about themselves."""
    print("\n=== PHASE A: counts from the tables ===")
    corpus = build_corpus()
    db = os.path.join(corpus, "tables.sqlite3")
    conn = sqlite3.connect(db)
    try:
        check("branches in the roster",
              conn.execute("SELECT count(*) FROM branch").fetchone()[0], 88)
        check("courses",
              conn.execute("SELECT count(*) FROM course").fetchone()[0], 51)
        check("total units",
              int(conn.execute("SELECT sum(units) FROM course").fetchone()[0]),
              152)
        islands = dict(conn.execute(
            "SELECT island, branches FROM branch_island "
            "WHERE island <> 'TOTAL'").fetchall())
        check("islands sum to the document's TOTAL",
              int(sum(islands.values())), 88)
        check("branches in Luzon", int(islands.get("Luzon", -1)), 48)
    finally:
        conn.close()


def test_phase_a_prerequisites() -> None:
    """Phase A: 38 edges, and not one of them names a course that is absent."""
    print("\n=== PHASE A: prerequisite edges ===")
    corpus = build_corpus()
    db = os.path.join(corpus, "tables.sqlite3")
    conn = sqlite3.connect(db)
    try:
        edges = conn.execute(
            "SELECT count(*) FROM course_prereq WHERE kind='course'").fetchone()[0]
        check("prerequisite edges", edges, 38)
        known = {c for (c,) in conn.execute("SELECT code FROM course")}
        dangling = [(a, b) for a, b in conn.execute(
            "SELECT course, prereq FROM course_prereq WHERE kind='course'")
            if b not in known]
        check("dangling edges", dangling, [])
        # The two non-course requirements must survive as text: dropping them
        # makes AI 405 look unconditional, which is a wrong answer.
        reqs = sorted(r for (r,) in conn.execute(
            "SELECT DISTINCT prereq FROM course_prereq WHERE kind='requirement'"))
        check("non-course requirements kept", len(reqs), 2)
    finally:
        conn.close()


def test_phase_a_org_tree() -> None:
    """Phase A: 22 boxes, 13 chairs, and every chair under a dean.

    The tree is the assertion, not just the count. The first implementation
    parented row 2's chairs to row 1's chairs -- a chain, which is
    geometrically true and hierarchically false. A count alone would have
    passed.
    """
    print("\n=== PHASE A: the org chart's box tree ===")
    corpus = build_corpus()
    db = os.path.join(corpus, "tables.sqlite3")
    conn = sqlite3.connect(db)
    try:
        check("positions drawn",
              conn.execute("SELECT count(*) FROM org_position").fetchone()[0], 22)
        levels = dict(conn.execute(
            "SELECT level, count(*) FROM org_position GROUP BY level"))
        check("chairs", levels.get("chair"), 13)
        check("deans", levels.get("dean"), 4)
        check("vice chancellors", levels.get("vice chancellor"), 4)
        check("chancellors", levels.get("chancellor"), 1)
        # Every chair reports to a dean, never to another chair.
        bad = [t for (t,) in conn.execute(
            "SELECT title FROM org_position WHERE level='chair' "
            "AND reports_to NOT LIKE 'Dean%'")]
        check("chairs reporting to a chair", bad, [])
        # One root, and it is the Chancellor.
        roots = [t for (t,) in conn.execute(
            "SELECT title FROM org_position WHERE reports_to IS NULL "
            "OR reports_to=''")]
        check("roots", roots, ["Chancellor"])
    finally:
        conn.close()


def test_phase_c_typed_tools() -> None:
    """Phase C: the tools answer the questions the model was guessing at."""
    print("\n=== PHASE C: typed answer tools ===")
    corpus = build_corpus()
    db = os.path.join(corpus, "tables.sqlite3")

    r = relations.org_count(db, "chair")
    check("org_count(chair)", (r["status"], r["value"]), ("success", 13))
    r = relations.org_count(db)
    # `needs_review`, not `success`: an unscoped "how many people" is the
    # ambiguous case Phase D exists for, and this expectation was written
    # before D. The value is still the drawn count, so a caller that ignores
    # the status gets the number the chart literally shows.
    check("org_count(all)", (r["status"], r["value"]), ("needs_review", 22))
    # The breakdown is the whole point: 13 chairs and 22 positions are both
    # right answers to "how many people", and one number alone invites the
    # other to be spoken as a wrong one.
    check("org_count returns the breakdown",
          sorted(relations.org_count(db)["breakdown"]),
          ["chair", "chancellor", "dean", "vice chancellor"])

    r = relations.branch_count(db, "Luzon")
    check("branch_count(Luzon)", (r["status"], int(r["value"])), ("success", 48))
    r = relations.branch_count(db)
    check("branch_count(all)", (r["status"], int(r["value"])), ("success", 88))

    r = relations.course_prereqs(db, "AI 305")
    direct = [d["course"] for d in r["direct"]]
    check("AI 305 direct prerequisites", direct, ["AI 301"])
    # The document's own chain, read off the semester tables:
    #   AI 305 -> AI 301 -> AI 203 -> AI 202 -> {AI 101, AI 102 -> MT 111}
    # Six distinct courses below AI 305. (An earlier version of this test said
    # 4; that was a guess, and the tables say 6 -- the test was wrong, not the
    # code.)
    check("AI 305 chain length", r["count"], 6)
    check("AI 305 chain is the document's",
          sorted(t["course"] for t in r["transitive"]),
          ["AI 101", "AI 102", "AI 202", "AI 203", "AI 301", "MT 111"])

    r = relations.org_person(db, "Garcia")
    check("org_person finds Noah Garcia", r["status"], "success")
    check("...and his title",
          r["matches"][0]["title"] if r["matches"] else "",
          "Dept. Chair, AI Systems")

    # A question the corpus cannot answer must be a refusal, not a zero.
    r = relations.course_prereqs(db, "ZZ 999")
    check("unknown course is not_found", r["status"], "not_found")


def test_phase_e_count_check() -> None:
    """Phase E: a wrong count is caught deterministically, before any model."""
    print("\n=== PHASE E: the deterministic count check ===")
    import verify

    q = "How many department chairs are there?"
    check("right count passes",
          verify.check_count("There are 13 department chairs.", 13, task=q),
          None)
    check("wrong count is caught",
          verify.check_count("There are 22 department chairs.", 13, task=q)
          is not None, True)
    check("no typed tool, no check",
          verify.check_count("There are 22 department chairs.", None, task=q),
          None)
    # An answer that legitimately carries other figures must not be flagged
    # just because one of them is not the count.
    check("other figures do not trip it",
          verify.check_count("There are 13 chairs across 4 schools.", 13, task=q),
          None)
    # ...but only when the question actually asked for a count.
    check("a non-count question is exempt",
          verify.check_count("The curriculum has 51 courses.", 13,
                             task="What does the curriculum cover?"),
          None)


def test_phase_d_scoped_org_count() -> None:
    """Phase D: "how many people" has three right answers and the tool says so.

    The chart draws 22 positions, holds 13 chairs, and the closing paragraph
    names 2 more people who are explicitly "not expanded". A tool that returns
    one of those unlabelled is how a right answer gets spoken as a wrong one.
    """
    print("\n=== PHASE D: scope disambiguation ===")
    corpus = build_corpus()
    db = os.path.join(corpus, "tables.sqlite3")

    unnamed = relations.org_count(db)
    check("an unscoped count asks for scope", unnamed["status"], "needs_review")
    check("chairs", unnamed["scopes"]["chairs"], 13)
    check("positions drawn", unnamed["scopes"]["positions"], 22)
    check("people named", unnamed["scopes"]["people_named"], 24)
    check("people holding a drawn box", unnamed["scopes"]["people_in_chart"], 22)
    # The number a caller who ignores the status still gets is the drawn one.
    check("the value is the drawn count", unnamed["value"], 22)

    # A scoped question is answered, not hedged.
    for level, want in (("chair", 13), ("dean", 4), ("chancellor", 1),
                        ("vice chancellor", 4)):
        got = relations.org_count(db, level)
        check(f"{level} is answered", got["status"], "success")
        check(f"{level} count", got["value"], want)

    # An unknown level is a refusal, and it still reports the scopes.
    unknown = relations.org_count(db, "grand poobah")
    check("an unknown level refuses", unknown["status"], "not_found")
    check("... and still shows the scopes",
          unknown["scopes"]["chairs"], 13)

    # The two undrawn names are the whole reason the count is 24 and not 22.
    conn = sqlite3.connect(db)
    try:
        undrawn = sorted(r for (r,) in conn.execute(
            "SELECT name FROM org_named WHERE drawn=0"))
    finally:
        conn.close()
    check("two people are named but not drawn", len(undrawn), 2)
    check("they are the ones the prose adds",
          undrawn, ["Grace U. Fuentes", "Leo M. Park"])


def test_phase_b_graph() -> None:
    """Phase B: the graph answers a code question and fits in 2 MB."""
    print("\n=== PHASE B: codes are entities, and the file is bounded ===")
    corpus = build_corpus()
    db = os.path.join(corpus, "graph.sqlite3")

    size = os.path.getsize(db)
    check("graph is under 2 MB", size < 2 * 1024 * 1024, True)
    print(f"        (measured {size:,} bytes)")

    # The question the word-bag could not answer at all.
    hit = graphlite.coverage(db, "AI 202")
    check("document_coverage finds a course code", len(hit["matches"]), 1)
    docs = hit["matches"][0]["documents"] if hit["matches"] else []
    check("... in two documents", len(docs), 2)
    check("... and the curriculum is one of them",
          any("Curriculum" in d["source"] for d in docs), True)

    # A branch code, a SKU code and a course code all resolve.
    for code in ("PHM-2640", "AI 101", "SUP-005"):
        got = graphlite.coverage(db, code)
        check(f"coverage({code!r})", len(got["matches"]) >= 1, True)

    # Codes are a kind of their own, which is what keeps them out of the
    # keep-rule that drops one-document terms.
    conn = sqlite3.connect(db)
    try:
        kinds = dict(conn.execute(
            "SELECT kind, COUNT(*) FROM entities GROUP BY kind"))
    finally:
        conn.close()
    check("codes are indexed as codes", kinds.get("code", 0) > 1000, True)
    print(f"        (kinds: {kinds})")

    # VACUUM is the reason the file is this size; without it the same data
    # occupied 34.8 MB. Assert the freelist, so a regression is caught even if
    # a future corpus happens to be small.
    conn = sqlite3.connect(db)
    try:
        free = conn.execute("PRAGMA freelist_count").fetchone()[0]
        pages = conn.execute("PRAGMA page_count").fetchone()[0]
    finally:
        conn.close()
    check("no free pages are left behind", free, 0)
    print(f"        ({free} free of {pages} pages)")


def test_phase_f_second_chart() -> None:
    """Phase F: a second chart must not overwrite the first.

    This is the regression that mattered. `org_position.id` was assigned as
    `len(rows) + 1` -- a position in one call's list -- while the table is keyed
    on id across the whole corpus. Measured before the fix: uploading a second
    chart into the same directory REPLACED the first chart's Chancellor and
    re-pointed its Dean at the second chart's root, so the corpus held two
    charts and answered about one.
    """
    print("\n=== PHASE F: two charts in one directory ===")
    corpus = tempfile.mkdtemp(prefix="me4two_")
    import ingest

    class Doc:
        def __init__(self, name, boxes):
            self.name = name
            self.blocks = []
            self.meta = {"boxes": boxes}

    first = Doc("chartA.pdf", [
        {"text": "Chancellor\nDr. A. One \u2014 Ph.D.", "parent": "",
         "page": 1, "rect": [0, 0, 10, 10]},
        {"text": "Dean, One\nDr. B. Two \u2014 Ph.D.", "parent": "Chancellor",
         "page": 1, "rect": [0, 20, 10, 30]}])
    second = Doc("chartB.pdf", [
        {"text": "President\nDr. C. Three \u2014 Ph.D.", "parent": "",
         "page": 1, "rect": [0, 0, 10, 10]},
        {"text": "Provost\nDr. D. Four \u2014 Ph.D.", "parent": "President",
         "page": 1, "rect": [0, 20, 10, 30]}])
    for doc in (first, second):
        with open(os.path.join(corpus, doc.name.replace(".pdf", ".md")), "w") as fh:
            fh.write(f"# {doc.name}\n\nSource: {doc.name}\n")
    db = os.path.join(corpus, "tables.sqlite3")
    open(db, "w").close()

    ingest._write_org_positions([first], db)
    ingest._write_org_positions([second], db)

    conn = sqlite3.connect(db)
    try:
        rows = conn.execute(
            "SELECT title, reports_to, source FROM org_position "
            "ORDER BY source, id").fetchall()
    finally:
        conn.close()
    check("both charts survive", len(rows), 4)
    check("the first chart keeps its root",
          ("Chancellor", "", "chartA.pdf") in rows, True)
    check("the second chart has its own root",
          ("President", "", "chartB.pdf") in rows, True)
    # The parent must resolve inside its own document.
    check("chartA's dean reports to chartA's chancellor",
          ("Dean, One", "Chancellor", "chartA.pdf") in rows, True)
    check("chartB's provost reports to chartB's president",
          ("Provost", "President", "chartB.pdf") in rows, True)
    # And no row may report to the other chart's title.
    check("no cross-chart parent",
          [r for r in rows if r[2] == "chartA.pdf" and r[1] == "President"], [])


def test_phase_f_refusal() -> None:
    """Phase F: with no such document, the tools refuse rather than invent."""
    print("\n=== PHASE F: refusal, not invention ===")
    empty = tempfile.mkdtemp(prefix="me4empty_")
    db = os.path.join(empty, "tables.sqlite3")
    conn = sqlite3.connect(db)
    try:
        conn.executescript(ingest_org_schema())
    finally:
        conn.close()

    check("org_count refuses an empty corpus",
          relations.org_count(db)["status"], "not_found")
    check("org_person refuses", relations.org_person(db, "Anyone")["status"],
          "not_found")
    check("course_prereqs refuses",
          relations.course_prereqs(db, "AI 101")["status"], "not_found")
    check("branch_count refuses", relations.branch_count(db)["status"],
          "not_found")
    # A refusal must carry no number, or the count check has something to
    # compare against and a refusal becomes an answer.
    for name, got in (("org_count", relations.org_count(db)),
                      ("branch_count", relations.branch_count(db))):
        check(f"{name} refusal carries no value", got.get("value"), None)


def ingest_org_schema() -> str:
    """The org tables' DDL, without running a whole ingest to get it."""
    import ingest

    return ingest.ORG_SCHEMA


def main() -> int:
    if not os.path.exists(ARCHIVE):
        print(f"SKIP: no archive at {ARCHIVE}")
        print("      set WANDOG_ME4_ZIP to run these assertions")
        return 2
    test_phase_a_tables_are_queryable()
    test_phase_a_counts_match_the_documents()
    test_phase_a_prerequisites()
    test_phase_a_org_tree()
    test_phase_c_typed_tools()
    test_phase_e_count_check()
    test_phase_d_scoped_org_count()
    test_phase_b_graph()
    test_phase_f_second_chart()
    test_phase_f_refusal()
    print(f"\n{_PASS} passed, {_FAIL} failed")
    return 0 if _FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
