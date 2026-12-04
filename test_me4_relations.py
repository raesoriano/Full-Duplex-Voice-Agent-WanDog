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
    check("org_count(all)", (r["status"], r["value"]), ("success", 22))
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
    print(f"\n{_PASS} passed, {_FAIL} failed")
    return 0 if _FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
