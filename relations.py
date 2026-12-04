"""Relations a passage cannot hold: who reports to whom, what unlocks what.

Why this module exists
----------------------
`tables.sqlite3` holds tables the document *drew*: a workbook's sheet, a PDF's
ruled table, a DOCX's `w:tbl`. Three questions on the ME4 corpus have no such
table and are the ones the agent gets wrong:

    "how many department chairs"          a LEVEL in a diagram, not a table
    "what does AI 301 require"            an edge between two rows
    "how many branches in Luzon"          a row in one table, a count in another

The word-bag graph answered none of them. Measured on me4.zip, before this
module: `document_coverage("AI 202")` returned `[]`, and 0 of the 1,408 terms
in `graph.sqlite3` contained a digit -- a course code was not an entity at all.

What it does instead
--------------------
It does not invent a second database. It writes **views over the tables the
ingester already produced**, so a relation and the rows it relates can never
disagree: `course_prereq` is a SELECT over the curriculum's own tables, not a
copy of them. The one exception is `org_position`, which is a real table
because the org chart is drawn as rectangles and there is no table to view.

Every view carries the source and the locator, so a count is citable. That is
the property the plan doc calls Rule 5 and the one thing the old graph lacked.

What is deliberately absent
---------------------------
No graph library, no new database file, no embeddings. A 51-node prerequisite
DAG closes with a recursive CTE, which is what `course_prereqs` uses.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# A course code as this corpus writes it: two or three letters, a space, three
# digits. `AI 301`, `CS 101`, `CAP 401`, `NT 101`.
COURSE_CODE_RE = re.compile(r"\b([A-Z]{2,3})\s*(\d{3})\b")

# What a prerequisite cell holds when it is not a course code. Kept as text so
# the answer can say "AI 405 needs 120 units earned" rather than dropping the
# only true thing about it.
NON_COURSE_PREREQ_RE = re.compile(
    r"(\d+\s*units|senior standing|consent|departmental|none)", re.IGNORECASE)

ORG_TABLE = "org_position"

# Phase D: a person's name as this corpus writes it -- an honorific, then one
# to three capitalised words. Used to count the people NAMED, which is a
# different question from the positions DRAWN.
#
# Measured on UAI_Org_Chart.pdf: 24 matches, 22 of them the drawn boxes and 2
# from the "not expanded" prose. The regex is deliberately narrow (an honorific
# is required) because a bare capitalised phrase in this chart is a title, not a
# name: "Dept. Chair, AI Systems" would otherwise count as a person.
PERSON_NAME_RE = re.compile(
    r"\b(?:Dr|Mr|Ms|Mrs|Prof|Atty|Engr)\.?\s+"
    r"([A-Z][A-Za-z'\-]+(?:\s+[A-Z]\.)?(?:\s+[A-Z][A-Za-z'\-]+){1,3})")

# A position title that the chart draws as a LEVEL, in the order the chart
# stacks them. Kept here rather than derived, because "vice chancellor" and
# "chancellor" share a word and a substring match gets the hierarchy wrong.
ORG_LEVELS = ("chancellor", "vice chancellor", "dean", "chair")


# ---------------------------------------------------------------------------
# Reading the tables that exist
# ---------------------------------------------------------------------------
def _tables(conn: sqlite3.Connection) -> Dict[str, Dict[str, Any]]:
    """Every table in `_catalog`, keyed by table name, with its columns."""
    import json

    out: Dict[str, Dict[str, Any]] = {}
    try:
        rows = conn.execute(
            "SELECT table_name, source, sheet, columns FROM _catalog").fetchall()
    except sqlite3.DatabaseError:
        return out
    for name, source, sheet, columns in rows:
        try:
            cols = json.loads(columns) if columns else []
        except Exception:
            cols = []
        out[name] = {"source": source, "sheet": sheet, "columns": cols}
    return out


def _has(cols: Sequence[str], *wanted: str) -> bool:
    """True when every one of `wanted` is present, ignoring case and punctuation.

    Column names are derived from the document's own header text, so a header
    `Pre-requisite(s)` becomes `pre_requisite_s`. Matching on a normalised form
    rather than an exact string is what lets this survive a re-export of the
    same document with one more space in a header.
    """
    have = {_norm(c) for c in cols}
    return all(_norm(w) in have for w in wanted)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def _col(cols: Sequence[str], wanted: str) -> str:
    for c in cols:
        if _norm(c) == _norm(wanted):
            return c
    raise KeyError(wanted)


# ---------------------------------------------------------------------------
# Course prerequisites
# ---------------------------------------------------------------------------
def parse_prereqs(cell: Any) -> Tuple[List[str], str]:
    """(course codes, the non-course text) from one prerequisite cell.

    `AI 101, CS 101` is two edges. `>= 120 units earned` is zero edges and one
    sentence, and the sentence is kept because it is the only true statement
    about that course's requirement -- dropping it makes AI 405 look
    unconditional, which is a wrong answer rather than a missing one.
    """
    text = str(cell or "").strip()
    if not text or _norm(text) == "none":
        return [], ""
    codes = [f"{m.group(1)} {m.group(2)}" for m in COURSE_CODE_RE.finditer(text)]
    rest = COURSE_CODE_RE.sub(" ", text)
    rest = re.sub(r"[,;/]|\band\b|\bor\b", " ", rest)
    rest = " ".join(rest.split()).strip(" .")
    # A leftover that is only punctuation or a bare word like "None" is not a
    # requirement worth a column.
    if rest and not NON_COURSE_PREREQ_RE.search(rest) and len(rest) < 4:
        rest = ""
    return codes, rest


# ---------------------------------------------------------------------------
# Building the views
# ---------------------------------------------------------------------------
def build(db_path: str) -> Dict[str, Any]:
    """Create or refresh every relation view in `tables.sqlite3`.

    Idempotent and cheap: each view is DROP + CREATE from the tables present in
    this call, so a re-ingest cannot leave a view describing a table that is
    gone. Returns what was built and what was skipped, because "the org chart
    view is missing" and "the org chart was never parsed" are different facts
    and the caller needs to tell them apart.
    """
    import os

    if not os.path.exists(db_path):
        return {"views": [], "skipped": [], "db": ""}
    conn = sqlite3.connect(db_path)
    try:
        tables = _tables(conn)
        built: List[str] = []
        skipped: List[Dict[str, str]] = []
        built += _view_branch_island(conn, tables, skipped)
        built += _view_branch(conn, tables, skipped)
        built += _view_course(conn, tables, skipped)
        built += _view_course_prereq(conn, tables, skipped)
        built += _view_org(conn, tables, skipped)
        conn.commit()
        return {"views": built, "skipped": skipped, "db": db_path}
    finally:
        conn.close()


def _drop(conn: sqlite3.Connection, name: str) -> None:
    conn.execute(f'DROP VIEW IF EXISTS "{name}"')


def _view_branch_island(conn, tables, skipped) -> List[str]:
    """`branch_island` -- the island summary, TOTAL row included and labelled.

    The TOTAL row is kept, not filtered. It is the document's own arithmetic
    check: if the three islands do not sum to it, the extraction lost a row, and
    a caller that silently dropped TOTAL could not notice.
    """
    found = [n for n, t in tables.items()
             if _has(t["columns"], "island", "branches")]
    if not found:
        skipped.append({"view": "branch_island", "why": "no island summary table"})
        return []
    name = found[0]
    cols = tables[name]["columns"]
    stores = next((c for c in cols if _norm(c).startswith("24div7")), "")
    staff = next((c for c in cols if "staff" in _norm(c)), "")
    _drop(conn, "branch_island")
    conn.execute(
        f'CREATE VIEW branch_island AS SELECT '
        f'{_q(conn, cols[0])} AS island, '
        f'{_q(conn, _col(cols, "branches"))} AS branches, '
        f'{_q(conn, stores) if stores else "NULL"} AS stores_24_7, '
        f'{_q(conn, staff) if staff else "NULL"} AS avg_staff, '
        f"'{tables[name]['source']}' AS source, "
        f"'{tables[name]['sheet']}' AS locator "
        f'FROM "{name}"')
    return ["branch_island"]


def _view_branch(conn, tables, skipped) -> List[str]:
    """`branch` -- the roster: code, name, city/region, manager."""
    found = [n for n, t in tables.items()
             if _has(t["columns"], "branch_name", "store_code")]
    if not found:
        skipped.append({"view": "branch", "why": "no branch roster table"})
        return []
    name = found[0]
    cols = tables[name]["columns"]
    city = next((c for c in cols if "city" in _norm(c) or "region" in _norm(c)), "")
    mgr = next((c for c in cols if "manager" in _norm(c)), "")
    _drop(conn, "branch")
    conn.execute(
        f'CREATE VIEW branch AS SELECT '
        f'{_q(conn, _col(cols, "store_code"))} AS code, '
        f'{_q(conn, _col(cols, "branch_name"))} AS name, '
        f'{_q(conn, city) if city else "NULL"} AS city_region, '
        f'{_q(conn, mgr) if mgr else "NULL"} AS manager, '
        f"'{tables[name]['source']}' AS source, "
        f"'{tables[name]['sheet']}' AS locator "
        f'FROM "{name}"')
    return ["branch"]


def _course_tables(tables) -> List[str]:
    """Every table that holds course codes and units, in document order.

    The curriculum writes one table per semester, so "all courses" is a union
    over eight tables. They are collected by their columns, not by a name, so a
    curriculum that adds a summer term needs no change here.
    """
    found = [n for n, t in tables.items()
             if _has(t["columns"], "course_code", "units")]
    # The course-description table (code, units, description) is a superset
    # that repeats every code. It is excluded from the course union so a course
    # is counted once, and used for the title fallback instead.
    found = [n for n in found if _has(tables[n]["columns"], "descriptive_title")]
    return sorted(found, key=lambda n: (tables[n]["source"], tables[n]["sheet"]))


def _view_course(conn, tables, skipped) -> List[str]:
    """`course` -- one row per course code, with units and the semester it sits in.

    A row whose `course_code` is empty is the semester's own "Semester Total"
    line. It is excluded: it is arithmetic about the table, not a course, and
    counting it is how 51 courses becomes 59.
    """
    names = _course_tables(tables)
    if not names:
        skipped.append({"view": "course", "why": "no course table"})
        return []
    parts = []
    for n in names:
        cols = tables[n]["columns"]
        title = next((c for c in cols if "title" in _norm(c)), "")
        parts.append(
            f'SELECT {_q(conn, _col(cols, "course_code"))} AS code, '
            f'{_q(conn, title) if title else "NULL"} AS title, '
            f'{_q(conn, _col(cols, "units"))} AS units, '
            f"'{tables[n]['source']}' AS source, "
            f"'{tables[n]['sheet']}' AS locator "
            f'FROM "{n}"')
    _drop(conn, "course")
    conn.execute(
        "CREATE VIEW course AS SELECT * FROM ("
        + " UNION ALL ".join(parts)
        + ") WHERE code IS NOT NULL AND TRIM(code) <> ''")
    return ["course"]


def _view_course_prereq(conn, tables, skipped) -> List[str]:
    """`course_prereq` -- one row per (course, prerequisite) edge.

    Parsed in Python, not in SQL, because the cell holds prose as well as codes
    and the split has to keep both halves. The parsed rows go into a real table
    so the view can be a plain SELECT and `run_sql` can read it without a
    parser.
    """
    names = _course_tables(tables)
    if not names:
        skipped.append({"view": "course_prereq", "why": "no course table"})
        return []
    rows: List[Tuple[str, str, str, str, str]] = []
    dangling: List[Tuple[str, str]] = []
    for n in names:
        cols = tables[n]["columns"]
        prereq_col = next((c for c in cols if "prereq" in _norm(c)
                           or "pre_requisite" in _norm(c)), "")
        if not prereq_col:
            continue
        try:
            got = conn.execute(
                f'SELECT {_q(conn, _col(cols, "course_code"))}, '
                f'{_q(conn, prereq_col)} FROM "{n}"').fetchall()
        except sqlite3.DatabaseError:
            continue
        for code, cell in got:
            code = str(code or "").strip()
            if not code:
                continue
            codes, note = parse_prereqs(cell)
            for p in codes:
                rows.append((code, p, "course", tables[n]["source"],
                             tables[n]["sheet"]))
            if note:
                rows.append((code, note, "requirement", tables[n]["source"],
                             tables[n]["sheet"]))
    if not rows:
        skipped.append({"view": "course_prereq", "why": "no prerequisite column"})
        return []
    conn.execute("DROP TABLE IF EXISTS _course_prereq")
    conn.execute(
        "CREATE TABLE _course_prereq (course TEXT, prereq TEXT, kind TEXT, "
        "source TEXT, locator TEXT)")
    conn.executemany(
        "INSERT INTO _course_prereq VALUES (?,?,?,?,?)", rows)
    _drop(conn, "course_prereq")
    conn.execute("CREATE VIEW course_prereq AS SELECT * FROM _course_prereq")
    # Every prerequisite must name a course the corpus also lists. A dangling
    # edge is a parse failure, not a fact, and it is the check that catches
    # `>= 120 units` being mistaken for a code.
    known = {c for (c,) in conn.execute(
        "SELECT DISTINCT code FROM course").fetchall() if c}
    dangling = [(c, p) for c, p, kind, _s, _l in rows
                if kind == "course" and p not in known]
    if dangling:
        skipped.append({"view": "course_prereq",
                        "why": f"{len(dangling)} prerequisite(s) name no course",
                        "detail": [f"{c} -> {p}" for c, p in dangling[:10]]})
    return ["course_prereq"]


def _view_org(conn, tables, skipped) -> List[str]:
    """`org_position` -- the box tree, when the PDF extractor found one."""
    if ORG_TABLE not in tables and not _has_org_table(conn):
        skipped.append({"view": "org_position",
                        "why": "no box tree in any document"})
        return []
    # `org_position` is a real table written by ingest, so there is no view to
    # build. This branch exists to report it as present rather than missing.
    return [ORG_TABLE]


def _has_org_table(conn) -> bool:
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (ORG_TABLE,)).fetchone()
    return row is not None


def _q(conn: sqlite3.Connection, name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


# ---------------------------------------------------------------------------
# The typed queries the tools run
# ---------------------------------------------------------------------------
def org_count(db_path: str, level: str = "") -> Dict[str, Any]:
    """How many positions are drawn, optionally at one level.

    Returns the count AND the breakdown by level, always. The org chart has
    three defensible answers to "how many people" -- 13 chairs, 22 positions,
    24 named -- and a tool that returns one number without the others is how a
    right answer gets spoken as a wrong one.
    """
    conn = _open(db_path)
    try:
        if not _has_org_table(conn):
            return _status("not_found", "no org chart in this corpus")
        scopes = _org_scopes(conn)
        by_level = scopes["by_level"]
        total = scopes["positions"]
        # An empty table is not a corpus with zero positions -- it is a corpus
        # with no org chart, and the difference is a refusal versus a "0".
        # `_has_org_table` only proves the DDL ran, which it does for every
        # ingest because the schema is executed unconditionally.
        if not total:
            return _status("not_found", "the org chart holds no positions")
        evidence = _org_evidence(conn)
        if level:
            wanted = _norm(level)
            hit = [n for lv, n in by_level.items() if _norm(lv) == wanted]
            if not hit:
                # `chair` is not a level name; the level is `chair` in this
                # table but a caller says "chairs". A substring match is what
                # makes the tool usable, and the breakdown is returned either
                # way so the caller can see why.
                hit = [n for lv, n in by_level.items()
                       if wanted and wanted in _norm(lv)]
            if not hit:
                return _status(
                    "not_found", f"no level matching {level!r}",
                    breakdown=by_level, value=total, scopes=scopes["scopes"])
            return {"status": "success", "value": sum(hit),
                    "level": level, "breakdown": by_level, "total": total,
                    "scopes": scopes["scopes"], "evidence": evidence}
        return _org_ambiguous(level, total, by_level, scopes, evidence)
    finally:
        conn.close()


def _org_scopes(conn) -> Dict[str, Any]:
    """The three counts this chart supports, each with its own question.

    Measured on UAI_Org_Chart.pdf: 13 chairs, 22 positions drawn, 24 people
    named. All three are right, and which one is wanted depends on the word the
    caller used. Returning one of them unlabelled is how a right answer gets
    spoken as a wrong one -- the failure Phase D exists to stop.
    """
    rows = conn.execute(
        "SELECT level, holder, title FROM org_position").fetchall()
    by_level: Dict[str, int] = {}
    for lv, _holder, _title in rows:
        by_level[str(lv)] = by_level.get(str(lv), 0) + 1
    holders = {(_norm(str(h)) if h else "") for _lv, h, _t in rows}
    holders.discard("")
    # The named set comes from `org_named` when the ingester wrote it, because
    # the prose adds people the boxes do not hold. Falling back to the holders
    # keeps an older corpus answerable rather than crashing on it.
    named = len(holders)
    if _exists(conn, "org_named"):
        row = conn.execute("SELECT COUNT(DISTINCT name) FROM org_named").fetchone()
        if row and row[0]:
            named = row[0]
    return {
        "by_level": by_level,
        "positions": len(rows),
        "people_named": named,
        "people_in_chart": len(holders),
        "scopes": {
            "chairs": by_level.get("chair", 0),
            "positions": len(rows),
            "people_named": named,
            "people_in_chart": len(holders),
        },
    }


def _org_ambiguous(level: str, total: int, by_level: Dict[str, int],
                   scopes: Dict[str, Any], evidence: List) -> Dict[str, Any]:
    """An unscoped "how many people" is answered with all three, not one.

    `needs_review` is the status the plan doc's Rule 4 asks for: the tool knows
    the answer is scope-dependent, so it says so instead of guessing. The
    caller can then ask which one, or read the labels.

    `value` is still filled -- with the DRAWN POSITIONS count -- because a
    caller that ignores the status must get the number the chart literally
    shows, not a silently larger one.
    """
    named = scopes["people_named"]
    in_chart = scopes["people_in_chart"]
    out: Dict[str, Any] = {
        "status": "needs_review",
        "value": total,
        "breakdown": by_level,
        "total": total,
        "scopes": scopes["scopes"],
        "evidence": evidence,
        "note": (
            "this chart supports three different counts; say which one is "
            f"meant -- {scopes['scopes']['chairs']} department chairs, "
            f"{total} positions drawn, {named} people named"),
    }
    # Only genuinely ambiguous when the numbers differ. A chart where every
    # drawn box names one person has one answer and must not be hedged.
    if named == in_chart == total:
        out["status"] = "success"
        out.pop("note", None)
    return out


def _org_evidence(conn) -> List[Dict[str, Any]]:
    rows = conn.execute(
        "SELECT source, locator, COUNT(*) FROM org_position "
        "GROUP BY source, locator").fetchall()
    return [{"source": s, "locator": l, "positions": n} for s, l, n in rows]


def org_person(db_path: str, name: str = "") -> Dict[str, Any]:
    """One named person's title, who they report to, and where it is written."""
    conn = _open(db_path)
    try:
        if not _has_org_table(conn):
            return _status("not_found", "no org chart in this corpus")
        wanted = _norm(name)
        if not wanted:
            return _status("not_found", "no name given")
        rows = conn.execute(
            "SELECT title, holder, credentials, level, reports_to, source, "
            "locator FROM org_position").fetchall()
        hits = [r for r in rows if wanted in _norm(str(r[1]))]
        if not hits:
            hits = [r for r in rows if wanted in _norm(str(r[0]))]
        if not hits:
            return _status("not_found", f"no position or person matching {name!r}")
        return {"status": "success", "matches": [
            {"title": t, "holder": h, "credentials": c, "level": lv,
             "reports_to": p, "source": s, "locator": loc}
            for t, h, c, lv, p, s, loc in hits]}
    finally:
        conn.close()


def course_prereqs(db_path: str, code: str = "", depth: int = 0) -> Dict[str, Any]:
    """Direct and transitive prerequisites of one course, by recursive CTE."""
    conn = _open(db_path)
    try:
        if not _exists(conn, "course_prereq"):
            return _status("not_found", "no prerequisite table in this corpus")
        wanted = " ".join(str(code or "").split()).upper()
        if not wanted:
            return _status("not_found", "no course code given")
        direct = conn.execute(
            "SELECT prereq, kind FROM course_prereq WHERE course=?",
            (wanted,)).fetchall()
        if not direct and not conn.execute(
                "SELECT 1 FROM course WHERE code=?", (wanted,)).fetchone():
            return _status("not_found", f"no course {wanted!r} in this corpus")
        hops = max(1, min(int(depth or 6), 12))
        chain = conn.execute(
            "WITH RECURSIVE walk(code, dist) AS ("
            "  SELECT prereq, 1 FROM course_prereq "
            "   WHERE course=? AND kind='course'"
            "  UNION"
            "  SELECT p.prereq, walk.dist+1 FROM course_prereq p"
            "   JOIN walk ON p.course = walk.code"
            "   WHERE p.kind='course' AND walk.dist < ?"
            ") SELECT code, MIN(dist) FROM walk GROUP BY code "
            "ORDER BY 2, 1", (wanted, hops)).fetchall()
        req = conn.execute(
            "SELECT prereq FROM course_prereq WHERE course=? AND kind<>'course'",
            (wanted,)).fetchall()
        titles = {}
        if _exists(conn, "course"):
            for c, t in conn.execute(
                    "SELECT code, title FROM course WHERE code IN "
                    f"({','.join('?' * (len(chain) + 1))})",
                    [wanted] + [c for c, _d in chain]).fetchall():
                titles[c] = t
        return {"status": "success", "course": wanted,
                "title": titles.get(wanted, ""),
                "direct": [{"course": p, "title": titles.get(p, "")}
                           for p, k in direct if k == "course"],
                "requirements": [p for p, _k in req],
                "transitive": [{"course": c, "title": titles.get(c, ""),
                                "distance": d} for c, d in chain
                               if c != wanted],
                "count": len([c for c, _d in chain if c != wanted]),
                "evidence": _prereq_evidence(conn, wanted)}
    finally:
        conn.close()


def _prereq_evidence(conn, code: str) -> List[Dict[str, Any]]:
    rows = conn.execute(
        "SELECT source, locator FROM course_prereq WHERE course=? "
        "GROUP BY source, locator", (code,)).fetchall()
    return [{"source": s, "locator": l} for s, l in rows]


def branch_count(db_path: str, island: str = "") -> Dict[str, Any]:
    """Branches overall or on one island, with the document's own TOTAL."""
    conn = _open(db_path)
    try:
        if not _exists(conn, "branch_island"):
            return _status("not_found", "no island summary in this corpus")
        rows = conn.execute(
            "SELECT island, branches, stores_24_7, avg_staff, source, locator "
            "FROM branch_island").fetchall()
        by_island = {str(i): n for i, n, *_ in rows if str(i).upper() != "TOTAL"}
        total_row = next((n for i, n, *_ in rows if str(i).upper() == "TOTAL"),
                         None)
        evidence = [{"source": s, "locator": l} for *_x, s, l in rows]
        if island:
            wanted = _norm(island)
            hit = [(i, n) for i, n, *_ in rows
                   if _norm(str(i)) == wanted or (wanted and wanted in _norm(str(i)))]
            if not hit:
                return _status("not_found", f"no island matching {island!r}",
                               breakdown=by_island)
            return {"status": "success", "value": sum(n for _i, n in hit),
                    "island": island, "breakdown": by_island,
                    "total": total_row, "evidence": evidence}
        value = total_row if total_row is not None else sum(by_island.values())
        out = {"status": "success", "value": value, "breakdown": by_island,
               "total": total_row, "evidence": evidence}
        # The document states its own total, so the two can be compared. A
        # mismatch is an extraction fault and the caller must see it.
        if total_row is not None and sum(by_island.values()) != total_row:
            out["status"] = "needs_review"
            out["note"] = (
                f"the islands sum to {sum(by_island.values())} but the "
                f"document's TOTAL row says {total_row}")
        return out
    finally:
        conn.close()


# ---------------------------------------------------------------------------
def _open(db_path: str) -> sqlite3.Connection:
    import os

    if not os.path.exists(db_path):
        raise ValueError(f"no table database at {db_path}")
    return sqlite3.connect(f"file:{os.path.abspath(db_path)}?mode=ro", uri=True)


def _exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name=?", (name,)).fetchone() is not None


def _status(status: str, why: str, **extra) -> Dict[str, Any]:
    out = {"status": status, "note": why, "value": None}
    out.update(extra)
    return out
