"""WanDog -- what the session's corpus actually holds, said to the model.

The problem this module solves
------------------------------
Files survive a restart already. ``session.activate()`` reads the ``.current``
pointer and continues the same folder unless ``--restart-session`` is given, so
the upload, its parsed ``.md``, ``tables.sqlite3``, ``graph.sqlite3`` and
``images/`` are all still on disk when the agent starts again.

What did NOT survive was the model's knowledge that any of it existed.

``context_kwargs = {"messages": []}`` built every session with an empty
context, and nothing in the prompt named the corpus. So a restarted agent sat
in front of six documents, seventeen queryable tables and a 1,415-entity graph
and could only find them by guessing to call ``local_search``. When it did not
guess -- and the prompt gives it no reason to -- it answered from the markdown
it stumbled on, or from nothing at all. That is the shape the user reported as
"struggling at counting and probably hallucinating": the databases were there
and the model had never been told.

What this module does
---------------------
Two functions and one frame processor's worth of data:

``manifest(corpus_dir)``
    A dict describing the corpus as it is on disk *right now*: each document
    with its type and locator count, each table database with its tables and
    row totals, the graph's entity counts by kind. Read-only, and measured at
    ~2 ms for the six-document ME4 corpus (0.45 ms of markdown heads, 0.70 ms
    of ``_catalog``, 0.82 ms of entity counts), so it is cheap enough to
    refresh on every turn rather than cache and go stale.

``briefing(manifest)``
    That dict as the few sentences a model can act on. Not a dump: a dump is
    noise the model skips. It names the count tools, says the databases are the
    source of truth for numbers, and says plainly when the corpus is empty --
    because "no documents" and "documents I could not read" must not look the
    same to the model.

Why a separate module
---------------------
``agent.py`` is the pipeline and ``ingest.py`` is the writer. Neither should
own the question "what is in here", which is read-only, has no Pipecat import,
and is the thing a test can call without a microphone. ``ingest.py`` is 3,900
lines and imports pypdf; a model briefing must not depend on that.

The manifest is derived, never stored
-------------------------------------
No sidecar JSON. A stored manifest is a second source of truth that goes wrong
the first time an ingest is killed halfway, and the whole point of this work is
that a wrong answer about the corpus is worse than no answer. The files ARE the
manifest; this module just reads them.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# The filenames ``sheetgrid`` and ``graphlite`` write. Imported from them where
# possible so the two modules cannot disagree, but guarded: this module must
# import cleanly in a bare checkout, and a constant is not worth an ImportError.
try:  # pragma: no cover - trivial
    from sheetgrid import TABLES_FILENAME as _TABLES_FILENAME
except Exception:  # noqa: BLE001
    _TABLES_FILENAME = "tables.sqlite3"
try:  # pragma: no cover - trivial
    from graphlite import GRAPH_FILENAME as _GRAPH_FILENAME
except Exception:  # noqa: BLE001
    _GRAPH_FILENAME = "graph.sqlite3"

TABLES_FILENAME = _TABLES_FILENAME
GRAPH_FILENAME = _GRAPH_FILENAME

# The dotted directory OnIt's search server keeps its index in. It lives inside
# the corpus (see the server's ``_shared_index_dir``), so a walk of the corpus
# would otherwise count the index as a document.
INDEX_DIRNAME = ".local_search"

# Headers written by ``ingest.write_text_corpus``. The manifest reads these
# rather than the whole file: a 500 KB markdown is 500 KB the manifest does not
# need to know the name of.
_MD_HEAD_LINES = 8


# ---------------------------------------------------------------------------
# Reading the corpus
# ---------------------------------------------------------------------------
def _read_md_head(path: str) -> Dict[str, Any]:
    """The first few lines of a corpus markdown: title, type, locators.

    The locator count is what makes the briefing useful for the question the
    user actually asks -- "how many pages" is answered by the number of ``##``
    headings, and it is a fact about the file rather than a guess.
    """
    title = ""
    kind = ""
    locators = 0
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                s = line.rstrip("\n")
                if i < _MD_HEAD_LINES:
                    if not title and s.startswith("# "):
                        title = s[2:].strip()
                    elif s.startswith("Type:"):
                        kind = s[5:].strip()
                # Count locator headings over the whole file: they are what a
                # citation names, so "how many pages can I cite" is this number.
                # The preamble section is not a locator -- it is the header
                # block, and counting it made every document look one page
                # longer than it is.
                if s.startswith("## ") and s[3:].strip() != "about this file":
                    locators += 1
    except OSError:
        return {}
    if not title:
        title = os.path.basename(path)
    return {"file": os.path.basename(path), "title": title,
            "kind": kind or "unknown", "locators": locators}


def _tables_summary(db_path: str) -> Dict[str, Any]:
    """Every table in ``tables.sqlite3``, grouped by source document.

    ``_catalog`` is the database's own index (sheetgrid writes it), so this
    reads one table rather than opening every data table.
    """
    out: Dict[str, Any] = {"tables": [], "sources": [], "total_rows": 0}
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        logger.debug("tables unreadable at %s: %s", db_path, exc)
        return out
    try:
        rows = conn.execute(
            "SELECT table_name, source, sheet, rows FROM _catalog "
            "ORDER BY source, sheet, table_name").fetchall()
    except sqlite3.Error:
        # A database without _catalog is not ours, or was written by an older
        # ingest. Report it as present with no detail rather than as absent.
        try:
            conn.close()
        finally:
            pass
        return {"tables": [], "sources": [], "total_rows": 0,
                "present": True, "catalog": False}
    finally:
        try:
            conn.close()
        except sqlite3.Error:
            pass

    by_source: Dict[str, Dict[str, Any]] = {}
    for name, source, sheet, nrows in rows:
        entry = by_source.setdefault(source, {"source": source,
                                              "tables": 0, "rows": 0})
        entry["tables"] += 1
        entry["rows"] += int(nrows or 0)
        out["tables"].append({"table": name, "source": source,
                              "sheet": sheet, "rows": int(nrows or 0)})
    out["sources"] = sorted(by_source.values(), key=lambda s: -s["rows"])
    out["total_rows"] = sum(s["rows"] for s in out["sources"])
    out["present"] = True
    out["catalog"] = True
    return out


def _graph_summary(db_path: str) -> Dict[str, Any]:
    """Entity counts by kind, and the widest-reaching entities.

    The ``kind`` breakdown is the honest headline: "1,415 entities" sounds like
    1,415 things the corpus is about, and it is really 6 documents, a sheet and
    1,408 terms. A count that flatters itself is how a model ends up citing a
    graph it should not trust for a number.
    """
    out: Dict[str, Any] = {"present": False, "entities": 0, "kinds": {},
                           "top": []}
    if not os.path.exists(db_path):
        return out
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        logger.debug("graph unreadable at %s: %s", db_path, exc)
        return out
    try:
        out["kinds"] = {k: int(n) for k, n in conn.execute(
            "SELECT kind, COUNT(*) FROM entities GROUP BY kind "
            "ORDER BY COUNT(*) DESC").fetchall()}
        out["entities"] = sum(out["kinds"].values())
        out["top"] = [{"entity": name, "kind": kind, "docs": int(n)}
                      for name, kind, n in conn.execute(
                          "SELECT name, kind, doc_count FROM entities "
                          "WHERE kind != 'term' "
                          "ORDER BY doc_count DESC, name LIMIT 8").fetchall()]
        out["present"] = True
    except sqlite3.Error as exc:
        logger.debug("graph has no entities table: %s", exc)
    finally:
        try:
            conn.close()
        except sqlite3.Error:
            pass
    return out


def manifest(corpus_dir: Optional[str]) -> Dict[str, Any]:
    """Describe the corpus at ``corpus_dir`` as it is on disk.

    Never raises: an unreadable corpus is reported as empty with a ``why``, and
    the caller says that to the model. A briefing that crashes the pipeline
    would be worse than no briefing.
    """
    out: Dict[str, Any] = {
        "dir": corpus_dir or "",
        "documents": [],
        "tables": {"present": False},
        "graph": {"present": False},
        "images": 0,
        "empty": True,
        "why": "",
    }
    if not corpus_dir or not os.path.isdir(corpus_dir):
        out["why"] = "no corpus directory"
        return out

    try:
        entries = sorted(os.listdir(corpus_dir))
    except OSError as exc:
        out["why"] = f"corpus unreadable: {exc}"
        return out

    for name in entries:
        path = os.path.join(corpus_dir, name)
        if name.startswith(".") or not os.path.isfile(path):
            continue
        if name.lower().endswith((".md", ".markdown", ".txt", ".text")):
            head = _read_md_head(path)
            if head:
                out["documents"].append(head)
        elif name.lower() == TABLES_FILENAME:
            out["tables"] = _tables_summary(path)
        elif name.lower() == GRAPH_FILENAME:
            out["graph"] = _graph_summary(path)

    img_dir = os.path.join(corpus_dir, "images")
    if os.path.isdir(img_dir):
        try:
            out["images"] = sum(1 for n in os.listdir(img_dir)
                                if not n.startswith("."))
        except OSError:
            out["images"] = 0

    out["empty"] = not out["documents"] and not out["tables"].get("present")
    if out["empty"]:
        out["why"] = "the folder holds no parsed documents"
    return out


def signature(corpus_dir: Optional[str]) -> str:
    """A cheap fingerprint of the corpus, so the briefing is refreshed only
    when the corpus changed.

    The tuple of (name, size, mtime) for every file directly in the corpus.
    Cheaper than parsing and precise enough: an ingest always rewrites the
    markdown and the databases, so any real change moves it.
    """
    if not corpus_dir or not os.path.isdir(corpus_dir):
        return ""
    parts: List[str] = []
    try:
        for name in sorted(os.listdir(corpus_dir)):
            if name.startswith("."):
                continue
            try:
                st = os.stat(os.path.join(corpus_dir, name))
            except OSError:
                continue
            parts.append(f"{name}:{st.st_size}:{int(st.st_mtime)}")
    except OSError:
        return ""
    return "|".join(parts)


# ---------------------------------------------------------------------------
# Saying it to the model
# ---------------------------------------------------------------------------
_KIND_LABELS = {
    "term": "term(s)",
    "code": "identifier(s)",
    "document": "document(s)",
    "sheet": "sheet(s)",
    "person": "person(s)",
}


def _kind_label(kind: str, n: int) -> str:
    """``3303 code`` -> ``3,303 identifier(s)``.

    The graph's ``kind`` column is an internal name; a briefing that says
    "3,303 code" reads as a number about code rather than a count of SKUs,
    branch codes and course numbers. The mapping is presentational only -- the
    manifest keeps the real kind, so a caller filtering on it still works.
    """
    return f"{_fmt_int(n)} {_KIND_LABELS.get(kind, kind)}"


def _fmt_int(n: int) -> str:
    return f"{int(n):,}"


def briefing(m: Dict[str, Any], continued: bool = False) -> str:
    """The manifest as the sentences a model can act on.

    Deliberately short. This goes into the context on every turn, so a
    paragraph of description costs tokens on every question forever; the tool
    list already describes the tools, and what the model lacks is not
    documentation but the fact that the corpus has structure at all.

    ``continued`` says whether this launch followed an earlier run. It changes
    one sentence and nothing else: on a fresh ``--restart-session`` the corpus
    is a new folder, so claiming "an upload from an earlier run is still here"
    would be a false statement about the user's own files -- and a briefing
    that lies once is a briefing the model is right to distrust.
    """
    if not m or m.get("empty"):
        why = (m or {}).get("why") or "no documents"
        return (
            "## This session's corpus is EMPTY\n\n"
            f"Reason: {why}.\n"
            "If the person asks about their files, say plainly that no "
            "documents are loaded and ask them to attach one. Do not answer "
            "from your own knowledge, and do not describe what the corpus "
            "contains -- you have not seen it."
        )

    docs = m.get("documents") or []
    lines = ["## This session's corpus", ""]
    if continued:
        lines.append(
            f"{len(docs)} document(s) are loaded and indexed. This session "
            "continued an earlier run, so a file uploaded then is still here "
            "-- do not tell the person it is missing without searching first.")
        # The conversation above may contradict this paragraph, and it is
        # usually the reason a person asks at all.
        #
        # Measured on session 2026-12-04T1138-36d2: the replayed twenty turns
        # ended with the agent saying "I don't have any documents loaded right
        # now", "I couldn't find a file named ME4.zip in your folder" and "I see
        # the file in your folder, but I am having trouble opening it". Those
        # were true when they were spoken and false by the time they were
        # replayed. Without this paragraph the model reads its own last denial
        # as the current state and repeats it -- which the person correctly
        # reported as "it does not recognise the zip, did you delete my files".
        #
        # Says "may", not "does": most continued sessions have no such turn,
        # and a briefing that asserts a contradiction that is not there is a
        # briefing the model learns to ignore.
        lines.append(
            "Some of the earlier turns above may say no documents were loaded "
            "or that a file was missing. Those statements are OUT OF DATE. The "
            "documents listed below are what is loaded NOW, and they take "
            "precedence over anything said earlier in the conversation. Do not "
            "repeat an earlier denial without searching first.")
    else:
        lines.append(f"{len(docs)} document(s) are loaded and indexed.")

    # One line per document. The type and locator count are what a citation
    # needs; the full text is what local_search is for.
    for d in docs[:24]:
        loc = f", {d['locators']} citable locator(s)" if d.get("locators") else ""
        lines.append(f"- {d['title']} ({d['kind']}{loc})")
    if len(docs) > 24:
        lines.append(f"- ... and {len(docs) - 24} more")

    tables = m.get("tables") or {}
    if tables.get("present") and tables.get("sources"):
        total = _fmt_int(tables.get("total_rows") or 0)
        n_tables = len(tables.get("tables") or [])
        lines += [
            "",
            f"**Tables:** {n_tables} queryable table(s), {total} rows, in "
            "`tables.sqlite3`.",
        ]
        for s in tables["sources"][:6]:
            lines.append(f"- {s['source']}: {s['tables']} table(s), "
                         f"{_fmt_int(s['rows'])} rows")
        lines.append(
            "Use `run_sql` for counts and sums over these. The markdown of a "
            "spreadsheet is a flattened dump and its numbers are not reliable "
            "-- the table is the source of truth for any figure.")

    graph = m.get("graph") or {}
    if graph.get("present"):
        kinds = graph.get("kinds") or {}
        detail = ", ".join(_kind_label(k, n) for k, n in kinds.items())
        lines += ["", f"**Graph:** `graph.sqlite3` -- {detail}."]
        # No "widest reach" line: measured on the ME4 corpus, the non-term
        # entities are the six documents themselves at doc_count 1 each, and
        # the widest terms are "units", "address", "data" -- true and useless.
        # A briefing line the model can only repeat is worse than none, because
        # it reads as a finding.
        lines.append(
            "Use `document_coverage` to ask WHICH documents mention something "
            "-- the answer keyword search loses -- and pass `depth=1` for what "
            "travels with it. That is a question about documents; "
            "`local_search` answers a question about passages.")

    typed = []
    if tables.get("present"):
        typed.append("`run_sql` over `tables.sqlite3`")
    typed.append("`local_search` for passages, `search_document` for one file")
    lines += [
        "",
        "For a number, prefer the structured source over prose: "
        + ", ".join(typed) + ".",
        "A count from a table or a typed tool is citable; a count recalled "
        "from a passage is not. Cite the locator you used.",
    ]
    return "\n".join(lines)


def describe(corpus_dir: Optional[str], continued: bool = False) -> Dict[str, Any]:
    """Manifest plus the briefing, for a caller that wants both."""
    m = manifest(corpus_dir)
    return {"manifest": m, "briefing": briefing(m, continued=continued),
            "signature": signature(corpus_dir)}
