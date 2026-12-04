"""Run the ME4 sample questions against the ingested corpus.

What this grades, and why each grade exists
-------------------------------------------
The pipeline produces an answer in three stages, and a sample set that only
checked the last one would hide exactly the defect that was here: retrieval
returned `location: ""` for every hit, so the model could answer correctly and
still have no way to say where the answer came from. So each case is graded on

    1. RETRIEVAL   the expected locator is in the top 3 of local_search
    2. ANSWER      the expected literals appear in the case's own answer text
                   (a static check: the numbers in cases.py are the numbers the
                   documents support, computed independently)
    3. VERIFY      verify.verify_answer leaves the answer alone, or its only
                   complaint is "unsupported" outside docs mode

Stage 2 is deliberately static. Asking the model to answer and then checking
its answer against the same model is a second opinion, not a fact-check, and it
is the thing verify.py is careful NOT to be. What a person needs to know is
whether the corpus supports the expected answer at all; the free-pass stage of
verify.py then answers that mechanically, because every literal in it appears
verbatim in a retrieved passage.

Usage
-----
    WANDOG_MCP_DOCS_PATH=<corpus> .venv/bin/python me4_qa/run_qa.py
    ... --rebuild        re-ingest the sample folder first
    ... --caption        run the vision pass over the images too (slow: one
                         model call per image, and the corpus then has image
                         blocks for the Q36-Q38 cases)
    ... --only Q1,Q15    run a subset
    ... --json out.json  machine-readable report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import cases as cases_mod  # noqa: E402

# The sample set is not committed. Both layouts occur: the zip unpacks to
# me4_sample_data/me4_sample_data/ in place, and to me4_sample_data/ one level
# up. Naming only the first silently graded a corpus built from a missing path.
def _sample_dir() -> Path:
    named = os.environ.get("ME4_SAMPLE_DIR")
    if named:
        return Path(named)
    base = Path("/home/raesoriano/sandbox/me4_sample_data")
    for candidate in (base / "me4_sample_data", base):
        if (candidate / "RF Q1.xlsx").exists():
            return candidate
    return base / "me4_sample_data"


SAMPLE_DIR = _sample_dir()


# Set once per run by main(); grade() reads it to decide whether the image
# cases can be graded at all.
_HAVE_IMAGES = False


def _corpus_dir() -> str:
    """Where local_search will look, and where --rebuild writes."""
    import config
    return (config.MCP_DOCUMENTS_PATH
            or (str(config.SESSION_WORK_DIR / "uploads")
                if config.SESSION_WORK_DIR is not None else ""))


def _toolkit_path() -> str:
    """The search toolkit this harness must index through.

    Asks ``config`` rather than hardcoding a path: config.ONIT_REPO resolves
    ``$ONIT_REPO``, then a sibling ``onit/`` checkout, then ``~/onit``. The old
    literal ``/home/raesoriano/onit`` meant this script could only ever run on
    one machine, and failed with FileNotFoundError everywhere else.

    OnIt renamed its package ``src/`` -> ``onit/`` in commit 7a5dfd5, so both
    layouts are tried. A missing file raises with the paths it looked at rather
    than a bare FileNotFoundError from deep inside importlib.
    """
    import config
    for parts in (("src",), ("onit",)):
        path = os.path.join(config.ONIT_REPO, *parts, "mcp", "servers", "tasks",
                            "local", "search", "toolkit.py")
        if os.path.exists(path):
            return path
    raise SystemExit(
        "cannot find OnIt's search toolkit. Looked for "
        f"{config.ONIT_REPO}/src/mcp/servers/tasks/local/search/toolkit.py and "
        f"{config.ONIT_REPO}/onit/... . Set ONIT_REPO to an OnIt checkout."
    )


def rebuild(corpus: str, caption: bool = False) -> dict:
    """Ingest the sample folder into the corpus dir, then index it.

    ``caption`` is off by default because the vision pass costs a model call
    per image and the question set is text-only -- but it must be *reachable*,
    or the image path (§4.4) is never exercised by this harness at all. With
    ``--caption`` the seven images in the archive become searchable blocks and
    Q36-Q38 have something to retrieve.
    """
    import ingest
    os.makedirs(corpus, exist_ok=True)
    result = ingest.ingest_dir(str(SAMPLE_DIR), corpus_dir=corpus,
                              jail_dir=corpus, caption=caption)
    # Index through the same toolkit local_search uses, so this script and the
    # server cannot disagree about what the corpus contains.
    import importlib.util
    tk_path = _toolkit_path()
    spec = importlib.util.spec_from_file_location("toolkit_under_test", tk_path)
    tk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tk)
    idx_dir = os.path.join(corpus, "local_search")
    os.makedirs(idx_dir, exist_ok=True)
    idx = tk.LocalSearchIndex(idx_dir)
    for path in result["written"]:
        idx._index_file(path, os.stat(path))
    idx.save()
    result["chunks"] = len(idx.chunks)
    return result


def open_index(corpus: str):
    import importlib.util
    tk_path = _toolkit_path()
    spec = importlib.util.spec_from_file_location("toolkit_under_test", tk_path)
    tk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tk)
    return tk, tk.LocalSearchIndex(os.path.join(corpus, "local_search"))


def corpus_has_images(corpus: str) -> bool:
    """Does the indexed corpus contain any image document?

    The three image cases (§4.4) can only be graded when the vision pass ran.
    Without it an image has no text layer, so there is genuinely nothing to
    retrieve -- and counting that as a retrieval MISS reports a harness
    configuration as a product defect. The cases are marked ``needs_image`` and
    this is what decides whether they are graded or skipped.
    """
    for path in Path(corpus).glob("*.md"):
        try:
            head = path.read_text(encoding="utf-8", errors="replace")[:400]
        except OSError:
            continue
        if any(f"Type: {t}" in head for t in
               ("png", "jpg", "jpeg", "bmp", "gif", "tif", "tiff", "webp")):
            return True
    return False


def grade(idx, case) -> dict:
    """One case, three grades."""
    import verify
    import mcp_bridge

    if case.get("needs_image") and not _HAVE_IMAGES:
        # Every key the summary reads, so a skipped case cannot crash the run
        # and cannot be silently counted as a pass either.
        return {"id": case["id"], "q": case["q"], "query": "",
                "top": [], "expected_locator": case["locator"],
                "retrieval": "skip", "retrieval_ok": True,
                "answer_ok": True, "answer_missing": [],
                "verify_reason": "not run", "verify_verdict": None,
                "verify_issues": 0, "verify_locators": [], "verify_ok": True,
                "skipped": "no image documents in this corpus; "
                           "run --rebuild --caption to grade it"}

    query = mcp_bridge._expand_local_query(case["q"])
    # How many results the case needs. Most questions are answered by one
    # passage; a comparison across five sheets needs all five in view, and
    # grading those at top-3 would be grading the ranking of a question that
    # no single chunk can answer.
    depth = int(case.get("top") or 3)
    hits = idx.search(query, top_k=depth)
    top = hits[0] if hits else {}
    row = {
        "id": case["id"], "q": case["q"], "query": query,
        "top": [(h["location"], os.path.basename(h["file"])) for h in hits],
        "expected_locator": case["locator"],
    }

    # 1. retrieval
    if case["locator"] is None:
        # A refusal case: nothing SHOULD match. Grade the absence of a strong
        # hit, not a locator that cannot exist.
        row["retrieval"] = "n/a"
        row["retrieval_ok"] = True
    else:
        # A question can legitimately be answered from more than one place
        # ("which methods do the deck and the workbook share"), so the case may
        # list several acceptable locators. Any one of them in the top 3 is a
        # pass -- requiring one specific page would grade the phrasing, not the
        # retrieval.
        wants = case.get("any_locator") or [case["locator"]]
        doc = case.get("doc") or ""
        found = any(any(w in (h["location"] or "") for w in wants)
                    and doc in os.path.basename(h["file"])
                    for h in hits)
        row["retrieval"] = "hit" if found else "miss"
        row["retrieval_ok"] = found

    # 2. the expected answer's literals appear in the answer text itself
    answer = case["answer"]
    missing = [m for m in case.get("must") or [] if m.lower() not in answer.lower()]
    row["answer_ok"] = not missing
    row["answer_missing"] = missing

    # 3. verification over the retrieved passages
    passages = [{"file": h["file"], "location": h["location"],
                 "text": h["text"], "tool": "local_search"} for h in hits]
    verdict = verify.verify_answer(task=case["q"], answer=answer,
                                  passages=passages, mode="docs")
    row["verify_reason"] = verdict["reason"]
    row["verify_verdict"] = verdict["verdict"]
    row["verify_issues"] = len(verdict["issues"])
    row["verify_locators"] = verdict["locators"]
    # Fail-open is fine; a contradiction is not.
    row["verify_ok"] = not any(i.get("problem") == "contradicted"
                               for i in verdict["issues"])
    return row


def grade_tables(corpus: str):
    """Grade ``run_sql`` against the workbook's arithmetic answers.

    These are the questions no passage can answer: each is a comparison across
    a column, and the answer exists only once the rows are addressable. They
    are graded here, against the same corpus the retrieval cases use, because
    the two artifacts are written from one parse and a disagreement between
    them is exactly what this catches.
    """
    db = os.path.join(corpus, "tables.sqlite3")
    if not os.path.exists(db):
        return 0, 0, []
    import config
    try:
        import importlib.util
        path = os.path.join(config.ONIT_REPO, "src", "mcp", "servers", "tasks",
                            "local", "search", "tables.py")
        if not os.path.exists(path):
            path = os.path.join(config.ONIT_REPO, "onit", "mcp", "servers",
                                "tasks", "local", "search", "tables.py")
        spec = importlib.util.spec_from_file_location("onit_tables", path)
        tables = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tables)
    except Exception as exc:  # noqa: BLE001
        return 0, 0, [("import tables.py", False, str(exc))]

    cases = [
        ("bisection: first iteration under tol is 10",
         "SELECT iteration FROM bisection_b1 WHERE exit_crit_lt_tol='yes' "
         "ORDER BY iteration LIMIT 1", "iteration", 10),
        ("bisection: the converged root is 1.90714",
         "SELECT c FROM bisection_b1 ORDER BY iteration DESC LIMIT 1",
         "c", 1.907135),
        ("regula-falsi band 1 converges in 10 iterations",
         "SELECT MAX(iteration) AS n FROM regula_falsi_b1", "n", 10),
        ("fixed-point band 2 diverges by iteration 92",
         "SELECT MAX(iteration) AS n FROM fixed_point_iteration_b2", "n", 92),
        # Five sheets, three bands each, one ``tol`` line per band -- the
        # line's ROW differs by sheet (Bisection and Regula-Falsi put it on
        # row 4, the rest on row 3), so the check is on the text, not the row.
        ("every one of the 15 tables carries tol 0.001",
         "SELECT COUNT(*) AS n FROM _setup WHERE text LIKE 'tol 0.001%'",
         "n", 15),
    ]
    rows = []
    ok = 0
    for label, sql, column, want in cases:
        try:
            got = tables.query(db, sql, limit=1)["rows"][0][column]
        except Exception as exc:  # noqa: BLE001
            rows.append((label, False, f"{type(exc).__name__}: {exc}"))
            continue
        if isinstance(want, float):
            good = abs(float(got) - want) < 1e-4
        else:
            good = int(got) == want
        rows.append((label, good, got))
        ok += 1 if good else 0
    return ok, len(cases), rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rebuild", action="store_true",
                    help="re-ingest the sample folder before running")
    ap.add_argument("--only", default="",
                    help="comma-separated case ids, e.g. Q1,Q15")
    ap.add_argument("--json", default="", help="write the report here")
    ap.add_argument("--caption", action="store_true",
                    help="run the vision pass over the images during --rebuild "
                         "(one model call per image)")
    args = ap.parse_args(argv)

    corpus = _corpus_dir()
    if not corpus:
        print("no corpus directory: set WANDOG_MCP_DOCS_PATH", file=sys.stderr)
        return 2

    if args.rebuild:
        if not SAMPLE_DIR.is_dir():
            print(f"sample folder not found: {SAMPLE_DIR}", file=sys.stderr)
            return 2
        res = rebuild(corpus, caption=args.caption)
        print(f"ingested {res['documents']} document(s), {res['blocks']} block(s), "
              f"{res['chunks']} chunk(s) from {res['source']}")
        print()

    global _HAVE_IMAGES
    _HAVE_IMAGES = corpus_has_images(corpus)

    tk, idx = open_index(corpus)
    if not idx.chunks:
        print(f"the corpus at {corpus} has no index; run with --rebuild",
              file=sys.stderr)
        return 2

    wanted = {c.strip().upper() for c in args.only.split(",") if c.strip()}
    rows = []
    for case in cases_mod.CASES:
        if wanted and case["id"].upper() not in wanted:
            continue
        rows.append(grade(idx, case))

    width = max(len(r["id"]) for r in rows) if rows else 2
    skipped = [r for r in rows if r.get("skipped")]
    graded = [r for r in rows if not r.get("skipped")]
    ret_ok = sum(1 for r in graded if r["retrieval_ok"])
    ans_ok = sum(1 for r in graded if r["answer_ok"])
    ver_ok = sum(1 for r in graded if r["verify_ok"])
    for r in rows:
        if r.get("skipped"):
            mark = "skip"
        elif (r["retrieval_ok"] and r["answer_ok"] and r["verify_ok"]):
            mark = "ok  "
        else:
            mark = "FAIL"
        top = r["top"][0] if r["top"] else ("-", "-")
        print(f"  {mark} {r['id']:<{width}}  retrieval={r['retrieval']:<4}"
              f"  top={top[0] or '(opening)':<38} {top[1][:26]:<26}"
              f"  verify={r['verify_reason']}")
        if not r["answer_ok"]:
            print(f"        answer is missing {r['answer_missing']}")
        if r["verify_issues"]:
            print(f"        verification raised {r['verify_issues']} issue(s)")

    print()
    print(f"cases: {len(rows)} ({len(skipped)} skipped)   "
          f"retrieval: {ret_ok}/{len(graded)}   "
          f"answer text: {ans_ok}/{len(graded)}   "
          f"verification: {ver_ok}/{len(graded)}")

    # The tables are a second artifact over the same workbook, so they are
    # graded here rather than in a suite of their own: a regression in band
    # splitting shows up as a wrong number here, which is the whole point.
    table_ok, table_total, table_rows = grade_tables(corpus)
    if table_total:
        print(f"tables: {table_ok}/{table_total}   "
              f"(run_sql over tables.sqlite3)")
        for label, ok, detail in table_rows:
            if not ok:
                print(f"  FAIL  {label}  [{detail}]")
    if skipped:
        print("skipped: " + ", ".join(r["id"] for r in skipped)
              + " -- " + skipped[0]["skipped"])

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"corpus": corpus, "chunks": len(idx.chunks), "rows": rows}, indent=1),
            encoding="utf-8")
        print(f"report: {args.json}")

    ok = (ret_ok == ans_ok == ver_ok == len(rows)) and table_ok == table_total
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
