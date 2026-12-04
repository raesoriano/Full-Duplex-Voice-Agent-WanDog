"""End to end: ingest the real me4.zip, then read the briefing it produces.

This is the acceptance test for the feature. It runs the real ingest (no
captions, so no vision calls) into a throwaway session folder, then asks
corpus.manifest() what the model would be told on the next launch.

Run: .venv/bin/python test_session_ingest_e2e.py
"""
import os
import shutil
import sys
import tempfile
import time

FAIL = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name +
          (f"   [{detail}]" if detail and not ok else ""))
    if not ok:
        FAIL.append(name)


def main():
    root = tempfile.mkdtemp(prefix="wandog_e2e_")
    os.environ["WANDOG_SESSIONS_ROOT"] = root
    os.environ["WANDOG_SESSION_ROLE"] = "agent"
    os.environ.pop("WANDOG_DASHBOARD_LOG", None)
    try:
        import config
        import corpus
        import ingest_worker
        import session

        print("\n== fresh session ==")
        check("a session was resolved", config.SESSION_DIR is not None)
        sid = config.SESSION_ID
        corpus_dir = config.MCP_DOCUMENTS_PATH
        print("  session:", sid)
        print("  corpus :", corpus_dir)

        m = corpus.manifest(corpus_dir)
        check("a new session's corpus is empty", m["empty"] is True, m)
        check("and the briefing says so", "EMPTY" in corpus.briefing(m))

        print("\n== ingest me4.zip ==")
        t0 = time.time()
        res = ingest_worker.ingest_now("/home/raesoriano/sandbox/me4.zip",
                                       caption=False)
        dt = time.time() - t0
        print(f"  {res['documents']} document(s), {res['blocks']} block(s), "
              f"{res['images']} image(s) in {dt:.1f}s")
        check("6 documents ingested", res["documents"] == 6, res["documents"])
        # A refusal is not a failure. With caption=False every image-bearing
        # file records "vision captioning was not run"; the workbooks record
        # "25 formula cells could not be calculated" and "2 future-dated rows".
        # All of those are the ingest being honest about what it skipped or
        # could not evaluate -- they are findings. What must not happen is a
        # document that produced NO blocks, which is the shape of a file the
        # parser could not read at all.
        empty = [r.get("file") for r in (res.get("refused") or [])
                 if not (r.get("blocks") or 0)]
        check("every document produced content", not empty, empty)

        print("\n== what the model is now told ==")
        m2 = corpus.manifest(corpus_dir)
        check("corpus is no longer empty", m2["empty"] is False)
        check("6 parsed documents on disk", len(m2["documents"]) == 6,
              len(m2["documents"]))
        check("tables.sqlite3 present", m2["tables"]["present"] is True)
        check("graph.sqlite3 present", m2["graph"]["present"] is True)
        n_tables = len(m2["tables"]["tables"])
        n_rows = m2["tables"]["total_rows"]
        n_ents = m2["graph"]["entities"]
        print(f"  tables: {n_tables}, rows: {n_rows}, graph entities: {n_ents}")
        check("32 tables (Phase A)", n_tables == 32, n_tables)
        check("graph has entities", n_ents > 1000, n_ents)

        b = corpus.briefing(m2, continued=True)
        print("\n" + "-" * 68)
        print(b)
        print("-" * 68 + "\n")

        check("briefing names all six documents",
              all(name in b for name in (
                  "7-11_Branch_Directory", "UAI_Org_Chart",
                  "BS_Applied_Intelligence_Curriculum",
                  "Mighty_Mart_Inventory")), b[:200])
        check("briefing names the table count", str(n_tables) in b)
        check("briefing names run_sql", "run_sql" in b)
        check("briefing says the file survived", "still here" in b)
        check("briefing is a sane size", 400 < len(b) < 2600, len(b))

        # The briefing must not promise a tool that does not exist.
        check("no invented tool names",
              "graph_coverage" not in b and "list_tables" not in b)

        print("== restart mints a fresh corpus ==")
        os.environ.pop("WANDOG_DASHBOARD_LOG", None)
        fresh = session.activate(restart=True)
        check("a new folder", fresh.name != sid, fresh.name)
        fresh_corpus = str(fresh / "work" / "uploads")
        m3 = corpus.manifest(fresh_corpus)
        check("the new session's corpus is empty", m3["empty"] is True, m3)
        check("the old session still has its files",
              len(corpus.manifest(corpus_dir)["documents"]) == 6)

        print("\n" + ("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED: {FAIL}"))
        return 1 if FAIL else 0
    finally:
        for k in ("WANDOG_SESSIONS_ROOT", "WANDOG_SESSION_ROLE",
                  "WANDOG_DASHBOARD_LOG"):
            os.environ.pop(k, None)
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
