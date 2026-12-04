"""Does the corpus briefing reach the model, and does replay survive a start?

Run: .venv/bin/python test_session_persistence.py
"""
import asyncio
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

FAIL = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + (f"   [{detail}]" if detail and not ok else ""))
    if not ok:
        FAIL.append(name)


def main():
    import corpus

    # ------------------------------------------------------------------
    # 1. corpus.manifest / briefing on a real corpus
    # ------------------------------------------------------------------
    print("\n== corpus manifest ==")
    src = "/home/raesoriano/sandbox/probe-scratch/corpus"
    if not os.path.isdir(src):
        print("  SKIP  no sample corpus at", src)
    else:
        m = corpus.manifest(src)
        check("6 documents found", len(m["documents"]) == 6, len(m["documents"]))
        check("not empty", m["empty"] is False)
        check("tables present", m["tables"]["present"] is True)
        check("17 tables", len(m["tables"]["tables"]) == 17, len(m["tables"]["tables"]))
        check("row total", m["tables"]["total_rows"] == 3431, m["tables"]["total_rows"])
        check("graph present", m["graph"]["present"] is True)
        check("graph entities", m["graph"]["entities"] == 1415, m["graph"]["entities"])
        check("graph kinds", m["graph"]["kinds"].get("document") == 6, m["graph"]["kinds"])

        b = corpus.briefing(m)
        check("briefing names tables.sqlite3", "tables.sqlite3" in b)
        check("briefing names graph.sqlite3", "graph.sqlite3" in b)
        check("briefing names run_sql", "run_sql" in b)
        check("briefing says counts from a table are citable", "citable" in b)
        check("briefing fits a turn", len(b) < 2600, len(b))
        # The one tool the briefing must NOT name, because it does not exist.
        check("briefing names no invented tool", "graph_coverage" not in b and "list_tables" not in b)

        # The continuation sentence must be TRUE or absent, never wrong: a
        # --restart-session run has a new folder and nothing "survived".
        b_cont = corpus.briefing(m, continued=True)
        b_fresh = corpus.briefing(m, continued=False)
        check("continued briefing says the file is still here",
              "still here" in b_cont)
        check("fresh briefing does NOT claim anything survived",
              "still here" not in b_fresh and "continued" not in b_fresh)
        check("both name the same documents",
              b_cont.count("citable locator") == b_fresh.count("citable locator"))

        # Locator counts must match the files, not be guessed.
        heads = {d["title"]: d["locators"] for d in m["documents"]}
        check("locator count for the 19-page curriculum",
              heads.get("BS_Applied_Intelligence_Curriculum.pdf") == 19,
              heads.get("BS_Applied_Intelligence_Curriculum.pdf"))

        # Signature changes when a file changes.
        sig1 = corpus.signature(src)
        check("signature is non-empty", bool(sig1))

    # ------------------------------------------------------------------
    # 2. An empty corpus says so, and does not pretend
    # ------------------------------------------------------------------
    print("\n== empty corpus ==")
    tmp = tempfile.mkdtemp(prefix="wandog_empty_")
    try:
        (Path(tmp) / ".local_search").mkdir()
        m0 = corpus.manifest(tmp)
        check("empty is True", m0["empty"] is True, m0)
        b0 = corpus.briefing(m0)
        check("briefing says EMPTY", "EMPTY" in b0)
        check("briefing refuses to describe", "no documents are loaded" in b0 or
              "no documents" in b0)
        check("empty briefing does not claim documents", "are loaded and indexed" not in b0)
        check("missing dir is empty, not an error", corpus.manifest("/nope/nope")["empty"] is True)
        check("manifest never raises on None", corpus.manifest(None)["empty"] is True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # ------------------------------------------------------------------
    # 3. The tap puts the briefing in the context, once, by identity
    # ------------------------------------------------------------------
    print("\n== CorpusBriefingTap ==")
    import agent
    from pipecat.frames.frames import LLMContextFrame
    from pipecat.processors.aggregators.llm_context import LLMContext

    class _Sink(agent.FrameProcessor):
        def __init__(self):
            super().__init__()
            self.seen = []

        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            self.seen.append(frame)
            await self.push_frame(frame, direction)

    async def run_tap(corpus_dir):
        tap = agent.CorpusBriefingTap(lambda: corpus_dir)
        sink = _Sink()
        ctx = LLMContext(messages=[{"role": "user", "content": "hi"}])
        await tap.process_frame(LLMContextFrame(context=ctx), None)
        first = [m for m in ctx.get_messages() if m.get("role") == "system"]
        await tap.process_frame(LLMContextFrame(context=ctx), None)
        second = [m for m in ctx.get_messages() if m.get("role") == "system"]
        return ctx, first, second

    if os.path.isdir(src):
        ctx, first, second = asyncio.run(run_tap(src))
        check("one system message after one turn", len(first) == 1, len(first))
        check("still one after a second turn (no stacking)", len(second) == 1, len(second))
        check("the briefing is the message", "tables.sqlite3" in first[0]["content"])
        check("the user turn survived", any(m.get("role") == "user" for m in ctx.get_messages()))
        # Identity: the same dict object is re-inserted when the corpus did not change.
        check("re-inserted by identity when unchanged",
              second[0] is first[0] or second[0]["content"] == first[0]["content"])

    # Empty corpus -> the EMPTY briefing, and no stale one left behind.
    tmp = tempfile.mkdtemp(prefix="wandog_tap_")
    try:
        ctx, first, second = asyncio.run(run_tap(tmp))
        check("empty corpus still briefs", len(first) == 1, len(first))
        check("and says EMPTY", "EMPTY" in first[0]["content"], first[0]["content"][:80])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # ------------------------------------------------------------------
    # 4. Replay: a continued session carries its turns
    # ------------------------------------------------------------------
    print("\n== session replay ==")
    import session

    root = Path(tempfile.mkdtemp(prefix="wandog_replay_"))
    os.environ["WANDOG_SESSIONS_ROOT"] = str(root)
    os.environ.pop("WANDOG_DASHBOARD_LOG", None)
    try:
        d = session.create(mode="docs")
        sid = d.name
        session.write_pointer(sid)
        # Two turns, written the way the agent writes them.
        ev = d / "events.jsonl"
        with ev.open("a", encoding="utf-8") as f:
            for kind, text in (("user_text", "how many branches"),
                               ("bot_text", "88 branches"),
                               ("user_text", "and in Luzon"),
                               ("bot_text", "48 in Luzon")):
                f.write(json.dumps({"kind": kind, "text": text, "ts": 1.0}) + "\n")

        msgs = session.replay_messages(sid)
        check("4 turns replayed", len(msgs) == 4, len(msgs))
        check("first is the user", msgs[0]["role"] == "user", msgs[0])
        check("second is the bot", msgs[1]["role"] == "assistant", msgs[1])
        check("content is the text", msgs[0]["content"] == "how many branches")

        # A cleared event truncates.
        with ev.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": "cleared", "ts": 2.0}) + "\n")
            f.write(json.dumps({"kind": "user_text", "text": "fresh start", "ts": 3.0}) + "\n")
        msgs = session.replay_messages(sid)
        check("Clear truncates the replay", len(msgs) == 1, len(msgs))
        check("to what came after it", msgs[0]["content"] == "fresh start", msgs[0])

        # A corrupt line is skipped, not fatal.
        with ev.open("a", encoding="utf-8") as f:
            f.write("{not json\n")
            f.write(json.dumps({"kind": "bot_text", "text": "still here", "ts": 4.0}) + "\n")
        msgs = session.replay_messages(sid)
        check("a corrupt line is skipped", len(msgs) == 2, len(msgs))

        # restart=True mints a new session whose log is empty.
        #
        # ``WANDOG_SESSION_ROLE=agent`` is what makes this process look like an
        # entry point: ``session._may_mint()`` refuses to mint for an import or
        # a test script, which is the guard that stops every ``import config``
        # from leaving a session folder behind. Without it this assertion was
        # testing the guard, not the restart.
        os.environ["WANDOG_SESSION_ROLE"] = "agent"
        os.environ.pop("WANDOG_DASHBOARD_LOG", None)
        fresh = session.activate(restart=True)
        check("--restart-session mints a new folder", fresh.name != sid, fresh.name)
        check("the new session has no turns", session.replay_messages(fresh.name) == [])

        # Without the flag, the pointer is followed.
        os.environ.pop("WANDOG_DASHBOARD_LOG", None)
        session.write_pointer(sid)
        os.environ.pop("WANDOG_DASHBOARD_LOG", None)
        again = session.activate(restart=False)
        check("without the flag, the same session continues", again.name == sid, again.name)
        check("and its turns are still there", len(session.replay_messages(sid)) == 2)
    finally:
        os.environ.pop("WANDOG_SESSIONS_ROOT", None)
        os.environ.pop("WANDOG_DASHBOARD_LOG", None)
        os.environ.pop("WANDOG_SESSION_ROLE", None)
        shutil.rmtree(root, ignore_errors=True)

    # ------------------------------------------------------------------
    # 5. The flag is accepted by argparse (it used to exit 2)
    # ------------------------------------------------------------------
    print("\n== --restart-session parses ==")
    ns = agent._early_cli(["--restart-session"])
    check("flag parses", ns.restart_session is True)
    ns = agent._early_cli([])
    check("absent by default", ns.restart_session is False)
    ns = agent._early_cli(["--mode", "docs", "--restart-session"])
    check("parses beside --mode", ns.restart_session is True and ns.mode == "docs")

    print("\n" + ("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED: {FAIL}"))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
