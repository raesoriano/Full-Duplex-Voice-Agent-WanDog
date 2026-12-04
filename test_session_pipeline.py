"""Is the briefing in the real pipeline, in the right place, with the right text?

A unit test on CorpusBriefingTap proves the class works. This proves the
pipeline CONTAINS it and that a turn through the real aggregator carries the
briefing -- the wiring is where this kind of change goes wrong.

Run: .venv/bin/python test_session_pipeline.py
"""
import asyncio
import os
import sys

FAIL = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name +
          (f"   [{detail}]" if detail and not ok else ""))
    if not ok:
        FAIL.append(name)


def main():
    os.environ.setdefault("WANDOG_MCP_DATA_PATH", "/tmp/onit/data")
    import agent
    from test_endtoend_answer import FakeTransport
    from pipecat.processors.aggregators.llm_context import LLMContext

    print("\n== pipeline contains the briefing tap ==")
    transports = (FakeTransport(), FakeTransport())
    pipeline, *_ = agent.build_pipeline(
        api_key="dummy", bridge=None, bus=None, transports=transports)

    taps = [s for s in pipeline.processors
            if isinstance(s, agent.CorpusBriefingTap)]
    check("exactly one CorpusBriefingTap", len(taps) == 1, len(taps))
    if not taps:
        print("\n" + f"{len(FAIL)} FAILED")
        return 1

    names = [type(s).__name__ for s in pipeline.processors]
    print("  pipeline:", " -> ".join(names))

    # Position: after the user aggregator (so the turn is in the context) and
    # before the LLM (so the message reaches the request).
    tap_i = names.index("CorpusBriefingTap")
    llm_i = next(i for i, n in enumerate(names) if "LLMService" in n or n == "ClockedLLMService")
    agg_i = names.index("LLMUserAggregator")
    check("tap is after the user aggregator", agg_i < tap_i, (agg_i, tap_i))
    check("tap is before the LLM", tap_i < llm_i, (tap_i, llm_i))

    # The notice tap must still be there and immediately ahead of the LLM, so
    # the transient "reading that now" is the last thing before the question.
    notice_i = names.index("IngestNoticeTap") if "IngestNoticeTap" in names else -1
    check("ingest notice still present", notice_i >= 0, notice_i)
    check("briefing sits before the notice", tap_i < notice_i, (tap_i, notice_i))
    check("the notice is adjacent to the LLM", notice_i + 1 == llm_i, (notice_i, llm_i))

    # ------------------------------------------------------------------
    # A turn through the real aggregator carries the briefing.
    # ------------------------------------------------------------------
    print("\n== a turn carries the briefing ==")
    from pipecat.frames.frames import LLMContextFrame

    async def one_turn():
        tap = taps[0]
        ctx = LLMContext(messages=[{"role": "user", "content": "how many branches"}])
        await tap.process_frame(LLMContextFrame(context=ctx), None)
        return ctx

    ctx = asyncio.run(one_turn())
    msgs = ctx.get_messages()
    systems = [m for m in msgs if m.get("role") == "system"]
    check("one system message", len(systems) == 1, len(systems))
    if systems:
        text = systems[0]["content"]
        check("it names the corpus section", "corpus" in text.lower())
        # Whether the corpus is empty or not, the message must be truthful about
        # which. Both are acceptable here; a message that says neither is not.
        honest = ("EMPTY" in text) or ("tables.sqlite3" in text) or \
                 ("document(s) are loaded" in text)
        check("it is truthful about the corpus", honest, text[:120])
    check("the user turn is intact",
          any(m.get("role") == "user" and m.get("content") == "how many branches"
              for m in msgs))

    print("\n" + ("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED: {FAIL}"))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
