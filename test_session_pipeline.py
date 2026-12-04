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

    # ------------------------------------------------------------------
    # The case that actually broke: a CONTINUED session, where the context
    # already holds replayed turns. The test above passes with one message and
    # could not catch the ordering bug -- the briefing was appended, so with
    # history in front of it the model read twenty of its own denials first.
    #
    # Measured on session 2026-12-04T1138-36d2: briefing at index 21, behind
    # "I don't have any documents loaded right now". The person reported it as
    # "it does not recognise the zip, did you delete my files".
    # ------------------------------------------------------------------
    print("\n== a CONTINUED session puts the briefing first ==")

    async def continued_turn():
        tap = taps[0]
        history = [
            {"role": "user", "content": "what are the contents of me4.zip"},
            {"role": "assistant",
             "content": "I don't have any documents loaded right now."},
            {"role": "user", "content": "did you delete my files?"},
            {"role": "assistant",
             "content": "I couldn't find a file named ME4.zip in your folder."},
        ]
        ctx = LLMContext(messages=history + [{"role": "user", "content": "try again"}])
        await tap.process_frame(LLMContextFrame(context=ctx), None)
        return ctx

    ctx = asyncio.run(continued_turn())
    msgs = ctx.get_messages()
    check("the briefing is message 0", 
          "This session's corpus" in str(msgs[0].get("content", "")),
          str(msgs[0])[:100])
    check("the question is still last",
          msgs[-1].get("content") == "try again", str(msgs[-1])[:80])
    check("history is preserved in order",
          [m.get("role") for m in msgs[1:5]] == ["user", "assistant", "user", "assistant"],
          [m.get("role") for m in msgs[1:5]])
    check("still exactly one briefing",
          sum(1 for m in msgs
              if "This session's corpus" in str(m.get("content", ""))) == 1)

    # A second turn must not stack briefings.
    async def two_turns():
        tap = taps[0]
        ctx = LLMContext(messages=[{"role": "user", "content": "one"}])
        await tap.process_frame(LLMContextFrame(context=ctx), None)
        await tap.process_frame(LLMContextFrame(context=ctx), None)
        return ctx

    ctx2 = asyncio.run(two_turns())
    check("a second turn leaves one briefing",
          sum(1 for m in ctx2.get_messages()
              if "This session's corpus" in str(m.get("content", ""))) == 1,
          len(ctx2.get_messages()))

    # The supersede paragraph is what tells the model its own history is stale.
    if "tables.sqlite3" in str(msgs[0].get("content", "")):
        text0 = str(msgs[0]["content"])
        check("a continued briefing marks earlier turns out of date",
              "OUT OF DATE" in text0 or "out of date" in text0, text0[:200])

    print("\n" + ("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED: {FAIL}"))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
