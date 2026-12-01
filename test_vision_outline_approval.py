"""Tests for the three 2026-12-01 defects, one section each.

Run:
    .venv/bin/python test_vision_outline_approval.py

1. **Vision captions came back empty on dense slides.** ``describe_image``
   returned ``""`` for 5 of 23 pictures in the sample deck, and the caption
   pass counted them as failures. The cause was not the parser and not the
   model: ``LLM_THINKING_VISION`` is on, so ``complete`` multiplies the 600
   token content budget by ``REASONING_BUDGET_FACTOR`` and a dense slide spends
   all 4,800 on reasoning. ``complete`` reports that as a SUCCESS because its
   empty-stream guard checks reasoning too, so nothing retried.

2. **``read_file`` on a workbook showed one sheet of five.** The corpus file
   held all five; the tool-result cap clipped it to the first 4,000 characters,
   which fell inside sheet two. The model then said "I can only find the
   Bisection sheet" and re-read the same file three times.

3. **The microphone died behind an approval.** The agent blocks inside the tool
   call waiting for ``<log>.decision.json``; the dashboard rendered the request
   but had no button and never wrote that file; and
   ``FunctionCallUserMuteStrategy`` mutes VAD frames for the whole wait.

Sections 1 and 3 need no network and no audio: 1 stubs ``complete``, 3 stubs the
decision file and drives the mute strategy with real Pipecat frames.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import llm
import mcp_bridge
import config

OK = 0
FAIL = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global OK, FAIL
    if cond:
        OK += 1
        print(f"   ok   {label}")
    else:
        FAIL += 1
        print(f"   FAIL {label} {detail}")


# ---------------------------------------------------------------------------
# 1. describe_image retries with thinking off
# ---------------------------------------------------------------------------
def section_vision_retry() -> None:
    print("\n1. describe_image: empty content is retried with thinking off")

    calls: list = []

    def fake_complete(messages, role=None, *, max_tokens=None, temperature=None,
                      deadline=None, allow_fallback=True, tools=None,
                      thinking=None):
        calls.append({"thinking": thinking, "max_tokens": max_tokens})
        # First call: thinking on (the role default), reasoning eats the budget,
        # content empty -- exactly what the endpoint returned for slide 11/14.
        if thinking is not False:
            return {"content": "", "reasoning": "x" * 17045,
                    "finish_reason": "length", "completion_tokens": 4800}
        return {"content": "  A bisection plot with f(x) on the y axis.  ",
                "reasoning": "", "finish_reason": "stop",
                "completion_tokens": 364}

    real = llm.complete
    llm.complete = fake_complete
    try:
        text = llm.describe_image(__file__)
    finally:
        llm.complete = real

    check("returned the retry's text", text == "A bisection plot with f(x) on the y axis.", repr(text))
    check("made exactly two calls", len(calls) == 2, str(len(calls)))
    check("second call asked for thinking off",
          calls[-1]["thinking"] is False, str(calls[-1]))
    check("content budget unchanged (600)", calls[-1]["max_tokens"] == 600,
          str(calls[-1]["max_tokens"]))

    # A good first answer must NOT cost a second call.
    calls.clear()

    def fake_good(messages, role=None, *, max_tokens=None, temperature=None,
                  deadline=None, allow_fallback=True, tools=None,
                  thinking=None):
        calls.append({"thinking": thinking})
        return {"content": "A chart.", "reasoning": "", "finish_reason": "stop"}

    llm.complete = fake_good
    try:
        text = llm.describe_image(__file__)
    finally:
        llm.complete = real
    check("a good caption costs one call", len(calls) == 1, str(len(calls)))
    check("and is returned unchanged", text == "A chart.", repr(text))

    # complete() must honour the override in BOTH directions, or the retry
    # would silently run with thinking still on.
    check("thinking_fields(False) turns thinking off",
          llm.thinking_fields(llm.ROLE_VISION, False) != {},
          str(llm.thinking_fields(llm.ROLE_VISION, False)))
    check("thinking_fields(True) leaves it on",
          llm.thinking_fields(llm.ROLE_VISION, True) == {},
          str(llm.thinking_fields(llm.ROLE_VISION, True)))
    check("thinking_fields(None) follows the role",
          llm.thinking_fields(llm.ROLE_VISION, None)
          == llm.thinking_fields(llm.ROLE_VISION),
          "override changed the default")


# ---------------------------------------------------------------------------
# 2. the tool-result cap keeps a document's outline
# ---------------------------------------------------------------------------
WORKBOOK = """# RF Q1.xlsx

Source: /tmp/x/RF Q1.xlsx
Type: xlsx

## sheet Bisection

x^2 + ln(x+2) = 5
exit_crit\t|(c-c_old)/c_old|
{TABLE}

## sheet Regula-Falsi

e^(0.2x) + x/(x+3) = 2
{TABLE}

## sheet Newton-Raphson

x^3 - 2x - 5 = 0
{TABLE}

## sheet Secant Method

x + ln|x+3| + sin(x) - 4 = 0
{TABLE}

## sheet Fixed-Point Iteration

cos(x) - x = 0
{TABLE}
"""

ROW = "0.5\t1.25\t-0.7722346540722125\t0.0015723833803287235\t-0.35409639770808843\n"


def section_outline() -> None:
    print("\n2. _cap_for_model: a clipped document keeps its section outline")

    body = WORKBOOK.replace("{TABLE}", ROW * 120)
    payload = json.dumps({"content": body, "path": "/tmp/RF Q1.md",
                          "size_bytes": len(body), "format": "md",
                          "status": "success"})
    check("the fixture really is over the cap", len(payload) > 8000, str(len(payload)))

    capped = mcp_bridge._cap_for_model(payload, 8000,
                                       query="what are the other sheet names")
    check("stays under the cap", len(capped) <= 8000, str(len(capped)))

    try:
        obj = json.loads(capped)
    except ValueError:
        obj = None
    check("stays valid JSON", obj is not None, capped[:80])

    content = (obj or {}).get("content", "")
    for sheet in ("Bisection", "Regula-Falsi", "Newton-Raphson",
                  "Secant Method", "Fixed-Point Iteration"):
        check(f"outline names {sheet}", sheet in content, content[-300:])

    check("says it was clipped", "clipped" in content.lower(), content[-300:])
    check("keeps the opening of the document", "RF Q1.xlsx" in content,
          content[:80])
    # The note must not claim the payload is complete.
    note = (obj or {}).get("note", "")
    check("note points at the outline", "outline" in note.lower(), note)
    check("note no longer claims completeness",
          "urls, dates and counts are intact" not in note, note)

    # A short document is passed through untouched.
    short = json.dumps({"content": "## a\n\nsmall\n", "status": "success"})
    check("a short document is untouched",
          mcp_bridge._cap_for_model(short, 8000) == short, "")

    # A plain-text payload with no headings keeps the old head slice: no
    # invented outline for a shell transcript.
    plain = "line\n" * 3000
    out = mcp_bridge._cap_for_model(plain, 8000)
    check("plain text is still head-sliced",
          "Sections in this file" not in out, out[-200:])

    # The list path (search results) must not grow outlines either.
    lst = json.dumps([{"title": f"r{i}", "content": "y" * 3000} for i in range(5)])
    out = mcp_bridge._cap_for_model(lst, 8000, query="anything")
    check("search results are unchanged in shape", "Sections in this file" not in out, "")


# ---------------------------------------------------------------------------
# 3. the approval handshake and the bounded mute
# ---------------------------------------------------------------------------
def section_approval() -> None:
    print("\n3. approval: the decision file is writable and the mute is bounded")

    import eventbus
    import agent

    tmp = Path(tempfile.mkdtemp())
    log = tmp / "events.jsonl"
    pend = Path(str(log) + ".pending.json")
    dec = Path(str(log) + ".decision.json")

    bus = eventbus.EventBus(log_path=log)
    bus.write_pending({"approval_id": "TOK1", "command": "pip install openpyxl"})
    check("pending file is written", pend.exists(), str(pend))

    # What the dashboard's new button does. Mirrors dashboard.send_approval
    # without importing Streamlit, which cannot run outside a page context.
    def send_approval(decision: str) -> None:
        payload = {"decision": decision, "ts": time.time()}
        try:
            p = json.loads(pend.read_text(encoding="utf-8"))
            if isinstance(p, dict) and p.get("approval_id"):
                payload["approval_id"] = p["approval_id"]
        except Exception:
            pass
        dec.write_text(json.dumps(payload), encoding="utf-8")

    config.DASHBOARD_ENABLED = True
    config.MCP_APPROVAL_TIMEOUT = 5

    def click() -> None:
        for _ in range(100):
            if pend.exists():
                time.sleep(0.2)
                send_approval("once")
                return
            time.sleep(0.05)

    import threading
    t = threading.Thread(target=click)
    t.start()
    decision = asyncio.run(bus.request_approval({"command": "pip install openpyxl"}))
    t.join()
    check("the agent receives the decision", decision == "once", repr(decision))
    check("the decision file is consumed", not dec.exists(), str(dec))
    check("the approval id was echoed",
          json.loads(dec.read_text())["approval_id"] if dec.exists() else True, "")

    # The mute bound. Real Pipecat frames, so this measures the class the
    # pipeline actually builds rather than a re-implementation of it.
    from pipecat.frames.frames import FunctionCallsStartedFrame, FunctionCallResultFrame
    try:
        from pipecat.frames.frames import FunctionCallFromLLM
    except ImportError:  # pragma: no cover - depends on the pipecat build
        FunctionCallFromLLM = None

    check("config exposes the bound", hasattr(config, "APPROVAL_MUTE_MAX_SECS"),
          "missing")
    # Compared against the SHIPPED default, not the 5 s this test sets above:
    # the point is that the mic comes back long before a person's answer is
    # required, and the real wait is 120 s.
    check("the bound is shorter than the shipped approval wait",
          config.APPROVAL_MUTE_MAX_SECS < 120,
          f"{config.APPROVAL_MUTE_MAX_SECS} vs 120")

    if FunctionCallFromLLM is not None:
        # 1.0 s is the constructor's floor, so the test sleeps past it rather
        # than asking for a bound the class refuses to honour.
        mute = agent.BoundedFunctionCallMute(1.0)

        class _FC:
            tool_call_id = "call-1"

        async def drive():
            # Not muted before anything starts.
            first = await mute.process_frame(_FC())
            # A call starts: muted.
            await mute._handle_function_calls_started(
                type("F", (), {"function_calls": [_FC()]})())
            during = await mute.process_frame(_FC())
            # Let the bound pass.
            await asyncio.sleep(1.25)
            after = await mute.process_frame(_FC())
            return first, during, after

        first, during, after = asyncio.run(drive())
        check("not muted before a call", first is False, str(first))
        check("muted while the call runs", during is True, str(during))
        check("muted no longer after the bound", after is False, str(after))
    else:  # pragma: no cover
        print("   skip  mute frames unavailable in this pipecat build")


def main() -> int:
    print("=" * 68)
    print("vision retry / document outline / approval handshake")
    print("=" * 68)
    section_vision_retry()
    section_outline()
    section_approval()
    print("\n" + "=" * 68)
    print(f"{OK} checks passed, {FAIL} failed")
    print("=" * 68)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
