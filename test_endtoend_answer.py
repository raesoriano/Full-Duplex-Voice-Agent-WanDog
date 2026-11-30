"""End-to-end: does the REAL agent.py pipeline actually ANSWER a question?

test_pipeline_asr.py proves the turn reaches the LLM. It stops there. This
test goes one step further and proves the bot's reply comes back out, which is
the only thing that matters when the user says "it is not answering".

It drives the production ``agent.build_pipeline()`` -- same stages, same
aggregators, same LLM, same turn strategies -- with a wav file injected in
place of the microphone, and fails unless a ``bot_text`` event appears.

Run:  .venv/bin/python test_endtoend_answer.py [/tmp/q_math.wav]
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
import wave

import numpy as np

import config
import agent
from pipecat.frames.frames import EndFrame, InputAudioRawFrame
from pipecat.processors.frame_processor import FrameProcessor

CAPTURE_RATE = config.INPUT_SAMPLE_RATE
CHUNK = 960              # 20 ms at 48 kHz
TAIL_SECS = 6.0          # enough silence for the turn to close AND be answered
ANSWER_BUDGET = 20.0     # speech end -> bot reply. Generous: the LLM is remote.


def load48k(path: str) -> np.ndarray:
    w = wave.open(path)
    sr, ch = w.getframerate(), w.getnchannels()
    raw = w.readframes(w.getnframes())
    a = np.frombuffer(raw, dtype=np.int16)
    if ch == 2:
        a = a.reshape(-1, 2).mean(axis=1).astype(np.int16)
    if sr != CAPTURE_RATE:
        n = int(len(a) * CAPTURE_RATE / sr)
        a = np.interp(
            np.linspace(0, len(a) - 1, n), np.arange(len(a)), a.astype(np.float32)
        ).astype(np.int16)
    return a


class FakeTransport(FrameProcessor):
    """Stands in for the mic/speaker pair.

    Must be a real FrameProcessor: ``Pipeline.__init__`` calls ``link()`` on
    every stage, so a plain object fails at construction. It forwards every
    frame it is given (notably StartFrame) and never produces audio.
    """

    def __init__(self):
        super().__init__()
        self.started = asyncio.Event()

    async def process_frame(self, frame, direction):
        from pipecat.frames.frames import StartFrame

        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame):
            self.started.set()
        await self.push_frame(frame, direction)


class Recorder:
    """Collects the event-bus traffic agent.py already publishes."""

    def __init__(self):
        self.events: list[tuple[float, str, str]] = []
        self._t0 = time.monotonic()

    def now(self) -> float:
        return time.monotonic() - self._t0

    def hook(self, bus):
        original = bus.emit

        async def emit(kind, **kwargs):
            text = kwargs.get("text", "")
            self.events.append((self.now(), kind, text))
            return await original(kind, **kwargs)

        bus.emit = emit


async def main() -> int:
    paths = sys.argv[1:] or ["/tmp/q_math.wav"]
    clips = [load48k(p) for p in paths]
    for p, c in zip(paths, clips):
        print(f"clip: {p}  {len(c) / CAPTURE_RATE:.2f}s")

    rec = Recorder()
    import eventbus

    rec.hook(eventbus.BUS)

    # A real LLM key is required; skip cleanly rather than fail if absent.
    try:
        api_key = config.resolve_llm_api_key()
    except Exception as e:  # noqa: BLE001
        print(f"SKIP: no LLM key ({e})")
        return 2

    pipeline, task, _in, _out = agent.build_pipeline(
        api_key, bridge=None, bus=eventbus.BUS, transports=(FakeTransport(), FakeTransport())
    )
    runner = agent.WorkerRunner()
    await runner.add_workers(task)

    pad = lambda secs: np.zeros(int(CAPTURE_RATE * secs), dtype=np.int16)
    # Separate questions by a pause long enough that each closes its own turn.
    pieces = [pad(0.5)]
    for c in clips:
        pieces += [c, pad(TAIL_SECS)]
    audio = np.concatenate(pieces)

    async def feed():
        await asyncio.sleep(8.0)  # let ASR models load (sherpa + whisper)
        for i in range(0, len(audio), CHUNK):
            await task.queue_frame(
                InputAudioRawFrame(
                    audio=audio[i : i + CHUNK].tobytes(),
                    sample_rate=CAPTURE_RATE,
                    num_channels=1,
                )
            )
            await asyncio.sleep(0.02)
        # Deliberately NO EndFrame here.
        #
        # Pushing EndFrame is what made this test hang rather than fail. The
        # worker answers it with _wait_for_pipeline_end(EndFrame), which waits
        # on an event that is only set when the frame reaches the sink -- and
        # unlike CancelFrame, EndFrame gets no timeout at all. Measured: the
        # reply was spoken at 20:29:07, EndFrame was pushed, and the process sat
        # in that wait until pytest's 280 s timeout killed it. The suite that
        # asks "does the agent answer?" was reporting TimeoutExpired for a turn
        # that had answered correctly.
        #
        # So the test drives the turn and grades the event bus, then leaves the
        # way the other live tests in this repo leave: hard. That is not a
        # workaround for a test-only problem -- `os._exit` after the assertions
        # is what test_tool_secrets_live.py does for the same reason (child MCP
        # processes keep non-daemon pipes open). What is test-only is the
        # decision not to depend on a graceful pipeline shutdown to learn
        # whether a reply came back.

    async def guard():
        await asyncio.sleep(120)

    # Run the three coroutines as tasks and WAIT on them with a deadline,
    # rather than `wait_for(gather(...))`.
    #
    # The difference is the whole bug. `wait_for` responds to its deadline by
    # CANCELLING the thing it wraps, and this runner cannot be cancelled
    # promptly: PipelineWorker._cancel_spawned_workers waits for the worker to
    # finish, the worker is inside _wait_for_pipeline_end, and that await has no
    # timeout for EndFrame (only CancelFrame gets one). So the cancellation is
    # delivered, ignored, and wait_for never returns -- the deadline it was
    # given is not a deadline at all.
    #
    # Measured: reply spoken at 20:29:07, gather deadline 140 s, process still
    # running at 280 s when pytest killed it. asyncio.wait() returns at its
    # timeout regardless of what the tasks do, which is what a test needs: the
    # turn is over, the events are recorded, and how the runner tears down is
    # not the question being asked.
    tasks = [asyncio.ensure_future(c) for c in
             (runner.run(auto_end=False), feed(), guard())]

    # Return as soon as the turn is answered, not at the deadline. The reply
    # for a 1.7 s clip lands ~20 s in (ASR model load + the turn itself), so
    # waiting the full 140 s spends two minutes proving nothing -- and the
    # deadline is only there to bound a turn that never answers at all.
    deadline = time.monotonic() + 140
    while time.monotonic() < deadline:
        if any(kind == "bot_text" for _t, kind, _txt in rec.events):
            break
        await asyncio.sleep(0.5)
    pending = [t for t in tasks if not t.done()]

    # The turn is graded from the event bus below. Anything still running is
    # abandoned on purpose -- see the note above and the hard exit at the end.
    # It is always non-empty in practice: `guard` is a 120 s sleep, and the
    # pipeline task only finishes when the runner is torn down, which is the
    # thing this test deliberately does not wait for.
    if pending:
        print(f"\nNOTE: {len(pending)} pipeline task(s) still running when the "
              "turn was answered; graded from the event bus.", flush=True)

    print("\n--- event bus ---")
    for t, kind, text in rec.events:
        print(f"  {t:6.2f}s  {kind:12s} {text!r}")

    user = [e for e in rec.events if e[1] == "user_text"]
    bot = [e for e in rec.events if e[1] == "bot_text"]
    stops = [e for e in rec.events if e[1] == "user_stopped"]

    ok = True
    if not user:
        print("\nFAIL: no user_text -- the turn never reached the LLM")
        ok = False
    else:
        print(f"\nPASS: user_text {user[0][2]!r}")

    if not bot:
        print("FAIL: no bot_text -- THE AGENT DID NOT ANSWER")
        ok = False
    else:
        print(f"PASS: bot_text {bot[0][2]!r}")
        if stops:
            lat = bot[0][0] - stops[0][0]
            verdict = "PASS" if lat <= ANSWER_BUDGET else "FAIL"
            print(f"{verdict}: answered {lat:.2f}s after speech ended "
                  f"(budget {ANSWER_BUDGET}s)")
            ok &= lat <= ANSWER_BUDGET

    print("\n" + ("ALL PASSED" if ok else "SOME FAILED"))
    return 0 if ok else 1


def _run_and_leave() -> None:
    """Run main(), print the verdict, then exit hard with its code.

    The hard exit is deliberate and is what the other live suites here do
    (test_tool_secrets_live.py): a pipeline worker abandoned at the deadline
    above can hold the interpreter open -- asyncio.run() drains the loop on the
    way out, and that drain is where the un-cancellable EndFrame wait gets a
    second chance to block. The verdict is already printed by then, so waiting
    for a tidy shutdown buys nothing and can cost the whole run.

    Exit 2 keeps its meaning: main() returns it for "no LLM key", and the
    runner script reads 2 as SKIP rather than FAIL.
    """
    code = 1
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        # run_until_complete, NOT asyncio.run. asyncio.run finishes by
        # cancelling every task still pending and AWAITING each one -- and the
        # pipeline task is exactly the one that cannot be cancelled promptly
        # (see the note on the run block above). So asyncio.run() blocks in its
        # own cleanup, after the verdict was already printed, and the hard exit
        # in the finally never gets a chance. Measured: the NOTE printed at
        # 21:00:29 and the process was still alive when the 280 s timeout fired.
        #
        # run_until_complete returns the moment main() does, leaving the
        # pending task pending, which is what we want: the turn is over and
        # graded, and the pipeline's shutdown is not part of the question.
        code = loop.run_until_complete(main())
    except BaseException as exc:  # noqa: BLE001
        print(f"unexpected failure: {type(exc).__name__}: {exc}")
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


if __name__ == "__main__":
    _run_and_leave()
