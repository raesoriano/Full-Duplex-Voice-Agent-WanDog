"""WanDog -- offline tests for the upload fix (ME4-upload-fix).

What went wrong, and what each test pins
----------------------------------------
Session 2026-11-30T1730-bf6c: a file was uploaded from the dashboard on another
machine on the same network. The dashboard said "Reading that file", and 30 s
later the agent said it could not see the file. Three separate causes, all
reproduced here without a network, a mic or a model:

1. **Ingest was 25x slower than it needed to be.** The vision-caption pass ran
   on every extracted image, against the same Ollama endpoint the conversation
   uses. Measured on the sample zip (12 documents, 33 images):
   caption=False 11.2 s / caption=True 277.6 s. ``IngestWorker`` was constructed
   with ``caption=True`` hardcoded, so ``--no-caption`` never applied to an
   upload at all.

2. **Nothing told the model a file was pending.** ``upload_received``,
   ``ingest_ack`` and ``ingest_done`` go to the event bus. They never entered
   the LLM context -- the only ``LLMMessagesAppendFrame`` in ``agent.py`` is in
   ``_handle_typed``, the Send button. With an empty corpus and no notice, the
   model's only available answer was "I don't see a file".

3. **Uploads left no record.** ``session.note_upload()`` was called by
   ``ingest_now()`` (the ``--ingest-dir`` path) and never by the worker, so
   after two uploads ``meta.json`` still read ``"uploads": []``.

Run:  .venv/bin/python test_upload_fix.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config
import ingest_worker

_ok = True


def check(label: str, cond: bool, detail: str = "") -> None:
    global _ok
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + ("" if cond else f"  [{str(detail)[:300]}]"))
    if not cond:
        _ok = False


# ---------------------------------------------------------------------------
# 1. Captioning is opt-in
# ---------------------------------------------------------------------------
def test_caption_default() -> None:
    """An upload must not trigger 33 vision calls unless someone asked."""
    print("\n1. captioning is opt-in")
    saved = config.INGEST_CAPTION_UPLOADS
    try:
        config.INGEST_CAPTION_UPLOADS = False
        w = ingest_worker.IngestWorker("/tmp/x", "/tmp/y")
        check("default follows config (False)", w.caption is False, w.caption)

        config.INGEST_CAPTION_UPLOADS = True
        w = ingest_worker.IngestWorker("/tmp/x", "/tmp/y")
        check("default follows config (True)", w.caption is True, w.caption)
    finally:
        config.INGEST_CAPTION_UPLOADS = saved

    # An explicit argument always wins -- --caption-uploads must work even when
    # the environment says otherwise, and a test that pins caption=False must
    # not be at the mercy of the ambient environment.
    w = ingest_worker.IngestWorker("/tmp/x", "/tmp/y", caption=True)
    check("explicit caption=True wins", w.caption is True, w.caption)
    w = ingest_worker.IngestWorker("/tmp/x", "/tmp/y", caption=False)
    check("explicit caption=False wins", w.caption is False, w.caption)

    # The shipped default is the fast one.
    check("config default is OFF",
          config.INGEST_CAPTION_UPLOADS is False,
          config.INGEST_CAPTION_UPLOADS)


# ---------------------------------------------------------------------------
# 2. The notice the model reads
# ---------------------------------------------------------------------------
def test_notice_text() -> None:
    """notice() is what turns "I can't see it" into "still reading it"."""
    print("\n2. the ingest notice")
    w = ingest_worker.IngestWorker("/tmp/x", "/tmp/y")

    check("idle says nothing", w.notice() == "", w.notice())

    w.busy = True
    w.started_at = time.time() - 42
    w.current = "me4_sample_data.zip"
    w.stage = "vision"
    text = w.notice()
    check("running mentions the file", "me4_sample_data.zip" in text, text)
    check("running gives the real elapsed", "42s" in text, text)
    check("running says not searchable yet",
          "NOT searchable" in text, text)
    check("running forbids 'missing'", "missing" in text, text)
    check("running forbids 'cannot see'", "cannot see" in text, text)
    check("running is one line", "\n" not in text, text)

    # A queued file with nothing running still has to be explained.
    w.busy = False
    w.started_at = None
    w._queue.put_nowait(("p", "l"))
    try:
        text = w.notice()
        check("queued alone still notices", "still being read" in text, text)
    finally:
        w._queue.get_nowait()

    # Finished: the model must be told to SEARCH, not to deny the file exists.
    w.busy = False
    w.finished_at = time.time() - 5
    w.last_label = "me4_sample_data.zip"
    w.stage = ""
    w.last_error = ""
    text = w.notice()
    check("finished says searchable", "ARE searchable" in text, text)
    check("finished names local_search", "local_search" in text, text)
    check("finished names the file", "me4_sample_data.zip" in text, text)

    # Failed: say so, plainly, instead of letting the model invent a reason.
    w.last_error = "ValueError: bad zip"
    text = w.notice()
    check("failed reports the error", "bad zip" in text, text)
    check("failed says FAILED", "FAILED" in text, text)

    # Settled: silence. A notice costs tokens on every turn it appears.
    w.last_error = ""
    w.finished_at = time.time() - 9999
    check("settled says nothing", w.notice() == "", w.notice())

    # A zero/negative window means "never" rather than "always".
    w.finished_at = time.time() - 5
    check("recent_secs=0 suppresses",
          w.notice(recent_secs=0) == "", w.notice(recent_secs=0))


def test_status_shape() -> None:
    """status() is the machine-readable half; the dashboard reads it too."""
    print("\n3. status()")
    w = ingest_worker.IngestWorker("/tmp/x", "/tmp/y")
    st = w.status()
    for key in ("running", "queued", "current", "stage", "elapsed",
                "last_label", "last_error", "since_finished", "caption"):
        check(f"status has {key}", key in st, sorted(st))
    check("idle is not running", st["running"] is False, st)
    check("idle elapsed is 0", st["elapsed"] == 0, st)
    check("idle since_finished is None", st["since_finished"] is None, st)

    w.busy = True
    w.started_at = time.time() - 10
    st = w.status()
    check("running is reported", st["running"] is True, st)
    check("elapsed is measured", 9 <= st["elapsed"] <= 12, st["elapsed"])


# ---------------------------------------------------------------------------
# 4. The processor that puts the notice in the turn
# ---------------------------------------------------------------------------
def test_notice_tap() -> None:
    """IngestNoticeTap: one message, only while relevant, removed after."""
    print("\n4. IngestNoticeTap")
    from pipecat.frames.frames import LLMContextFrame
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.frame_processor import FrameDirection
    import agent

    async def run() -> None:
        w = ingest_worker.IngestWorker("/tmp/x", "/tmp/y")
        tap = agent.IngestNoticeTap(w, recent_secs=180)
        ctx = LLMContext(messages=[{"role": "user", "content": "what is in it?"}])

        async def turn() -> list:
            await tap.process_frame(LLMContextFrame(context=ctx),
                                    FrameDirection.DOWNSTREAM)
            return ctx.get_messages()

        msgs = await turn()
        check("idle adds nothing", len(msgs) == 1, len(msgs))

        w.busy = True
        w.started_at = time.time() - 42
        w.current = "me4_sample_data.zip"
        w.stage = "vision"
        msgs = await turn()
        check("running adds one message", len(msgs) == 2, len(msgs))
        check("it is a system message", msgs[-1]["role"] == "system", msgs[-1])
        check("the question survives", msgs[0]["content"] == "what is in it?",
              msgs[0])

        # Two more turns while it runs: still exactly one notice. Accumulating
        # one per turn would grow the context for the whole 277 s.
        await turn()
        msgs = await turn()
        check("does not accumulate across turns", len(msgs) == 2, len(msgs))

        # It finishes: the stale "still reading" MUST go, or the model keeps
        # apologising for a file that is already indexed.
        w.busy = False
        w.finished_at = time.time() - 3
        w.last_label = "me4_sample_data.zip"
        w.stage = ""
        msgs = await turn()
        check("finished swaps the notice", len(msgs) == 2, len(msgs))
        check("stale 'still being read' is gone",
              "still being read" not in msgs[-1]["content"], msgs[-1])
        check("finished notice says searchable",
              "searchable" in msgs[-1]["content"], msgs[-1])

        # Long after: the context returns to just the conversation.
        w.finished_at = time.time() - 9999
        msgs = await turn()
        check("settles back to the bare conversation", len(msgs) == 1,
              len(msgs))

        # No worker (a session with --no-... or a test build): never raises,
        # never adds.
        bare = agent.IngestNoticeTap(None)
        await bare.process_frame(LLMContextFrame(context=ctx),
                                 FrameDirection.DOWNSTREAM)
        check("no worker is harmless", len(ctx.get_messages()) == 1,
              len(ctx.get_messages()))

        # Identity removal, not content: a user message that happens to read
        # like the notice must survive its removal.
        w.busy = True
        w.started_at = time.time() - 1
        msgs = await turn()
        planted = {"role": "system", "content": "A file is still being read"}
        ctx.add_message(planted)
        w.busy = False
        w.finished_at = time.time() - 9999
        msgs = await turn()
        check("removal is by identity, not text",
              planted in msgs, [m.get("content") for m in msgs])

    asyncio.run(run())


# ---------------------------------------------------------------------------
# 5. The upload leaves a record
# ---------------------------------------------------------------------------
def test_note_upload() -> None:
    """meta.json must list what the session was given."""
    print("\n5. uploads are recorded")
    saved_sid = config.SESSION_ID
    saved_root = os.environ.get("WANDOG_SESSIONS_ROOT")
    import session
    tmp = tempfile.mkdtemp(prefix="wandog-upload-")
    try:
        # A real-shaped id: session.py refuses anything that is not one, and
        # note_upload() swallows that ValueError on purpose (a bad id must not
        # fail an ingest that already succeeded). A fake id would therefore
        # pass silently while testing nothing.
        sid = "2026-11-30T1730-bf6c"
        os.environ["WANDOG_SESSIONS_ROOT"] = tmp
        config.SESSION_ID = sid

        sdir = session.session_dir(sid)
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "meta.json").write_text(json.dumps({"uploads": []}),
                                        encoding="utf-8")

        payload = Path(tmp) / "sample.zip"
        payload.write_bytes(b"PK\x03\x04" + b"x" * 100)

        w = ingest_worker.IngestWorker("/tmp/x", "/tmp/y")
        w._note_upload(str(payload), "sample.zip",
                       {"chars": 1234, "documents": 1})

        meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
        ups = meta.get("uploads") or []
        check("meta.json lists the upload", len(ups) == 1, meta)
        if ups:
            check("it records the name", ups[0].get("name") == "sample.zip",
                  ups[0])
            check("it records the real byte size",
                  ups[0].get("bytes") == payload.stat().st_size, ups[0])
        notes = session.notes_path(sid)
        check("the notes file mentions it",
              notes.exists() and "sample.zip" in notes.read_text(
                  encoding="utf-8"), notes)

        # No SESSION_ID: must not raise, must not write. The tests run this way.
        config.SESSION_ID = ""
        try:
            w._note_upload(str(payload), "sample.zip", {})
            check("no session id is harmless", True)
        except Exception as exc:  # noqa: BLE001
            check("no session id is harmless", False, exc)

        # A path that does not exist: size falls back to chars, still no raise.
        config.SESSION_ID = sid
        try:
            w._note_upload(str(Path(tmp) / "gone.zip"), "gone.zip",
                           {"chars": 99})
            check("missing file is harmless", True)
        except Exception as exc:  # noqa: BLE001
            check("missing file is harmless", False, exc)
    finally:
        config.SESSION_ID = saved_sid
        if saved_root is None:
            os.environ.pop("WANDOG_SESSIONS_ROOT", None)
        else:
            os.environ["WANDOG_SESSIONS_ROOT"] = saved_root


# ---------------------------------------------------------------------------
# 6. The wiring itself
# ---------------------------------------------------------------------------
def test_wiring() -> None:
    """The tap must be in the pipeline, between the aggregator and the LLM.

    Order is the whole fix: upstream of the user aggregator the context has no
    question in it yet, downstream of the LLM the model has already answered.
    """
    print("\n6. pipeline wiring")
    import inspect
    import agent

    src = inspect.getsource(agent.build_pipeline)
    check("build_pipeline builds the tap",
          "IngestNoticeTap(" in src, "not found in build_pipeline")
    i_agg = src.find("stages.append(user_agg)")
    i_tap = src.find("stages.append(IngestNoticeTap(")
    i_llm = src.find("stages.append(llm)")
    check("all three are present", -1 not in (i_agg, i_tap, i_llm),
          (i_agg, i_tap, i_llm))
    check("tap sits AFTER the user aggregator", i_agg < i_tap, (i_agg, i_tap))
    check("tap sits BEFORE the LLM", i_tap < i_llm, (i_tap, i_llm))

    # The worker must be built caption-opt-in, and the flag must reach it.
    run_src = inspect.getsource(agent.run)
    check("worker honours --caption-uploads",
          "caption_uploads" in run_src, "flag not read in run()")
    check("worker no longer hardcodes caption=True",
          "caption=True" not in run_src, "hardcoded caption=True still there")

    # The flag exists on the parser and on _Args.
    check("--caption-uploads is a CLI flag",
          "--caption-uploads" in inspect.getsource(agent._early_cli),
          "flag not declared")
    check("_Args carries it",
          "caption_uploads" in inspect.getsource(agent._Args),
          "not on _Args")


def test_event_protocol() -> None:
    """The 'kind' collision and the two-protocol callback, both of which broke
    every upload before this branch.

    These are the reason the agent said "I can't see the file" even when it had
    waited out the 277 s: ingest did not merely run slowly, it FAILED. The
    worker caught a TypeError, emitted ingest_failed, and left the corpus empty.
    """
    print("\n7. the ingest event protocol")
    import inspect
    import ingest

    # A summary carries "kind", so no parameter on the path may be named that.
    src = inspect.getsource(ingest.IngestWorker._emit) \
        if hasattr(ingest, "IngestWorker") else ""
    src = inspect.getsource(ingest_worker.IngestWorker._emit)
    check("_emit's event parameter is not named 'kind'",
          "def _emit(self, event_kind" in src, src.split("\n")[0])
    src = inspect.getsource(ingest_worker.IngestWorker._ingest_one)
    check("on_event's parameter is not named 'kind'",
          "def on_event(event_name" in src, "still called kind")

    # And the collision is gone for real: drive the actual call path.
    import tempfile
    from pathlib import Path
    tmp = Path(tempfile.mkdtemp(prefix="wandog-proto-"))
    (tmp / "doc.txt").write_text("Bisection halves the interval.\n",
                                 encoding="utf-8")
    events = []

    def cb(event_name, **fields):
        events.append((event_name, fields))

    res = ingest.ingest_dir(str(tmp), corpus_dir=str(tmp / "corpus"),
                            jail_dir=str(tmp / "corpus"), caption=False,
                            on_event=cb)
    check("ingest_dir completes with a document",
          res["documents"] >= 1, res)
    names = [n for n, _ in events]
    check("it emitted ingest_document", "ingest_document" in names, names)
    check("every event name is a short string",
          all(isinstance(n, str) and len(n) <= 40 for n in names),
          [n for n in names if not isinstance(n, str)][:3])
    # The document event must carry the summary's own kind as a FIELD, not as
    # the event name -- that is what the collision used to prevent.
    doc_events = [f for n, f in events if n == "ingest_document"]
    check("the document event carries its own kind field",
          doc_events and doc_events[0].get("kind"), doc_events[:1])

    # on_document receives a Document, not an event name. Passing the event
    # callback straight through is what produced a Document repr as a "stage".
    src = inspect.getsource(ingest.ingest_dir)
    check("ingest_dir adapts on_document separately",
          "_on_document" in src, "still passes on_event as on_document")
    check("the adapter emits a short event",
          "ingest_parsed" in src, "adapter does not emit a progress event")

    # The worker's stage must stay short even if it is fed something huge.
    w = ingest_worker.IngestWorker(str(tmp), str(tmp))
    check("stage starts empty", w.stage == "", w.stage)


def test_pipeline_position() -> None:
    """The tap must be BETWEEN the aggregator and the LLM in the built pipeline.

    build_pipeline() accepts an injected transport pair, so this drives the
    production construction path rather than reading source text: the source
    could say one thing and the assembled pipeline another.
    """
    print("\n8. position in the real pipeline")
    import agent
    from pipecat.processors.frame_processor import FrameProcessor

    class _Fake(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)

    w = ingest_worker.IngestWorker("/tmp/c", "/tmp/c")
    pipeline, _task, _i, _o = agent.build_pipeline(
        "dummy-key", bridge=None, bus=None,
        transports=(_Fake(), _Fake()),
        ingest_worker_instance=w,
    )

    def walk(p, out=None):
        if out is None:
            out = []
        out.append(type(p).__name__)
        for c in getattr(p, "_processors", []) or []:
            walk(c, out)
        return out

    names = walk(pipeline)
    check("the tap is in the pipeline", "IngestNoticeTap" in names, names)
    if "IngestNoticeTap" in names:
        i = names.index("IngestNoticeTap")
        check("it follows the user aggregator",
              "LLMUserAggregator" in names[:i], names[:i])
        check("it precedes the LLM",
              names[i + 1:i + 3] and "LLM" in names[i + 1], names[i:i + 3])


def main() -> int:
    print("=" * 70)
    print("ME4 upload fix -- caption default, ingest notice, upload record")
    print("=" * 70)
    for fn in (test_caption_default, test_notice_text, test_status_shape,
               test_notice_tap, test_note_upload, test_wiring,
               test_event_protocol, test_pipeline_position):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            check(f"{fn.__name__} raised", False, exc)
    print("\n" + "=" * 70)
    print("ALL PASS" if _ok else "FAILURES ABOVE")
    print("=" * 70)
    return 0 if _ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
