"""WanDog -- the heart of the voice agent.

A local, full-duplex voice command agent built on Pipecat:

    mic -> VAD (Silero ONNX) -> LLM (OnIt, OpenAI-compatible) -> TTS (Piper) -> speaker

No ASR in this stage: the LLM consumes raw audio directly (OpenAI-compatible
audio input). Barge-in is handled by Pipecat's input transport (interrupting
the bot when the user starts speaking). The rest of the pipeline (ASR, MCP
tools, dashboard) is added on top of this core later.

Run:
    .venv/bin/python agent.py
"""

from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------------------
# Early command line -- parsed BEFORE the heavy imports below, on purpose
# ---------------------------------------------------------------------------
# Two of the flags cannot be handled anywhere else:
#
#   doctor      exists to report a broken install. The audio stack is a
#               plausible thing to be broken, and `import pyaudio` raises
#               ImportError outright when PortAudio is missing. Parse the
#               command line after that import and doctor dies with the exact
#               traceback it was written to explain. So the subcommand is
#               served here, above the Pipecat imports, and never touches them.
#
#   --mode      config.py reads WANDOG_MODE at import time to decide which MCP
#               servers exist. A flag applied after `import config` would be
#               read too late and silently do nothing -- the failure mode
#               ME4plan.md §8 calls "a silent no-op".
#
# Everything else (the voice agent itself) is unchanged and still runs from
# main() at the bottom of the file.
_ARGS = None


class _Args:
    """The parsed command line, with the defaults the module needs."""

    def __init__(self) -> None:
        self.command: str | None = None
        self.ingest_dir: str | None = None
        self.mode: str | None = None
        self.no_caption: bool = False
        self.caption_uploads: bool = False
        self.tools: bool = False
        self.restart_session: bool = False


def _early_cli(argv: list[str] | None = None) -> _Args:
    """Parse argv, apply the flags that must land before `import config`.

    Runs ``doctor`` and exits when that subcommand is given. When the module is
    imported rather than run (every test in this repo does ``import agent``),
    it is called with an empty argv so a test's own arguments -- several pass
    wav paths -- are never mistaken for ours.
    """
    args = _Args()
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        return args

    import argparse

    parser = argparse.ArgumentParser(
        prog="agent.py",
        description="WanDog -- full-duplex voice agent.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="examples:\n"
               "  agent.py                                 run the voice agent\n"
               "  agent.py doctor                          what can this machine parse\n"
               "  agent.py doctor --tools                  ...and count the MCP tools\n"
               "  agent.py --mode docs --ingest-dir DIR    documents session, no web tools\n"
               "  agent.py --mode open                     ME3 behaviour, web only\n",
    )
    parser.add_argument("command", nargs="?", default=None,
                        choices=["run", "doctor"],
                        help="'doctor' prints a capability report and exits")
    parser.add_argument("--mode", default=None,
                        choices=["docs", "hybrid", "open"],
                        help="docs = the session corpus only (default); "
                             "hybrid = documents then web, labelled; "
                             "open = ME3 behaviour, web only")
    parser.add_argument("--ingest-dir", dest="ingest_dir", default=None,
                        metavar="DIR",
                        help="folder (or one file, or an archive) to ingest "
                             "into this session's corpus before listening")
    parser.add_argument("--no-caption", dest="no_caption", action="store_true",
                        help="--ingest-dir: skip the vision caption pass "
                             "(OCR only). Faster, and free.")
    parser.add_argument("--caption-uploads", dest="caption_uploads",
                        action="store_true",
                        help="caption images in files uploaded from the "
                             "dashboard. Off by default: 25x slower (11 s -> "
                             "278 s on the sample zip) because every image is "
                             "a vision call on the same model the conversation "
                             "uses. On when the images ARE the content.")
    parser.add_argument("--tools", action="store_true",
                        help="doctor only: spawn the MCP servers to count tools")
    # The flag ``session.wants_restart()`` already scans for. It was documented
    # in session.py and honoured by ``activate()``, but never declared here, so
    # ``agent.py --restart-session`` died in argparse with exit 2 before a
    # session could be resolved -- the one flag that decides WHICH session the
    # process is could not be typed. Declaring it changes no behaviour: the
    # scan in session.py still does the work, at ``import config`` time, which
    # is before this parse even runs. It is here so the flag is accepted and
    # listed in --help rather than being an unparseable error.
    parser.add_argument("--restart-session", dest="restart_session",
                        action="store_true",
                        help="start a FRESH session: new folder, empty corpus, "
                             "no replayed conversation. Without it the agent "
                             "continues the last session, with its uploads and "
                             "parsed files still loaded")
    ns = parser.parse_args(argv)

    args.command = ns.command
    args.mode = ns.mode
    args.ingest_dir = ns.ingest_dir
    args.no_caption = ns.no_caption
    args.caption_uploads = ns.caption_uploads
    args.tools = ns.tools
    args.restart_session = ns.restart_session

    # --mode must reach config.py's import-time read. This happens BEFORE the
    # doctor branch below, so `agent.py --mode docs doctor` reports the mode it
    # would actually run in -- a report that describes a different mode than the
    # one on the command line is worse than no report.
    if args.mode:
        os.environ["WANDOG_MODE"] = args.mode

    # ``doctor`` must not touch the session.
    #
    # ``import config`` calls ``session.activate()``, which MINTS a session when
    # ``--restart-session`` is on the command line -- and ``doctor`` is the one
    # subcommand that only inspects. Measured: ``agent.py doctor
    # --restart-session`` created an empty session folder and moved ``.current``
    # to it, so the next real launch would have continued an empty session and
    # the user's actual corpus would have looked lost. That is this session's
    # whole bug, caused by the command that is supposed to diagnose it.
    #
    # ``WANDOG_DASHBOARD_LOG`` is what ``activate()`` treats as "already
    # resolved, do not mint" -- so doctor is pointed at a scratch path that is
    # never written, and no pointer moves. Set BEFORE config is imported, which
    # is below.
    if ns.command == "doctor" and args.restart_session:
        os.environ.setdefault(
            "WANDOG_DASHBOARD_LOG",
            os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         ".doctor-events.jsonl"))

    # --ingest-dir is handed to ingest.py in run(), not here. Doing it at import
    # time would make every `import agent` in the test suite ingest a folder --
    # and it would run before the session folder exists, which is where the
    # corpus has to land (§4.0). It is recorded here and acted on there.
    if args.ingest_dir:
        from pathlib import Path as _Path

        p = _Path(args.ingest_dir).expanduser().resolve()
        if not p.exists():
            print(f"agent.py: --ingest-dir {p} does not exist", file=sys.stderr)
            raise SystemExit(2)
        os.environ["WANDOG_INGEST_DIR"] = str(p)

    if ns.command == "doctor":
        # `doctor.py` sits next to this file. Running `python agent.py` puts the
        # script's directory on sys.path already, but agent.py is also imported
        # and executed by other means (runpy, a wrapper script), where it is
        # not. doctor exists to diagnose a broken install, so it must not be
        # the thing that breaks.
        _here = str(__import__("pathlib").Path(__file__).resolve().parent)
        if _here not in sys.path:
            sys.path.insert(0, _here)
        import doctor  # noqa: PLC0415 -- deliberately after the parse
        raise SystemExit(doctor.main(["--tools"] if args.tools else []))

    return args


if __name__ == "__main__":
    _ARGS = _early_cli()
else:
    _ARGS = _early_cli([])

import asyncio
import logging
import re
import time
from pathlib import Path

import pyaudio
from loguru import logger

import json

import config
import corpus
import ingest_worker
import llm
import mcp_bridge
import modes
from resample import AudioResampleProcessor
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    LLMContextFrame,
    LLMTextFrame,
    StartFrame,
    STTMuteFrame,
    TranscriptionFrame,
    InterimTranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMAssistantAggregatorParams,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.turns.user_start.vad_user_turn_start_strategy import VADUserTurnStartStrategy
from pipecat.turns.user_mute.function_call_user_mute_strategy import (
    FunctionCallUserMuteStrategy,
)
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import (
    SpeechTimeoutUserTurnStopStrategy,
)


class BoundedFunctionCallMute(FunctionCallUserMuteStrategy):
    """Mute the mic during a tool call, but never for longer than a bound.

    The stock strategy mutes for as long as any function call is in flight, and
    the mute covers VAD frames. That is right for a 2-second search and wrong
    for a command waiting on a person: measured 2026-12-01, an approval request
    muted the microphone for the full ``MCP_APPROVAL_TIMEOUT`` of 120 s, the
    person said "Can you hear me" twice 133 s apart, and the event log contains
    no ``user_text`` between them -- the VAD frames were being dropped before
    ASR, so nothing could answer.

    The fix is to bound the mute, not the approval. ``config.
    APPROVAL_MUTE_MAX_SECS`` (20 s) after a call starts, this stops reporting
    "muted" so the mic comes back and the person can talk, while the tool call
    itself keeps waiting for its decision. A person who steps away loses
    nothing; a person who is standing there is not made deaf.

    Why a subclass and not a timeout inside the tool: the tool call has no way
    to reach the aggregator's mute set, and the mute is evaluated per frame, so
    the only place the bound can live is here.
    """

    def __init__(self, max_secs: float):
        super().__init__()
        self._max_secs = max(1.0, float(max_secs))
        self._started: dict = {}

    async def _handle_function_calls_started(self, frame):
        now = time.monotonic()
        for f in frame.function_calls:
            self._started.setdefault(f.tool_call_id, now)
        await super()._handle_function_calls_started(frame)

    async def process_frame(self, frame) -> bool:
        muted = await super().process_frame(frame)
        if not muted:
            self._started.clear()
            return False
        now = time.monotonic()
        # Drop the mute for any call that has outlived the bound. Doing it here,
        # per frame, is what makes the recovery immediate rather than waiting
        # for the next event.
        expired = [cid for cid in self._function_call_in_progress
                   if now - self._started.get(cid, now) > self._max_secs]
        for cid in expired:
            self._function_call_in_progress.discard(cid)
            self._started.pop(cid, None)
        return bool(self._function_call_in_progress)
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.piper.tts import PiperTTSService
from pipecat.services.whisper.stt import WhisperSTTService
from streaming_asr import SherpaStreamingSTTService
from pipecat.transports.local.audio import (
    LocalAudioInputTransport,
    LocalAudioTransportParams,
)
# Not LocalAudioOutputTransport: that one dies for good when the USB speaker
# re-enumerates. See audio_out.py for the evidence.
from audio_out import RecoveringAudioOutputTransport
from pipecat.workers.runner import WorkerRunner

logging.basicConfig(level=logging.INFO)


class MicControlWatcher(FrameProcessor):
    """Honour the dashboard's mic toggle.

    The dashboard writes ``<log>.mic_control.json`` with ``{"enabled": bool}``.
    Nothing used to read that file, so the toggle was decorative. This
    processor polls it and, on change, pushes an ``STTMuteFrame`` upstream so
    the ASR stops transcribing. Muting the ASR (rather than dropping audio)
    keeps VAD and barge-in behaviour intact and is the officially supported
    way to stop a Pipecat STT service.

    Muting the STT is not enough on its own
    ---------------------------------------
    ``STTMuteFrame`` is honoured in exactly one place in Pipecat:
    ``STTService.process_frame`` (``elif isinstance(frame, STTMuteFrame): self._muted
    = frame.mute``). ``VADProcessor`` has no such branch -- it forwards the
    frame and keeps analysing every ``InputAudioRawFrame`` it receives. The
    pipeline runs the VAD BEFORE the STT, so the VAD is upstream of this
    processor and the mute never reached it.

    Measured, with the real pipeline and 4.5 s of speech, muted vs live:

        mic LIVE    VAD start frames 1   activity frames 19
        mic MUTED   VAD start frames 1   activity frames 19

    Identical -- which is the report: "the VAD trips even when I am muted".
    The dashboard opened a turn and showed the agent listening, and no
    transcript could ever follow, because the STT was discarding the audio.

    So this processor also gates the audio. ``process_frame`` drops
    ``InputAudioRawFrame`` while muted, which is what makes the mute true for
    BOTH consumers of the microphone: the ``VADProcessor`` upstream and the
    user aggregator downstream, which owns a second analyzer and would
    otherwise trip on the same speech.

    Where it has to sit
    -------------------
    IMMEDIATELY AFTER the resampler and BEFORE the ``VADProcessor``. Dropping
    audio further down the pipeline is too late: the VAD is upstream of the
    STT, so it has already analysed the frame by the time anything downstream
    sees it. Measured with the gate placed after the STT: the aggregator's
    audio count went 223 -> 0, and the VAD still reported 1 start frame and 19
    activity frames, identical to unmuted.

    Because it now sits upstream of the STT, the mute frame is BROADCAST
    rather than pushed upstream -- pushed, it would travel to the resampler and
    the transport and never reach the STT that acts on it. Broadcast sends it
    both ways, so it still lands on the STT while this processor stays ahead of
    the VAD.

    Why dropping audio is safe
    --------------------------
    ``VADController`` runs an ``audio_idle_timeout`` (1.0 s by default, and
    used by both controllers) that forces a speech stop when no audio arrives
    while it believes the person is speaking. So muting mid-sentence closes
    that turn instead of hanging it open with the Send button stuck on Stop.

    The ``STTMuteFrame`` is still sent. It is what stops the STT emitting a
    partial for a segment already in flight, and it keeps the mute visible in
    the STT's own logs.
    """

    def __init__(self, control_path: str, poll_secs: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self._path = Path(control_path)
        self._poll = poll_secs
        self._last: bool | None = None
        self._task: asyncio.Task | None = None
        # Starts unmuted, matching the STT and the missing-file default. The
        # first poll replaces this within poll_secs, and _watch applies that
        # first read, so a persisted "muted" is true from the first tick.
        self._enabled = True

    def _read(self) -> bool:
        """True = mic enabled. Missing/corrupt file means enabled."""
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            return bool(data.get("enabled", True))
        except Exception:
            return True

    async def _watch(self):
        # The FIRST read is applied, not just remembered.
        #
        # It used to be skipped (`if self._last is not None`), on the reasoning
        # that the STT starts unmuted so "enabled" is already the truth. That
        # holds only for enabled. With the dashboard left muted, the agent
        # started, read enabled=False, recorded it, pushed nothing -- and then
        # never pushed again, because the value never changed. Measured: the
        # agent was started against {"enabled": false} and the STT still
        # transcribed ("What in the dog?"). The mic was live while the UI said
        # it was muted, so speech the person thought was ignored still became a
        # turn.
        #
        # Pushing the initial state is harmless when it agrees (the STT is
        # already unmuted) and is the only thing that makes a persisted "muted"
        # true when it disagrees.
        first = True
        while True:
            enabled = self._read()
            if first or enabled != self._last:
                logger.info("Mic {}", "enabled" if enabled else "muted")
                # Set before the push so process_frame starts gating audio in
                # the same instant the STT is told. The other order leaves one
                # poll interval in which the STT is muted and the VAD is not --
                # the exact window this class exists to close.
                self._enabled = enabled
                # Broadcast, not upstream: this processor now sits ahead of
                # the VAD, so the STT is DOWNSTREAM of it. A pushed frame would
                # go to the resampler and the transport and never arrive.
                await self.broadcast_frame(STTMuteFrame, mute=not enabled)
                self._last = enabled
                first = False
            await asyncio.sleep(self._poll)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame) and self._task is None:
            self._task = asyncio.create_task(self._watch())
        # Swallow the microphone while muted, in either direction.
        #
        # Direction is not checked: the VAD is upstream and the aggregator
        # downstream, so an audio frame travelling the other way is still the
        # microphone, and neither consumer should see it.
        if not self._enabled and isinstance(frame, InputAudioRawFrame):
            return
        await self.push_frame(frame, direction)

    async def cleanup(self):
        if self._task is not None:
            self._task.cancel()
            self._task = None
        await super().cleanup()


class DashboardControlWatcher(FrameProcessor):
    """Consume the dashboard's Send (typed text) and Stop (interrupt) buttons.

    Both are plain files next to the event log, the same mechanism the mic
    toggle uses, for the same reason: the dashboard is a separate process that
    may crash, restart or never start, and none of that may take the voice loop
    down. The agent owns the files -- it deletes each one after acting on it --
    so a message is answered exactly once even if the dashboard is left open
    and its rerun loop writes again.

    Why a pipeline stage rather than a callback
    -------------------------------------------
    Both actions are frames, and frames enter a pipeline through the task. A
    typed message is appended to the SAME LLM context the spoken turns use
    (``LLMMessagesAppendFrame`` with ``run_llm=True``), so it is
    indistinguishable from a spoken turn afterwards: the context is shared, the
    model sees one conversation, and the reply is spoken by the same TTS. A
    stop is an ``InterruptionFrame``, which is exactly what a barge-in
    broadcasts -- so the stop button cannot drift from real barge-in behaviour
    (it stops the LLM mid-generation and drops the TTS's interruptible audio).

    Placement: this stage sits BEFORE the user aggregator, because
    ``queue_frame()`` pushes the typed message into this stage's own input
    queue and it then flows DOWNSTREAM from here -- so the aggregator that
    handles ``LLMMessagesAppendFrame`` must be downstream of this point. A stop
    is an ``InterruptionFrame`` broadcast in both directions, so it reaches the
    STT upstream and the LLM/TTS downstream regardless.
    """

    def __init__(self, typed_path: str, stop_path: str, bus=None,
                 poll_secs: float = 0.2, clear_path: str | None = None,
                 upload_path: str | None = None,
                 ingest_worker=None, **kwargs):
        super().__init__(**kwargs)
        self._typed_path = Path(typed_path)
        self._stop_path = Path(stop_path)
        self._clear_path = Path(clear_path) if clear_path else None
        # ME4 §6: the dashboard's "attach a file" control. A path, not bytes:
        # the dashboard writes the file into the session's uploads/ first, then
        # tells the agent its path, because a frame payload is not a place to
        # put a 20 MB PDF.
        self._upload_path = Path(upload_path) if upload_path else None
        self._ingest = ingest_worker
        self._bus = bus
        self._poll = poll_secs
        self._task: asyncio.Task | None = None
        # Last id acted on, so a file that could not be deleted (permissions,
        # a racing writer) still cannot be answered twice.
        self._last_typed_id = None
        self._last_stop_id = None
        self._last_clear_id = None
        self._last_upload_id = None

    # -- file plumbing -----------------------------------------------------

    def _take(self, path: Path) -> dict | None:
        """Read a control file and delete it. Returns None when there is
        nothing new to do.

        Deleting before acting (rather than after) is deliberate: if acting
        raises, the message is lost rather than answered twice. A dropped
        question is a visible, recoverable problem -- the person sees no reply
        and asks again -- while a duplicate is a confusing double answer with
        two replies spoken over each other.
        """
        try:
            if not path.exists():
                return None
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 -- a half-written file is retried next tick
            return None
        try:
            path.unlink()
        except OSError:
            pass
        return payload if isinstance(payload, dict) else None

    # -- actions -----------------------------------------------------------

    async def _handle_typed(self, payload: dict) -> None:
        text = (payload.get("text") or "").strip()
        if not text:
            return
        msg_id = payload.get("id")
        if msg_id is not None and msg_id == self._last_typed_id:
            return
        self._last_typed_id = msg_id

        logger.info(" typed: {}", text)
        if self._bus is not None:
            # source="typed" lets the dashboard tell a typed turn from a
            # spoken one -- they render the same otherwise, and a person
            # reading back the log should be able to see which was which.
            await self._bus.emit("user_text", text=text, source="typed")

        # Appending to the context (rather than injecting a fake transcription
        # frame) is the supported path: the aggregator adds the message and,
        # with run_llm=True, pushes an LLMContextFrame that starts inference.
        # A fake TranscriptionFrame would instead have to satisfy the turn
        # strategies -- VAD start, VAD stop, transcript timeout -- none of
        # which a typed message has any reason to fake.
        from pipecat.frames.frames import LLMMessagesAppendFrame
        await self.queue_frame(
            LLMMessagesAppendFrame(
                messages=[{"role": "user", "content": text}], run_llm=True
            )
        )

    async def _handle_stop(self, payload: dict) -> None:
        stop_id = payload.get("id")
        if stop_id is not None and stop_id == self._last_stop_id:
            return
        self._last_stop_id = stop_id

        logger.info(" stop requested from the dashboard")
        if self._bus is not None:
            await self._bus.emit("interrupted", source="dashboard")
        # Same frame a barge-in broadcasts: stops LLM generation and drops the
        # TTS's interruptible audio contexts, so the bot goes quiet mid-word.
        await self.broadcast_interruption()

    async def _handle_clear(self, payload: dict) -> None:
        clear_id = payload.get("id")
        if clear_id is not None and clear_id == self._last_clear_id:
            return
        self._last_clear_id = clear_id

        logger.info(" clear history requested from the dashboard")
        # Stop whatever is being said first. Clearing the context of a turn that
        # is still generating would let the in-flight reply finish and then be
        # written back into the freshly emptied context by the assistant
        # aggregator -- the conversation would reappear one turn at a time.
        await self.broadcast_interruption()
        # LLMMessagesUpdateFrame with an empty list and run_llm=False: the model
        # forgets the conversation, and no new inference is started. Clearing is
        # not a question, so it must not produce an answer.
        from pipecat.frames.frames import LLMMessagesUpdateFrame
        await self.queue_frame(LLMMessagesUpdateFrame(messages=[], run_llm=False))
        if self._bus is not None:
            await self._bus.emit("cleared")

    async def _handle_upload(self, payload: dict) -> None:
        """Queue an ingest for a file the dashboard already saved.

        §6 point 1: enqueue, speak a fixed acknowledgement, never block. The
        ingest itself happens on ``IngestWorker``'s thread, because pypdf on a
        19-page deck or faster-whisper on an audio file would stall the audio
        callback if it ran here -- and a stalled audio callback is audible.

        The acknowledgement is FIXED TEXT, not a model turn. A model round-trip
        would make the first thing the user hears be a two-second silence, and
        the thing they need to hear is "it landed", which needs no model.
        """
        path = (payload.get("path") or "").strip()
        if not path:
            return
        up_id = payload.get("id")
        if up_id is not None and up_id == self._last_upload_id:
            return
        self._last_upload_id = up_id

        label = (payload.get("name") or os.path.basename(path)).strip()
        logger.info(" upload: {}", label)
        if self._bus is not None:
            await self._bus.emit("upload_received", file=label, path=path)

        if self._ingest is None:
            await self._say_upload("I cannot read files in this session.")
            return

        queued = self._ingest.submit(path, label=label)
        await self._say_upload(
            ingest_worker.ACK_UPLOAD if queued else
            "I am still reading the last file. Give me a moment.")

    async def _say_upload(self, text: str) -> None:
        if self._bus is not None:
            await self._bus.emit("ingest_ack", text=text)
        from pipecat.frames.frames import TTSSpeakFrame
        try:
            await self.queue_frame(TTSSpeakFrame(text=text))
        except Exception as exc:  # noqa: BLE001
            logger.debug("could not speak ingest acknowledgement: %s", exc)

    async def _watch(self):
        while True:
            typed = self._take(self._typed_path)
            if typed is not None:
                await self._handle_typed(typed)
            stop = self._take(self._stop_path)
            if stop is not None:
                await self._handle_stop(stop)
            if self._clear_path is not None:
                clear = self._take(self._clear_path)
                if clear is not None:
                    await self._handle_clear(clear)
            if self._upload_path is not None:
                upload = self._take(self._upload_path)
                if upload is not None:
                    await self._handle_upload(upload)
            await asyncio.sleep(self._poll)

    # -- pipeline ----------------------------------------------------------

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame) and self._task is None:
            self._task = asyncio.create_task(self._watch())
        await self.push_frame(frame, direction)

    async def cleanup(self):
        if self._task is not None:
            self._task.cancel()
            self._task = None
        await super().cleanup()


class WanDogLogger(FrameProcessor):
    """Observer that prints what the agent hears and says, and records it to
    the event bus so the dashboard can show the interaction live.

    Why this is split in two
    ------------------------
    The user's words and the bot's words are NOT available as frames by the
    time any observer at the end of the pipeline could see them:

      * ``TranscriptionFrame`` is consumed by ``LLMUserAggregator``
        (``_handle_transcription``) and never pushed downstream;
      * ``LLMTextFrame`` is consumed by ``LLMAssistantAggregator``, whose
        ``process_frame`` has no TextFrame branch and therefore never pushes it.

    An earlier version of this class listened for exactly those two frame types
    from the tail of the pipeline, so ``user_text`` and ``bot_text`` were never
    emitted and the dashboard chat stayed empty no matter what was said. That is
    what the transcript events below fix: they come from the aggregators' own
    event handlers (``on_user_turn_message_added`` and
    ``on_assistant_turn_stopped``), which fire with the finished text.

    The frame half still handles what genuinely IS broadcast -- the speaking
    start/stop frames -- so the dashboard can show a live "listening" /
    "speaking" caption.
    """

    def __init__(self, bus=None):
        super().__init__()
        self.bus = bus

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await self.push_frame(frame, direction)

        if isinstance(frame, UserStartedSpeakingFrame):
            logger.info(" started speaking")
            if self.bus is not None:
                await self.bus.emit("user_started")
        elif isinstance(frame, UserStoppedSpeakingFrame):
            logger.info(" stopped speaking")
            if self.bus is not None:
                await self.bus.emit("user_stopped")
        elif isinstance(frame, BotStartedSpeakingFrame):
            logger.info(" started speaking")
            if self.bus is not None:
                await self.bus.emit("bot_started")
        elif isinstance(frame, BotStoppedSpeakingFrame):
            logger.info(" stopped speaking")
            if self.bus is not None:
                await self.bus.emit("bot_stopped")
        elif isinstance(frame, ErrorFrame):
            logger.error(" {}", frame.error)
            # An error is part of the record, not just the console log.
            #
            # This used to be logger.error() and nothing else, so a failed turn
            # was indistinguishable from a slow one on the dashboard: the
            # question appeared, no reply appeared, and the composer sat on Stop
            # because no bot_stopped ever came. The person could not tell
            # "still thinking" from "gave up", and had nothing to act on.
            #
            # ``fatal`` is carried through so the page can say whether the
            # pipeline died or just this turn failed. Errors also end the turn
            # (see dashboard.turn_in_flight), which is what puts the Send button
            # back.
            if self.bus is not None:
                await self.bus.emit(
                    "error",
                    text=str(getattr(frame, "error", "") or ""),
                    fatal=bool(getattr(frame, "fatal", False)),
                )


class PartialTranscriptTap(FrameProcessor):
    """Publish live partial transcripts to the event bus.

    The streaming ASR emits an ``InterimTranscriptionFrame`` every few hundred
    milliseconds while the user is talking. Those frames are consumed by the
    user aggregator (they never reach the tail of the pipeline), so the
    dashboard cannot see them from ``WanDogLogger``. This tap sits between the
    STT and the aggregator and forwards each partial as a ``user_partial``
    event, which the dashboard renders as a growing draft line above the chat.

    The final ``TranscriptionFrame`` still arrives through the aggregator's
    ``on_user_turn_message_added`` event as ``user_text``; the dashboard clears
    the draft when it sees that.
    """

    def __init__(self, bus=None):
        super().__init__()
        self.bus = bus
        self._last = ""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        # super() is NOT optional: FrameProcessor.process_frame() is what handles
        # StartFrame (marking this stage started and letting the pipeline become
        # ready) and CancelFrame/InterruptionFrame. Without it this stage never
        # reports itself started, the StartFrame handshake stalls, and every
        # frame queued behind it -- including the final TranscriptionFrame that
        # closes the turn -- waits forever. Symptom: the transcript is produced
        # and logged by the STT, the VAD stop is seen, and then the turn only
        # ever ends on the 5 s inactivity ceiling with an EMPTY transcript, so
        # the LLM is asked "the user said something but it was not recognized".
        await super().process_frame(frame, direction)

        # Partial transcripts are ours to forward; everything else is pushed
        # through untouched so the aggregator behaves exactly as before.
        if isinstance(frame, InterimTranscriptionFrame):
            text = (frame.text or "").strip()
            if self.bus is not None and text and text != self._last:
                self._last = text
                await self.bus.emit("user_partial", text=text)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TranscriptionFrame):
            self._last = ""

        await self.push_frame(frame, direction)


class IngestNoticeTap(FrameProcessor):
    """Tell the model what it cannot otherwise know: a file is being read.

    The bug this closes
    -------------------
    Session 2026-11-30T1730-bf6c, from the event log:

        +0.0 s  upload_received  me4_sample_data.zip
        +0.0 s  ingest_ack       "Got it. Reading that now."
        +0.0 s  ingest_start
       +30.1 s  bot_text         "I still can't find that zip file"
        +246 s  (ingest still running, nothing on the bus)
        +496 s  (log ends -- no ingest_done)

    Two separate faults, and this class fixes the second. The first was that
    ingest took 277 s (see ``config.INGEST_CAPTION_UPLOADS``). The second is
    that ``upload_received``, ``ingest_ack`` and ``ingest_done`` are emitted to
    the EVENT BUS only. Nothing ever put them in the LLM context: the one
    ``LLMMessagesAppendFrame`` in this file belongs to ``_handle_typed``, the
    Send button. So the model was told nothing, the corpus was empty, and it
    answered the only way it could -- by looking for a file and not finding one.

    Where it sits, and why
    ----------------------
    Between the user aggregator and the LLM. The aggregator is what builds the
    ``LLMContextFrame`` for a turn; anything upstream of it sees the frame
    before the turn's message is in it. Sitting here means the notice is added
    to a context that already contains the question, and removed again before
    the next turn, so it is never mistaken for something the user said.

    Why a system message and not the system prompt
    ----------------------------------------------
    The prompt is built once and the clock is refreshed in it per inference
    (see ``ClockedLLMService``). This notice changes on a timescale of seconds
    and must disappear when the ingest ends. Rewriting the prompt each turn to
    carry a transient fact would make the prompt a moving target; a message is
    scoped to the turn, which is exactly the lifetime wanted.

    Removal is by IDENTITY, not by content. Two ingests can produce the same
    sentence, and a substring match would remove the wrong one -- or fail to
    remove any and leave the model insisting a file is still loading long after
    it finished.
    """

    def __init__(self, ingest_worker, recent_secs: float = 180.0):
        super().__init__()
        self._worker = ingest_worker
        self._recent_secs = recent_secs
        # The message object this tap inserted, if any. Identity is the key.
        self._inserted = None
        # Last text inserted, so an unchanged notice is not re-added (it would
        # otherwise accumulate one message per turn for the whole ingest).
        self._inserted_text = ""

    def _notice(self) -> str:
        if self._worker is None:
            return ""
        try:
            return self._worker.notice(self._recent_secs) or ""
        except Exception as exc:  # noqa: BLE001
            # A notice is an improvement, not a dependency. If the worker's
            # state is unreadable the turn must still happen.
            logger.debug("ingest notice unavailable: %s", exc)
            return ""

    def _strip(self, context) -> None:
        if self._inserted is None:
            return
        try:
            messages = context.get_messages()
            context.set_messages([m for m in messages if m is not self._inserted])
        except Exception as exc:  # noqa: BLE001
            logger.debug("could not remove ingest notice: %s", exc)
        self._inserted = None
        self._inserted_text = ""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return

        context = frame.context
        text = self._notice()

        # Always clear the previous turn's notice first: its elapsed figure is
        # already wrong, and a stale "still reading" is the exact failure this
        # class exists to prevent.
        self._strip(context)

        if text:
            message = {"role": "system", "content": text}
            try:
                context.add_message(message)
                # add_message appends the dict itself (no copy), so this is the
                # object the context holds and identity removal is exact.
                self._inserted = message
                self._inserted_text = text
                logger.info(" ingest notice on this turn: {}", text[:90])
            except Exception as exc:  # noqa: BLE001
                logger.debug("could not add ingest notice: %s", exc)
                self._inserted = None
                self._inserted_text = ""

        await self.push_frame(frame, direction)


class CorpusBriefingTap(FrameProcessor):
    """Tell the model what the session's corpus actually holds.

    The failure this closes
    -----------------------
    Files already survived a restart: ``session.activate()`` continues the same
    folder unless ``--restart-session`` is given, so ``me4.zip``, its six parsed
    ``.md`` files, ``tables.sqlite3`` (17 tables, 3,431 rows) and
    ``graph.sqlite3`` (1,415 entities) were all still on disk when the agent
    started again.

    What was missing was any statement of that fact. The prompt described the
    TOOLS and never the corpus, and ``context_kwargs = {"messages": []}``
    started every launch empty. So the model sat in front of structured data it
    had no reason to look for, and answered from whichever markdown a search
    happened to return -- the reported "counting is wrong and it is probably
    hallucinating". The databases were not missing. Nothing had pointed at them.

    Why a message and not the system prompt
    ---------------------------------------
    Same reasoning as ``IngestNoticeTap``, for a different reason. The prompt is
    composed once and only the clock is refreshed in it; the corpus changes
    every time an ingest finishes. A message can be replaced on the turn it
    changes and removed when it does not apply.

    Why refreshed on a SIGNATURE
    ----------------------------
    ``corpus.manifest()`` costs ~2 ms on the ME4 corpus, so re-reading it every
    turn is affordable. Re-rendering the string every turn is not free in a
    different currency: a message whose text changes each turn is a message the
    provider's prefix cache misses on. So the manifest is re-read each turn and
    the message is rebuilt only when the corpus signature moves (a file added,
    a database rewritten). Between ingests the same dict object is re-inserted,
    which is also what makes identity removal exact.

    Removal is by IDENTITY, as in ``IngestNoticeTap``: the briefing is removed
    before it is re-added, so a corpus that empties leaves no stale "6 documents
    are loaded" behind.
    """

    def __init__(self, corpus_dir_fn, continued: bool = False, **kwargs):
        super().__init__(**kwargs)
        # A callable, not a path: the corpus directory is fixed per process but
        # a test can point it elsewhere after import.
        self._corpus_dir_fn = corpus_dir_fn
        # Whether this launch continued an earlier session. Fixed for the life
        # of the process, so it is a constructor argument rather than a per-turn
        # probe -- and it is what keeps the briefing from telling a
        # --restart-session run that its files "survived" when they did not.
        self._continued = bool(continued)
        self._inserted = None
        self._signature: str | None = None
        self._text = ""
        self._last_manifest = None

    def _build(self) -> str:
        try:
            d = self._corpus_dir_fn()
        except Exception as exc:  # noqa: BLE001
            logger.debug("corpus dir unavailable: %s", exc)
            return ""
        try:
            sig = corpus.signature(d)
            if sig == self._signature and self._text:
                return self._text
            m = corpus.manifest(d)
            self._last_manifest = m
            self._text = corpus.briefing(m, continued=self._continued)
            self._signature = sig
            logger.info(" corpus briefing: {} document(s), {} table(s), "
                        "{} entit(ies)",
                        len(m.get("documents") or []),
                        len((m.get("tables") or {}).get("tables") or []),
                        (m.get("graph") or {}).get("entities", 0))
            return self._text
        except Exception as exc:  # noqa: BLE001 -- a briefing is an improvement
            logger.debug("could not build corpus briefing: %s", exc)
            return ""

    def _strip(self, context) -> None:
        if self._inserted is None:
            return
        try:
            messages = context.get_messages()
            context.set_messages([m for m in messages if m is not self._inserted])
        except Exception as exc:  # noqa: BLE001
            logger.debug("could not remove corpus briefing: %s", exc)
        self._inserted = None

    @staticmethod
    def _insert_at_front(context, message) -> None:
        """Put ``message`` at index 0, keeping the rest in order.

        ``LLMContext.add_message`` only appends, and there is no
        ``prepend_message`` in the pipecat version this runs against, so the
        list is rebuilt. ``set_messages`` takes the new list wholesale, which is
        also why removal can stay an identity filter.
        """
        try:
            messages = list(context.get_messages())
        except Exception:  # noqa: BLE001
            messages = []
        messages.insert(0, message)
        context.set_messages(messages)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return

        context = frame.context
        self._strip(context)

        text = self._build()
        if text:
            message = {"role": "system", "content": text}
            try:
                # PREPEND, not append. Measured on session
                # 2026-12-04T1138-36d2: with 20 replayed turns the briefing was
                # appended at index 21 -- twenty messages after the question,
                # and behind turns in which the agent had said "I don't have any
                # documents loaded right now". The model answered by repeating
                # its own most recent denial while six documents sat on disk.
                #
                # Position is the fix, not wording: the fact that a corpus is
                # loaded has to arrive BEFORE the history that contradicts it,
                # so the contradiction reads as something that has since been
                # resolved rather than as the latest word.
                #
                # A stable prefix is also what the provider's prefix cache
                # wants: the briefing is byte-identical between ingests, so
                # putting it first keeps every later token in the same position.
                self._insert_at_front(context, message)
                self._inserted = message
            except Exception as exc:  # noqa: BLE001
                logger.debug("could not add corpus briefing: %s", exc)
                self._inserted = None

        await self.push_frame(frame, direction)


class ClockedLLMService(OpenAILLMService):
    """An OpenAI-compatible LLM service that re-reads the clock per inference.

    The system prompt carries the current date and time (see
    ``config.clock_line``). Building it once in ``build_pipeline`` is not
    enough: this agent runs for hours, so a prompt composed at startup tells
    the model the time the agent was launched, and "what time is it" answers
    with a stale clock -- which is the same class of bug as inventing one, and
    harder to notice.

    ``get_chat_completions`` is the one call every inference passes through
    (``_process_context`` builds its request there and nowhere else), so the
    clock is refreshed there. Only the clock sentence is replaced; the rest of
    the prompt is a constant and is not rebuilt.

    Why not a runtime ``LLMUpdateSettingsFrame`` per turn: that would need a
    frame injected before each user turn, and the clock would then be a turn
    behind whenever the turn boundary moved (barge-in, a speculative turn that
    is confirmed). Overriding here cannot drift.
    """

    # Matches the clock sentence wherever it sits in the prompt. The persona
    # comes first and the clock sits inside the tools section, so this cannot
    # be a startswith/prefix swap -- a prefix swap would prepend a second
    # clock line and leave the stale one in the middle, growing the prompt on
    # every turn.
    _CLOCK_RE = re.compile(
        r"The current date and time here is .*?\([^()]*UTC[+-]\d{4}\)\. "
    )

    async def get_chat_completions(self, context):
        self._refresh_clock()
        return await super().get_chat_completions(context)

    def build_chat_completion_params(self, params_from_context):
        """Give a tool-calling turn room for the tool's arguments.

        ``LLM_MAX_TOKENS`` is a speech budget -- one or two sentences. A turn
        that calls ``write_file`` spends that same budget on the *file*, and the
        file is not speech. At 300 tokens the stream is cut inside the
        ``content`` argument before ``path`` is ever emitted, so the tool
        correctly reports "Missing required argument(s): path." and the agent
        retries forever, apologising for forgetting an argument it was never
        allowed to send. See ``config.LLM_TOOL_MAX_TOKENS`` for the measurement.

        The cap is raised only when the request actually carries tools, so a
        plain spoken turn keeps the speech ceiling and its latency. This is a
        ceiling and not a target: the model still stops when it is done, which
        is why the spoken answer is the same length at either cap.
        """
        params = super().build_chat_completion_params(params_from_context)
        tools = (params_from_context or {}).get("tools")
        if not tools or config.LLM_TOOL_MAX_TOKENS <= config.LLM_MAX_TOKENS:
            return params
        # `max_completion_tokens` is the modern spelling and takes precedence
        # where a provider honours it; pipecat sends BOTH keys, so both have to
        # move or the smaller one silently wins.
        for key in ("max_tokens", "max_completion_tokens"):
            # Only raise a cap pipecat actually set. Its NOT_GIVEN sentinel is
            # not an int, and is left alone so the provider's own default holds.
            if isinstance(params.get(key), int):
                params[key] = config.LLM_TOOL_MAX_TOKENS
        return params

    def _refresh_clock(self) -> None:
        """Replace the clock sentence in the system instruction with a fresh one."""
        current = self._settings.system_instruction
        if not isinstance(current, str):
            return
        fresh = config.clock_line()
        if self._CLOCK_RE.search(current):
            updated = self._CLOCK_RE.sub(lambda _m: fresh, current, count=1)
        else:
            # No clock to replace (a prompt built by something else, or the
            # guard fired before build_pipeline composed one). Insert the clock
            # after the persona rather than in front of it, and keep the rest
            # of the prompt as it stands instead of rebuilding from config --
            # rebuilding would discard any instruction a caller had added.
            #
            # The anchor is persona+owner, not the persona alone: the owner
            # block sits between the persona and the clock, so inserting after
            # the persona alone would push the clock in front of it and split
            # the "who is speaking" line from the identity it belongs to.
            anchor = config.SYSTEM_PROMPT + " " + config.OWNER_PROMPT
            if current.startswith(anchor):
                updated = anchor + " " + fresh + current[len(anchor):].lstrip()
            elif current.startswith(config.SYSTEM_PROMPT):
                updated = (config.SYSTEM_PROMPT + " " + fresh
                           + current[len(config.SYSTEM_PROMPT):].lstrip())
            else:
                updated = fresh + current
        if updated != current:
            self._settings.system_instruction = updated
            # The base prompt is the snapshot composition rebuilds from; if it
            # is not updated the next _compose_system_instruction reverts us.
            self._base_system_instruction = updated


def wire_transcript_events(user_agg, assistant_agg, bus, *,
                           passages=None, mode_state=None,
                           bridge=None) -> None:
    """Record the user's words and the bot's reply on the event bus.

    These two texts exist only inside the aggregators (see ``WanDogLogger``),
    so we subscribe to the events they emit when a turn completes rather than
    trying to catch a frame that is never pushed downstream.

    ME4 §7: the user-turn hook also RESETS the passage set, because the evidence
    for one turn must never verify the next. The bot-turn hook runs the check
    and, when it finds something, corrects by note.
    """
    if bus is None:
        return

    if user_agg is not None:

        @user_agg.event_handler("on_user_turn_message_added")
        async def _on_user_turn_message_added(aggregator, message):
            text = (getattr(message, "content", "") or "").strip()
            if passages is not None:
                # A new turn: the previous turn's evidence is no longer this
                # turn's evidence.
                passages.reset()
            # Same rule for the typed-tool value: a chair count from the last
            # turn must never be the number this answer is checked against.
            if bridge is not None and hasattr(bridge, "reset_relation"):
                bridge.reset_relation()
            if text:
                logger.info(" {}", text)
                await bus.emit("user_text", text=text)

    if assistant_agg is not None:

        @assistant_agg.event_handler("on_assistant_turn_stopped")
        async def _on_assistant_turn_stopped(aggregator, message):
            text = (getattr(message, "content", "") or "").strip()
            if not text:
                return
            logger.info(" {}", text)
            await bus.emit("bot_text", text=text)
            # The validated-answers pass (ME4 §7). It runs AFTER the text is on
            # the bus because the spoken answer has already gone out -- this is
            # a correction appended to the record and announced, not a
            # re-generation. It never blocks the turn: the pipeline does not
            # wait on this handler.
            if passages is None or not len(passages):
                return
            try:
                import verify
                mode = mode_state.mode if mode_state is not None else config.MODE
                task_text = _last_user_text(aggregator) or "the user's question"
                # Phase E: a typed tool that ran this turn already knows the
                # right number, so the count is checked deterministically
                # before (and instead of) the model-based verdict. That check
                # is the only one that can catch a wrong count, because the
                # verdict compares against passages and a passage cannot be
                # counted by the verifier.
                expected = None
                if bridge is not None:
                    expected = getattr(bridge, "_last_relation", None)
                result = verify.verify_answer(
                    task=task_text, answer=text,
                    passages=passages.passages, mode=mode,
                    expected_count=expected)
                await bus.emit("verify", **{
                    k: result[k] for k in
                    ("checked", "elapsed", "reason", "note", "locators")
                })
                if result["issues"]:
                    await bus.emit("verify_correction", text=result["answer"])
                    logger.warning(" fact-check corrected the answer: {}",
                                   result["note"])
            except Exception as exc:  # noqa: BLE001
                # Fail open, always: a fact-checker must never break a turn.
                logger.warning("fact-check failed open: {}: {}", type(exc).__name__, exc)
                await bus.emit("verify", checked=False, reason=f"error: {exc}")


def _last_user_text(aggregator) -> str:
    """The most recent user message in the shared context, for the verdict
    prompt. Best-effort: the prompt is better with it and still works without."""
    try:
        ctx = getattr(aggregator, "context", None)
        messages = getattr(ctx, "messages", None) or []
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()
    except Exception:
        pass
    return ""


def report_mic_gain() -> None:
    """Log the mic's current capture gain. Read-only -- never changes it.

    The gain is deliberately NOT set by the agent: it is a property of the
    room and the user's distance from the mic, so it belongs to the person
    sitting in front of it. 100% was too hot for this desk -- it clipped on
    speech (peak 1.02) and let Silero score the keyboard and the speaker's
    own output as speech. Set it yourself and it stays:

        amixer -c 2 sset Mic 70% cap
    """
    if not config.MIC_CARD:
        return
    try:
        import subprocess

        for ctl in ("Mic", "Mic Capture"):
            r = subprocess.run(
                ["amixer", "-c", config.MIC_CARD, "sget", ctl],
                capture_output=True, text=True, timeout=5,
            )
            if r.returncode != 0:
                continue
            # The level line is the one carrying "[N%]"; "Capture channels"
            # and "Limits" also match on "Capture" but carry no level.
            line = next(
                (ln.strip() for ln in r.stdout.splitlines() if "[" in ln and "%]" in ln),
                "",
            )
            logger.info("  Mic gain (unchanged): {} card {}: {}",
                        ctl, config.MIC_CARD, line or "no level reported")
            return
        logger.debug("Could not read mic gain on card {}", config.MIC_CARD)
    except Exception as e:  # noqa: BLE001 -- never block startup on this
        logger.debug("Could not read mic gain: {}", e)


def describe_asr() -> str:
    """One-line label for the ASR stage, for the log and the dashboard."""
    if not config.ASR_ENABLED:
        return "off (raw-audio LLM)"
    if config.ASR_BACKEND == "streaming":
        label = "streaming " + Path(config.ASR_STREAM_MODEL_DIR).name
        if config.ASR_FINAL_PASS == "whisper":
            label += " + final " + config.ASR_FINAL_MODEL
        return label
    return "whisper " + config.ASR_MODEL


def pipeline_stage_names() -> list[str]:
    """The stage order ``build_pipeline`` produces, as class names.

    Exists so a test can assert on the ORDER without starting the pipeline --
    starting it needs a microphone and an LLM. Order is not cosmetic here: the
    dashboard's typed text is queued as a frame that flows DOWNSTREAM from the
    stage that queues it, so a watcher placed after the aggregator that handles
    it is a silent no-op. That exact mistake was made once already.
    """
    pipeline, _task, _inp, _out = build_pipeline("stage-order-probe")
    return [type(p).__name__ for p in pipeline._processors]



def _audio_out_event(bus):
    """Adapt the transport's ``on_event(kind, fields)`` to the event bus.

    The transport calls this from the audio task, which is an event-loop
    thread, so emitting is scheduled on the loop rather than awaited here.
    Without this the dashboard shows nothing when the speaker drops out and
    comes back -- which is how a recoverable glitch looks like a dead agent.
    """
    if bus is None:
        return None

    def emit(kind: str, fields: dict) -> None:
        async def _emit():
            try:
                await bus.emit(kind, **fields)
            except Exception:  # noqa: BLE001 - reporting must never break audio
                logger.debug("audio_out: bus emit failed", exc_info=True)

        try:
            asyncio.get_running_loop().create_task(_emit())
        except RuntimeError:
            logger.debug("audio_out: no running loop for %s", kind)

    return emit


def build_pipeline(api_key: str, bridge: "mcp_bridge.ToolBridgeProcessor | None" = None,
                   bus=None, transports=None, mode_state: "modes.ModeState | None" = None,
                   ingest_worker_instance=None):
    """Construct the Pipecat pipeline.

    Returns (pipeline, task, input, output). When ``bridge`` is given, its
    tools are registered on the LLM context so the model can call OnIt's
    tools; the system prompt is extended to tell it so. ``bus`` is the event
    bus the logger records to (the dashboard's data source).

    ``mode_state`` carries the session's mode and, crucially, the FULL tool
    list -- so a filter applied for docs mode can be undone by a later switch
    (modes.py explains the one-way door).
    """
    if mode_state is None:
        mode_state = modes.ModeState()

    # Where this session's corpus lives -- the folder holding the upload, the
    # parsed markdown, tables.sqlite3 and graph.sqlite3. One definition, used by
    # the corpus briefing and by the has_corpus test below, so the two cannot
    # disagree about whether the session has documents.
    def _corpus_dir() -> str:
        return (config.MCP_DOCUMENTS_PATH
                or (str(config.SESSION_WORK_DIR / "uploads")
                    if config.SESSION_WORK_DIR is not None else ""))

    def _continued_session() -> bool:
        """Did this launch pick up a session that already had content?

        Not "is a session folder set" -- ``activate()`` MINTS one when there is
        none, so that is true either way. The honest test is whether the folder
        predates this process: a fresh ``--restart-session`` creates it at
        startup, and a continued run opens one that has been on disk. Comparing
        mtimes rather than counting turns keeps it true for a session that was
        created but never spoken to, which is still a continuation of its
        uploads if any landed.
        """
        if getattr(_ARGS, "restart_session", False):
            return False
        if config.SESSION_DIR is None:
            return False
        try:
            started = getattr(config, "SESSION_STARTED_AT", 0.0) or 0.0
            return os.stat(config.SESSION_DIR / "meta.json").st_mtime < started
        except OSError:
            return False

    # --- Audio transport (mic + speaker) -----------------------------------
    # ``transports`` lets a test inject a transport pair (see test_pipeline_asr.py)
    # so the whole chain -- VAD, streaming ASR, aggregators, LLM -- can be
    # driven from a wav file without a microphone. Production passes None.
    capture_rate = config.INPUT_SAMPLE_RATE
    # Everything downstream of the resampler sees this rate.
    proc_rate = config.ASR_SAMPLE_RATE if config.ASR_ENABLED else capture_rate
    if transports is not None:
        input_transport, output_transport = transports
    else:
        # Read-only: the agent must never touch the mic gain (see report_mic_gain).
        report_mic_gain()
        pa = pyaudio.PyAudio()
        # The mic is ALWAYS captured at the hardware rate (48 kHz). This card
        # accepts no other capture rate -- 8k/16k/22.05k/32k/44.1k/96k all fail
        # with "Errno -9997 Invalid sample rate". We therefore capture at 48 kHz
        # and convert down to what VAD and ASR need (16 kHz) in the pipeline,
        # using AudioResampleProcessor right after the input transport.
        transport_params = LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_in_sample_rate=capture_rate,
            audio_in_channels=1,
            audio_out_enabled=True,
            audio_out_sample_rate=config.OUTPUT_SAMPLE_RATE,
            audio_out_channels=1,
            audio_out_volume=1.0,
            # Pin the mic (USB PnP Audio Device) and speaker (USB Composite
            # Device) so the agent never picks the wrong card.
            input_device_index=config.INPUT_DEVICE_INDEX,
            output_device_index=config.OUTPUT_DEVICE_INDEX,
        )
        input_transport = LocalAudioInputTransport(pa, transport_params)
        # The speaker is a USB device that re-enumerates on its own (dmesg:
        # "usb 3-2: USB disconnect ... new full-speed USB device"), and the
        # stock transport turns one stalled write into a permanent "unusable"
        # verdict -- after which Pipecat drops every audio frame and the agent
        # is silently mute until the process restarts. This one reopens the
        # device instead. `on_event` reports it to the dashboard.
        output_transport = RecoveringAudioOutputTransport(
            pa,
            transport_params,
            on_event=_audio_out_event(bus),
        )

    # --- VAD (Silero ONNX, torch-free) -------------------------------------
    # In Pipecat 1.15 barge-in is NOT driven by a standalone VADProcessor.
    # The analyzer is handed to the LLM user aggregator (below), whose
    # internal UserTurnController + VADUserTurnStartStrategy turn "user
    # started speaking" into an InterruptionFrame that stops the bot's TTS.
    # The analyzer must run at the rate of the InputAudioRawFrames it will
    # actually see, which is AFTER the resampler (16 kHz when ASR is on).
    # Silero rejects anything but 8000/16000, so this is not optional.
    #
    # ONE ANALYZER PER CONSUMER. A VADAnalyzer is stateful -- it accumulates
    # bytes in ``_vad_buffer`` and advances ``_vad_stopping_count`` inside
    # ``_run_analyzer``. Handing the SAME instance to both ``VADProcessor``
    # and ``LLMUserAggregatorParams`` makes both controllers feed it every
    # audio frame, so each 32 ms window is counted twice and every gate runs
    # at half its configured value:
    #
    #     stop_secs 0.7 -> 11 quiet windows instead of 22 -> 0.35 s
    #     start_secs 0.25 -> 4 speaking windows instead of 8  -> 0.13 s
    #
    # Measured on a two-part utterance ("Senate elections." / pause /
    # "As in senators.") fed through the real pipeline: shared -> the VAD
    # reported a stop after 0.33 s of silence and the question was split in
    # two at every pause tested; separate -> 0.71 s, as configured.
    #
    # This is also why ``VAD_STOP_SECS`` "felt" shorter than 0.7 s for the
    # whole life of this file, and why ``VAD_CONFIDENCE`` had to be pushed to
    # 0.6 to stop keyboard clicks starting turns: the start debounce was
    # 0.13 s, not 0.25 s, so a click outlasted it.
    def _make_vad_analyzer() -> SileroVADAnalyzer:
        return SileroVADAnalyzer(
            sample_rate=proc_rate,
            params=VADParams(
                confidence=config.VAD_CONFIDENCE,
                start_secs=config.VAD_START_SECS,
                stop_secs=config.VAD_STOP_SECS,
                min_volume=config.VAD_MIN_VOLUME,
            ),
        )

    vad_analyzer = _make_vad_analyzer()          # for VADProcessor (downstream)
    aggregator_vad_analyzer = _make_vad_analyzer()  # for the user aggregator

    # --- LLM (OnIt, OpenAI-compatible, raw-audio input) --------------------
    # The clock goes in even without the bridge. Before this, the whole prompt
    # extension was gated on tools, so an agent with tools off had no date and
    # no time AND no bash to read them with -- it could only say it did not
    # know. The clock is one line and answers "what time is it" by itself.
    system_prompt = (config.SYSTEM_PROMPT + " " + config.OWNER_PROMPT
                     + " " + config.clock_line()
                     + " " + config.CLOCK_GUARD).strip()
    if bridge is not None:
        system_prompt = (system_prompt + " " + config.TOOLS_SYSTEM_PROMPT).strip()
    # §5/§6: the mode's instruction block. Enforcement is the tool filter below;
    # this is how the model knows what to DO with the constraint once the web
    # tools are gone -- cite the locator, refuse when the corpus is silent.
    # Whether the session actually HAS documents, not merely a corpus folder.
    #
    # This was ``os.path.isdir(MCP_DOCUMENTS_PATH)``, and the folder is created
    # for every session -- it holds ``.local_search/`` and nothing else until
    # something is ingested. So a session with zero documents was told "the user
    # gave you documents, answer only from them, cite the locator, refuse when
    # the corpus is silent", which is an instruction to refuse every question
    # and an invitation to describe a corpus that is not there. The manifest is
    # the honest test: it reads the folder and reports what is in it.
    has_corpus = not corpus.manifest(_corpus_dir()).get("empty", True)
    mode_block = modes.prompt_block(mode_state.mode, has_corpus=has_corpus)
    if mode_block:
        system_prompt = (system_prompt + "\n\n" + mode_block).strip()
    elif not has_corpus and modes.normalise(mode_state.mode) != modes.MODE_OPEN:
        # Said out loud rather than silently downgraded: a docs-mode launch on
        # an empty corpus is a launch mistake, and the operator should see it.
        logger.info("  Corpus: empty -- the %s instruction block is withheld "
                    "until a document is ingested", mode_state.mode)
    llm_settings: dict = dict(
        model=config.LLM_MODEL,
        system_instruction=system_prompt,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=config.LLM_MAX_TOKENS,
    )
    if not config.LLM_THINKING:
        # Thinking models return empty `content` by default; their reasoning
        # goes to a separate field. Disable it so the voice agent actually gets
        # text to speak.
        #
        # ME4 §3.3: the knob that used to be here -- chat_template_kwargs --
        # is a vLLM spelling and Ollama IGNORES it. Measured 2026-11-30
        # against this endpoint: 60 chars of reasoning still produced, and on
        # a non-streaming call with a tight cap the whole budget went to
        # reasoning and `content` came back EMPTY, which on a voice turn is
        # silence. That was a live defect, not a risk.
        #
        # `reasoning_effort: "none"` is the field Ollama honours: measured 0
        # reasoning chunks and 1.16 s against 1.36 s. It rides in the request
        # body directly (not extra_body -- that is an SDK passthrough for
        # vLLM-only fields). chat_template_kwargs is kept beside it because it
        # is harmless when ignored and would matter on a vLLM endpoint.
        # See llm.thinking_fields(), which is the single definition.
        # `llm` is the local LLM service further down; the module is `llm` too,
        # so the module is referenced through `_llm` to keep the two apart.
        import llm as _llm
        llm_settings["extra"] = {"extra_body": _llm.thinking_fields(_llm.ROLE_VOICE)}
    llm = ClockedLLMService(
        api_key=api_key,
        base_url=config.LLM_BASE_URL,
        settings=OpenAILLMService.Settings(**llm_settings),
    )

    # --- TTS (Piper, local) -------------------------------------------------
    tts = PiperTTSService(
        settings=PiperTTSService.Settings(voice=config.PIPER_VOICE),
        download_dir=config.PIPER_VOICE_DIR,
    )

    # --- ASR (local, no API key) --------------------------------------------
    # Two backends (see config.ASR_BACKEND):
    #
    #   streaming -- sherpa-onnx zipformer decodes the mic as it arrives, so
    #       the words appear while you are still talking and the final text is
    #       ready the moment you stop. This is the default.
    #   whisper   -- the old segmented faster-whisper path: silence until you
    #       stop, then ~4.9 s of transcription on this Pi.
    #
    # Either way the mic's 48 kHz is resampled to 16 kHz first, and the LLM
    # consumes TEXT rather than raw audio, which is what lets the dashboard
    # show your words.
    stt = None
    if config.ASR_ENABLED:
        if config.ASR_BACKEND == "streaming":
            stt = SherpaStreamingSTTService(
                model_dir=config.ASR_STREAM_MODEL_DIR,
                num_threads=config.ASR_THREADS,
                final_pass=config.ASR_FINAL_PASS,
                final_model=config.ASR_FINAL_MODEL,
                final_compute=config.ASR_COMPUTE,
                language=config.ASR_LANGUAGE,
                pre_roll_secs=config.ASR_PREROLL_SECS,
                # Measured: the streaming final text is ready at speech end, so
                # the only wait is the faster-whisper pass (~0.9 s for a short
                # turn). This is the safety net the turn stop strategy uses if
                # a transcript never arrives.
                ttfs_p99_latency=1.2,
            )
        else:
            stt = WhisperSTTService(
                settings=WhisperSTTService.Settings(
                    model=config.ASR_MODEL,
                    language=config.ASR_LANGUAGE,
                ),
                device=config.ASR_DEVICE,
                compute_type=config.ASR_COMPUTE,
            )

    # --- LLM user aggregator (context + barge-in) ----------------------------
    # This is the stage that drives barge-in in 1.15: it owns the VAD analyzer
    # and the UserTurnController, and when the user starts speaking it
    # broadcasts an InterruptionFrame that stops the bot's TTS. It must ALWAYS
    # be in the pipeline -- even with no tools -- or barge-in silently does not
    # work. (Previously it was only created when a tool bridge existed, which
    # disabled barge-in in the default no-tools, ASR-on configuration.)
    user_params = LLMUserAggregatorParams(
        vad_analyzer=aggregator_vad_analyzer,
        # VAD-only turn start: the turn (and the barge-in) fires the moment the
        # analyzer hears speech, without waiting for a transcript.
        #
        # The stop side is what used to cost 3 of the 5.2 s on every turn. The
        # 1.15 default is Smart Turn (TurnAnalyzerUserTurnStopStrategy), which
        # waits 3 s of silence and then asks the STT for text it does not have.
        # With streaming ASR the text is already in hand when you stop, so a
        # plain speech timeout is both faster and more predictable: the turn
        # ends TURN_STOP_SECS after the VAD stop.
        user_turn_strategies=UserTurnStrategies(
            start=[VADUserTurnStartStrategy()],
            stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=config.TURN_STOP_SECS)],
        ),
        # Echo guard for the agent's own fixed announcements.
        #
        # There is no AEC anywhere in this pipeline (no pywebrtc_audio filter,
        # no Speex), so the mic hears the speaker. The tool bridge speaks a
        # fixed line ("Searching for that.") before every tool call, and that
        # line comes back through the mic as speech: measured in
        # /tmp/wandog_events.jsonl, 5 of the 7 cancelled tool calls were
        # cancelled by the agent's own announcement -- user_partial "Search"
        # -> user_text "Searching for that." 0.6-1.1s after the tool started,
        # which raises a VAD turn start, which broadcasts InterruptionFrame,
        # which cancels the in-flight search. The model then had to say
        # "it looks like that search was cancelled" (idx 2097, 2123).
        #
        # FunctionCallUserMuteStrategy suppresses user frames -- VAD frames
        # included, they are in the mute list in
        # llm_response_universal.py:_should_mute -- for exactly as long as a
        # function call is in progress, which is precisely the window the
        # announcement occupies. Barge-in on the agent's *answers* is
        # untouched: the mute lifts on FunctionCallResultFrame.
        # Bounded, not the stock strategy: an approval request holds a tool
        # call open for up to MCP_APPROVAL_TIMEOUT (120 s) and the stock mute
        # covers that whole window, which makes the agent deaf. See the class.
        user_mute_strategies=[
            BoundedFunctionCallMute(config.APPROVAL_MUTE_MAX_SECS)
        ],
        # Hard ceiling so a turn can never hang open waiting for text.
        user_turn_stop_timeout=config.TURN_STOP_TIMEOUT_SECS,
    )
    #
    # BOTH aggregators must share ONE context. The user half is what pushes
    # LLMContextFrame -- that object IS the prompt the model receives. The
    # assistant half records the bot's replies by writing them into ITS
    # context. Give them two different LLMContext objects and the model's
    # replies are written to a context nobody ever sends: every prompt becomes
    #
    #     [system, user("Q1"), user("Q2"), user("Q3"), ...]
    #
    # with no assistant turns at all. The model then sees a stack of
    # unanswered questions and picks whichever one it likes -- which is
    # exactly the "it answers the previous question" symptom. Tools went to
    # the assistant context too, so the model was also told nothing about
    # them. One shared context fixes both.
    # The prompt lives on the LLM service's `system_instruction`, NOT in the
    # context. Putting it in both sends it TWICE: the adapter prepends the
    # settings copy and keeps the context copy, so every request carried two
    # identical 1400-char system messages (measured -- see test_clock.py).
    # Pipecat warns about exactly this and calls the context copy deprecated.
    # It also made the clock unfixable: the stale copy in the context would
    # have shadowed any refresh of the settings one.
    # A continued session continues its CONVERSATION, not just its files.
    #
    # ``session.replay_messages()`` existed and was called from exactly one
    # place -- a test. So every launch began with an empty context while the
    # event log beside it held the last twenty turns: the model was handed a
    # corpus it had never discussed and a person who had already asked three
    # questions got a stranger. ``read_turns`` stops at the most recent
    # ``cleared`` event, so pressing Clear still means what it says.
    #
    # Not replayed: tool calls and results. They are not cleanly rebuildable as
    # messages, and a replayed tool result is evidence for a turn that has
    # already been answered -- the next question would be verified against it.
    # See the note on ``session._REPLAY_KINDS``.
    replay = []
    if config.SESSION_ID and not getattr(_ARGS, "restart_session", False):
        try:
            import session as _session
            replay = _session.replay_messages(config.SESSION_ID)
        except Exception as exc:  # noqa: BLE001 -- history is an improvement
            logger.debug("could not replay session turns: %s", exc)
    if replay:
        logger.info("  Hist: replaying {} turn(s) from this session", len(replay))

    context_kwargs = {"messages": replay}
    if bridge is not None and bridge.tools:
        # §5 of the plan: docs mode must not merely discourage the web, it must
        # remove it. Dropping the 'net' server in config.py takes `search` and
        # `get_weather` out of existence; these two live on the local server
        # and reach the web anyway, so they are filtered here.
        # `local_search` is untouched -- it is what docs mode is for.
        #
        # The filter runs against the FULL bridge list every time (modes.py
        # keeps that list), because filtering the already-filtered list is a
        # one-way door: once fetch_content is gone it can never come back.
        mode_state.remember(bridge.tools)
        tools = mode_state.tools(bridge.tools)
        gone = modes.withheld(bridge.tools, mode_state.mode)
        if gone:
            logger.info("  Mode {}: withholding {} web tool(s): {}",
                        mode_state.mode, len(gone), ", ".join(gone))
        context_kwargs["tools"] = tools
    context = LLMContext(**context_kwargs)
    user_agg = LLMUserAggregator(context, params=user_params)

    # The assistant aggregator records the bot's replies into the SAME context.
    # It is also the ONLY place the bot's finished reply text is available (it
    # consumes LLMTextFrame), so the dashboard's bot_text event comes from it.
    # It is therefore always built, not just when tools are present.
    assistant_agg = LLMAssistantAggregator(
        context,
        params=LLMAssistantAggregatorParams(),
    )
    # Hook the transcript events before the pipeline runs so no turn is missed.
    # `passages` is the per-turn evidence the verifier checks against (§7); the
    # bridge fills it, the user-turn hook resets it, the bot-turn hook uses it.
    wire_transcript_events(user_agg, assistant_agg, bus,
                           passages=getattr(bridge, "passages", None),
                           mode_state=mode_state, bridge=bridge)

    # --- Pipeline ------------------------------------------------------------
    # mic -> resample -> MIC GATE -> ASR -> user agg (VAD + barge-in) -> LLM ->
    # [assistant agg] -> TTS. The user aggregator sits after ASR so it sees the
    # user's audio (for VAD) and the transcript (for context) and pushes the
    # LLMContextFrame to the LLM. When ASR is off the LLM takes raw audio.
    # VAD MUST run before the STT. SegmentedSTTService only transcribes when it
    # receives VADUserStoppedSpeakingFrame, and its process_frame() swallows
    # both VAD frames without pushing them downstream. With the VAD living
    # only in the user aggregator (downstream of the STT), the STT waited
    # forever for a stop frame that could never arrive -- so Whisper never
    # flushed a segment and the agent appeared completely deaf. VADProcessor
    # broadcasts its frames to every processor, so the STT and the aggregator
    # both receive them.
    # The mic gate sits above the VAD for the same reason it must: the VAD is
    # upstream of the STT, so anything that gates audio at or below the STT has
    # already let the VAD hear it.
    stages = [
        input_transport,
        AudioResampleProcessor(capture_rate, proc_rate),
    ]
    # The mic toggle MUST sit here: after the resampler, BEFORE the VAD.
    #
    # It used to sit after the STT, on the reasoning that STTMuteFrame travels
    # upstream to the STT that consumes it. That is true for the STT and false
    # for the VAD, which is upstream of this point and has no STTMuteFrame
    # branch at all -- so a muted mic still ran the analyzer over every frame.
    # Measured through the real pipeline with 4.5 s of speech: muted produced
    # 1 VAD start frame and 19 activity frames, identical to unmuted, and the
    # dashboard opened a turn and showed the agent listening while no
    # transcript could follow.
    #
    # Ahead of the VAD it can swallow the microphone before either analyzer
    # sees it -- the VADProcessor's, and the user aggregator's further down.
    # It broadcasts its STTMuteFrame, so the STT downstream still receives it.
    stages.append(MicControlWatcher(config.DASHBOARD_MIC_FILE))
    stages.append(VADProcessor(vad_analyzer=vad_analyzer))
    if stt is not None:
        stages.append(stt)
        # Publish the live partial transcripts the streaming ASR emits. Must sit
        # between the STT and the aggregator: the aggregator consumes them.
        stages.append(PartialTranscriptTap(bus))
    # Typed text and the Stop button from the dashboard.
    #
    # MUST sit BEFORE the user aggregator. A typed message is delivered by
    # queue_frame(), which pushes the frame into this stage's own input queue
    # and lets it flow DOWNSTREAM from here -- so anything upstream of this
    # point never sees it, and the aggregator that actually handles
    # LLMMessagesAppendFrame is downstream. Placing this after the aggregator
    # made Send a no-op: the frame was queued, flowed away from the aggregator,
    # and the question was never added to the context.
    #
    # A stop is an InterruptionFrame, which broadcast_interruption() sends in
    # both directions, so it reaches the STT and the transports upstream and
    # the LLM and TTS downstream from here either way.
    stages.append(DashboardControlWatcher(
        config.DASHBOARD_TYPED_FILE,
        config.DASHBOARD_STOP_FILE,
        bus=bus,
        poll_secs=config.DASHBOARD_CONTROL_POLL_SECS,
        clear_path=config.DASHBOARD_CLEAR_FILE,
        upload_path=config.DASHBOARD_UPLOAD_FILE,
        ingest_worker=ingest_worker_instance,
    ))
    stages.append(user_agg)
    # Between the aggregator and the LLM, so the notice lands in a context that
    # already holds the user's question and is gone before the next turn.
    # See IngestNoticeTap for why it cannot sit further upstream or down.
    # What the corpus HOLDS, not just what it can be asked. Placed BEFORE the
    # ingest notice, so the stable facts (what is loaded) sit further from the
    # turn than the transient one ("still reading that file"). Both are removed
    # and re-added per turn by identity, so this is the order the model reads.
    #
    # The order also keeps IngestNoticeTap adjacent to the LLM, which
    # test_upload_fix.py asserts and is the right shape: a notice about a file
    # being read right now is the thing most likely to be misread as an answer,
    # so it belongs nearest the question.
    stages.append(CorpusBriefingTap(_corpus_dir, continued=_continued_session()))
    stages.append(IngestNoticeTap(
        ingest_worker_instance,
        recent_secs=config.INGEST_NOTICE_RECENT_SECS,
    ))
    stages.append(llm)
    # TTS comes straight after the LLM. The assistant aggregator must come AFTER
    # it, not before: LLMAssistantAggregator.process_frame() has no TextFrame
    # branch, so it CONSUMES LLMTextFrame and never pushes it downstream. With
    # the aggregator between the LLM and the TTS the TTS received no text at
    # all and the agent was silent -- while the LLM had in fact answered.
    # This is the canonical Pipecat order: llm -> tts -> output -> assistant_agg.
    stages.append(tts)
    stages.append(output_transport)
    if assistant_agg is not None:
        stages.append(assistant_agg)
    # The logger observes speaking frames, which are pushed downstream all the
    # way to the end of the pipeline, so it stays last. The mic toggle is NOT
    # here: it pushes STTMuteFrame UPSTREAM, so it must sit after the STT.
    stages.append(WanDogLogger(bus))
    pipeline = Pipeline(stages)
    task = PipelineTask(pipeline)

    # The tool bridge speaks its acknowledgements by queuing a TTSSpeakFrame,
    # and a frame enters the pipeline through the task. The bridge is not a
    # stage in the list above (the tools live on the LLM context, not in the
    # chain), so hand it the task explicitly.
    if bridge is not None:
        bridge.task = task

    return pipeline, task, input_transport, output_transport


async def run() -> None:
    api_key = config.resolve_llm_api_key()

    # Event bus: the record of the interaction. The dashboard tails the JSONL
    # log this writes and pings it for live approval decisions.
    import eventbus
    bus = eventbus.BUS

    # Build the OnIt MCP tool bridge (spawns OnIt's stdio servers). None when
    # tools are disabled or OnIt's interpreter is missing.
    #
    # The Guard is the harness side of OnIt's approval safeguard: when a
    # command is not on the allowlist, the OnIt server returns a
    # needs_approval ticket and the Guard asks a person (dashboard first, then
    # the console) whether to redeem it. Fail-closed: no answer within the
    # timeout = deny.
    guard = mcp_bridge.Guard(timeout=config.MCP_APPROVAL_TIMEOUT, bus=bus)
    bridge = mcp_bridge.build_bridge(guard=guard)
    if bridge is not None:
        await bridge.discover()
        # §7: the per-turn evidence collector. The bridge fills it as retrieval
        # tools return; verify.py reads it at the end of the turn.
        import verify
        bridge.passages = verify.PassageSet()

    # §9's --ingest-dir, and it runs BEFORE the pipeline starts listening: there
    # is no voice turn to protect yet, and finishing before the first question
    # beats racing it. §4.3's bulk path -- one command, not 40 attach clicks.
    ingest_result = None
    launch_dir = os.environ.get("WANDOG_INGEST_DIR")
    if launch_dir:
        import ingest_worker
        logger.info("  ING: ingesting {} ...", launch_dir)
        try:
            ingest_result = ingest_worker.ingest_now(
                launch_dir, caption=not _ARGS.no_caption)
            logger.info("  ING: {} document(s), {} block(s), {} image(s) in {}s",
                        ingest_result["documents"], ingest_result["blocks"],
                        ingest_result["images"], ingest_result["elapsed"])
            for bad in ingest_result["refused"][:5]:
                logger.warning("  ING: refused {}: {}",
                               bad.get("file"), "; ".join(bad.get("refusals") or []))
        except Exception as exc:  # noqa: BLE001
            logger.error("  ING: --ingest-dir failed: {}: {}", type(exc).__name__, exc)

    # §4.3/§6: the background ingest worker. One thread, a bounded queue, and
    # progress on the bus -- so an upload never stalls the audio callback.
    import ingest_worker as _iw
    ingest_worker_instance = _iw.IngestWorker(
        corpus_dir=_iw.corpus_dir_for_session(),
        jail_dir=_iw.jail_dir_for_session(),
        bus=bus,
        # Uploads are caption-free unless asked for. The flag and the config
        # default agree; the flag exists so a session can opt in without an
        # environment variable. See config.INGEST_CAPTION_UPLOADS for the 25x.
        caption=(True if getattr(_ARGS, "caption_uploads", False) else None),
    )
    ingest_worker_instance.start()
    # Repair an existing corpus in the background. The upload path only ever
    # captioned files that ARRIVED, so a deck ingested under the broken pass
    # stayed broken across every restart: the captions were in the cache, the
    # .md still had placeholders, and the header still said "vision captioning
    # was not run". Cache hits, so this costs no vision calls on a healthy
    # corpus. Skipped when captioning ran at ingest -- there is nothing to fill.
    if not getattr(_ARGS, "caption_uploads", False):
        ingest_worker_instance.start_caption_repair()

    pipeline, task, input_transport, output_transport = build_pipeline(
        api_key, bridge, bus,
        ingest_worker_instance=ingest_worker_instance)

    await bus.emit("session_start",
                   llm=config.LLM_MODEL, base_url=config.LLM_BASE_URL,
                   asr=describe_asr(),
                   tools=len(bridge.tools) if bridge else 0,
                   mode=config.MODE,
                   ingest=({k: ingest_result[k] for k in
                            ("documents", "blocks", "images", "elapsed")}
                           if ingest_result else None))

    logger.info("WanDog starting")
    logger.info("  LLM : {} @ {}", config.LLM_MODEL, config.LLM_BASE_URL)
    logger.info("  ASR : {}", describe_asr())
    logger.info("  TTS : Piper {} ({})", config.PIPER_VOICE, config.PIPER_VOICE_DIR)
    if config.DASHBOARD_ENABLED:
        logger.info("  Dash: on (log: {}, approval via {} / {})",
                    config.DASHBOARD_LOG,
                    Path(config.DASHBOARD_LOG).with_name(
                        Path(config.DASHBOARD_LOG).name + ".pending.json"),
                    Path(config.DASHBOARD_LOG).with_name(
                        Path(config.DASHBOARD_LOG).name + ".decision.json"))
    if bridge is not None:
        logger.info("  Tools: {} OnIt MCP tools (jail: {})",
                    len(bridge.tools), config.MCP_DATA_PATH)
        # Whether `search` exists at all, said out loud. In docs mode the net
        # server is never spawned, so the tool list has no web search and the
        # model cannot search even if asked to. The tool count above does not
        # reveal that -- 13 tools with no `search` looks exactly like 13 tools
        # with one -- and the absence is what made "the web search is broken"
        # the only visible explanation.
        if not any(getattr(t, "__name__", "") == "search" for t in bridge.tools):
            logger.info("  Web : OFF -- no `search` tool (mode {}). "
                        "Use --mode hybrid to add it.", config.MODE)
        else:
            logger.info("  Web : search available (mode {})", config.MODE)
        logger.info("  Guard: approval gate on (timeout {}s, fail-closed)",
                    config.MCP_APPROVAL_TIMEOUT)
        # Which tool keys resolved, and from where. Names and sources only --
        # never a value. A MISSING key is not fatal: that one tool degrades.
        for line in config.describe_tool_secrets():
            logger.info("    secret: {}", line)
    logger.info(
        "  Audio: in {} Hz, out {} Hz", config.INPUT_SAMPLE_RATE, config.OUTPUT_SAMPLE_RATE
    )
    logger.info("  Ctrl+C to stop")

    runner = WorkerRunner()
    await runner.add_workers(task)

    # runner.run() is what actually STARTS the registered workers. Adding a
    # worker only attaches it to the bus and registry; nothing is started
    # until run() is entered (see WorkerRunner.add_workers docstring). This
    # was missing, so the pipeline never started: no StartFrame, the input
    # transport never opened the mic, VAD never ran, ASR never transcribed,
    # and the dashboard only ever saw session_start.
    #
    # auto_end=False keeps the runner alive until we cancel it, instead of
    # exiting the moment the single pipeline worker finishes.
    try:
        await runner.run(auto_end=False)
    except (KeyboardInterrupt, asyncio.CancelledError):
        logger.info("Shutting down...")
    finally:
        await runner.cancel()
        if bridge is not None:
            await bridge.close()
        await bus.emit("session_end")
        logger.info("Bye!")


def main() -> None:
    try:
        asyncio.run(run())
    except SystemExit:
        raise
    except Exception as e:
        logger.exception("Fatal: {}", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
