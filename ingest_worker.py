"""WanDog -- the ingest worker: a folder or an upload, off the voice thread.

ME4 plan §4.3 (bulk) and §6 (wiring). This is the piece that makes "no single
ingest blocks the voice pipeline" true rather than aspirational: ingestion runs
in a worker thread, the spoken acknowledgement is FIXED TEXT (it must not depend
on the model), and progress arrives as events on the existing bus.

Why a thread and not a task on the pipeline's loop
--------------------------------------------------
``ingest.py`` is pure Python and blocks -- pypdf on a 19-page deck, faster-
whisper on an audio file, a vision call over 24 images. Running that on the
event loop would stall the audio callback, and a stalled audio callback is
audible. One worker thread per ingest, results on the bus.

The queue is a queue, not a list
--------------------------------
Two uploads in a row must not run at once: each would spawn its own vision
calls and its own index walk. One worker, a bounded queue, and a refusal when
the queue is full -- said out loud, because a silently dropped upload is worse
than a slow one.
"""

from __future__ import annotations

import logging
import os
import queue
import shutil
import threading
import time
from pathlib import Path
from typing import Optional

import config
import ingest

logger = logging.getLogger(__name__)

# How many ingests may wait. One running plus this many queued.
MAX_QUEUE = int(os.environ.get("WANDOG_INGEST_QUEUE", "4"))

# The fixed acknowledgement. Deliberately not model-generated: it must be said
# the moment the file lands, and a model round-trip would make the first thing
# the user hears be a two-second silence.
ACK_UPLOAD = "Got it. Reading that now."
ACK_FOLDER = "Got it. Reading that folder now."
ACK_BUSY = "I am still reading the last file. Give me a moment."
ACK_REFUSED = "I could not read that one."
ACK_DONE = "Done reading."


class IngestWorker:
    """One background thread that ingests files into the session's corpus."""

    def __init__(self, corpus_dir: str, jail_dir: str,
                 bus=None, caption: Optional[bool] = None) -> None:
        self.corpus_dir = corpus_dir
        self.jail_dir = jail_dir
        self.bus = bus
        # Captioning is OPT-IN, not opt-out.
        #
        # It was opt-out (``caption: bool = True``, hardcoded True at the call
        # site), and that single default is what made an upload look broken.
        # Measured on the 12-document / 33-image sample zip:
        #
        #     caption=False   11.2 s   128 blocks   55,903 chars
        #     caption=True   277.6 s   156 blocks   75,967 chars
        #
        # 25x, because every image is a separate vision call against the same
        # Ollama endpoint the conversation uses -- so those calls queue behind
        # the user's own turns and the delay compounds. The user was told "Got
        # it. Reading that now.", asked about the file 30 s later, and the agent
        # said it could not find it, because ingest had four minutes to run.
        #
        # Captions are worth having when someone asks for them (a deck of
        # diagrams). They are not worth a quarter-hour of silence by default.
        self.caption = (config.INGEST_CAPTION_UPLOADS if caption is None
                        else bool(caption))
        self._queue: "queue.Queue[tuple]" = queue.Queue(maxsize=MAX_QUEUE)
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.busy = False
        self.results: list = []
        # What the agent needs in order to say something true about a file it
        # cannot answer from yet. Guarded by ``_lock``: the worker thread writes,
        # the event loop reads.
        self.started_at: Optional[float] = None     # when the current run began
        self.current: str = ""                      # its label
        self.stage: str = ""                        # last progress event
        self.finished_at: Optional[float] = None    # when the last run ended
        self.last_label: str = ""                   # what it was
        self.last_error: str = ""                   # "" when it worked

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="ingest-worker",
                                        daemon=True)
        self._thread.start()
        logger.info("ingest worker started (corpus=%s)", self.corpus_dir)

    def start_caption_repair(self) -> None:
        """Repair a corpus that was captioned before the fix, at startup.

        The upload path starts a caption pass when a file arrives, but nothing
        ever looked at a corpus that was ALREADY there. So a session whose deck
        was ingested under the broken pass stayed broken across every restart:
        the cache held the captions, the ``.md`` still held placeholders, and
        the header still said "vision captioning was not run". Measured on the
        live session: 23 of 52 blocks were placeholders with a caption already
        sitting in ``captions.json``.

        This is safe to call on a healthy corpus: everything is a cache hit, so
        it costs one directory walk and a JSON read, no vision calls, and
        :func:`captions.retire_incomplete_note` only rewrites a file whose
        captioning refusal has actually become false.
        """
        try:
            import captions
        except Exception as exc:  # noqa: BLE001
            logger.debug("captioner unavailable: %s", exc)
            return
        try:
            self._caption_thread = captions.start_background(
                self.corpus_dir, bus=self.bus, name="caption-repair")
            logger.info("caption repair started (corpus=%s)", self.corpus_dir)
        except Exception as exc:  # noqa: BLE001
            logger.debug("could not start caption repair: %s", exc)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    # -- submission --------------------------------------------------------
    def submit(self, path: str, *, label: str = "") -> bool:
        """Queue one path. False when the queue is full (refused, not dropped)."""
        try:
            self._queue.put_nowait((str(path), label))
            return True
        except queue.Full:
            logger.warning("ingest queue full; refused %s", path)
            return False

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    # -- what the agent may say about a file it has not got yet -------------
    def status(self) -> dict:
        """A snapshot the LLM side can turn into one honest sentence.

        Everything here exists so the model can answer "still reading it" with
        the real number of seconds instead of "I don't see a file". The previous
        behaviour was to tell the model nothing at all, which left it free to
        answer from an empty corpus and conclude the file was missing.
        """
        with self._lock:
            started = self.started_at
            finished = self.finished_at
            current = self.current
            stage = self.stage
            last_label = self.last_label
            last_error = self.last_error
        now = time.time()
        running = bool(self.busy)
        queued = self.pending
        elapsed = round(now - started, 1) if (running and started) else 0.0
        since = round(now - finished, 1) if finished else None
        return {
            "running": running,
            "queued": queued,
            "current": current,
            "stage": stage,
            "elapsed": elapsed,
            "last_label": last_label,
            "last_error": last_error,
            "since_finished": since,
            "caption": bool(self.caption),
        }

    def notice(self, recent_secs: float = 180.0) -> str:
        """One line for the model, or "" when there is nothing worth saying.

        Deliberately terse and factual. It is appended to the turn's context as
        a system message, so it costs tokens on every turn it appears -- which
        is why it says nothing at all once the dust has settled.
        """
        st = self.status()
        if st["running"] or st["queued"]:
            who = st["current"] or "the file"
            bits = [f"A file ({who}) is still being read into the document "
                    f"index, {st['elapsed']:.0f}s so far"]
            if st["stage"]:
                bits.append(f"current stage {st['stage']}")
            if st["queued"]:
                bits.append(f"{st['queued']} more queued")
            head = "; ".join(bits)
            return (f"{head}. Its contents are NOT searchable yet. Do not say "
                    f"the file is missing or that you cannot see it. Say it is "
                    f"still being read, and offer to answer once it is in.")
        since = st["since_finished"]
        if since is not None and since <= recent_secs:
            who = st["last_label"] or "the file"
            if st["last_error"]:
                return (f"The file ({who}) finished being read but FAILED: "
                        f"{st['last_error']}. Tell the user that, plainly, "
                        f"rather than saying it is missing.")
            return (f"The file ({who}) was indexed {since:.0f}s ago and its "
                    f"contents ARE searchable now with local_search. If the "
                    f"user asks about it, search the corpus -- do not say you "
                    f"cannot see the file.")
        return ""

    # -- the worker --------------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            path, label = item
            self.busy = True
            with self._lock:
                self.started_at = time.time()
                self.current = label or os.path.basename(path)
                self.stage = "starting"
                self.last_error = ""
            try:
                self._ingest_one(path, label)
            except Exception as exc:  # noqa: BLE001
                logger.exception("ingest failed for %s", path)
                with self._lock:
                    self.last_error = f"{type(exc).__name__}: {exc}"
                self._emit("ingest_failed", file=os.path.basename(path),
                           error=f"{type(exc).__name__}: {exc}")
            finally:
                self.busy = False
                with self._lock:
                    self.finished_at = time.time()
                    self.last_label = self.current
                    self.stage = ""
                self._queue.task_done()

    def _ingest_one(self, path: str, label: str) -> None:
        started = time.time()
        self._emit("ingest_start", file=os.path.basename(path), label=label)

        def on_event(event_name: str, **fields) -> None:
            # ``event_name``, not ``kind``. ``ingest.write_text_corpus`` calls
            # this as ``on_event("ingest_document", **doc.summary())``, and
            # summary() carries a "kind" key -- so a parameter called ``kind``
            # made every ingest die on its first document with
            # "got multiple values for argument 'kind'".
            #
            # ``stage`` is kept SHORT on purpose. It is injected into the model's
            # context by IngestNoticeTap, and it is written from a thread, so it
            # must never hold a payload: an earlier version stored whatever the
            # callback received, which for on_document was a whole Document
            # repr (thousands of characters) with the entire slide text in it.
            if isinstance(event_name, str) and len(event_name) <= 40:
                with self._lock:
                    self.stage = event_name
            self._emit(event_name, **fields)

        result = ingest.ingest_dir(
            path, corpus_dir=self.corpus_dir, jail_dir=self.jail_dir,
            caption=self.caption, on_event=on_event,
            # Pictures are always extracted. Captions are opt-in (see
            # __init__); extraction is not, because a corpus with no
            # image blocks looks identical to a parser that cannot see
            # images -- and that was the bug report.
            images=True)
        result["elapsed"] = round(time.time() - started, 2)
        with self._lock:
            self.results.append(result)
        # Record the upload in the session's notes and meta.json.
        #
        # Only ``ingest_now()`` did this, so the --ingest-dir path left a record
        # and the dashboard-upload path left nothing: after two uploads
        # meta.json still read "uploads": [], and the session's handover could
        # not say what it had been given. The worker is the thing that actually
        # ingests an upload, so the worker is where the record belongs.
        self._note_upload(path, label, result)
        self._emit("ingest_done", **{k: result[k] for k in
                                     ("source", "files_seen", "documents",
                                      "indexed_files", "blocks", "chars",
                                      "images", "elapsed")})
        logger.info("ingest done: %s -> %d document(s), %d block(s) in %.1fs",
                    os.path.basename(path), result["documents"],
                    result["blocks"], result["elapsed"])

        # Pictures the user can now find but not read. Fill them in behind the
        # conversation instead of making the upload wait -- see captions.py for
        # why this is a separate pass and not part of the ingest.
        self._start_captioning(result)

    def _start_captioning(self, result: dict) -> None:
        """Kick off the background caption pass, unless there is nothing to do.

        Only when the ingest skipped captions: if ``caption`` was on, the text
        is already there and a second pass would just confirm it. The pass is
        idempotent either way, so a wrong guess costs a few cache lookups.
        """
        if self.caption:
            return
        if not int(result.get("images") or 0):
            return
        try:
            import captions
        except Exception as exc:  # noqa: BLE001
            logger.debug("captioner unavailable: %s", exc)
            return
        # One thread per run, replaced each time. The previous run's thread may
        # still be working through the same pictures; the cache makes the
        # overlap harmless, and stopping it would leave a half-written file.
        try:
            self._caption_thread = captions.start_background(
                self.corpus_dir, bus=self.bus,
                name=f"captioner-{int(time.time())}")
        except Exception as exc:  # noqa: BLE001
            logger.debug("could not start captioner: %s", exc)

    def _note_upload(self, path: str, label: str, result: dict) -> None:
        """Write the upload into the session's notes. Never raises.

        Best effort by design: a session with no SESSION_ID (the tests) or an
        unwritable notes file must not fail an ingest that already succeeded.
        """
        sid = getattr(config, "SESSION_ID", "") or ""
        if not sid:
            return
        name = label or os.path.basename(path)
        try:
            size = os.path.getsize(path)
        except OSError:
            size = int(result.get("chars") or 0)
        try:
            import session as session_mod
            session_mod.note_upload(sid, name, size)
        except Exception as exc:  # noqa: BLE001
            logger.debug("could not note upload %s: %s", name, exc)

    def _emit(self, event_kind: str, **fields) -> None:
        # ``event_kind``, not ``kind``, for the same reason as on_event above:
        # a document summary carries a "kind" key, and this is where it lands.
        if self.bus is None:
            return
        try:
            import asyncio
            coro = self.bus.emit(event_kind, **fields)
            # The bus is async; this thread is not. Schedule onto the loop the
            # bus was created on when there is one, else drop (the dashboard
            # still shows the final state from `results`).
            loop = getattr(self.bus, "loop", None)
            if loop is not None and loop.is_running():
                asyncio.run_coroutine_threadsafe(coro, loop)
            else:
                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    asyncio.run(coro)
                else:
                    asyncio.ensure_future(coro)
        except Exception as exc:  # noqa: BLE001
            logger.debug("ingest event %s not emitted: %s", kind, exc)


# ---------------------------------------------------------------------------
# Where an ingest lands
# ---------------------------------------------------------------------------
def corpus_dir_for_session() -> str:
    """The directory `local_search` walks for this session's documents.

    §4.0: one index, not two. OnIt's server indexes DOCUMENTS_PATH (shared) and
    the per-session corpus under data_path. WanDog writes the parsed text into
    the session's ``uploads/`` and points DOCUMENTS_PATH at it (config.py), so
    the retriever finds it with no second code path.
    """
    if config.MCP_DOCUMENTS_PATH:
        return config.MCP_DOCUMENTS_PATH
    if config.SESSION_WORK_DIR is not None:
        return str(config.SESSION_WORK_DIR / "uploads")
    return config.MCP_DATA_PATH


def jail_dir_for_session() -> str:
    if config.SESSION_WORK_DIR is not None:
        return str(config.SESSION_WORK_DIR / "uploads")
    return config.MCP_DATA_PATH


# ---------------------------------------------------------------------------
# The one-shot path: --ingest-dir on launch (§9)
# ---------------------------------------------------------------------------
def ingest_now(path: str, *, caption: bool = True,
               on_event=None) -> dict:
    """Ingest synchronously. Used by ``--ingest-dir`` and by the tests.

    Synchronous on purpose for the launch flag: the agent has not started
    listening yet, so there is no voice turn to protect, and finishing before
    the first question is better than racing it.
    """
    corpus = corpus_dir_for_session()
    jail = jail_dir_for_session()
    os.makedirs(corpus, exist_ok=True)
    os.makedirs(jail, exist_ok=True)
    result = ingest.ingest_dir(path, corpus_dir=corpus, jail_dir=jail,
                               caption=caption, on_event=on_event,
                               images=True)
    # Record what was ingested in the session notes, so the handover file says
    # what the session was given (§2's reason for notes existing).
    if config.SESSION_ID:
        try:
            import session as session_mod
            for name in {os.path.basename(w) for w in result.get("written", [])}:
                session_mod.note_upload(config.SESSION_ID, name, 0)
        except Exception:
            pass
    return result


def copy_upload(src: str, dest_dir: str, name: Optional[str] = None) -> str:
    """Copy one uploaded file into the session's uploads/ and return the path.

    The upload is a file the person handed us, so it is copied rather than
    moved: the browser's temp copy may be reaped, and the session should keep
    its own.

    The name is reduced to ONE path segment here as well as in the browser --
    a name arrives attacker-controlled, and "it was sanitised upstream" is the
    assumption that produces a traversal bug.
    """
    os.makedirs(dest_dir, exist_ok=True)
    base = Path(str(name or os.path.basename(src)).replace("\\", "/")).name
    base = base.lstrip(".") or "upload"
    stem, dot, ext = base.rpartition(".")
    if len(base) > 120:
        base = (stem[:110] + dot + ext) if dot else base[:120]
    target = os.path.join(dest_dir, base)
    n = 1
    while os.path.exists(target):
        stem, dot, ext = base.rpartition(".")
        target = os.path.join(dest_dir, f"{stem} ({n}){dot}{ext}")
        n += 1
    shutil.copyfile(src, target)
    return target
