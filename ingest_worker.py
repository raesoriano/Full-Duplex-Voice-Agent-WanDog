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
                 bus=None, caption: bool = True) -> None:
        self.corpus_dir = corpus_dir
        self.jail_dir = jail_dir
        self.bus = bus
        self.caption = caption
        self._queue: "queue.Queue[tuple]" = queue.Queue(maxsize=MAX_QUEUE)
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.busy = False
        self.results: list = []

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="ingest-worker",
                                        daemon=True)
        self._thread.start()
        logger.info("ingest worker started (corpus=%s)", self.corpus_dir)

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
            try:
                self._ingest_one(path, label)
            except Exception as exc:  # noqa: BLE001
                logger.exception("ingest failed for %s", path)
                self._emit("ingest_failed", file=os.path.basename(path),
                           error=f"{type(exc).__name__}: {exc}")
            finally:
                self.busy = False
                self._queue.task_done()

    def _ingest_one(self, path: str, label: str) -> None:
        started = time.time()
        self._emit("ingest_start", file=os.path.basename(path), label=label)

        def on_event(kind: str, **fields) -> None:
            self._emit(kind, **fields)

        result = ingest.ingest_dir(
            path, corpus_dir=self.corpus_dir, jail_dir=self.jail_dir,
            caption=self.caption, on_event=on_event)
        result["elapsed"] = round(time.time() - started, 2)
        with self._lock:
            self.results.append(result)
        self._emit("ingest_done", **{k: result[k] for k in
                                     ("source", "files_seen", "documents",
                                      "indexed_files", "blocks", "chars",
                                      "images", "elapsed")})
        logger.info("ingest done: %s -> %d document(s), %d block(s) in %.1fs",
                    os.path.basename(path), result["documents"],
                    result["blocks"], result["elapsed"])

    def _emit(self, kind: str, **fields) -> None:
        if self.bus is None:
            return
        try:
            import asyncio
            coro = self.bus.emit(kind, **fields)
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
                               caption=caption, on_event=on_event)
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
