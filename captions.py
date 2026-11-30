"""Captioning a corpus without making the upload wait for it.

Why this module exists
----------------------
Three things were true at once, and together they made the agent answer "I
cannot see any images in that file" about a file whose images it had extracted
perfectly:

1. Uploads skipped the vision pass by default, because a vision call per image
   against the same endpoint the conversation uses turned a 9-second ingest
   into a 278-second one (config.INGEST_CAPTION_UPLOADS).
2. ``tesseract`` is not installed on this machine, so OCR produced nothing.
   Every picture therefore produced no text at all.
3. So every picture became a placeholder saying "ask for captioning if its
   contents matter" -- and no tool existed to ask. The bytes were not even on
   disk, because they were only written inside the captioning branch.

The parser was right the whole time. What was missing was a way for a caption
to arrive LATER: after the file is searchable, in the background, once, cached.

The design, and why
-------------------
- **Persist first.** ``ingest.see()`` writes every extracted picture to
  ``<jail>/images/`` whether or not it is captioning now. Without that there is
  nothing to caption later; this is the load-bearing change.

- **Cache by content.** ``captions.json`` maps a picture's sha256 to its
  caption. Re-ingesting the same zip, or the same deck with one slide changed,
  costs nothing for the pictures that did not change. A path-keyed cache would
  miss whenever the file was re-uploaded under a new name, which is exactly
  what a browser does (``me4_sample_data (3).zip``).

- **Caption in the background, then rewrite.** The upload stays fast: the
  corpus is searchable in ~10 s with placeholders. A worker then captions the
  pictures a few at a time, rewrites the ``.md`` with real descriptions, and
  the retriever picks it up on its next index. The user sees text first and
  images fill in, instead of nothing for five minutes.

- **Never silently drop one.** Every picture either gets a caption, OCR text,
  or a placeholder that names its path. A count of captions is emitted so a
  zero is visible rather than inferred.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger("wandog.captions")

CAPTIONS_FILE = "captions.json"

# How many vision calls to run before pausing. A caption is ~1.5 s; doing all
# 46 in one burst would hold the endpoint for over a minute while the user is
# talking to it. Small batches keep the conversation responsive.
BATCH = int(os.environ.get("WANDOG_CAPTION_BATCH", "4"))
BATCH_PAUSE = float(os.environ.get("WANDOG_CAPTION_PAUSE", "2.0"))

# The placeholder is the thing we are replacing, so recognise it exactly.
# Two patterns, not one: the first only has to answer "is this block still a
# placeholder", and the second digs out the path. A single pattern with an
# optional middle group let `.*` absorb the path, so `path` came back None on
# every block and the whole pass silently found nothing to do.
_PLACEHOLDER_RE = re.compile(r"^\[picture at [^:]+: [^\]]*\]$", re.S)
_PLACEHOLDER_PATH_RE = re.compile(r"Saved at (?P<path>[^\]]+?)\.\s")


# ---------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------
class CaptionCache:
    """sha256 -> caption. One small JSON file beside the index.

    Not a database on purpose: this is a cache, it is bounded by the number of
    distinct pictures a person has ever uploaded, and a corrupt file must be
    ignorable rather than fatal.
    """

    def __init__(self, corpus_dir: str) -> None:
        self.path = os.path.join(corpus_dir, CAPTIONS_FILE)
        self._lock = threading.Lock()
        self._data: dict = {}
        self.load()

    def load(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if isinstance(raw, dict):
                self._data = raw
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            # A cache that cannot be read is empty, not broken. Say so once.
            logger.warning("caption cache unreadable, starting empty: %s", exc)
            self._data = {}

    def get(self, sha: str) -> Optional[str]:
        if not sha:
            return None
        with self._lock:
            entry = self._data.get(sha)
        if isinstance(entry, dict):
            text = entry.get("caption")
        else:
            text = entry
        return text or None

    def put(self, sha: str, caption: str, *, path: str = "",
            model: str = "") -> None:
        if not sha or not caption:
            return
        with self._lock:
            self._data[sha] = {
                "caption": caption,
                "path": path,
                "model": model,
                "at": round(time.time(), 1),
            }
        self._flush()

    def _flush(self) -> None:
        """Write atomically. A half-written cache is worse than none."""
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            with self._lock:
                payload = json.dumps(self._data, ensure_ascii=False, indent=0)
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp, self.path)
        except OSError as exc:
            logger.debug("could not write caption cache: %s", exc)

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


# ---------------------------------------------------------------------------
# Finding what still needs a caption
# ---------------------------------------------------------------------------
def sha256_file(path: str) -> str:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return ""


_RASTER_MAGIC = (
    b"\x89PNG", b"\xff\xd8", b"GIF8", b"BM",
)


def is_raster(path: str) -> bool:
    """True when the bytes are an image the vision endpoint will accept.

    Checked by signature, not by extension: the extension is exactly what was
    wrong before (an EMF saved as .png), and a caller that trusts it spends a
    vision call to learn otherwise.
    """
    try:
        with open(path, "rb") as fh:
            head = fh.read(12)
    except OSError:
        return False
    if any(head.startswith(sig) for sig in _RASTER_MAGIC):
        return True
    # TIFF and WebP are legitimate rasters with less obvious signatures.
    if head.startswith(b"II*\x00") or head.startswith(b"MM\x00*"):
        return True
    if len(head) >= 12 and head[8:12] == b"WEBP":
        return True
    return False


def pending(corpus_dir: str, cache: Optional[CaptionCache] = None) -> list:
    """Every (md_path, locator, image_path) in the corpus with no caption yet.

    Walks the ``.md`` files because they are the corpus -- the same thing the
    retriever indexes. A picture is pending when its block is still a
    placeholder that names a path, and that path exists, and the cache has no
    entry for it. That last check is what makes a re-run cheap.
    """
    cache = cache or CaptionCache(corpus_dir)
    out = []
    for md in sorted(Path(corpus_dir).glob("*.md")):
        try:
            text = md.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        # Locator headings are "## <loc>", the block under it is the body.
        for block in re.split(r"^## ", text, flags=re.M)[1:]:
            head, _, body = block.partition("\n")
            loc = head.strip()
            body = body.strip()
            if not _PLACEHOLDER_RE.match(body):
                continue
            m = _PLACEHOLDER_PATH_RE.search(body)
            img_path = (m.group("path") or "").strip() if m else ""
            if not img_path or not os.path.exists(img_path):
                continue
            # A metafile is saved without an extension and cannot be captioned.
            # Retrying it every pass would burn a vision call each time to
            # collect the same HTTP 400.
            if not is_raster(img_path):
                continue
            sha = sha256_file(img_path)
            if not sha or cache.get(sha):
                continue
            out.append((str(md), loc, img_path, sha))
    return out


# ---------------------------------------------------------------------------
# Rewriting the corpus file
# ---------------------------------------------------------------------------
def apply_caption(md_path: str, locator: str, caption: str) -> bool:
    """Replace one placeholder block with the caption. Returns True if changed.

    Written in place rather than regenerating the document: the ``.md`` is the
    only copy of the parsed text, and re-parsing the original to add one
    caption would risk changing text the user has already been given answers
    from. A surgical replace cannot.
    """
    try:
        text = Path(md_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    parts = re.split(r"^## ", text, flags=re.M)
    changed = False
    for i in range(1, len(parts)):
        head, sep, body = parts[i].partition("\n")
        if head.strip() != locator:
            continue
        if not _PLACEHOLDER_RE.match(body.strip()):
            continue
        # Keep the blank-line structure: heading, blank, text, blank.
        parts[i] = f"{head}{sep}\n{caption}\n\n"
        changed = True
        break
    if not changed:
        return False
    try:
        tmp = md_path + ".tmp"
        Path(tmp).write_text("## ".join(parts), encoding="utf-8")
        os.replace(tmp, md_path)
    except OSError as exc:
        logger.debug("could not rewrite %s: %s", md_path, exc)
        return False
    return True


# ---------------------------------------------------------------------------
# The runner
# ---------------------------------------------------------------------------
def caption_pending(corpus_dir: str, *, bus=None, limit: Optional[int] = None,
                    pause: Optional[float] = None,
                    should_stop=None) -> dict:
    """Caption what the corpus still cannot describe. Safe to call repeatedly.

    Returns a small dict rather than raising, because this runs on a background
    thread where an exception would be invisible: ``{cached, captioned,
    failed, remaining, elapsed}``.
    """
    import llm

    cache = CaptionCache(corpus_dir)
    todo = pending(corpus_dir, cache)
    started = time.time()
    result = {"cached": len(cache), "captioned": 0, "failed": 0,
              "remaining": len(todo), "elapsed": 0.0, "total": len(todo)}
    if not todo:
        result["elapsed"] = round(time.time() - started, 2)
        return result
    if not llm.vision_available():
        # Do not pretend. The caller (and the log) must be able to tell "no
        # pictures" from "no vision".
        result["reason"] = "vision unavailable"
        result["elapsed"] = round(time.time() - started, 2)
        return result

    pause = BATCH_PAUSE if pause is None else pause
    done = 0
    for md_path, loc, img_path, sha in todo:
        if should_stop is not None and should_stop():
            break
        if limit is not None and done >= limit:
            break
        try:
            text = llm.describe_image(img_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("caption failed for %s (%s): %s", loc,
                           os.path.basename(img_path), exc)
            result["failed"] += 1
            done += 1
            continue
        text = (text or "").strip()
        if not text:
            result["failed"] += 1
            done += 1
            continue
        if apply_caption(md_path, loc, text):
            cache.put(sha, text, path=img_path,
                      model=getattr(llm, "VISION_MODEL", "") or "")
            result["captioned"] += 1
        done += 1
        if done % BATCH == 0 and pause:
            time.sleep(pause)

    result["remaining"] = max(0, len(todo) - done)
    result["elapsed"] = round(time.time() - started, 2)
    _emit(bus, "caption_done", **{k: result[k] for k in
                                  ("captioned", "failed", "remaining",
                                   "elapsed")})
    return result


def _emit(bus, kind: str, **fields) -> None:
    if bus is None:
        return
    try:
        import asyncio
        res = bus.emit(kind, **fields)
        if asyncio.iscoroutine(res):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                asyncio.run(res)
            else:
                loop.create_task(res)
    except Exception as exc:  # noqa: BLE001
        logger.debug("could not emit %s: %s", kind, exc)


def start_background(corpus_dir: str, *, bus=None, name: str = "captioner"):
    """Run :func:`caption_pending` on a daemon thread. Returns the thread."""
    def _run():
        try:
            res = caption_pending(corpus_dir, bus=bus)
            logger.info("captioning finished: %s", res)
        except Exception as exc:  # noqa: BLE001
            logger.warning("background captioning failed: %s", exc)

    t = threading.Thread(target=_run, name=name, daemon=True)
    t.start()
    return t
