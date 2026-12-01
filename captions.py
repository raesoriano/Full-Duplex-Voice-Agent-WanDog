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
# The locator a placeholder states about itself: "[picture at slide 5/img 5: ...]".
# This is the canonical locator; the section heading may be widened.
_PLACEHOLDER_LOC_RE = re.compile(r"^\[picture at (?P<loc>[^:\]]+):")
_PLACEHOLDER_PATH_RE = re.compile(r"Saved at (?P<path>[^\]]+?)\.\s")

# Every rewrite below is read-modify-write on a whole file. Two caption passes
# can now run at once -- the startup repair and an upload's pass -- and an
# interleaved pair would lose one side's work silently. One lock, held for the
# duration of a rewrite, makes the pair sequential. Cheap: rewrites are
# milliseconds and the vision calls (the slow part) happen outside it.
_REWRITE_LOCK = threading.Lock()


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
    """Every (md_path, locator, image_path, sha) still waiting to be WRITTEN.

    Walks the ``.md`` files because they are the corpus -- the same thing the
    retriever indexes. A block is pending when it is still a placeholder that
    names a path, and that path exists, and the bytes are a raster image.

    The cache is deliberately NOT a filter here, and that is the fix for the
    bug that made this whole pass report success while doing nothing.
    ------------------------------------------------------------------------
    This used to ``continue`` when ``cache.get(sha)`` was set, on the reasoning
    that a cached picture costs nothing. But the cache is keyed by *content*
    while the corpus is keyed by *file*, and the two can disagree: the caption
    gets written into one copy of a document, the sha lands in captions.json,
    and every OTHER corpus file holding the same picture -- including a newer,
    better parse of the same deck -- is then skipped forever. Measured on a
    real session: of 24 placeholder blocks in the newest 52-image parse, 23 had
    a caption sitting in the cache and none of the 23 had ever been written
    into that file. ``pending()`` returned 0, the pass emitted
    ``captioned: 28, failed: 0, remaining: 0``, and the deck stayed
    uncaptioned. Reporting success while leaving the corpus untouched is worse
    than failing, because nothing retries.

    So a cached sha now means "write it, do not pay for it again": the vision
    call is skipped in :func:`caption_pending`, not the write. That also makes
    the pass self-healing -- any corpus file that missed a caption is repaired
    on the next run at no vision cost.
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
            # A picture block's heading is widened ("slide 5 (picture 1 of 1)")
            # and its body opens with the slide's own text. The locator the
            # cache and apply_caption use is still the original one, so peel
            # both back before matching.
            body = _strip_lead(body)
            if not _PLACEHOLDER_RE.match(body):
                continue
            # The heading is widened ("slide 5 (picture 1 of 1)"); the locator
            # apply_caption and the cache use is the original one, and the
            # placeholder body still states it. Prefer that.
            stated = _PLACEHOLDER_LOC_RE.match(body)
            if stated:
                loc = stated.group("loc").strip()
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
            if not sha:
                continue
            # NOT ``if cache.get(sha): continue`` -- see the docstring. A cached
            # caption still has to be written into THIS file; caption_pending
            # skips the vision call, not the write.
            out.append((str(md), loc, img_path, sha))
    return out


# ---------------------------------------------------------------------------
# Rewriting the corpus file
# ---------------------------------------------------------------------------
# A locator that names a picture: "slide 5/img 5", "page 12/fig 3".
_PICTURE_LOC_RE = re.compile(r"/\s*(?:img|fig|image)\s*\d+\s*$", re.I)

_PICTURE_HEAD_RE = re.compile(r"^(?P<slide>[^/]+) \(picture")


def _heading_is(head: str, locator: str) -> bool:
    """Does this ``##`` heading name this locator?

    Exact match, or -- for a picture -- the heading is the widened form of the
    locator's slide: ``slide 5/img 5`` matches ``slide 5 (picture 1 of 1)``.

    The picture number is not compared, because the heading deliberately drops
    it (see ingest._picture_heading). That is safe: the caller passes the
    locator of a block it has already located, and the body still states the
    canonical locator verbatim.
    """
    head = (head or "").strip()
    locator = (locator or "").strip()
    if not head or not locator:
        return False
    if head == locator:
        return True
    # Only a PICTURE locator may match a widened heading. "slide 1" names the
    # slide's text block and must keep matching exactly, or a caption would be
    # written over the slide's own text.
    if not _PICTURE_LOC_RE.search(locator):
        return False
    m = _PICTURE_HEAD_RE.match(head)
    if not m:
        return False
    slide_of_locator = _PICTURE_LOC_RE.split(locator, maxsplit=1)[0].strip()
    return bool(slide_of_locator) and m.group("slide").strip() == slide_of_locator


def _strip_lead(body: str) -> str:
    """Drop the "On this slide: ..." line a picture block now opens with.

    Only that exact prefix is removed, and only from the first line, so a
    caption that happens to mention a slide is untouched.
    """
    body = body.strip()
    if body.startswith("On this slide: "):
        _, _, rest = body.partition("\n")
        return rest.strip()
    return body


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
        if not _heading_is(head, locator):
            continue
        if not _PLACEHOLDER_RE.match(_strip_lead(body)):
            continue
        # Keep the slide's own text at the top of the block, if it has one --
        # that line is what makes one retrieved chunk answer "what is on slide
        # 5" without needing the slide's separate block as well. Replacing the
        # whole body would caption the picture and lose its slide.
        lead = ""
        raw = body.strip()
        if raw.startswith("On this slide: "):
            lead, _, _rest = raw.partition("\n")
            lead = lead.strip() + "\n\n"
        # Keep the blank-line structure: heading, blank, text, blank.
        parts[i] = f"{head}{sep}\n{lead}{caption}\n\n"
        changed = True
        break
    if not changed:
        return False
    with _REWRITE_LOCK:
        try:
            tmp = md_path + ".tmp"
            Path(tmp).write_text("## ".join(parts), encoding="utf-8")
            os.replace(tmp, md_path)
        except OSError as exc:
            logger.debug("could not rewrite %s: %s", md_path, exc)
            return False
    return True


# ---------------------------------------------------------------------------
# Repairing the header that said "not captioned"
# ---------------------------------------------------------------------------
# ingest.write_text_corpus writes "Incomplete: this file was only partly read."
# plus the reason it was not captioned -- and NOTHING ever rewrote it. The
# background pass then filled the body with real captions while the header
# still announced the opposite, and the header is the first thing the model
# reads. Measured on a real deck: 29 of 52 blocks captioned, header still
# saying "vision captioning was not run for this file", agent still answering
# "the images were not captioned". The body was right; the summary lied.
#
# The claim is retired only when it is actually false: every picture block in
# the file has real text. A refusal about anything else (a skipped archive
# member, a sheet cap) is left alone, because that one is still true.

_NO_CAPTION_RE = re.compile(
    r"^\s*-\s*vision captioning was not run.*$", re.I | re.M)


def _has_uncaptioned_block(text: str) -> bool:
    """True when this corpus still holds a picture that COULD be captioned.

    "Could" is the whole point, and the first version got it wrong. It counted
    every placeholder, so a single vector metafile -- which the vision endpoint
    will never accept, and whose placeholder already says so in its own words
    -- kept the file marked "vision captioning was not run" forever. Measured
    on the real deck: 52 blocks, 51 captioned, 1 metafile, header never
    repaired.

    So this mirrors :func:`pending` exactly: a block blocks retirement only if
    it names a path that exists AND those bytes are a raster image. If nothing
    captionable remains, the header claim is false and must go.
    """
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        _, _, body = block.partition("\n")
        body = _strip_lead(body)
        if not _PLACEHOLDER_RE.match(body):
            continue
        m = _PLACEHOLDER_PATH_RE.search(body)
        img_path = (m.group("path") or "").strip() if m else ""
        if not img_path or not os.path.exists(img_path):
            continue
        if not is_raster(img_path):
            continue
        return True
    return False


def retire_incomplete_note(md_path: str) -> bool:
    """Drop the "not captioned" claim once every picture has a caption.

    Returns True if the file changed. Only the captioning refusal is removed:
    the "Incomplete:" heading stays while any OTHER refusal is still listed,
    because those were never addressed by captioning.
    """
    with _REWRITE_LOCK:
        return _retire_locked(md_path)


def _retire_locked(md_path: str) -> bool:
    try:
        text = Path(md_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    if "vision captioning was not run" not in text.lower():
        return False
    if _has_uncaptioned_block(text):
        return False

    lines = text.split("\n")
    kept = [ln for ln in lines if not _NO_CAPTION_RE.match(ln)]
    # If that refusal was the only bullet under "Incomplete:", the heading is
    # now false too -- and an empty "Incomplete:" section reads as a truncation
    # that never happened.
    out = []
    i = 0
    while i < len(kept):
        line = kept[i]
        if line.startswith("Incomplete:"):
            j = i + 1
            bullets = []
            while j < len(kept) and kept[j].lstrip().startswith("- "):
                bullets.append(kept[j])
                j += 1
            if not bullets:
                # Drop the heading and the blank line that follows it.
                if j < len(kept) and not kept[j].strip():
                    j += 1
                i = j
                continue
            out.append(line)
            out.extend(bullets)
            i = j
            continue
        out.append(line)
        i += 1

    new = "\n".join(out)
    if new == text:
        return False
    try:
        tmp = md_path + ".tmp"
        Path(tmp).write_text(new, encoding="utf-8")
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
    reused = 0
    for md_path, loc, img_path, sha in todo:
        if should_stop is not None and should_stop():
            break
        if limit is not None and done >= limit:
            break
        # A caption already in the cache costs nothing to reuse -- but it still
        # has to be written into THIS corpus file. Skipping the write here was
        # the bug: the cache said "described", the .md still said "[picture ...
        # not described]", and pending() then refused to look at it again.
        text = cache.get(sha)
        if text:
            reused += 1
        else:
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
            cache.put(sha, text, path=img_path,
                      model=getattr(llm, "VISION_MODEL", "") or "")
        if apply_caption(md_path, loc, text):
            result["captioned"] += 1
        done += 1
        if done % BATCH == 0 and pause and not reused:
            time.sleep(pause)

    result["reused"] = reused

    result["remaining"] = max(0, len(todo) - done)
    result["elapsed"] = round(time.time() - started, 2)
    # Retire the "not captioned" header on every file that is now fully
    # captioned. Done after the writes, in one pass over the corpus, so a
    # file only loses the claim once it is actually false.
    repaired = 0
    try:
        for md in sorted(Path(corpus_dir).glob("*.md")):
            if retire_incomplete_note(str(md)):
                repaired += 1
    except Exception as exc:  # noqa: BLE001
        logger.debug("could not retire incomplete notes: %s", exc)
    result["headers_repaired"] = repaired
    _emit(bus, "caption_done", **{k: result[k] for k in
                                  ("captioned", "failed", "remaining",
                                   "reused", "headers_repaired",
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
