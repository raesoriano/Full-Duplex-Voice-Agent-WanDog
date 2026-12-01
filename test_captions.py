"""Tests for the caption pipeline: persist, cache, background, on-demand.

The bug this covers, stated once so the assertions make sense:

    The parsers found every picture. The corpus said so, in a placeholder:
    "[picture at slide 4/img 2: embedded, 22 KB. No text was read from it and
    it was not described -- ask for captioning if its contents matter.]"

    The model read that, told the user it could not see the image, and was
    right: nothing could caption it. The bytes were never written to disk
    (captioning was off by default, and the write happened inside the caption
    branch), no tool existed to ask, and the placeholder's instruction pointed
    nowhere.

So the tests are about the *promise being keepable*, not about the parser.
Each one fails if the pipeline regresses to a state where the placeholder is
unanswerable again.

Run: .venv/bin/python -m pytest test_captions.py -v
"""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

import captions
import ingest


# A 1x1 PNG. Real bytes with a real signature, so the raster check passes.
PNG_1PX = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
    "890000000a49444154789c63000100000500010d0a2db40000000049454e44ae"
    "426082")

# An EMF header, the shape PowerPoint stores for a chart. Not a raster image.
EMF_HEAD = bytes.fromhex("0100090000033c4d00000000000000")


def _doc_with_images(n=3, ext="png", blob=PNG_1PX):
    """A Document with n pictures, built by hand so no file format is involved.

    Each picture gets distinct bytes. Identical bytes are one picture by
    content hash -- correct behaviour, but it would make a test that counts
    "n pictures" measure the deduplicator instead.
    """
    doc = ingest.Document(source_path="/tmp/deck.pptx")
    doc.kind = "pptx"
    doc.blocks.append(("slide 1", "Some slide text."))
    for i in range(1, n + 1):
        data = blob + bytes([i]) * 8 if i > 1 else blob
        doc.images.append({
            "locator": f"slide {i}/img {i}",
            "bytes": data,
            "ext": ext,
            "sha256": hashlib.sha256(data).hexdigest(),
            "also_at": [],
        })
    return doc


# ---------------------------------------------------------------------------
# 1. Persistence -- the bytes have to survive the ingest
# ---------------------------------------------------------------------------
def test_images_are_written_even_when_captioning_is_off():
    """The whole fix rests on this. caption=False must still save the bytes.

    Before: the write lived inside `if have_vision`, so a fast ingest wrote
    nothing and the pictures were unrecoverable.
    """
    jail = tempfile.mkdtemp()
    doc = _doc_with_images(3)
    ingest.see(doc, jail, caption=False)

    written = list(Path(jail, "images").glob("*"))
    assert len(written) == 3, f"expected 3 pictures on disk, got {len(written)}"
    assert all(p.stat().st_size > 0 for p in written)
    assert doc.meta.get("images_persisted") == 3


def test_each_picture_gets_its_own_path():
    """Two pictures in one document must not overwrite each other."""
    jail = tempfile.mkdtemp()
    ingest.see(_doc_with_images(4), jail, caption=False)
    names = {p.name for p in Path(jail, "images").glob("*")}
    assert len(names) == 4


def test_picture_path_is_named_after_its_locator():
    """A person reading the corpus must be able to tell which slide a file is."""
    jail = tempfile.mkdtemp()
    ingest.see(_doc_with_images(2), jail, caption=False)
    names = " ".join(p.name for p in Path(jail, "images").glob("*"))
    assert "slide_1_img_1" in names
    assert "slide_2_img_2" in names


def test_locator_with_slashes_still_makes_a_valid_filename():
    jail = tempfile.mkdtemp()
    doc = _doc_with_images(1)
    doc.images[0]["locator"] = "page 12/fig 3"
    ingest.see(doc, jail, caption=False)
    written = list(Path(jail, "images").glob("*"))
    assert len(written) == 1
    assert "/" not in written[0].name


# ---------------------------------------------------------------------------
# 2. The placeholder must name a real, reachable path
# ---------------------------------------------------------------------------
def test_placeholder_names_the_saved_path():
    """The model is told where the picture is, and that path exists."""
    jail = tempfile.mkdtemp()
    doc = _doc_with_images(1)
    ingest.see(doc, jail, caption=False)
    # The placeholder is no longer at position 0 -- the block opens with the
    # slide's own text. Find the block that CONTAINS a placeholder.
    text = " ".join(t for _loc, t in doc.blocks if "[picture at" in t)
    assert text, "no block carried a placeholder"
    assert "Saved at" in text
    # The path ends at ". Call caption_image" (or ".]" when not saved).
    saved = text.split("Saved at ", 1)[1]
    for stop in (". Call caption_image", ".]"):
        if stop in saved:
            saved = saved.split(stop, 1)[0]
            break
    assert os.path.exists(saved), f"placeholder names a path that does not exist: {saved}"


def test_placeholder_tells_the_model_how_to_ask():
    """It must name the tool, or the instruction is a dead end."""
    jail = tempfile.mkdtemp()
    doc = _doc_with_images(1)
    ingest.see(doc, jail, caption=False)
    text = " ".join(t for _loc, t in doc.blocks if "[picture at" in t)
    assert text, "no block carried a placeholder"
    assert "caption_image" in text


def test_metafile_placeholder_does_not_promise_a_caption():
    """An EMF cannot be captioned. Saying otherwise sends the model to fail.

    Measured on the ME4 deck: slide 5/img 5 is a 679 KB EMF. It was saved as
    ".png", the vision endpoint rejected it with HTTP 400 "expected image mime
    type, got application/octet-stream", and the placeholder still said "call
    caption_image".
    """
    jail = tempfile.mkdtemp()
    doc = _doc_with_images(1, ext="", blob=EMF_HEAD * 100)
    ingest.see(doc, jail, caption=False)
    text = " ".join(t for _loc, t in doc.blocks if "[picture at" in t)
    assert text, "no block carried a placeholder"
    assert "caption_image" not in text, "a metafile must not be offered for captioning"
    assert "metafile" in text or "not a raster" in text


def test_metafile_is_not_given_a_fake_png_extension():
    """The old code ended `_image_ext` with `return "png"` for anything unknown."""
    assert ingest._image_ext("/ppt/media/image5.emf", EMF_HEAD) == ""
    jail = tempfile.mkdtemp()
    ingest.see(_doc_with_images(1, ext="", blob=EMF_HEAD * 100), jail, caption=False)
    names = [p.name for p in Path(jail, "images").glob("*")]
    assert len(names) == 1
    assert not names[0].endswith(".png"), f"metafile mislabelled as png: {names[0]}"


def test_image_ext_detects_a_real_png_by_signature():
    assert ingest._image_ext("/ppt/media/image1", PNG_1PX) == "png"


def test_image_ext_detects_emf():
    assert ingest._image_ext("/ppt/media/image1.emf", EMF_HEAD) == ""


# ---------------------------------------------------------------------------
# 3. The cache -- one vision call per distinct picture, ever
# ---------------------------------------------------------------------------
def test_cache_round_trips():
    d = tempfile.mkdtemp()
    c = captions.CaptionCache(d)
    c.put("abc123", "a red bar chart", path="/x.png", model="m")
    assert captions.CaptionCache(d).get("abc123") == "a red bar chart"


def test_cache_is_keyed_by_content_not_path():
    """A re-upload under a new filename must not cost new captions.

    A browser saves "me4_sample_data (3).zip"; the path changes, the bytes do
    not. A path-keyed cache would miss every time.
    """
    d = tempfile.mkdtemp()
    c = captions.CaptionCache(d)
    c.put("samehash", "the same picture", path="/a/one.png")
    assert c.get("samehash") == "the same picture"
    c.put("samehash", "the same picture", path="/b/two.png")
    assert c.get("samehash") == "the same picture"


def test_corrupt_cache_is_ignored_not_fatal():
    d = tempfile.mkdtemp()
    Path(d, captions.CAPTIONS_FILE).write_text("{not json", encoding="utf-8")
    c = captions.CaptionCache(d)
    assert c.get("anything") is None
    c.put("h", "text")
    assert captions.CaptionCache(d).get("h") == "text"


def test_sha256_matches_for_identical_bytes():
    d = tempfile.mkdtemp()
    a = Path(d, "a.png")
    b = Path(d, "b.png")
    a.write_bytes(PNG_1PX)
    b.write_bytes(PNG_1PX)
    assert captions.sha256_file(str(a)) == captions.sha256_file(str(b))


def test_raster_check_rejects_a_metafile():
    d = tempfile.mkdtemp()
    p = Path(d, "x.png")          # a .png name with EMF bytes: the old bug
    p.write_bytes(EMF_HEAD * 10)
    assert not captions.is_raster(str(p))


def test_raster_check_accepts_a_png():
    d = tempfile.mkdtemp()
    p = Path(d, "x.png")
    p.write_bytes(PNG_1PX)
    assert captions.is_raster(str(p))


# ---------------------------------------------------------------------------
# 4. Finding what still needs a caption
# ---------------------------------------------------------------------------
def _corpus_with_placeholders(n=2):
    d = tempfile.mkdtemp()
    doc = _doc_with_images(n)
    ingest.see(doc, d, caption=False)
    ingest.write_text_corpus([doc], d)
    return d


def test_pending_finds_uncaptioned_pictures():
    d = _corpus_with_placeholders(3)
    assert len(captions.pending(d)) == 3


def test_pending_keeps_a_cached_picture_that_was_never_written():
    """A cached sha means "do not pay again", NOT "already done".

    This test used to assert the opposite -- that a cached picture vanished
    from ``pending()`` -- and that assertion WAS the bug. The cache is keyed by
    content, the corpus by file, so a caption written into one copy of a
    document makes every other copy holding the same picture invisible. The
    pass then reports success forever while the file stays uncaptioned.
    Measured on a real deck: 23 of 24 placeholder blocks had a caption in the
    cache and none of them had ever been written into that file.
    """
    d = _corpus_with_placeholders(2)
    todo = captions.pending(d)
    cache = captions.CaptionCache(d)
    cache.put(todo[0][3], "already described")
    # Still pending: the block in THIS file is still a placeholder.
    assert len(captions.pending(d)) == 2


def test_caption_pending_reuses_a_cached_caption_without_a_vision_call(monkeypatch):
    """The other half: reuse must skip the CALL, and still do the WRITE."""
    d = _corpus_with_placeholders(2)
    todo = captions.pending(d)
    cache = captions.CaptionCache(d)
    cache.put(todo[0][3], "a caption that was already paid for")

    calls = []

    def fake(path, **kwargs):
        calls.append(path)
        return "freshly described"

    import llm
    monkeypatch.setattr(llm, "vision_available", lambda: True)
    monkeypatch.setattr(llm, "describe_image", fake)

    res = captions.caption_pending(d, pause=0)

    # One picture was cached, one was not: exactly one vision call.
    assert len(calls) == 1, f"expected 1 vision call, made {len(calls)}"
    assert res["reused"] == 1, res
    assert res["captioned"] == 2, res
    body = Path(todo[0][0]).read_text(encoding="utf-8")
    assert "a caption that was already paid for" in body, \
        "the cached caption was never written into the corpus"
    assert "[picture at" not in body


def test_pending_skips_a_metafile():
    """No raster bytes, no point spending a vision call on it."""
    d = tempfile.mkdtemp()
    doc = _doc_with_images(1, ext="", blob=EMF_HEAD * 100)
    ingest.see(doc, d, caption=False)
    ingest.write_text_corpus([doc], d)
    assert captions.pending(d) == []


def test_pending_is_empty_for_a_corpus_with_no_pictures():
    d = tempfile.mkdtemp()
    doc = ingest.Document(source_path="/tmp/plain.txt")
    doc.kind = "text"
    doc.blocks.append(("", "just words"))
    ingest.write_text_corpus([doc], d)
    assert captions.pending(d) == []


# ---------------------------------------------------------------------------
# 5. Writing the caption back into the corpus
# ---------------------------------------------------------------------------
def test_apply_caption_replaces_the_placeholder():
    d = _corpus_with_placeholders(1)
    md, loc, path, sha = captions.pending(d)[0]
    assert captions.apply_caption(md, loc, "A scatter plot of error against step.")
    body = Path(md).read_text(encoding="utf-8")
    assert "A scatter plot of error against step." in body
    assert "[picture at" not in body


def test_apply_caption_heads_the_block_with_its_slide():
    """A picture block is headed by its SLIDE, and still states its locator.

    This replaces an assertion that the heading was "## slide 1/img 1". That
    heading made a picture its own destination: the caption and the slide's text
    were separate chunks of the same file, and OnIt caps a result page at two
    chunks per file, so a question about a slide could not retrieve both. The
    report was exactly that -- "it identified the image but could not link it to
    the slide".

    The contract now: the heading names the slide (so "slide 5" finds it for the
    right reason), and the body states the canonical locator verbatim (so
    apply_caption and the caption cache keep keying on "slide 1/img 1").
    """
    jail = tempfile.mkdtemp()
    doc = _doc_with_images(1)
    ingest.see(doc, jail, caption=False)
    md = ingest.write_text_corpus([doc], jail)[0]
    body = Path(md).read_text(encoding="utf-8")

    assert "## slide 1 (picture)" in body, body[-400:]
    assert "/img 1" in body, "the canonical locator must survive in the body"
    # And the slide's own text is repeated, so the block is self-contained.
    assert "On this slide: Some slide text." in body, body[-400:]


def test_apply_caption_leaves_other_blocks_alone():
    d = _corpus_with_placeholders(3)
    md, loc, path, sha = captions.pending(d)[0]
    before = Path(md).read_text(encoding="utf-8")
    captions.apply_caption(md, loc, "one description")
    after = Path(md).read_text(encoding="utf-8")
    assert after.count("[picture at") == before.count("[picture at") - 1
    assert "Some slide text." in after


def test_apply_caption_is_a_no_op_on_a_block_that_is_not_a_placeholder():
    d = _corpus_with_placeholders(1)
    md = next(Path(d).glob("*.md"))
    assert captions.apply_caption(str(md), "slide 1", "text") is False


# ---------------------------------------------------------------------------
# 6. The pass as a whole
# ---------------------------------------------------------------------------
def test_caption_pending_reports_a_zero_rather_than_raising(monkeypatch):
    """No pictures is a normal answer, not an error."""
    d = tempfile.mkdtemp()
    res = captions.caption_pending(d)
    assert res["total"] == 0
    assert res["captioned"] == 0


def test_caption_pending_says_so_when_vision_is_missing(monkeypatch):
    """It must distinguish "no pictures" from "no vision"."""
    d = _corpus_with_placeholders(2)
    import llm
    monkeypatch.setattr(llm, "vision_available", lambda: False)
    res = captions.caption_pending(d)
    assert res["reason"] == "vision unavailable"
    assert res["captioned"] == 0


def test_caption_pending_captions_and_caches(monkeypatch):
    d = _corpus_with_placeholders(2)
    import llm
    monkeypatch.setattr(llm, "vision_available", lambda: True)
    monkeypatch.setattr(llm, "describe_image", lambda p, **k: "a described picture")
    res = captions.caption_pending(d)
    assert res["captioned"] == 2
    assert len(captions.CaptionCache(d)) == 2
    assert captions.pending(d) == [], "nothing should remain uncaptioned"


def test_a_failed_vision_call_keeps_the_placeholder(monkeypatch):
    """A picture that cannot be described must stay visible as undescribed."""
    d = _corpus_with_placeholders(1)
    import llm
    monkeypatch.setattr(llm, "vision_available", lambda: True)

    def boom(path, **kwargs):
        raise RuntimeError("endpoint said no")

    monkeypatch.setattr(llm, "describe_image", boom)
    res = captions.caption_pending(d)
    assert res["failed"] == 1
    assert res["captioned"] == 0
    body = next(Path(d).glob("*.md")).read_text(encoding="utf-8")
    assert "[picture at" in body, "the placeholder must survive a failure"


def test_an_empty_caption_does_not_overwrite_the_placeholder(monkeypatch):
    """The model sometimes returns nothing. That is not a description."""
    d = _corpus_with_placeholders(1)
    import llm
    monkeypatch.setattr(llm, "vision_available", lambda: True)
    monkeypatch.setattr(llm, "describe_image", lambda p, **k: "   ")
    res = captions.caption_pending(d)
    assert res["failed"] == 1
    assert "[picture at" in next(Path(d).glob("*.md")).read_text(encoding="utf-8")


def test_limit_stops_the_pass_early(monkeypatch):
    d = _corpus_with_placeholders(5)
    import llm
    monkeypatch.setattr(llm, "vision_available", lambda: True)
    monkeypatch.setattr(llm, "describe_image", lambda p, **k: "described")
    res = captions.caption_pending(d, limit=2, pause=0)
    assert res["captioned"] == 2
    assert res["remaining"] >= 2


def test_a_second_pass_costs_nothing(monkeypatch):
    """The cache is the whole reason a re-run is cheap."""
    d = _corpus_with_placeholders(2)
    import llm
    monkeypatch.setattr(llm, "vision_available", lambda: True)
    calls = []
    monkeypatch.setattr(llm, "describe_image",
                        lambda p, **k: calls.append(p) or "described")
    captions.caption_pending(d)
    assert len(calls) == 2
    captions.caption_pending(d)
    assert len(calls) == 2, "a second pass must not repeat vision calls"


# ---------------------------------------------------------------------------
# 7. The tool that answers the placeholder
# ---------------------------------------------------------------------------
def test_caption_image_is_registered_as_a_tool():
    """The corpus tells the model to call it, so it has to exist."""
    import mcp_bridge
    bridge = mcp_bridge.ToolBridgeProcessor([], guard=None)
    bridge._add_local_tools()
    names = [getattr(t, "__name__", "") for t in bridge.tools]
    assert "caption_image" in names


def test_caption_image_takes_a_path_argument():
    """A tool the model cannot pass a path to cannot answer the placeholder."""
    import inspect
    import mcp_bridge
    bridge = mcp_bridge.ToolBridgeProcessor([], guard=None)
    bridge._add_local_tools()
    tool = next(t for t in bridge.tools
                if getattr(t, "__name__", "") == "caption_image")
    params = inspect.signature(tool).parameters
    assert "path" in params


def test_registering_twice_does_not_duplicate_the_tool():
    import mcp_bridge
    bridge = mcp_bridge.ToolBridgeProcessor([], guard=None)
    bridge._add_local_tools()
    bridge._add_local_tools()
    names = [getattr(t, "__name__", "") for t in bridge.tools]
    assert names.count("caption_image") == 1


def test_caption_image_refuses_a_path_outside_the_jail():
    """The path comes from the model, so it is untrusted input."""
    import asyncio
    import mcp_bridge
    bridge = mcp_bridge.ToolBridgeProcessor([], guard=None)
    out = asyncio.get_event_loop_policy().new_event_loop().run_until_complete(
        bridge._caption_image({"path": "/etc/passwd"}))
    assert "outside" in out.lower() or "refusing" in out.lower()


def test_caption_image_asks_for_a_path_when_none_is_given():
    import asyncio
    import mcp_bridge
    bridge = mcp_bridge.ToolBridgeProcessor([], guard=None)
    out = asyncio.get_event_loop_policy().new_event_loop().run_until_complete(
        bridge._caption_image({}))
    assert "path" in out.lower()


# ---------------------------------------------------------------------------
# 8. The worker starts the pass
# ---------------------------------------------------------------------------
def test_worker_skips_captioning_when_it_already_captioned():
    """If captions were made inline, a second pass would be wasted work."""
    import ingest_worker
    w = ingest_worker.IngestWorker(corpus_dir=tempfile.mkdtemp(),
                                   jail_dir=tempfile.mkdtemp(),
                                   bus=None, caption=True)
    called = []
    import captions as cap
    orig = cap.start_background
    cap.start_background = lambda *a, **k: called.append(1)
    try:
        w._start_captioning({"images": 10})
    finally:
        cap.start_background = orig
    assert called == []


def test_worker_starts_the_pass_for_an_uncaptioned_ingest():
    import ingest_worker
    w = ingest_worker.IngestWorker(corpus_dir=tempfile.mkdtemp(),
                                   jail_dir=tempfile.mkdtemp(),
                                   bus=None, caption=False)
    called = []
    import captions as cap
    orig = cap.start_background
    cap.start_background = lambda *a, **k: called.append(1)
    try:
        w._start_captioning({"images": 10})
    finally:
        cap.start_background = orig
    assert called == [1]


def test_worker_does_not_start_a_pass_with_no_pictures():
    import ingest_worker
    w = ingest_worker.IngestWorker(corpus_dir=tempfile.mkdtemp(),
                                   jail_dir=tempfile.mkdtemp(),
                                   bus=None, caption=False)
    called = []
    import captions as cap
    orig = cap.start_background
    cap.start_background = lambda *a, **k: called.append(1)
    try:
        w._start_captioning({"images": 0})
    finally:
        cap.start_background = orig
    assert called == []


# ---------------------------------------------------------------------------
# 9. The archive path -- where the first version of this fix silently failed
# ---------------------------------------------------------------------------
def test_pictures_from_an_archive_survive_the_temp_dir():
    """Archive members unpack to a temp dir that is deleted. Pictures must not
    be written there.

    Measured before the fix: a 46-image zip produced 46 images in the counters
    and 0 files on disk, because `ingest_paths` passed `jail_dir=tmpdir` down
    to every member and then removed tmpdir.
    """
    import zipfile
    work = tempfile.mkdtemp()
    src = Path(work, "deck.png")
    src.write_bytes(PNG_1PX)
    zip_path = Path(work, "bundle.zip")
    with zipfile.ZipFile(zip_path, "w") as z:
        z.write(src, "inside/deck.png")

    corpus = tempfile.mkdtemp()
    ingest.ingest_dir(str(zip_path), corpus_dir=corpus, jail_dir=corpus,
                      caption=False, images=True)
    written = list(Path(corpus, "images").glob("*"))
    assert len(written) == 1, "the picture died with the unpack temp dir"
    assert written[0].stat().st_size == len(PNG_1PX)


# ---------------------------------------------------------------------------
# 10. The header that kept saying "not captioned"
# ---------------------------------------------------------------------------
# The background pass filled the body with real captions and nothing ever
# rewrote the sentence at the top of the file that said the opposite. The
# header is the first thing the model reads, so it kept answering "the images
# were not captioned" about a file whose images were all captioned. Measured
# on the real deck: 29 of 52 blocks described, header unchanged.
def test_retire_note_drops_the_claim_once_every_picture_is_described(monkeypatch):
    d = _corpus_with_placeholders(2)
    import llm
    monkeypatch.setattr(llm, "vision_available", lambda: True)
    monkeypatch.setattr(llm, "describe_image", lambda p, **k: "described")

    md = next(Path(d).glob("*.md"))
    assert "vision captioning was not run" in md.read_text(encoding="utf-8")

    captions.caption_pending(d, pause=0)

    text = md.read_text(encoding="utf-8")
    assert "vision captioning was not run" not in text, \
        "the header still claims the images were not captioned"
    assert "Incomplete:" not in text, \
        "an empty Incomplete: section reads as a truncation that never happened"
    assert "described" in text


def test_retire_note_keeps_the_claim_while_a_picture_is_undescribed():
    """A failed picture means the claim is still true. Do not lie."""
    d = _corpus_with_placeholders(1)
    md = next(Path(d).glob("*.md"))
    assert captions.retire_incomplete_note(str(md)) is False
    assert "vision captioning was not run" in md.read_text(encoding="utf-8")


def test_retire_note_ignores_a_metafile_it_can_never_caption(monkeypatch):
    """One vector metafile must not hold the header hostage forever.

    This was the second half of the bug: the first version counted every
    placeholder, so a single EMF -- which the vision endpoint will never
    accept, and whose placeholder says so in its own words -- kept the file
    marked incomplete for good.
    """
    d = tempfile.mkdtemp()
    doc = _doc_with_images(1, ext="", blob=EMF_HEAD * 100)
    ingest.see(doc, d, caption=False)
    ingest.write_text_corpus([doc], d)
    md = next(Path(d).glob("*.md"))
    assert "[picture at" in md.read_text(encoding="utf-8")
    assert captions.retire_incomplete_note(str(md)) is True
    assert "vision captioning was not run" not in md.read_text(encoding="utf-8")


def test_retire_note_keeps_a_refusal_it_did_not_address():
    """A skipped archive member is still skipped after captioning."""
    d = tempfile.mkdtemp()
    doc = ingest.Document(source_path="/tmp/x.pptx")
    doc.kind = "pptx"
    doc.refusals = ["28 picture(s) skipped (cap 24 images per document)",
                    "vision captioning was not run for this file"]
    doc.blocks.append(("slide 1", "text"))
    ingest.write_text_corpus([doc], d)
    md = next(Path(d).glob("*.md"))

    assert captions.retire_incomplete_note(str(md)) is True
    text = md.read_text(encoding="utf-8")
    assert "vision captioning was not run" not in text
    assert "28 picture(s) skipped" in text, \
        "a refusal about the image cap was never fixed by captioning"
    assert "Incomplete:" in text, \
        "the heading must stay while another refusal is still listed"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
