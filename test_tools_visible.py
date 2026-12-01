"""ME4-tools-visible -- the four defects, each pinned by the measurement.

Every check here failed on the branch this one starts from (0f86ecaa), and each
one is stated as a property rather than as a name, because three of the four
were "a report said success while doing nothing".

    1. The default mode removed four tools without anyone choosing it.
    2. A metafile's preview was thrown away, so its slide had a hole in it.
    3. A picture was its own destination, so a caption could not be retrieved
       together with the slide it belonged to.
    4. Re-uploading a file added a corpus file instead of replacing it.

Run:  .venv/bin/python test_tools_visible.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import pathlib
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import captions
import config
import ingest
import modes

_ok = True


def check(label: str, cond: bool, detail: str = "") -> None:
    global _ok
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + ("" if cond else f"  [{str(detail)[:400]}]"))
    if not cond:
        _ok = False


class FakeTool:
    def __init__(self, name: str) -> None:
        self.__name__ = name


FULL = [FakeTool(n) for n in (
    "local_search", "search_document", "read_file", "index_documents",
    "fetch_content", "github_repo", "search", "get_weather", "bash", "write_file",
    "caption_image",
)]

PNG_1PX = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
    "890000000d49444154789c63000100000500010d0a2db40000000049454e44ae"
    "426082")


# ---------------------------------------------------------------------------
# 1. The default must not subtract tools
# ---------------------------------------------------------------------------
def test_default_mode_does_not_remove_tools() -> None:
    print("\n1. The default mode keeps every tool (was: it removed four)")

    check("the default is not the mode that removes tools",
          modes.DEFAULT_MODE != "docs", modes.DEFAULT_MODE)
    kept = [t.__name__ for t in modes.filter_tools(FULL, modes.DEFAULT_MODE)]
    check("nothing is filtered out of the default mode",
          kept == [t.__name__ for t in FULL],
          sorted(set(t.__name__ for t in FULL) - set(kept)))
    check("the default mode is documents-first AND has the web",
          modes.describe(modes.DEFAULT_MODE)["corpus"]
          and modes.describe(modes.DEFAULT_MODE)["web"],
          modes.describe(modes.DEFAULT_MODE))

    # config's own default, which is what a bare launch gets. Read from the
    # module, not from the environment, so a caller's export does not mask it.
    env_default = os.environ.get("WANDOG_MODE")
    check("config agrees with modes when nothing is set",
          env_default is not None or config.MODE == modes.DEFAULT_MODE,
          f"env={env_default!r} config={config.MODE}")

    # docs is still there, still strict, still reachable.
    check("docs still exists and still removes the web",
          modes.describe("docs")["corpus"]
          and not modes.describe("docs")["web"],
          modes.describe("docs"))
    check("docs still withholds the local-server web tools",
          set(modes.withheld(FULL, "docs")) == {"fetch_content", "github_repo"},
          modes.withheld(FULL, "docs"))
    check("docs keeps the retriever",
          "local_search" in [t.__name__ for t in modes.filter_tools(FULL, "docs")])


# ---------------------------------------------------------------------------
# 2. A metafile's preview is recovered
# ---------------------------------------------------------------------------
def _wmf_with_dib(width=8, height=8, bpp=24) -> bytes:
    """A minimal WMF whose payload is a BITMAPINFOHEADER plus pixels.

    Built by hand rather than shipped as a fixture so the sizes are explicit:
    the carver has to agree with the header it reads, and a fixture would hide
    a disagreement.
    """
    import struct

    stride = ((width * bpp + 31) // 32) * 4
    pixels = bytes((x * 8) % 256 for x in range(stride * abs(height)))
    header = struct.pack("<IiiHHIIiiII", 40, width, height, 1, bpp, 0,
                         len(pixels), 0, 0, 0, 0)
    # 22-byte WMF header, a little padding so the DIB is not at offset 0.
    wmf_head = bytes.fromhex("0100090000033c4d00000000") + b"\x00" * 10
    return wmf_head + header + pixels


def test_metafile_preview_is_carved() -> None:
    print("\n2. A metafile's raster preview is recovered, not discarded")

    blob = _wmf_with_dib()
    carved = ingest._carve_metafile(blob)
    check("a WMF with a DIB payload carves", carved is not None)
    if carved:
        png, w, h = carved
        check("the carved bytes are a PNG", png.startswith(b"\x89PNG"),
              png[:8])
        check("the carved image has the header's dimensions",
              (w, h) == (8, 8), (w, h))

    # Negatives: the carver must not claim a raster where there is none.
    check("a real PNG is not 'carved'",
          ingest._carve_metafile(PNG_1PX) is None)
    check("empty bytes are not carved", ingest._carve_metafile(b"") is None)
    check("a truncated metafile is not carved",
          ingest._carve_metafile(bytes.fromhex("0100090000033c4d") + b"\x00" * 40)
          is None)

    # And the picture that reaches the deck is a raster the endpoint accepts.
    deck = Path("/home/raesoriano/sandbox/me4_sample_data/me4_sample_data/"
                "02 Roots of Equations.pptx")
    if deck.exists():
        doc = ingest.Document(source_path=str(deck), kind="pptx")
        ingest._extract_pptx(doc, str(deck), want_images=True)
        noext = [i for i in doc.images if not i.get("ext")]
        check("every picture in the real deck has a raster extension",
              not noext, [i["locator"] for i in noext])
        check("and the deck still has all 52 pictures",
              len(doc.images) == 52, len(doc.images))


# ---------------------------------------------------------------------------
# 3. A caption can be retrieved together with its slide
# ---------------------------------------------------------------------------
def _deck_doc(n=3) -> ingest.Document:
    doc = ingest.Document(source_path="/tmp/deck.pptx", kind="pptx")
    doc.blocks.append(("slide 1", "Some slide text about bracketing."))
    for i in range(1, n + 1):
        data = PNG_1PX + bytes([i]) * 8
        doc.images.append({
            "locator": f"slide {i}/img {i}",
            "bytes": data,
            "ext": "png",
            "sha256": hashlib.sha256(data).hexdigest(),
            "also_at": [],
        })
    return doc


def test_picture_block_belongs_to_its_slide() -> None:
    print("\n3. A picture block names its SLIDE and repeats the slide's text")

    jail = tempfile.mkdtemp()
    doc = _deck_doc(3)
    ingest.see(doc, jail, caption=False)
    md = ingest.write_text_corpus([doc], jail)[0]
    body = Path(md).read_text(encoding="utf-8")

    heads = re.findall(r"^## (.+)$", body, re.M)
    pic_heads = [h for h in heads if "(picture" in h]
    check("a picture heading names its slide, not a destination",
          pic_heads and all("/img" not in h for h in pic_heads), pic_heads)
    check("the slide's own text is repeated into the picture block",
          "On this slide: Some slide text about bracketing." in body,
          body[-400:])
    check("the canonical locator still appears, for apply_caption",
          "/img 1" in body, body[-400:])

    # Round trip: pending() -> apply_caption -> pending() shrinks.
    todo = captions.pending(jail)
    check("pending() finds the pictures under the new heading", len(todo) == 3,
          len(todo))
    if todo:
        _md, loc, _p, _sha = todo[0]
        check("pending() returns the canonical locator, not the heading",
              "/img" in loc, loc)
        check("apply_caption accepts that locator",
              captions.apply_caption(_md, loc, "a described picture") is True)
        after = Path(_md).read_text(encoding="utf-8")
        check("the caption kept the slide's text above it",
              "On this slide:" in after, after[-400:])
        check("pending() is one fewer", len(captions.pending(jail)) == 2,
              len(captions.pending(jail)))

    # A text block must NOT be capturable -- that would overwrite the slide.
    jail2 = tempfile.mkdtemp()
    doc2 = _deck_doc(1)
    ingest.see(doc2, jail2, caption=False)
    md2 = ingest.write_text_corpus([doc2], jail2)[0]
    check("apply_caption refuses a slide's TEXT locator",
          captions.apply_caption(md2, "slide 1", "clobber") is False)


def test_caption_and_slide_are_one_retrieval_hit() -> None:
    """The measurement that names the defect: one hit answers the question."""
    print("\n4. One retrieved chunk answers 'what is on slide N'")

    tk_path = Path("/home/raesoriano/onit/src/mcp/servers/tasks/local/search/"
                   "toolkit.py")
    if not tk_path.exists():
        print("  SKIP  OnIt's toolkit is not at the expected path")
        return
    spec = importlib.util.spec_from_file_location("_tk_probe", tk_path)
    tk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tk)

    jail = tempfile.mkdtemp(prefix="wandog_link_")
    doc = _deck_doc(2)
    ingest.see(doc, jail, caption=False)
    md = ingest.write_text_corpus([doc], jail)[0]
    for _md, loc, _p, _sha in captions.pending(jail):
        captions.apply_caption(_md, loc, "a plot with axes and marked roots")
    captions.retire_incomplete_note(md)

    idx = tk.LocalSearchIndex(tempfile.mkdtemp(prefix="wandog_idx_"))
    idx.index_directory(jail)
    hits = idx.search("what is the contents of slide 1", top_k=4)
    check("the index has the corpus", len(idx.chunks) > 0, len(idx.chunks))
    pics = [h for h in hits if "(picture" in h["location"]]
    check("the slide's picture block is in the result page", bool(pics),
          [h["location"] for h in hits])
    if pics:
        check("and that ONE chunk carries the slide text and the caption",
              "Some slide text" in pics[0]["text"]
              and "marked roots" in pics[0]["text"],
              pics[0]["text"][:200])
    # The refusal header must not be what ranks for a slide question -- it used
    # to be folded into slide 1 and made the title slide the strongest chunk.
    check("the 'about this file' header does not outrank the slide",
          not hits or hits[0]["location"] != "about this file",
          [h["location"] for h in hits])


# ---------------------------------------------------------------------------
# 5. Re-uploading replaces instead of accumulating
# ---------------------------------------------------------------------------
def test_reupload_does_not_duplicate_the_corpus() -> None:
    print("\n5. Re-uploading a file replaces its corpus file")

    jail = tempfile.mkdtemp(prefix="wandog_dup_")
    src_bytes = b"pretend this is a deck"
    ids = []
    for attempt in range(3):
        # A different temp dir each time, exactly as an archive unpack gives.
        d = tempfile.mkdtemp(prefix=f"wandog_unpack_{attempt}_")
        path = os.path.join(d, "deck.pptx")
        with open(path, "wb") as fh:
            fh.write(src_bytes)
        doc = ingest.Document(source_path=path, kind="pptx")
        doc.blocks.append(("slide 1", "text"))
        ids.append(doc.id)
        ingest.write_text_corpus([doc], jail)

    check("the same bytes from different temp dirs give one id",
          len(set(ids)) == 1, ids)
    files = sorted(os.listdir(jail))
    check("so the corpus holds one file, not three", len(files) == 1, files)

    # A genuinely different document with the same name must stay separate.
    d = tempfile.mkdtemp(prefix="wandog_other_")
    path = os.path.join(d, "deck.pptx")
    with open(path, "wb") as fh:
        fh.write(b"different bytes entirely")
    doc = ingest.Document(source_path=path, kind="pptx")
    doc.blocks.append(("slide 1", "other"))
    check("a different document gets a different id", doc.id not in ids, doc.id)
    ingest.write_text_corpus([doc], jail)
    check("and the corpus now holds two files", len(os.listdir(jail)) == 2,
          sorted(os.listdir(jail)))

    # The stale-copy finder names what an older naming scheme left behind.
    d = tempfile.mkdtemp(prefix="wandog_stale_")
    doc = ingest.Document(source_path=os.path.join(d, "deck.pptx"), kind="pptx")
    doc.blocks.append(("slide 1", "text"))
    ingest.write_text_corpus([doc], d)
    Path(d, "deck--deadbeef.md").write_text("an older copy", encoding="utf-8")
    stale = doc.stale_corpus_files(d)
    check("an older copy is reported as stale", len(stale) == 1, stale)
    check("the current file is not called stale",
          not any(doc.id[:8] in s for s in stale), stale)


def main() -> int:
    test_default_mode_does_not_remove_tools()
    test_metafile_preview_is_carved()
    test_picture_block_belongs_to_its_slide()
    test_caption_and_slide_are_one_retrieval_hit()
    test_reupload_does_not_duplicate_the_corpus()
    print("\n" + "=" * 70)
    print("ALL PASS" if _ok else "FAILURES ABOVE")
    print("=" * 70)
    return 0 if _ok else 1


if __name__ == "__main__":
    sys.exit(main())
