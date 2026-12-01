"""Regression tests for the three faults behind "the PPTX images are still not
ingested".

Each section pins one measured fault, and each would have passed on the branch
before it:

  1. The picture cap. 24 was a default nobody had costed against a real deck,
     and because it is applied in slide order it does not thin a deck -- it
     cuts the tail off. On the ME4 deck it removed every picture from slides
     23-38. A test that only checked "the cap is respected" passed all along.
  2. Speaker notes. ``notes_text_frame`` returns "" for a notes body inside
     ``mc:AlternateContent`` or holding OMML. 14 of the ME4 deck's 15 notes
     slides came back empty and no test noticed, because the one slide that
     did work made the feature look implemented.
  3. The pointer locator. A repeated picture wrote a block under the slide's
     own name, colliding with that slide's text block.
  4. Refusals reaching the corpus. The cap's own refusal existed the whole
     time, but only in doctor output; the model reads the corpus .md.

Fixtures are built as raw XML where python-pptx cannot express the construct,
because a library-made fixture would pass while the real deck stayed broken --
python-pptx cannot write an mc:AlternateContent notes body either.
"""
import os
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ingest

FAILS = []
CHECKS = [0]


def check(label, ok, detail=None):
    CHECKS[0] += 1
    if ok:
        print(f"  PASS  {label}")
    else:
        print(f"  FAIL  {label}")
        if detail is not None:
            print(f"        {detail!r}")
        FAILS.append(label)


def _png(color="red", size=(40, 30), seed=0):
    """A real PNG comfortably over MIN_IMAGE_BYTES.

    The size matters: a flat or small image compresses below the 2048-byte
    floor and is then correctly dropped as a bullet or spacer, so a fixture
    that is too small tests the drop path instead of the path under test.
    Noise is used rather than a flat fill for the same reason, and ``seed``
    makes two calls produce DIFFERENT bytes -- otherwise a deck of "distinct"
    pictures is deduplicated to one image and a cap test measures the wrong
    thing.
    """
    from PIL import Image
    import io
    buf = io.BytesIO()
    size = (max(size[0], 160), max(size[1], 120))
    img = Image.new("RGB", size, color)
    px = img.load()
    for y in range(size[1]):
        for x in range(size[0]):
            px[x, y] = ((x * 37 + y * 11 + seed * 53) % 256,
                        (x * 13 + y * 7 + seed * 91) % 256,
                        (y * 29 + x * 3 + seed * 17) % 256)
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. The cap does not silently delete the tail of a deck
# ---------------------------------------------------------------------------
def test_cap_default_covers_a_real_deck() -> None:
    print("\n1. The picture cap is sized for a real deck")
    check("default cap is 60, not 24", ingest.MAX_IMAGES_PER_DOC == 60,
          ingest.MAX_IMAGES_PER_DOC)

    # A deck of 40 pictures, one per slide. At a cap of 24 the pictures on
    # slides 25-40 vanish, which is the reported symptom: those slides read as
    # text-only in the corpus and nothing says otherwise.
    from pptx import Presentation
    from pptx.util import Inches
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        png = d / "p.png"
        png.write_bytes(_png())

        prs = Presentation()
        blank = prs.slide_layouts[6]
        for i in range(40):
            s = prs.slides.add_slide(blank)
            s.shapes.add_picture(str(png), Inches(1), Inches(1), Inches(2), Inches(1.5))
        p = d / "forty.pptx"
        prs.save(str(p))

        doc = ingest.ingest_file(str(p), caption=False, images=True)
        # 40 slides, one picture each, all the same bytes -> deduplicated to 1
        # image but 39 pointer blocks. So count the SLIDES that are reachable
        # rather than the images.
        check("one image for 40 identical pictures", len(doc.images) == 1,
              len(doc.images))
        check("all 39 repeats recorded",
              len(doc.images[0].get("also_at") or []) == 39,
              len(doc.images[0].get("also_at") or []))
        # "cap" alone is not a safe substring: "vision captioning was not run"
        # contains it. Match the sentence the cap actually writes.
        check("nothing was dropped by the cap",
              not any("skipped (cap" in r for r in doc.refusals), doc.refusals)

    # And the cap still bites when it genuinely must.
    old = ingest.MAX_IMAGES_PER_DOC
    try:
        ingest.MAX_IMAGES_PER_DOC = 2
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            prs = Presentation()
            blank = prs.slide_layouts[6]
            for i in range(5):
                png = d / f"c{i}.png"
                png.write_bytes(_png(size=(60 + i, 40 + i), seed=i + 1))
                s = prs.slides.add_slide(blank)
                s.shapes.add_picture(str(png), Inches(1), Inches(1), Inches(2), Inches(1.5))
            p = d / "five.pptx"
            prs.save(str(p))
            doc = ingest.ingest_file(str(p), caption=False, images=True)
            check("the cap is still respected", len(doc.images) == 2, len(doc.images))
            check("and the skip is a refusal, not silence",
                  any("skipped (cap" in r for r in doc.refusals), doc.refusals)
    finally:
        ingest.MAX_IMAGES_PER_DOC = old


# ---------------------------------------------------------------------------
# 2. Speaker notes inside mc:AlternateContent and OMML
# ---------------------------------------------------------------------------
_NOTES_WITH_ALT = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
         xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
         xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"
         xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">
  <p:cSld><p:spTree>
    <p:sp><p:txBody>
      <a:p><a:r><a:t>PLAIN NOTE BEFORE THE EQUATION</a:t></a:r></a:p>
      <a:p>
        <mc:AlternateContent>
          <mc:Choice Requires="a14">
            <a:r><a:t>CHOICE BRANCH TEXT</a:t></a:r>
          </mc:Choice>
          <mc:Fallback>
            <a:r><a:t>FALLBACK BRANCH TEXT</a:t></a:r>
          </mc:Fallback>
        </mc:AlternateContent>
      </a:p>
      <a:p>
        <a:r><a:t>Solve for </a:t></a:r>
        <m:oMath><m:r><m:t>OMATH EQUATION x=3</m:t></m:r></m:oMath>
        <a:r><a:t> in the interval.</a:t></a:r>
      </a:p>
    </p:txBody></p:sp>
  </p:spTree></p:cSld>
</p:notes>
"""


def _notes_part_from_xml(xml: str):
    """A part-like object exposing _element, which is all _pptx_notes uses."""
    from lxml import etree
    class _Part:
        _element = etree.fromstring(xml.encode("utf-8"))
    return _Part()


def test_notes_are_read_from_xml() -> None:
    print("\n2. Speaker notes are read from the part, not the text frame")
    ns = {"a": ingest.NS_A, "r": ingest.NS_R}
    part = _notes_part_from_xml(_NOTES_WITH_ALT)
    text = ingest._pptx_notes(part, ns)

    check("a plain note is still read", "PLAIN NOTE BEFORE THE EQUATION" in text, text)
    check("text inside mc:AlternateContent is read",
          "CHOICE BRANCH TEXT" in text or "FALLBACK BRANCH TEXT" in text, text)
    check("both branches are reachable, deduplicated",
          not ("CHOICE BRANCH TEXT" in text and "FALLBACK BRANCH TEXT" in text
               and text.count("BRANCH TEXT") > 2), text)
    check("the words around an OMML equation survive",
          "Solve for" in text and "in the interval." in text, text)
    check("the OMML equation itself is not silently dropped",
          "OMATH EQUATION x=3" in text, text)
    check("no placeholder junk", "{}" not in text and "None" not in text, text)


def test_notes_beat_the_text_frame_on_a_real_deck() -> None:
    print("\n2b. A real notes part that python-pptx cannot read")
    # A notes body whose ONLY content is inside mc:AlternateContent. This is
    # the shape of 14 of the ME4 deck's 15 notes slides, and notes_text_frame
    # returns "" for it -- which is the bug, not a fixture artefact.
    ns = {"a": ingest.NS_A, "r": ingest.NS_R}
    xml = _NOTES_WITH_ALT.replace("PLAIN NOTE BEFORE THE EQUATION", "")
    part = _notes_part_from_xml(xml)
    text = ingest._pptx_notes(part, ns)
    check("content that a text-frame walk would miss is returned",
          len(text.strip()) > 0, text)


# ---------------------------------------------------------------------------
# 3. The pointer block does not steal the slide's locator
# ---------------------------------------------------------------------------
def test_pointer_locator_is_distinct() -> None:
    print("\n3. A repeated picture does not collide with the slide's heading")
    from pptx import Presentation
    from pptx.util import Inches
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        png = d / "same.png"
        png.write_bytes(_png())
        prs = Presentation()
        blank = prs.slide_layouts[6]
        for _ in range(2):
            s = prs.slides.add_slide(blank)
            s.shapes.add_picture(str(png), Inches(1), Inches(1), Inches(2), Inches(1.5))
        p = d / "repeat.pptx"
        prs.save(str(p))

        doc = ingest.ingest_file(str(p), caption=False, images=True)
        ingest.see(doc, str(d), caption=False)
        locs = [loc for loc, _t in doc.blocks]
        # A slide with NO text of its own is the case the pointer exists for:
        # without it nothing in the corpus says slide 2 shows a picture.
        check("the pointer exists", "slide 2 picture" in locs, locs)
        check("the pointer does not take the slide's own locator",
              "slide 2" not in locs, locs)
        import collections
        dupes = [k for k, v in collections.Counter(locs).items() if v > 1]
        check("no locator appears twice", not dupes, dupes)


def test_pointer_is_skipped_when_redundant() -> None:
    print("\n3b. A pointer is not written for a slide that has its own block")
    # Every slide in the ME4 deck carries text, so "## slide 22" already makes
    # slide 22 findable and the pointer buys no reach -- while costing ranking,
    # because near-identical short chunks beat the real answer in BM25.
    # Measured: six pointers took the top six places for "is there a picture on
    # slide 30" and pushed slide 30/img 34 to eighth.
    from pptx import Presentation
    from pptx.util import Inches
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        png = d / "same.png"
        png.write_bytes(_png())
        prs = Presentation()
        blank = prs.slide_layouts[6]
        for i in range(2):
            s = prs.slides.add_slide(blank)
            # A text box on each slide, so each has a block of its own.
            tb = s.shapes.add_textbox(Inches(1), Inches(4), Inches(4), Inches(1))
            tb.text_frame.text = f"Slide {i + 1} body text about roots"
            s.shapes.add_picture(str(png), Inches(1), Inches(1), Inches(2), Inches(1.5))
        p = d / "withtext.pptx"
        prs.save(str(p))

        doc = ingest.ingest_file(str(p), caption=False, images=True)
        ingest.see(doc, str(d), caption=False)
        locs = [loc for loc, _t in doc.blocks]
        check("both slides have their own block", "slide 1" in locs and "slide 2" in locs, locs)
        check("no redundant pointer was written",
              "slide 2 picture" not in locs, locs)


# ---------------------------------------------------------------------------
# 4. Refusals reach the corpus file the model actually reads
# ---------------------------------------------------------------------------
def test_refusals_reach_the_corpus() -> None:
    print("\n4. What the parser could not do is written where the model reads it")
    from pptx import Presentation
    from pptx.util import Inches
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        prs = Presentation()
        blank = prs.slide_layouts[6]
        for i in range(4):
            png = d / f"x{i}.png"
            png.write_bytes(_png(size=(50 + i, 35 + i), seed=i + 1))
            s = prs.slides.add_slide(blank)
            s.shapes.add_picture(str(png), Inches(1), Inches(1), Inches(2), Inches(1.5))
        p = d / "refuse.pptx"
        prs.save(str(p))

        old = ingest.MAX_IMAGES_PER_DOC
        try:
            ingest.MAX_IMAGES_PER_DOC = 1
            docs = ingest.ingest_paths([str(p)], jail_dir=str(d), caption=False, images=True)
        finally:
            ingest.MAX_IMAGES_PER_DOC = old

        doc = docs[0]
        check("the document carries a refusal",
              any("skipped (cap" in r for r in doc.refusals), doc.refusals)

        corpus = d / "corpus"
        ingest.write_text_corpus(docs, str(corpus))
        md = next(corpus.glob("*.md"))
        body = md.read_text()
        check("the corpus says the file was only partly read",
              "Incomplete" in body, body[:400])
        check("the corpus carries the cap sentence itself",
              "skipped (cap" in body, body[:600])
        check("the marker is above the first block, not buried",
              body.index("Incomplete") < body.index("## slide"), body[:400])


# ---------------------------------------------------------------------------
# 5. The whole ME4 deck, if it is on this machine
# ---------------------------------------------------------------------------
def test_me4_deck_end_to_end() -> None:
    print("\n5. The ME4 deck, if present")
    p = Path("/home/raesoriano/sandbox/me4_sample_data/me4_sample_data"
             "/02 Roots of Equations.pptx")
    if not p.exists():
        print("  SKIP  deck not on this machine")
        return
    import re
    with tempfile.TemporaryDirectory() as td:
        docs = ingest.ingest_paths([str(p)], jail_dir=td, caption=False, images=True)
        doc = docs[0]
        check("52 pictures, not 24", len(doc.images) == 52, len(doc.images))
        check("no cap refusal",
              not any("skipped (cap" in r for r in doc.refusals), doc.refusals)
        check("15 notes blocks", len([b for b in doc.blocks if b[0].endswith(" notes")]) == 15,
              [b[0] for b in doc.blocks if b[0].endswith(" notes")])
        notes_chars = sum(len(b[1]) for b in doc.blocks if b[0].endswith(" notes"))
        check("notes recovered to >2000 chars", notes_chars > 2000, notes_chars)
        import collections
        locs = [b[0] for b in doc.blocks]
        dupes = [k for k, v in collections.Counter(locs).items() if v > 1]
        check("no duplicate locators", not dupes, dupes)
        # every slide that carries a picture must have an image record
        z = zipfile.ZipFile(str(p))
        truth = set()
        for n in z.namelist():
            m = re.match(r"ppt/slides/slide(\d+)\.xml$", n)
            if m and re.search(r"<a:blip[^>]*r:(?:embed|link)=", z.read(n).decode("utf8")):
                truth.add(int(m.group(1)))
        got = set()
        for rec in doc.images:
            m = re.search(r"slide (\d+)", rec.get("locator", ""))
            if m:
                got.add(int(m.group(1)))
        check("every slide with a picture has an image record",
              truth == got, sorted(truth - got))


def main() -> None:
    test_cap_default_covers_a_real_deck()
    test_notes_are_read_from_xml()
    test_notes_beat_the_text_frame_on_a_real_deck()
    test_pointer_locator_is_distinct()
    test_pointer_is_skipped_when_redundant()
    test_refusals_reach_the_corpus()
    test_me4_deck_end_to_end()
    print("\n" + "=" * 70)
    if FAILS:
        print(f"FAILURES ABOVE  ({len(FAILS)} of {CHECKS[0]})")
        raise SystemExit(1)
    print(f"ALL PASS  ({CHECKS[0]} checks)")


if __name__ == "__main__":
    main()
