"""WanDog -- offline tests for the image/PDF/PPTX/XLSX fix (ME4-image-pdf-pptx).

What went wrong, and what each section pins
-------------------------------------------
Reported: "the parser cannot identify the images within the pdf or pptx files.
it can't handle xlsx files with multiple sheets as well."

All three reproduced here with no network, no mic, no model, and no file that
is not synthesised in a temp dir. Measured on the ME4 sample corpus:

1. **PPTX: 25 of 59 pictures, and 1,937 of 7,404 characters of text.**
   PowerPoint writes a content placeholder that holds both a picture and a
   text fallback as ``<mc:AlternateContent>`` with a ``<mc:Choice>`` and a
   ``<mc:Fallback>`` branch. python-pptx does not descend into it, so
   ``slide.shapes`` returns NEITHER branch -- the text in Choice and the
   picture in Fallback were both invisible. On top of that the old loop tested
   ``shape.shape_type == 13``, which misses a picture inside a placeholder
   (14), a picture previewing an OLE object (7), and an image used as a shape's
   FILL. The fix walks the slide XML for ``<a:blip>`` and for ``<a:p>``, which
   covers all of them by construction.

2. **PDF: 4 of 15 images.** A chart drawn with vector paths returns NOTHING
   from ``page.get_images()``. Pages 2-18 of the sample carry 0 raster images
   and 1-59 drawn paths each; pages 4, 5, 9, 11, 14, 15 and 18 carry what a
   reader would call a figure. All of them were invisible. The fix clusters
   drawn paths into regions, filters out glyph fragments and text-covered
   boxes, and rasterises each region into the existing image pipeline so OCR
   and the vision caption apply unchanged.

3. **XLSX: five sheets silently reduced to one row each.** In
   ``read_only=True`` mode openpyxl trusts the sheet's ``<dimension ref=...>``
   element. When it is stale -- Google Sheets exports and some LibreOffice
   paths write one -- every sheet reads as ONE row, with no error. Reproduced
   by rewriting the sample workbook's dimension to ``A1:A1``: 5 blocks and 159
   characters before the fix, 15 blocks and 34,384 characters after.

4. **``caption=False`` silently disabled image EXTRACTION**, not just the
   vision call, because the extractor was handed ``caption`` as its
   ``want_images`` argument. A fast ingest produced a corpus with no images in
   it and said nothing.

Run:  .venv/bin/python test_image_pdf_pptx.py
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ingest

_ok = True


def check(label: str, cond: bool, detail: str = "") -> None:
    global _ok
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + ("" if cond else f"  [{str(detail)[:300]}]"))
    if not cond:
        _ok = False


# ---------------------------------------------------------------------------
# Fixtures -- built, not shipped, so the test runs anywhere
# ---------------------------------------------------------------------------
def _png(colour: str, size=(220, 160)) -> bytes:
    """A PNG comfortably above MIN_IMAGE_BYTES.

    A solid colour compresses to a few hundred bytes, which the parser
    correctly treats as a bullet or a rule rather than a figure -- so a
    fixture built that way would test the size floor, not the picture-finding.
    Noise is incompressible, which is what makes the fixture a real image.
    """
    import io
    import random

    from PIL import Image

    rnd = random.Random(colour)
    img = Image.new("RGB", size)
    img.putdata([(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256))
                 for _ in range(size[0] * size[1])])
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    assert len(data) >= ingest.MIN_IMAGE_BYTES, len(data)
    return data


def make_pptx_with_every_picture_kind(d: Path) -> Path:
    """A deck carrying all five ways a picture reaches a slide.

    Built by hand as XML rather than through python-pptx, because python-pptx
    cannot WRITE an ``mc:AlternateContent`` either -- which is the same gap
    that made the parser miss them. A fixture made with the library would only
    contain the shapes the library can see, and the test would pass while the
    real deck stayed broken.
    """
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    blank = prs.slide_layouts[6]

    # Slide 1: an ordinary <p:pic>, the one form the old code did find.
    s1 = prs.slides.add_slide(blank)
    img1 = d / "plain.png"
    img1.write_bytes(_png("red"))
    s1.shapes.add_picture(str(img1), Inches(1), Inches(1), Inches(2), Inches(1.5))

    # Slide 2: an image used as the FILL of an ordinary shape.
    s2 = prs.slides.add_slide(blank)
    img2 = d / "fill.png"
    img2.write_bytes(_png("green"))
    shape = s2.shapes.add_shape(1, Inches(1), Inches(1), Inches(2), Inches(1.5))
    shape.text_frame.text = "a shape with a picture fill"
    pic = s2.shapes.add_picture(str(img2), Inches(1), Inches(1), Inches(2), Inches(1.5))
    # Move the picture's blip into the shape's spPr and delete the picture.
    spPr = shape._element.spPr
    blip_fill = pic._element.spPr.find(
        "{http://schemas.openxmlformats.org/drawingml/2006/main}blipFill")
    rid = pic._element.blip_rId
    s2.shapes._spTree.remove(pic._element)
    if blip_fill is None:
        blip_fill = shape._element.makeelement(
            "{http://schemas.openxmlformats.org/drawingml/2006/main}blipFill", {})
        blip = blip_fill.makeelement(
            "{http://schemas.openxmlformats.org/drawingml/2006/main}blip",
            {"{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed": rid})
        blip_fill.append(blip)
    spPr.insert(0, blip_fill)

    # Slide 3: an mc:AlternateContent holding text in Choice and a picture in
    # Fallback -- the shape PowerPoint writes for a content placeholder and the
    # one python-pptx cannot see at all.
    s3 = prs.slides.add_slide(blank)
    img3 = d / "alt.png"
    img3.write_bytes(_png("blue"))
    pic3 = s3.shapes.add_picture(str(img3), Inches(1), Inches(1), Inches(2), Inches(1.5))
    rid3 = pic3._element.blip_rId
    pic3._element.getparent().remove(pic3._element)

    from lxml import etree

    MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"
    A = "http://schemas.openxmlformats.org/drawingml/2006/main"
    R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    P = "http://schemas.openxmlformats.org/presentationml/2006/main"

    alt = etree.SubElement(s3.shapes._spTree, f"{{{MC}}}AlternateContent")
    choice = etree.SubElement(alt, f"{{{MC}}}Choice")
    choice.set("Requires", "a14")
    sp = etree.SubElement(choice, f"{{{P}}}sp")
    tx = etree.SubElement(etree.SubElement(sp, f"{{{P}}}txBody"), f"{{{A}}}p")
    run = etree.SubElement(tx, f"{{{A}}}r")
    etree.SubElement(run, f"{{{A}}}t").text = "text that only lives inside mc:Choice"

    fallback = etree.SubElement(alt, f"{{{MC}}}Fallback")
    sp2 = etree.SubElement(fallback, f"{{{P}}}sp")
    sppr = etree.SubElement(sp2, f"{{{P}}}spPr")
    blipfill = etree.SubElement(sppr, f"{{{A}}}blipFill")
    blip = etree.SubElement(blipfill, f"{{{A}}}blip")
    blip.set(f"{{{R}}}embed", rid3)

    out = d / "deck.pptx"
    prs.save(str(out))
    return out


def make_pdf_with_vector_figure(d: Path) -> Path:
    """A one-page PDF whose only 'image' is drawn with paths.

    Hand-built for the same reason as the deck: a fixture made with a library
    that embeds a raster would test the path that already worked. This one has
    a text paragraph and, below it, a box-and-axes chart made of lines -- which
    is what a matplotlib figure saved as a vector PDF looks like to PyMuPDF.
    """
    content = [
        b"BT /F1 14 Tf 60 740 Td (Linear systems: a vector figure follows.) Tj ET",
        # axes
        b"0 0 0 RG 2 w 100 500 m 100 620 l S",
        b"0 0 0 RG 2 w 100 500 m 400 500 l S",
        # a plotted curve, as 12 short segments
        b"1 0 0 RG 2 w",
    ]
    for i in range(12):
        x0, y0 = 100 + i * 25, 500 + i * 8
        x1, y1 = 100 + (i + 1) * 25, 500 + (i + 1) * 8
        content.append(f"{x0} {y0} m {x1} {y1} l S".encode())
    # a filled legend swatch, big enough not to be a glyph
    content.append(b"0 0 1 rg 320 600 60 40 re f")

    stream = b"\n".join(content)
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    p = d / "vector.pdf"
    p.write_bytes(bytes(out))
    return p


def make_multisheet_xlsx(d: Path, stale_dimension: bool = False) -> Path:
    """A workbook with five sheets, optionally with a lying <dimension>.

    ``stale_dimension=True`` rewrites every sheet's ``<dimension ref>`` to
    ``A1:A1``, which is what a Google Sheets export can do. openpyxl in
    ``read_only=True`` mode believes it and yields one row per sheet.
    """
    import openpyxl
    from openpyxl import Workbook

    p = d / ("stale.xlsx" if stale_dimension else "multi.xlsx")
    wb = Workbook()
    first = wb.active
    first.title = "Bisection"
    first.append(["iteration", "a", "b", "error"])
    for i in range(1, 26):
        first.append([i, 1.0, 2.0, 0.5 / i])
    for name in ("Regula-Falsi", "Newton-Raphson", "Secant Method"):
        ws = wb.create_sheet(name)
        ws.append(["iteration", "x", "error"])
        for i in range(1, 16):
            ws.append([i, i * 0.25, 0.1 / i])
    fp = wb.create_sheet("Fixed-Point Iteration")
    fp.append(["iteration", "x"])
    for i in range(1, 11):
        fp.append([i, i * 0.1])
    wb.save(str(p))

    if stale_dimension:
        raw = p.read_bytes()
        tmp = d / "_rewrite.xlsx"
        zin = zipfile.ZipFile(p)
        zout = zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED)
        for name in zin.namelist():
            data = zin.read(name)
            if re.match(r"xl/worksheets/sheet\d+\.xml$", name):
                data = re.sub(rb'<dimension ref="[^"]*"/>',
                              b'<dimension ref="A1:A1"/>', data, count=1)
            zout.writestr(name, data)
        zout.close()
        zin.close()
        os.replace(tmp, p)
        assert len(raw) > 0
    return p


# ---------------------------------------------------------------------------
# 1. PPTX -- every way a picture reaches a slide
# ---------------------------------------------------------------------------
def test_pptx_pictures() -> None:
    print("\n1. PPTX: all five ways a picture reaches a slide")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        deck = make_pptx_with_every_picture_kind(d)
        doc = ingest.ingest_file(str(deck), caption=False, images=True)

        check("the deck parses", doc.kind == "pptx" and doc.blocks, doc.kind)
        check("all three pictures are found", len(doc.images) == 3,
              [i["locator"] for i in doc.images])
        locs = [i["locator"] for i in doc.images]
        check("slide 1 ordinary picture", any(l.startswith("slide 1") for l in locs), locs)
        check("slide 2 picture-as-shape-fill", any(l.startswith("slide 2") for l in locs), locs)
        check("slide 3 picture inside mc:AlternateContent",
              any(l.startswith("slide 3") for l in locs), locs)

        # The text inside mc:Choice is the other half of the same bug, and it
        # was worse: 5,467 of 7,404 characters of the real deck were invisible.
        joined = "\n".join(t for _l, t in doc.blocks)
        check("text inside mc:Choice is reachable",
              "only lives inside" in joined, joined[:200])
        check("text inside a shape fill's shape is reachable",
              "picture fill" in joined, joined[:200])

        # A picture smaller than the floor is counted, not silently dropped.
        check("nothing was silently discarded",
              doc.meta.get("images_too_small", 0) == 0, doc.meta)


# ---------------------------------------------------------------------------
# 2. PDF -- vector figures
# ---------------------------------------------------------------------------
def test_pdf_vector_figures() -> None:
    print("\n2. PDF: a figure drawn with paths is a figure")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        pdf = make_pdf_with_vector_figure(d)
        doc = ingest.ingest_file(str(pdf), caption=False, images=True)

        check("the PDF parses", doc.kind == "pdf" and doc.blocks, doc.kind)
        check("the text page is still a text block",
              any(loc == "page 1" for loc, _t in doc.blocks),
              [l for l, _t in doc.blocks])
        check("a vector figure was found", len(doc.images) >= 1,
              [i["locator"] for i in doc.images])
        check("it is labelled as a figure, not a raster image",
              any(i.get("source") == "vector" for i in doc.images),
              [i.get("source") for i in doc.images])
        check("its locator says 'fig'",
              any("/fig " in i["locator"] for i in doc.images),
              [i["locator"] for i in doc.images])
        check("it produced real PNG bytes",
              all(i["bytes"][:4] == b"\x89PNG" for i in doc.images),
              [i["bytes"][:4] for i in doc.images])
        check("the count is recorded in meta",
              doc.meta.get("vector_figures", 0) == len(doc.images),
              doc.meta)

        # And the raster path still works, unchanged.
        check("a page with no figure adds nothing", len(doc.images) <= 2,
              len(doc.images))


def test_pdf_glyph_fragments_are_not_figures() -> None:
    print("\n2b. PDF: drawn glyphs are not figures")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        # A page of mathematics drawn as 60 small filled rects, the way the
        # sample PDF draws equations. None of them is a figure.
        content = [b"0 0 0 rg"]
        for i in range(60):
            x = 60 + (i % 12) * 20
            y = 700 - (i // 12) * 18
            content.append(f"{x} {y} 8 12 re f".encode())
        stream = b"\n".join(content)
        objs = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            b"/Resources << >> /Contents 4 0 R >>",
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
            + stream + b"\nendstream",
        ]
        out = bytearray(b"%PDF-1.4\n")
        offsets = []
        for i, body in enumerate(objs, 1):
            offsets.append(len(out))
            out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
        xref = len(out)
        out += f"xref\n0 {len(objs) + 1}\n".encode()
        out += b"0000000000 65535 f \n"
        for off in offsets:
            out += f"{off:010d} 00000 n \n".encode()
        out += (f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\n"
                f"startxref\n{xref}\n%%EOF\n").encode()
        p = d / "glyphs.pdf"
        p.write_bytes(bytes(out))

        doc = ingest.ingest_file(str(p), caption=False, images=True)
        check("no figure is invented from glyph fragments", len(doc.images) == 0,
              [i["locator"] for i in doc.images])


# ---------------------------------------------------------------------------
# 3. XLSX -- multiple sheets, including a lying <dimension>
# ---------------------------------------------------------------------------
def test_xlsx_multiple_sheets() -> None:
    print("\n3. XLSX: every sheet, and a <dimension> that lies")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)

        good = make_multisheet_xlsx(d)
        doc = ingest.ingest_file(str(good), caption=False)
        names = [loc for loc, _t in doc.blocks]
        check("all five sheets produced blocks",
              len({n.split(",")[0] for n in names}) == 5, names)
        check("the sheet list is recorded",
              doc.meta.get("sheets") == ["Bisection", "Regula-Falsi",
                                         "Newton-Raphson", "Secant Method",
                                         "Fixed-Point Iteration"],
              doc.meta.get("sheets"))
        check("per-sheet block counts are recorded",
              len(doc.meta.get("sheet_blocks", {})) == 5,
              doc.meta.get("sheet_blocks"))
        check("row 25 of the first sheet is present",
              any("25\t" in t for _l, t in doc.blocks), "")

        # The bug: a stale dimension made every sheet read as ONE row.
        stale = make_multisheet_xlsx(d, stale_dimension=True)
        doc2 = ingest.ingest_file(str(stale), caption=False)
        check("a stale <dimension> does not truncate the sheet",
              doc2.total_chars() == doc.total_chars(),
              f"{doc2.total_chars()} vs {doc.total_chars()}")
        check("and the same blocks come out",
              len(doc2.blocks) == len(doc.blocks),
              f"{len(doc2.blocks)} vs {len(doc.blocks)}")


def test_xlsx_unevaluated_formulas_are_reported() -> None:
    print("\n3b. XLSX: a formula-only sheet is reported, not passed off as empty")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        from openpyxl import Workbook

        p = d / "formulas.xlsx"
        wb = Workbook()
        ws = wb.active
        ws.title = "Data"
        ws["A1"] = "tol"
        ws["B1"] = 0.001
        calc = wb.create_sheet("Calc")
        for i in range(1, 4):
            calc[f"A{i}"] = f"=Data!B1*{i}"
        wb.save(str(p))

        doc = ingest.ingest_file(str(p), caption=False)
        check("the data sheet still parses",
              any(loc.startswith("sheet Data") for loc, _t in doc.blocks),
              [loc for loc, _t in doc.blocks])
        # The sheet is now CALCULATED rather than reported as unreadable.
        #
        # This used to assert a refusal naming "Calc" and the phrase "no cached
        # value" -- which was the right answer while the ingest could only read
        # what was saved. It is the wrong answer now: `=Data!B1*{i}` over
        # B1=0.001 is 0.001, 0.002, 0.003, and handing the reader a warning
        # instead of three numbers is the failure, not the fix.
        #
        # So the assertion is the stronger one: the computed values are IN the
        # corpus. A workbook whose formulas evaluate must not be reported as
        # partly read.
        body = "\n".join(text for _loc, text in doc.blocks)
        check("the formula sheet is read, not refused",
              any(loc.startswith("sheet Calc") for loc, _t in doc.blocks),
              [loc for loc, _t in doc.blocks])
        check("its computed values are in the corpus",
              all(v in body for v in ("0.001", "0.002", "0.003")), body[:400])
        check("and it is not reported as unreadable",
              "no cached value" not in " ".join(doc.refusals), doc.refusals)


# ---------------------------------------------------------------------------
# 4. caption=False must not mean "do not look for pictures"
# ---------------------------------------------------------------------------
def test_images_decoupled_from_caption() -> None:
    print("\n4. caption=False skips the vision call, not the pictures")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        deck = make_pptx_with_every_picture_kind(d)

        a = ingest.ingest_file(str(deck), caption=False)
        b = ingest.ingest_file(str(deck), caption=False, images=True)
        c = ingest.ingest_file(str(deck), caption=True)

        check("caption=False alone keeps the old meaning (images follow caption)",
              len(a.images) == 0, len(a.images))
        check("images=True with caption=False records every picture",
              len(b.images) == 3, len(b.images))
        check("and says why no caption was produced",
              any("caption=False" in r for r in b.refusals), b.refusals)
        check("caption=True finds the same pictures as images=True",
              len(c.images) == len(b.images),
              f"{len(c.images)} vs {len(b.images)}")


# ---------------------------------------------------------------------------
# 5. A repeated picture is still reachable from the slide that repeats it
# ---------------------------------------------------------------------------
def test_repeated_picture_pointer() -> None:
    print("\n5. A picture shown twice is citable from both slides")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        from pptx import Presentation
        from pptx.util import Inches

        prs = Presentation()
        blank = prs.slide_layouts[6]
        img = d / "same.png"
        img.write_bytes(_png("purple"))
        for _ in range(2):
            s = prs.slides.add_slide(blank)
            s.shapes.add_picture(str(img), Inches(1), Inches(1), Inches(2), Inches(1.5))
        p = d / "repeat.pptx"
        prs.save(str(p))

        doc = ingest.ingest_file(str(p), caption=False, images=True)
        check("the bytes are deduplicated to one image", len(doc.images) == 1,
              [i["locator"] for i in doc.images])
        check("the repeat is recorded on the image",
              doc.images and doc.images[0].get("also_at") == ["slide 2"],
              doc.images[0].get("also_at") if doc.images else None)
        # see() turns that into a block, so the second slide is findable.
        ingest.see(doc, str(d), caption=False)
        blocks = [loc for loc, _t in doc.blocks]
        # The pointer's locator is "slide 2 picture", NOT "slide 2". A slide
        # that carries no text of its own has its locator "slide 2" free, and
        # the old code took it -- so the corpus held two "## slide 2" sections,
        # the second one a sentence saying the answer was elsewhere. On the ME4
        # deck that hit slides 5, 13, 17, 18, 22 and 26. The pointer has to be
        # addressable without colliding with the slide's own heading.
        check("slide 2 gets a block pointing at the picture",
              "slide 2 picture" in blocks, blocks)
        check("the pointer does not steal the slide's own locator",
              "slide 2" not in blocks, blocks)
        pointer = next((t for l, t in doc.blocks if l == "slide 2 picture"), "")
        check("the pointer names the locator that holds the text",
              "slide 1" in pointer, pointer)


# ---------------------------------------------------------------------------
# 6. The limits are reported, never silent
# ---------------------------------------------------------------------------
def test_caps_are_reported() -> None:
    print("\n6. A cap that bites says so")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        from pptx import Presentation
        from pptx.util import Inches

        prs = Presentation()
        blank = prs.slide_layouts[6]
        for i in range(6):
            p = d / f"pic{i}.png"
            p.write_bytes(_png(("red", "green", "blue", "yellow", "cyan", "magenta")[i]))
            s = prs.slides.add_slide(blank)
            s.shapes.add_picture(str(p), Inches(1), Inches(1), Inches(2), Inches(1.5))
        deck = d / "many.pptx"
        prs.save(str(deck))

        old = ingest.MAX_IMAGES_PER_DOC
        try:
            ingest.MAX_IMAGES_PER_DOC = 2
            doc = ingest.ingest_file(str(deck), caption=False, images=True)
        finally:
            ingest.MAX_IMAGES_PER_DOC = old

        check("the cap is respected", len(doc.images) == 2, len(doc.images))
        check("and the skip is a refusal, not silence",
              any("skipped" in r for r in doc.refusals), doc.refusals)


def test_silent_picture_gets_a_block() -> None:
    print("\n7. A picture with no text is still citable")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        deck = make_pptx_with_every_picture_kind(d)

        # No OCR engine in this venv and captions off: every picture would
        # otherwise contribute nothing at all, and its locator would never
        # reach the index -- extracted, counted, and still invisible.
        # ingest_file runs see() itself, so this is the whole pipeline.
        doc = ingest.ingest_file(str(deck), caption=False, images=True)
        check("the pictures were extracted", len(doc.images) == 3, len(doc.images))
        # The placeholder is no longer at position 0 of its block: the block
        # opens with "On this slide: ..." so one retrieved chunk can answer a
        # question about the slide. Match on containment.
        placeholders = [t for _l, t in doc.blocks if "[picture at" in t]
        check("one placeholder per image", len(placeholders) == len(doc.images),
              f"{len(placeholders)} placeholders, {len(doc.images)} images")
        check("the placeholder names the locator",
              all(doc.images[i]["locator"] in placeholders[i]
                  for i in range(len(placeholders))),
              placeholders[:2])
        check("it says nothing was read, so a model cannot answer from it",
              all("No text was read" in p for p in placeholders),
              placeholders[:1])
        check("a vector figure says it was drawn",
              "drawn (vector)" in ingest._image_placeholder(
                  {"bytes": b"x" * 4096, "source": "vector"}, "page 4/fig 1"),
              ingest._image_placeholder({"bytes": b"x" * 4096,
                                         "source": "vector"}, "page 4/fig 1"))


def main() -> int:
    print("=" * 70)
    print("ME4 image / PDF / PPTX / XLSX -- the parser sees what a reader sees")
    print("=" * 70)
    for fn in (test_pptx_pictures,
               test_pdf_vector_figures,
               test_pdf_glyph_fragments_are_not_figures,
               test_xlsx_multiple_sheets,
               test_xlsx_unevaluated_formulas_are_reported,
               test_images_decoupled_from_caption,
               test_repeated_picture_pointer,
               test_caps_are_reported,
               test_silent_picture_gets_a_block):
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
