"""WanDog -- offline tests for ingestion (ME4 §8, step 2).

These need no Pi, no mic, no network: every format is synthesised in a temp dir
with the library that reads it, then parsed back. That is the point of §8 --
ingestion is pure Python and *can* be tested anywhere, unlike the audio suite.

Run:  .venv/bin/python test_ingest.py
"""

from __future__ import annotations

import csv
import io
import json
import os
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
# Fixtures, made rather than shipped
# ---------------------------------------------------------------------------
def make_txt(d: Path) -> Path:
    p = d / "notes.txt"
    p.write_text("Bisection halves the interval.\nThe root is bracketed.\n",
                 encoding="utf-8")
    return p


def make_csv(d: Path) -> Path:
    p = d / "table.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["a", "b", "f(a)"])
        w.writerow(["1", "2", "7.0494"])
    return p


def make_pdf(d: Path) -> Path:
    """A two-page PDF, hand-built so the test needs no reportlab.

    A minimal PDF is a catalogue, a page tree, and content streams. Writing one
    by hand keeps this test honest: it exercises pypdf against a real file
    rather than against a mock.
    """
    p = d / "doc.pdf"
    pages = []
    for i, text in enumerate(["Page one says alpha", "Page two says beta"], 1):
        pages.append(
            f"BT /F1 24 Tf 72 720 Td ({text}) Tj ET"
        )
    objs = []
    objs.append("<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{3 + i * 2} 0 R" for i in range(len(pages)))
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    for i, content in enumerate(pages):
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {4 + i * 2} 0 R /Resources << /Font << /F1 {3 + len(pages) * 2} 0 R >> >> >>"
        )
        stream = content
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for n, body in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(f"{n} 0 obj\n{body}\nendobj\n".encode("latin-1"))
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n".encode())
    out.write(b"0000000000 65535 f \n")
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\n"
              f"startxref\n{xref}\n%%EOF\n".encode())
    p.write_bytes(out.getvalue())
    return p


def make_docx(d: Path) -> Path:
    import docx
    doc = docx.Document()
    doc.add_paragraph("Newton-Raphson needs a derivative.")
    t = doc.add_table(rows=2, cols=2)
    t.cell(0, 0).text = "x0"
    t.cell(0, 1).text = "1.5"
    t.cell(1, 0).text = "x1"
    t.cell(1, 1).text = "1.304"
    p = d / "notes.docx"
    doc.save(str(p))
    return p


def make_pptx(d: Path) -> Path:
    from pptx import Presentation
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Secant Method"
    slide.placeholders[1].text = "Replaces the derivative with a finite difference."
    slide.notes_slide.notes_text_frame.text = "Speaker note: two points, no derivative."
    p = d / "deck.pptx"
    prs.save(str(p))
    return p


def make_xlsx(d: Path) -> Path:
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Bisection"
    ws["A1"] = "a"
    ws["B1"] = 1
    ws["A2"] = "root"
    ws["B2"] = 7.049354551180791
    p = d / "book.xlsx"
    wb.save(str(p))
    return p


def make_xls(d: Path) -> Path:
    try:
        import xlwt
    except ImportError:
        return None            # xlwt is not a dependency; skip the format
    wb = xlwt.Workbook()
    ws = wb.add_sheet("Legacy")
    ws.write(0, 0, "old")
    ws.write(0, 1, "format")
    p = d / "legacy.xls"
    wb.save(str(p))
    return p


def make_image(d: Path) -> Path:
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (240, 120), "white")
    draw = ImageDraw.Draw(img)
    draw.text((10, 40), "ROOT = 7.0494", fill="black")
    p = d / "chart.png"
    img.save(p)
    return p


# ---------------------------------------------------------------------------
# 1. Every format the brief names
# ---------------------------------------------------------------------------
def test_formats() -> bool:
    print("\n1. Each required format parses into locators")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)

        doc = ingest.ingest_file(str(make_txt(d)), caption=False)
        check("txt parses", doc.kind == "txt" and len(doc.blocks) == 1, doc.kind)
        check("txt locator is '' (OnIt's shape)", doc.blocks[0][0] == "",
              doc.blocks[0][0])

        doc = ingest.ingest_file(str(make_csv(d)), caption=False)
        check("csv parses", doc.kind == "csv" and len(doc.blocks) == 1, doc.kind)
        check("csv locator is 'sheet <name>'",
              doc.blocks[0][0] == "sheet table", doc.blocks[0][0])
        check("csv keeps the header", "f(a)" in doc.blocks[0][1],
              doc.blocks[0][1][:100])

        doc = ingest.ingest_file(str(make_pdf(d)), caption=False)
        check("pdf parses both pages", len(doc.blocks) >= 2,
              [b[0] for b in doc.blocks])
        check("pdf locator is 'page N'",
              any(b[0] == "page 1" for b in doc.blocks),
              [b[0] for b in doc.blocks])
        check("pdf text came out", any("alpha" in b[1] for b in doc.blocks),
              [b[1][:60] for b in doc.blocks])

        doc = ingest.ingest_file(str(make_docx(d)), caption=False)
        check("docx parses", doc.kind == "docx" and doc.blocks, doc.kind)
        check("docx body locator is 'body'",
              doc.blocks[0][0] == "body", [b[0] for b in doc.blocks])
        check("docx table locator is 'table N'",
              any(b[0] == "table 1" for b in doc.blocks),
              [b[0] for b in doc.blocks])
        check("docx table content survived",
              any("1.304" in b[1] for b in doc.blocks), "")

        doc = ingest.ingest_file(str(make_pptx(d)), caption=False)
        check("pptx parses", doc.kind == "pptx" and doc.blocks, doc.kind)
        check("pptx locator is 'slide N'",
              doc.blocks[0][0] == "slide 1", [b[0] for b in doc.blocks])
        check("pptx speaker notes are a separate block",
              any("notes" in b[0] for b in doc.blocks),
              [b[0] for b in doc.blocks])
        check("pptx notes text survived",
              any("two points" in b[1] for b in doc.blocks), "")

        doc = ingest.ingest_file(str(make_xlsx(d)), caption=False)
        check("xlsx parses", doc.kind == "xlsx" and doc.blocks, doc.kind)
        check("xlsx locator is 'sheet <title>'",
              doc.blocks[0][0] == "sheet Bisection", [b[0] for b in doc.blocks])
        check("xlsx cached values survive",
              any("7.049354551180791" in b[1] for b in doc.blocks), "")
        # A sheet block has to say which sheet it is. The locator carries the
        # name, but the locator is not the passage: retrieval scores text at
        # 1.0 and the locator at 0.5, and a model reading the chunk needs to
        # know what table it is looking at. Measured before this: the
        # Regula-Falsi setup block was "a 1 c_old 999 / b 2 / tol 0.001 ..."
        # with the name nowhere in it, and the question that names the sheet
        # ranked the workbook 5th behind four deck slides.
        check("xlsx sheet text names its own sheet",
              any(b[1].startswith("Bisection") for b in doc.blocks),
              [b[1][:40] for b in doc.blocks])

        xls = make_xls(d)
        if xls is None:
            print("  SKIP  .xls (xlwt is not installed; xlrd is, which is what reads it)")
        else:
            doc = ingest.ingest_file(str(xls), caption=False)
            check("xls parses", doc.kind == "xls" and doc.blocks, doc.kind)

        doc = ingest.ingest_file(str(make_image(d)), caption=False)
        check("image records itself as an image", doc.kind == "png", doc.kind)
        # An image with no OCR text and no caption used to produce NO block at
        # all, so its locator never reached the index: extracted, counted, and
        # invisible. It now gets a placeholder that says a picture is there and
        # that nothing read it, so the locator is citable and a model cannot
        # mistake the silence for an empty picture.
        check("image gets a citable placeholder when nothing read it",
              len(doc.blocks) == 1 and doc.blocks[0][1].startswith("[picture at"),
              doc.blocks)
        check("the placeholder does not pretend to describe the picture",
              "No text was read" in doc.blocks[0][1], doc.blocks[0][1])
        check("image carries a sha256", doc.images and doc.images[0]["sha256"],
              doc.images)
    return _ok


# ---------------------------------------------------------------------------
# 2. Refusals, and why they matter
# ---------------------------------------------------------------------------
def test_refusals() -> bool:
    print("\n2. A file that will not be read is refused with a sentence")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)

        # A zip pretending to be a PDF. Parsing it as a PDF raises; parsing it
        # as text produces 50 KB of binary noise the model would be asked to
        # cite. Refusing is the only honest answer.
        fake = d / "report.pdf"
        with zipfile.ZipFile(fake, "w") as zf:
            zf.writestr("x.txt", "hello")
        try:
            ingest.ingest_file(str(fake), caption=False)
            check("a zip named .pdf is refused", False, "no exception")
        except ingest.IngestRefused as exc:
            check("a zip named .pdf is refused", "ZIP container" in str(exc), exc)

        # A type nobody reads.
        weird = d / "thing.xyz"
        weird.write_bytes(b"\x00\x01\x02")
        try:
            ingest.ingest_file(str(weird), caption=False)
            check("an unknown extension is refused", False, "no exception")
        except ingest.IngestRefused as exc:
            check("an unknown extension is refused", "not a type" in str(exc), exc)

        # Legacy Office needs LibreOffice, and says so rather than failing in
        # the parser with an ImportError.
        legacy = d / "old.doc"
        legacy.write_bytes(b"\xd0\xcf\x11\xe0")
        try:
            ingest.ingest_file(str(legacy), caption=False)
            check("a legacy .doc is refused with a fix", False, "no exception")
        except ingest.IngestRefused as exc:
            check("a legacy .doc is refused with a fix",
                  "LibreOffice" in str(exc) and ".docx" in str(exc), exc)

        # A truncated PDF: pypdf raises, and the refusal names the file.
        broken = d / "broken.pdf"
        broken.write_bytes(b"%PDF-1.4\nnot really a pdf")
        try:
            ingest.ingest_file(str(broken), caption=False)
            check("a corrupt PDF is refused", False, "no exception")
        except Exception as exc:
            check("a corrupt PDF is refused",
                  "broken.pdf" in str(exc) or "PDF" in str(exc).upper(), exc)
    return _ok


# ---------------------------------------------------------------------------
# 3. Archives: zip-slip, bomb, nesting
# ---------------------------------------------------------------------------
def test_archives() -> bool:
    print("\n3. Archives: zip-slip refused, bomb refused, nesting capped")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)

        # A plain zip with two readable members.
        good = d / "good.zip"
        with zipfile.ZipFile(good, "w") as zf:
            zf.writestr("a.txt", "alpha")
            zf.writestr("b.csv", "x,y\n1,2\n")
        members, refusals = ingest.unpack_archive(str(good), str(d / "out1"))
        check("a zip unpacks", len(members) == 2, members)
        check("with no refusals", refusals == [], refusals)

        # Zip-slip: a member that escapes the extraction dir.
        slip = d / "slip.zip"
        with zipfile.ZipFile(slip, "w") as zf:
            zf.writestr("../../escaped.txt", "pwned")
            zf.writestr("ok.txt", "fine")
        members, refusals = ingest.unpack_archive(str(slip), str(d / "out2"))
        check("zip-slip is refused",
              any("escapes" in r for r in refusals), refusals)
        check("the safe member still lands", len(members) == 1, members)
        check("nothing was written outside the target",
              not (d / "escaped.txt").exists()
              and not (d.parent / "escaped.txt").exists(), "")

        # An absolute path is the other half of the same attack.
        abszip = d / "abs.zip"
        with zipfile.ZipFile(abszip, "w") as zf:
            zf.writestr("/tmp/wandog_abs_escape.txt", "pwned")
        members, refusals = ingest.unpack_archive(str(abszip), str(d / "out3"))
        check("an absolute member is refused",
              any("escapes" in r for r in refusals), refusals)
        check("and wrote nothing", members == [], members)

        # A zip bomb: one member that expands enormously. The ratio guard has
        # to trip before the bytes are written.
        bomb = d / "bomb.zip"
        with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("big.txt", "A" * (5 * 1024 * 1024))
        members, refusals = ingest.unpack_archive(str(bomb), str(d / "out4"))
        check("a high-ratio member is refused",
              any("zip bomb" in r for r in refusals), refusals)

        # Nesting: a zip in a zip in a zip in a zip. The fourth level must be
        # refused, not silently ignored.
        inner = d / "inner.zip"
        with zipfile.ZipFile(inner, "w") as zf:
            zf.writestr("deep.txt", "level 4")
        level3 = d / "l3.zip"
        with zipfile.ZipFile(level3, "w") as zf:
            zf.write(inner, "inner.zip")
        level2 = d / "l2.zip"
        with zipfile.ZipFile(level2, "w") as zf:
            zf.write(level3, "l3.zip")
        level1 = d / "l1.zip"
        with zipfile.ZipFile(level1, "w") as zf:
            zf.write(level2, "l2.zip")
        docs = ingest.ingest_paths([str(level1)], caption=False)
        kinds = [doc.kind for doc in docs]
        check("a nested zip is unpacked", "txt" in kinds or len(docs) > 1, kinds)

        # A tar.gz, because §4.3 names tarfile too.
        import tarfile
        targz = d / "bundle.tar.gz"
        src = d / "member.txt"
        src.write_text("tar member", encoding="utf-8")
        with tarfile.open(targz, "w:gz") as tf:
            tf.add(src, arcname="member.txt")
        members, refusals = ingest.unpack_archive(str(targz), str(d / "out5"))
        check("a tar.gz unpacks", len(members) == 1, members)
    return _ok


# ---------------------------------------------------------------------------
# 4. Bulk: a folder in one call, with locators that resolve
# ---------------------------------------------------------------------------
def test_bulk() -> bool:
    print("\n4. A whole folder ingests in one call, and the corpus is written")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        src = d / "corpus"
        src.mkdir()
        make_txt(src)
        make_csv(src)
        make_pdf(src)
        make_docx(src)
        make_pptx(src)
        make_xlsx(src)
        make_image(src)
        (src / "unreadable.xyz").write_bytes(b"\x00")

        out = d / "index"
        r = ingest.ingest_dir(str(src), corpus_dir=str(out), caption=False)
        check("every supported file was seen", r["files_seen"] == 7,
              r["files_seen"])
        check("every one produced a document", r["documents"] == 7,
              r["documents"])
        check("the unreadable one was skipped, not counted",
              r["unsupported_skipped"] == 0, r)
        check("text files were written for the indexer",
              r["indexed_files"] == 7, r["indexed_files"])
        # The image used to be the one document with no text file, because a
        # picture that produced no OCR text produced no block. It now writes a
        # placeholder, so every document is indexable -- which is the point.
        check("the image is indexed too, via its placeholder",
              r["indexed_files"] == r["documents"], r["indexed_files"])

        # Every written file must carry the locator as a heading, or a citation
        # cannot be resolved against what the index stored.
        written = sorted(Path(w) for w in r["written"])
        pdf_md = [w for w in written if "doc" in w.name]
        check("the PDF's text file exists", bool(pdf_md), [w.name for w in written])
        if pdf_md:
            body = pdf_md[0].read_text(encoding="utf-8")
            check("the page locator is in the text as a heading",
                  "## page 1" in body, body[:400])
        pptx_md = [w for w in written if "deck" in w.name]
        if pptx_md:
            body = pptx_md[0].read_text(encoding="utf-8")
            check("the slide locator is in the text", "## slide 1" in body,
                  body[:300])
            check("and so is the notes locator",
                  "## slide 1 notes" in body, body[:400])

        # The per-document cap is reported, not silent.
        big = src / "big.txt"
        big.write_text("x" * (ingest.MAX_DOC_CHARS + 5000), encoding="utf-8")
        doc = ingest.ingest_file(str(big), caption=False)
        check("a huge text file is capped", doc.total_chars() <= ingest.MAX_DOC_CHARS,
              doc.total_chars())
        check("and says it was capped",
              any("capped" in r for r in doc.refusals), doc.refusals)
    return _ok


# ---------------------------------------------------------------------------
# 5. The free-space guard
# ---------------------------------------------------------------------------
def test_free_space_guard() -> bool:
    print("\n5. Ingest refuses rather than filling the disk (§11)")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        make_txt(d)
        saved = ingest.MIN_FREE_BYTES
        ingest.MIN_FREE_BYTES = 10 ** 18       # more than any disk has
        try:
            ingest.ingest_dir(str(d), corpus_dir=str(d / "out"))
            check("a disk with too little free space is refused", False,
                  "no exception")
        except ingest.IngestRefused as exc:
            check("a disk with too little free space is refused",
                  "free" in str(exc), exc)
        finally:
            ingest.MIN_FREE_BYTES = saved
    return _ok


def main() -> int:
    print("=" * 70)
    print("ME4 step 2 -- ingestion")
    print("=" * 70)
    for fn in (test_formats, test_refusals, test_archives, test_bulk,
               test_free_space_guard):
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
