"""WanDog -- ingestion: one file in, citable text blocks out.

ME4 plan §4. One entry point, one place that decides what a file is.

    ingest_file(path) -> Document
      Document: id, source_path, kind, text_blocks[(locator, text)], images, meta

``locator`` is the provenance key -- ``page 12`` for a PDF page, ``sheet Sales``
for a spreadsheet, ``slide 7`` for a deck, ``t=00:03:12`` for audio. Everything
downstream (chunking, citation, verification) keys off it, which is why §4.1
says to build it first: retrofitting provenance later is the expensive mistake.

The locator vocabulary is not invented here
-------------------------------------------
``toolkit.parse_document`` in OnIt emits ``page N``, ``sheet <title>``,
``table N`` and ``""``, and ``local_search`` hands those back unchanged. That is
the target, and it is reached by emitting the SAME strings, not by mapping
between two vocabularies: a citation that says "page 12" has to be resolvable
against what the index actually stored. So:

    pdf     -> "page N"        (matches OnIt)
    xlsx    -> "sheet <title>" (matches OnIt)
    docx    -> "body", "table N" (matches OnIt)
    csv     -> "sheet <name>"  (matches OnIt's spreadsheet shape)
    text    -> ""              (matches OnIt)
    pptx    -> "slide N"       (NEW -- OnIt has no pptx parser)
    image   -> "" for the file itself; "page N/img K" inside a document
    audio   -> "t=mm:ss"

Two of those are new, so ``pptx`` and ``audio`` will be indexed but their
locators are the ones this module writes. That is honest: there is no existing
vocabulary to match.

The eight stages, and why they are stages
-----------------------------------------
Only stages 3 and 4 differ by type. That is what keeps "other file types" from
becoming fifteen special cases -- §4.1's point.

    1 sniff      extension first, then magic bytes. Mismatch = refuse.
    2 unpack     archive? extract inside the jail, recurse depth<=3, guards.
    3 extract    text blocks, one per native locator.
    4 see        per image: OCR first, then a vision caption (both optional).
    5 normalise  strip control chars, collapse whitespace, drop empties, cap.
    6 write      the file stays where it is; only text is produced here.
    7 index      local_search picks it up (indexing is the server's job).
    8 report     one event per document, so the dashboard shows progress and
                 the voice loop never waits.

What this module deliberately does NOT do
-----------------------------------------
It does not index. §4.0 is explicit: one parser set feeds ``local_search``, and
a second index would diverge from the first. This module's output is written
as plain text next to the original, which is exactly what the indexer already
walks. ``local_search`` then chunks it at 1600/200 with the locators carried
onto every chunk.

It also does not own the upload allowlist any more -- well, it does now, and
``session.py`` no longer does (§2.1). One module owns "what is a document".
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import mimetypes
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# What is a document
# ---------------------------------------------------------------------------
# §4.2's matrix. The first line is what the brief requires; the rest is what a
# real folder contains.
TEXT_EXT = {".txt", ".text", ".md", ".markdown", ".rst", ".log", ".html",
            ".htm", ".xml", ".json", ".yaml", ".yml", ".ini", ".cfg", ".py"}
CSV_EXT = {".csv", ".tsv"}
PDF_EXT = {".pdf"}
DOCX_EXT = {".docx"}
PPTX_EXT = {".pptx"}
XLSX_EXT = {".xlsx", ".xlsm"}
XLS_EXT = {".xls"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tif", ".tiff"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac"}
ARCHIVE_EXT = {".zip", ".tar", ".gz", ".bz2", ".xz", ".tgz", ".7z", ".rar"}
LEGACY_EXT = {".doc", ".ppt"}          # needs LibreOffice; refused with a sentence

SUPPORTED_EXT = (TEXT_EXT | CSV_EXT | PDF_EXT | DOCX_EXT | PPTX_EXT
                 | XLSX_EXT | XLS_EXT | IMAGE_EXT | AUDIO_EXT | ARCHIVE_EXT)

# Magic-byte prefixes for the formats where the extension can lie. Not a full
# libmagic: the point is to catch "report.pdf" that is really a zip, and
# "notes.txt" that is really a PNG, because both would otherwise be parsed into
# nonsense rather than refused.
_MAGIC = {
    b"%PDF": "pdf",
    b"PK\x03\x04": "zip",              # docx/xlsx/pptx/zip all start here
    b"\x89PNG": "png",
    b"\xff\xd8\xff": "jpeg",
    b"GIF8": "gif",
    b"BM": "bmp",
    b"RIFF": "riff",                   # wav, webp
    b"ID3": "mp3",
    b"\xff\xfb": "mp3",
    b"OggS": "ogg",
    b"fLaC": "flac",
    b"7z\xbc\xaf": "7z",
    b"Rar!": "rar",
    b"\x1f\x8b": "gzip",
    b"BZh": "bzip2",
    b"\xfd7zXZ": "xz",
}

# A PDF's page text is what the model reads, so the cap is per document and it
# is reported when it bites (§4.7). 200k chars is ~50k tokens: comfortably more
# than any question needs from one file, and small enough that a 200 MB CSV
# does not become an index of itself.
MAX_DOC_CHARS = int(os.environ.get("WANDOG_INGEST_MAX_CHARS", "200000"))
# Per-sheet row cap. Matches OnIt's MAX_SHEET_ROWS so the two agree.
MAX_SHEET_ROWS = int(os.environ.get("WANDOG_INGEST_MAX_ROWS", "5000"))
# Archive guards (§4.3).
MAX_ARCHIVE_BYTES = int(os.environ.get("WANDOG_INGEST_MAX_ARCHIVE", str(2 * 1024**3)))
MAX_ARCHIVE_MEMBERS = int(os.environ.get("WANDOG_INGEST_MAX_MEMBERS", "20000"))
MAX_COMPRESSION_RATIO = float(os.environ.get("WANDOG_INGEST_MAX_RATIO", "200"))
MAX_ARCHIVE_DEPTH = 3
# Images per document that get a vision caption. A deck with 200 screenshots
# would otherwise cost 200 cloud calls (§11: "cap images per document").
MAX_IMAGES_PER_DOC = int(os.environ.get("WANDOG_INGEST_MAX_IMAGES", "24"))
# Free-space guard (§11: "a large upload fills the disk").
MIN_FREE_BYTES = int(os.environ.get("WANDOG_INGEST_MIN_FREE", str(2 * 1024**3)))


class IngestRefused(ValueError):
    """A file this module will not read, with a sentence a person can act on."""


# ---------------------------------------------------------------------------
# The Document
# ---------------------------------------------------------------------------
@dataclass
class Document:
    """One source file, parsed into citable blocks.

    ``text_blocks`` is the contract: a list of ``(locator, text)``. The moment
    a Document stops being convertible to that pair it stops being searchable
    by ``local_search``, which is the only retriever in this plan (§4.1).
    """
    source_path: str
    kind: str = ""                      # pdf | docx | xlsx | pptx | csv | text | image | audio
    blocks: list = field(default_factory=list)      # [(locator, text)]
    images: list = field(default_factory=list)      # [{"locator", "path", "bytes"}]
    meta: dict = field(default_factory=dict)
    refusals: list = field(default_factory=list)    # sentences, shown in doctor/dashboard

    @property
    def id(self) -> str:
        return hashlib.sha256(self.source_path.encode("utf-8")).hexdigest()[:16]

    @property
    def name(self) -> str:
        return os.path.basename(self.source_path)

    def text_blocks(self) -> list:
        """``(locator, text)`` pairs -- the form the index consumes."""
        return list(self.blocks)

    def total_chars(self) -> int:
        return sum(len(t) for _, t in self.blocks)

    def summary(self) -> dict:
        return {
            "file": self.name,
            "path": self.source_path,
            "kind": self.kind,
            "blocks": len(self.blocks),
            "chars": self.total_chars(),
            "images": len(self.images),
            "refusals": self.refusals,
            "meta": self.meta,
        }


# ---------------------------------------------------------------------------
# Stage 1 -- sniff
# ---------------------------------------------------------------------------
def sniff(path: str) -> str:
    """What is this file, really? Extension first, then magic bytes.

    A mismatch is a REFUSAL, not a guess (§4.1). The reason is that both
    directions of guessing are worse than saying no: parsing a zip as a PDF
    produces an exception, and parsing a PDF as text produces 50 KB of binary
    noise that the model will then be asked to cite.
    """
    p = Path(path)
    ext = p.suffix.lower()
    if ext in LEGACY_EXT:
        raise IngestRefused(
            f"{p.name}: legacy {ext} needs LibreOffice, which is not installed. "
            f"Save it as {'.docx' if ext == '.doc' else '.pptx'} and it will be "
            f"read directly.")
    if ext not in SUPPORTED_EXT:
        raise IngestRefused(
            f"{p.name}: {ext or 'no extension'} is not a type WanDog reads. "
            f"Supported: " + ", ".join(sorted(SUPPORTED_EXT)))

    try:
        with open(path, "rb") as fh:
            head = fh.read(16)
    except OSError as exc:
        raise IngestRefused(f"{p.name}: cannot read ({exc})") from exc

    kind = _MAGIC.get(head[:2]) or _MAGIC.get(head[:4]) or _MAGIC.get(head[:8])
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        kind = "riff"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        kind = "webp"

    # The zip container is the ambiguous one: .docx/.xlsx/.pptx are zips. Only
    # complain when the extension says "text-ish or pdf" but the bytes say zip.
    if kind == "zip" and ext not in (XLSX_EXT | DOCX_EXT | PPTX_EXT | ARCHIVE_EXT):
        raise IngestRefused(
            f"{p.name}: the bytes are a ZIP container but the extension is "
            f"{ext}. Refusing rather than guessing which one it is.")
    if kind == "pdf" and ext not in PDF_EXT:
        raise IngestRefused(
            f"{p.name}: the bytes are a PDF but the extension is {ext}.")
    if kind in ("png", "jpeg", "gif", "bmp", "webp") and ext not in IMAGE_EXT:
        raise IngestRefused(
            f"{p.name}: the bytes are a {kind} image but the extension is {ext}.")

    # A zip container whose extension is one of the Office formats IS that
    # format -- the container is how all three are stored, so reporting "zip"
    # would mislabel a deck as an archive. The extension decides here; the
    # magic-byte check above has already ruled out a lie.
    if kind == "zip" and ext in (XLSX_EXT | DOCX_EXT | PPTX_EXT):
        return ext.lstrip(".")
    return kind or ext.lstrip(".")


# ---------------------------------------------------------------------------
# Stage 3 -- extract, by type
# ---------------------------------------------------------------------------
def _clean(text: str) -> str:
    """Stage 5, in one place: control chars out, whitespace collapsed.

    NULs and other C0 controls are removed rather than replaced, because they
    reach the model as literal bytes and make a JSON tool result unparseable.
    """
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _extract_pdf(doc: Document, path: str, want_images: bool) -> None:
    """page N blocks from pypdf; tables and images from PyMuPDF.

    Two libraries on purpose (§4.2): pypdf's text layer is the page text, and
    PyMuPDF is the only one of the two with a table extractor. A page with no
    text layer is a scanned page -- recorded as such so the corpus does not
    look empty (§4.4), and OCR'd if tesseract is present.
    """
    from pypdf import PdfReader

    reader = PdfReader(path)
    scanned = []
    for i, page in enumerate(reader.pages, 1):
        try:
            text = _clean(page.extract_text() or "")
        except Exception as exc:                       # a broken page, not a broken file
            doc.refusals.append(f"page {i}: could not read text ({exc})")
            text = ""
        if text:
            doc.blocks.append((f"page {i}", text))
        else:
            scanned.append(i)

    doc.meta["pages"] = len(reader.pages)
    doc.meta["pages_without_text"] = scanned

    # Tables and images. PyMuPDF is imported here so a missing wheel degrades
    # to "pypdf text only" instead of failing the whole ingest.
    try:
        import pymupdf
    except ImportError:
        try:
            import fitz as pymupdf                  # the deprecated alias
        except ImportError:
            pymupdf = None

    if pymupdf is not None:
        try:
            with pymupdf.open(path) as pdf:
                for i, page in enumerate(pdf, 1):
                    try:
                        tables = page.find_tables()
                    except Exception:
                        tables = None
                    for t_i, table in enumerate(getattr(tables, "tables", []) or [], 1):
                        try:
                            rows = table.extract()
                        except Exception:
                            continue
                        body = "\n".join(
                            "\t".join("" if c is None else str(c).strip() for c in row)
                            for row in rows if any(row))
                        body = _clean(body)
                        if body:
                            doc.blocks.append((f"page {i} table {t_i}", body))
                    if want_images:
                        _pdf_page_images(doc, page, i)
        except Exception as exc:
            doc.refusals.append(f"PyMuPDF: {type(exc).__name__}: {exc}")

    # Scanned pages: OCR, if there is an engine (§4.4).
    if scanned and ocr_available():
        for i in scanned:
            text = _ocr_pdf_page(path, i)
            if text:
                doc.blocks.append((f"page {i}", text))
                doc.meta.setdefault("ocr_pages", []).append(i)


def _pdf_page_images(doc: Document, page, page_no: int) -> None:
    if len(doc.images) >= MAX_IMAGES_PER_DOC:
        return
    try:
        infos = page.get_images(full=True) or []
    except Exception:
        return
    for img_no, info in enumerate(infos, 1):
        if len(doc.images) >= MAX_IMAGES_PER_DOC:
            doc.refusals.append(
                f"page {page_no}: further images skipped (cap "
                f"{MAX_IMAGES_PER_DOC} per document)")
            return
        try:
            xref = info[0]
            pix = page.parent.extract_image(xref)
            data = pix.get("image")
            ext = pix.get("ext") or "png"
        except Exception:
            continue
        if not data or len(data) < 2048:              # bullets, rules, spacers
            continue
        doc.images.append({
            "locator": f"page {page_no}/img {img_no}",
            "bytes": data,
            "ext": ext,
            "sha256": hashlib.sha256(data).hexdigest(),
        })


def _extract_docx(doc: Document, path: str, want_images: bool) -> None:
    """body + table N, matching OnIt's vocabulary, plus inline images.

    OnIt's parser stops at paragraphs and tables. Images are added because a
    report's chart is often the answer, and a caption is citable where a live
    look at the image would not be (§3.4).
    """
    import docx

    document = docx.Document(path)
    paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    if paragraphs:
        doc.blocks.append(("body", _clean("\n".join(paragraphs))))
    for idx, table in enumerate(document.tables, 1):
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                rows.append("\t".join(cells))
        if rows:
            doc.blocks.append((f"table {idx}", _clean("\n".join(rows))))
    doc.meta["paragraphs"] = len(paragraphs)
    doc.meta["tables"] = len(document.tables)

    if want_images:
        try:
            for idx, rel in enumerate(document.part.rels.values(), 1):
                if "image" not in rel.reltype:
                    continue
                if len(doc.images) >= MAX_IMAGES_PER_DOC:
                    break
                try:
                    data = rel.target_part.blob
                except Exception:
                    continue
                if len(data) < 2048:
                    continue
                doc.images.append({
                    "locator": f"image {idx}",
                    "bytes": data,
                    "ext": (rel.target_part.partname.suffix or ".png").lstrip("."),
                    "sha256": hashlib.sha256(data).hexdigest(),
                })
        except Exception as exc:
            doc.refusals.append(f"inline images: {type(exc).__name__}: {exc}")


def _extract_pptx(doc: Document, path: str, want_images: bool) -> None:
    """slide N, with speaker notes, and picture shapes.

    New code -- OnIt has no pptx parser at all (§4.2). The notes are included
    because a lecturer's notes are usually the plain-language version of the
    slide, which is what a question is answered from.
    """
    from pptx import Presentation

    prs = Presentation(path)
    seen_images: set = set()
    for i, slide in enumerate(prs.slides, 1):
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                t = shape.text_frame.text.strip()
                if t:
                    parts.append(t)
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells]
                    if any(cells):
                        parts.append("\t".join(cells))
            if want_images and shape.shape_type == 13:      # MSO_SHAPE_TYPE.PICTURE
                try:
                    blob = shape.image.blob
                    sha = hashlib.sha256(blob).hexdigest()
                except Exception:
                    continue
                if len(blob) < 2048 or sha in seen_images:
                    continue
                if len(doc.images) >= MAX_IMAGES_PER_DOC:
                    continue
                seen_images.add(sha)
                doc.images.append({
                    "locator": f"slide {i}/img {len(doc.images) + 1}",
                    "bytes": blob,
                    "ext": (shape.image.ext or "png"),
                    "sha256": sha,
                })
        body = _clean("\n".join(parts))
        if body:
            doc.blocks.append((f"slide {i}", body))
        # Speaker notes: same slide locator, separate block, so a citation can
        # say "slide 7" without the answer having to say which half it came from.
        try:
            notes_slide = slide.notes_slide
            tf = notes_slide.notes_text_frame if notes_slide is not None else None
            notes = _clean(tf.text) if tf is not None else ""
        except Exception:
            notes = ""
        if notes:
            doc.blocks.append((f"slide {i} notes", notes))
    doc.meta["slides"] = len(prs.slides)


# A row that starts a table rather than a parameter list: the iteration header
# of a worked method, or any row whose first cell is the word "iteration".
_TABLE_HEADER = re.compile(r"^[ \t]*iteration\b", re.I)
# How many table rows go in one block. Small enough that a row is findable and
# citable, large enough that the block still reads as a table.
SHEET_TABLE_WINDOW = 25


def _sheet_blocks(title: str, numbered: list) -> list:
    """Split one sheet into a setup block and table blocks.

    Why: a worked root-finding sheet is ~7000 characters and was ONE chunk, so
    "what tolerance does the Bisection sheet use" -- four words in row 4 --
    competed against every table row in the same chunk and lost. Parameters and
    results are different questions and deserve different blocks.

    A sheet with no recognisable table header stays exactly as it was: one
    block, locator ``sheet <title>``.
    """
    if not numbered:
        return []
    head_at = None
    for i, (_row, text) in enumerate(numbered):
        if _TABLE_HEADER.match(text):
            head_at = i
            break
    if head_at is None or head_at == 0:
        body = _clean("\n".join(t for _r, t in numbered))
        return [(f"sheet {title}", _titled(title, body))]

    setup = _clean("\n".join(t for _r, t in numbered[:head_at]))
    blocks = []
    if setup:
        blocks.append((f"sheet {title}", _titled(title, setup)))

    table = numbered[head_at:]
    for start in range(0, len(table), SHEET_TABLE_WINDOW):
        window = table[start:start + SHEET_TABLE_WINDOW]
        first_row, last_row = window[0][0], window[-1][0]
        body = _clean("\n".join(t for _r, t in window))
        if body:
            blocks.append((f"sheet {title}, rows {first_row}-{last_row}",
                           _titled(title, body)))
    return blocks


def _titled(title: str, body: str) -> str:
    """Put the sheet's name at the top of its own block text.

    A slide block already contains its own title -- the deck writes "Regula-Falsi
    Method" as the first line of slide 11 -- so the words a person says are in
    the passage. A sheet block had only the numbers: the setup block for
    Regula-Falsi reads "a 1 c_old 999 / b 2 / tol 0.001 ...", and the title
    existed nowhere but the locator. Two consequences, both measured on the ME4
    sample corpus:

      * the model retrieved a table it could not identify, and had to trust the
        locator for what it was looking at;
      * "What is the iteration formula in the Regula-Falsi sheet?" ranked the
        workbook 5th, behind four deck slides, because the query's two most
        specific words -- regula, falsi -- scored zero against the sheet's text
        and only 0.5-weighted in the locator field.

    One line, so the block says what it is. The locator is unchanged, and it
    stays the citation: this is the passage becoming self-describing, not the
    locator moving into the text.
    """
    if not title or not body:
        return body
    return f"{title}\n{body}"


def _extract_xlsx(doc: Document, path: str, _want_images: bool) -> None:
    """sheet <title>, rows capped, matching OnIt exactly.

    ``data_only=True`` because a formula is not an answer -- the cached value
    is. A workbook whose formulas were never evaluated therefore reads as
    empty, which is reported rather than passed off as "no data".
    """
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet in wb.worksheets:
            numbered = []
            capped = False
            for row_num, row in enumerate(sheet.iter_rows(values_only=True), 1):
                if row_num > MAX_SHEET_ROWS:
                    capped = True
                    break
                cells = ["" if c is None else str(c).strip() for c in row]
                if any(cells):
                    numbered.append((row_num, "\t".join(cells)))
            if capped:
                doc.refusals.append(
                    f"sheet {sheet.title}: stopped at {MAX_SHEET_ROWS} rows")
            for locator, body in _sheet_blocks(sheet.title, numbered):
                doc.blocks.append((locator, body))
    finally:
        wb.close()
    doc.meta["sheets"] = [s.title for s in wb.worksheets]


def _extract_xls(doc: Document, path: str, _want_images: bool) -> None:
    """Legacy .xls via xlrd -- 100 KB against LibreOffice's 277 MB."""
    import xlrd

    book = xlrd.open_workbook(path)
    for sheet in book.sheets():
        rows = []
        for r in range(min(sheet.nrows, MAX_SHEET_ROWS)):
            cells = [str(sheet.cell_value(r, c)).strip()
                     for c in range(sheet.ncols)]
            if any(cells):
                rows.append("\t".join(cells))
        if rows:
            doc.blocks.append((f"sheet {sheet.name}",
                               _titled(sheet.name, _clean("\n".join(rows)))))
    doc.meta["sheets"] = [s.name for s in book.sheets()]


def _extract_csv(doc: Document, path: str, _want_images: bool) -> None:
    """Header + rows, quote-aware. Locator matches the spreadsheet shape."""
    raw = Path(path).read_bytes()
    text = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            doc.meta["encoding"] = enc
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise IngestRefused(f"{doc.name}: no usable text encoding found")

    delimiter = "\t" if Path(path).suffix.lower() == ".tsv" else ","
    try:
        sample = text[:4096]
        if delimiter == "," and sample.count(";") > sample.count(","):
            delimiter = ";"
    except Exception:
        pass

    rows = []
    capped = False
    for i, row in enumerate(csv.reader(io.StringIO(text), delimiter=delimiter)):
        if i >= MAX_SHEET_ROWS:
            capped = True
            break
        if any(c.strip() for c in row):
            rows.append("\t".join(c.strip() for c in row))
    if rows:
        if capped:
            doc.refusals.append(f"stopped at {MAX_SHEET_ROWS} rows")
        doc.blocks.append((f"sheet {Path(path).stem}",
                           _titled(Path(path).stem, _clean("\n".join(rows)))))
    doc.meta["rows"] = len(rows)


def _extract_text(doc: Document, path: str, _want_images: bool) -> None:
    """One block, encoding detected, locator "" -- OnIt's shape."""
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            doc.meta["encoding"] = enc
            break
        except UnicodeDecodeError:
            continue
    else:
        raise IngestRefused(f"{doc.name}: no usable text encoding found")
    body = _clean(text)
    if body:
        doc.blocks.extend(_split_problem_set(body))


# A numbered item, as a problem set writes one: "22.<tab>text" or "7. text".
# The lookahead keeps "9.81 m/s^2" from starting a block, because a decimal
# has a digit after the point and an item marker does not.
_NUMBERED_ITEM = re.compile(
    r"^[ \t]*(\d{1,3})\.[ \t]+(?=[A-Za-z\u00c0-\u024f(\[])", re.M)

# A section heading, as these problem sets write one: "I.<tab>UNIFORM MOTION
# WORD PROBLEMS." or just "CONVERSION." on its own line, all capitals.
_SECTION = re.compile(
    r"^[ \t]*(?:[IVXLC]+\.)?[ \t]*([A-Z][A-Z0-9 ()/&,'-]{7,}?)\.[ \t]?(?=[A-Z0-9(]|$)",
    re.M)

# What ends a problem. Every item in these sets closes with it, which makes it
# a better boundary than blank lines -- the blank lines are inside the answer
# space, not between items.
_FINAL_ANSWER = re.compile(r"Final Answer:", re.I)


def _split_problem_set(body: str) -> list:
    """One block per problem, with a locator that names it.

    Why this exists: a problem set parsed as a single block is one chunk of
    7000 characters competing with every other chunk for the whole file.
    Asking "how high is the Empire State Building in the King Kong problem"
    then loses to whichever chunk repeats the word "problem" most, and the
    answer -- problem 20, mid-file -- is never in the top few results. Each
    problem gets its own chunk AND a locator (``FREE FALL WORD PROBLEMS,
    problem 20``) that a docs-mode answer can cite, which is what ME4 §4.1
    asks for.

    Three shapes are handled, because the two sample problem sets use
    different ones:
      * numbered items ("22.<tab>...") -- problem sets 2 and 3
      * unnumbered items that close with "Final Answer:" -- problem set 1
      * neither -- one block, locator "", exactly as before

    Which shape applies is decided per SECTION, with the document's own shape
    as the fallback. PS 1 needs this: its VECTOR ADDITION section is four
    numbered tables, and its VECTOR WORD PROBLEMS section is five unnumbered
    items closing with "Final Answer:". A document-level decision picked
    "numbered" from the tables, so the word problems stayed one unsplit block
    and every question drawn from them retrieved the section heading instead
    of the problem -- a miss, not a ranking wobble.
    """
    numbered_total = len(_NUMBERED_ITEM.findall(body))
    answer_total = len(_FINAL_ANSWER.findall(body))
    mode = "numbered" if numbered_total >= 3 else (
        "answers" if answer_total >= 3 else "")

    sections = [(m.start(), m.group(1).strip()) for m in _SECTION.finditer(body)]
    if not sections:
        return _split_items(body, "", mode)
    blocks = []
    head = body[:sections[0][0]].strip()
    if head:
        blocks.append(("", head))
    for i, (pos, name) in enumerate(sections):
        end = sections[i + 1][0] if i + 1 < len(sections) else len(body)
        region = body[pos:end].strip()
        blocks.extend(_split_items(region, name, _section_mode(region, mode)))
    return blocks or [("", body)]


def _section_mode(region: str, fallback: str) -> str:
    """The shape THIS section has, or the document's when it has no say.

    Only a section with enough items of its own to be sure overrides the
    document. A section with two numbered tables and no "Final Answer:" is
    still numbered; a section with five "Final Answer:" items and no numbers
    is still answers.
    """
    numbered = len(_NUMBERED_ITEM.findall(region))
    answers = len(_FINAL_ANSWER.findall(region))
    if numbered >= 3 and numbered >= answers:
        return "numbered"
    if answers >= 3 and answers > numbered:
        return "answers"
    return fallback


def _split_items(region: str, section: str, mode: str) -> list:
    """Split one section by the shape the whole document was found to have."""
    if mode == "numbered":
        numbered = [(m.start(), m.group(1))
                    for m in _NUMBERED_ITEM.finditer(region)]
        if numbered:
            blocks = []
            head = region[:numbered[0][0]].strip()
            if head:
                blocks.append((section, head))
            for i, (pos, number) in enumerate(numbered):
                end = (numbered[i + 1][0] if i + 1 < len(numbered)
                       else len(region))
                piece = region[pos:end].strip()
                if piece:
                    locator = (f"{section}, problem {number}" if section
                               else f"problem {number}")
                    blocks.append((locator, piece))
            return blocks

    if mode == "answers":
        # Unnumbered: cut after each "Final Answer:", which is where an item
        # ends.
        cuts = [m.end() for m in _FINAL_ANSWER.finditer(region)]
        if cuts:
            blocks = []
            start = 0
            for n, cut in enumerate(cuts, 1):
                piece = region[start:cut].strip()
                if piece:
                    locator = (f"{section}, item {n}" if section
                               else f"item {n}")
                    blocks.append((locator, piece))
                start = cut
            tail = region[start:].strip()
            if tail:
                blocks.append((section or "", tail))
            return blocks

    return [(section, region)]


def _extract_image(doc: Document, path: str, _want_images: bool) -> None:
    """Stage 4's job, not stage 3's. Record the image; text comes from OCR
    and/or a vision caption in ``see()``.

    A standalone image gets locator ``image 1``. Leaving it "" -- which it did
    -- meant the caption landed under the locator ``description``, so a
    docs-mode answer could never say *which* image it read, and every image in
    a folder shared the same uncitable locator. Embedded images already carry
    ``page 3/img 1`` or ``slide 12/img 2`` from their parent; only a top-level
    image file needs a number of its own.
    """
    data = Path(path).read_bytes()
    doc.images.append({
        "locator": f"image {len(doc.images) + 1}",
        "bytes": data,
        "ext": Path(path).suffix.lstrip(".").lower() or "png",
        "sha256": hashlib.sha256(data).hexdigest(),
    })


def _extract_audio(doc: Document, path: str, _want_images: bool) -> None:
    """Transcript segments at t=mm:ss.

    Reuses the ASR the agent already has (§4.5): faster-whisper is in the venv
    for the whisper backend. A long file is transcribed in one pass and then
    split into ~30 s segments with their own locator, so a citation can point
    at a moment.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise IngestRefused(
            f"{doc.name}: audio needs faster-whisper, which is not installed")
    model_dir = getattr(config, "ASR_MODEL", "base")
    try:
        model = WhisperModel(model_dir, device="cpu", compute_type="int8")
        segments, info = model.transcribe(str(path), beam_size=1)
    except Exception as exc:
        raise IngestRefused(f"{doc.name}: transcription failed ({exc})") from exc
    doc.meta["duration"] = round(getattr(info, "duration", 0.0), 1)
    doc.meta["language"] = getattr(info, "language", "")
    for seg in segments:
        text = _clean(seg.text)
        if not text:
            continue
        m, s = divmod(int(seg.start), 60)
        doc.blocks.append((f"t={m:02d}:{s:02d}", text))


_EXTRACTORS = {
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
    ".pptx": _extract_pptx,
    ".xlsx": _extract_xlsx,
    ".xlsm": _extract_xlsx,
    ".xls": _extract_xls,
    ".csv": _extract_csv,
    ".tsv": _extract_csv,
}


# ---------------------------------------------------------------------------
# Stage 4 -- see (OCR first, then a vision caption)
# ---------------------------------------------------------------------------
def ocr_available() -> bool:
    """Is there a tesseract BINARY? The Python wrapper alone is not enough --
    ``pytesseract`` imports fine with no engine and then fails on every call,
    which is the "silent no-op" the plan warns about (§11)."""
    if shutil.which("tesseract"):
        return True
    return False


def _ocr_bytes(data: bytes, ext: str = "png") -> str:
    if not ocr_available():
        return ""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""
    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            return _clean(pytesseract.image_to_string(img))
    except Exception as exc:
        logger.debug("OCR failed: %s", exc)
        return ""


def _ocr_pdf_page(path: str, page_no: int) -> str:
    """Render one page and OCR it. Needs a PDF rasteriser.

    ``pdftoppm`` (poppler) is used when present because it is already on this
    machine; PyMuPDF's own rasteriser is the fallback. Without either, a
    scanned page stays text-less and the document says so.
    """
    if not ocr_available():
        return ""
    tmpdir = tempfile.mkdtemp(prefix="wandog_ocr_")
    try:
        prefix = os.path.join(tmpdir, "page")
        if shutil.which("pdftoppm"):
            subprocess.run(
                ["pdftoppm", "-f", str(page_no), "-l", str(page_no),
                 "-r", "200", "-png", path, prefix],
                check=False, capture_output=True, timeout=120)
            produced = sorted(Path(tmpdir).glob("page*.png"))
            if produced:
                return _ocr_bytes(produced[0].read_bytes())
            return ""
        try:
            import pymupdf
        except ImportError:
            try:
                import fitz as pymupdf
            except ImportError:
                return ""
        with pymupdf.open(path) as pdf:
            page = pdf[page_no - 1]
            pix = page.get_pixmap(dpi=200)
            return _ocr_bytes(pix.tobytes("png"))
    except Exception as exc:
        logger.debug("page OCR failed: %s", exc)
        return ""
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def see(doc: Document, jail_dir: str, caption: bool = True) -> None:
    """Turn each recorded image into text blocks.

    Two jobs, and §4.4 is explicit that they are distinct: OCR reads the *text*
    in an image, a vision call describes what it *shows*. Numbers, axes and
    units are what OCR cannot reach, so both run and both produce a block under
    the image's own locator.

    Skipped entirely when the startup probe says no vision (§3.5) -- and said
    so, rather than silently producing nothing.
    """
    if not doc.images:
        return
    import llm

    have_vision = False
    vision_note = ""
    if caption:
        try:
            have_vision = llm.vision_available()
            if not have_vision:
                probe = llm.probe_vision()
                vision_note = (f"vision unavailable ({probe.get('detail') or 'probe failed'}); "
                               f"OCR only")
        except Exception as exc:
            vision_note = f"vision probe failed ({exc}); OCR only"
    else:
        # caption=False is not the same as "this image had nothing in it". It
        # means the caller asked to skip the vision pass -- `--ingest-dir
        # --no-caption`, or a bulk ingest where 200 captions would cost more
        # than the demo has. Silence here is how a corpus ends up with images
        # that produced no text and no explanation, which reads exactly like a
        # parser bug. Record why, once per document.
        vision_note = ("vision captioning was not run for this file (ingest "
                       "called with caption=False); only OCR text, if any, is "
                       "searchable")
    if vision_note:
        doc.refusals.append(vision_note)

    os.makedirs(jail_dir, exist_ok=True)
    for idx, img in enumerate(doc.images, 1):
        data = img["bytes"]
        loc = img["locator"] or "image"

        ocr_text = _ocr_bytes(data, img.get("ext", "png"))
        if ocr_text:
            doc.blocks.append((f"{loc} text" if loc else "text", ocr_text))
            img["ocr_chars"] = len(ocr_text)

        if not have_vision:
            continue
        # The bytes go to a file because the vision call reads a path; the file
        # lives in the jail, so it is inside the same boundary as everything else.
        ext = img.get("ext") or "png"
        out = os.path.join(jail_dir, f"img{idx}_{img['sha256'][:8]}.{ext}")
        try:
            with open(out, "wb") as fh:
                fh.write(data)
        except OSError:
            continue
        img["path"] = out
        try:
            caption_text = llm.describe_image(out)
        except Exception as exc:
            doc.refusals.append(f"{loc}: vision call failed ({exc})")
            continue
        if caption_text:
            doc.blocks.append((f"{loc} description" if loc else "description",
                               _clean(caption_text)))
            img["caption_chars"] = len(caption_text)


# ---------------------------------------------------------------------------
# Stage 2 -- unpack (archives)
# ---------------------------------------------------------------------------
def _safe_member_path(name: str) -> Optional[str]:
    """None when a member would escape the extraction dir.

    Zip-slip is the whole reason this exists: a member named
    ``../../.ssh/authorized_keys`` extracts outside the jail on a naive
    ``extractall``. Absolute paths and any ``..`` segment are refused rather
    than sanitised -- a sanitised name is a different file than the archive
    described, and the caller deserves to know.
    """
    if not name or name.endswith("/"):
        return None
    if os.path.isabs(name) or name.startswith("\\"):
        return None
    parts = re.split(r"[\\/]+", name)
    if any(p == ".." for p in parts):
        return None
    return name


def unpack_archive(path: str, dest_dir: str, depth: int = 0) -> list:
    """Extract one archive into ``dest_dir`` and return the member paths.

    Guards (§4.3): uncompressed total, member count, compression ratio, and
    depth. Each refusal is a sentence, not an exception, so one bad member does
    not lose the whole archive.
    """
    if depth > MAX_ARCHIVE_DEPTH:
        raise IngestRefused(
            f"{os.path.basename(path)}: archives nested deeper than "
            f"{MAX_ARCHIVE_DEPTH} are not unpacked")

    ext = Path(path).suffix.lower()
    out: list = []
    refusals: list = []

    if ext in (".zip", ".7z", ".rar"):
        if ext == ".zip":
            try:
                zf = zipfile.ZipFile(path)
            except zipfile.BadZipFile as exc:
                raise IngestRefused(f"{os.path.basename(path)}: not a valid zip ({exc})")
        elif ext == ".7z":
            try:
                import py7zr
            except ImportError:
                raise IngestRefused(f"{os.path.basename(path)}: .7z needs py7zr")
            zf = py7zr.SevenZipFile(path, mode="r")
        else:
            try:
                import rarfile
            except ImportError:
                raise IngestRefused(f"{os.path.basename(path)}: .rar needs rarfile")
            zf = rarfile.RarFile(path)

        try:
            infos = zf.infolist() if hasattr(zf, "infolist") else zf.list()
            total = 0
            for info in infos:
                name = getattr(info, "filename", None) or getattr(info, "name", "")
                size = getattr(info, "file_size", 0) or 0
                csize = getattr(info, "compress_size", 0) or 0
                if len(out) + len(refusals) >= MAX_ARCHIVE_MEMBERS:
                    refusals.append(
                        f"stopped at {MAX_ARCHIVE_MEMBERS} members")
                    break
                total += size
                if total > MAX_ARCHIVE_BYTES:
                    refusals.append(
                        f"stopped: uncompressed size over "
                        f"{MAX_ARCHIVE_BYTES // (1024**3)} GB")
                    break
                if csize and size / max(csize, 1) > MAX_COMPRESSION_RATIO:
                    refusals.append(
                        f"skipped {name}: compression ratio over "
                        f"{MAX_COMPRESSION_RATIO:.0f}:1 (possible zip bomb)")
                    continue
                safe = _safe_member_path(name)
                if safe is None:
                    if name and not name.endswith("/"):
                        refusals.append(f"skipped {name}: escapes the archive folder")
                    continue
                target = os.path.join(dest_dir, safe)
                os.makedirs(os.path.dirname(target) or dest_dir, exist_ok=True)
                try:
                    if ext == ".zip":
                        with zf.open(info) as src, open(target, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                    else:
                        zf.extract(info, dest_dir)
                        if not os.path.exists(target):
                            found = list(Path(dest_dir).rglob(os.path.basename(safe)))
                            target = str(found[0]) if found else target
                except Exception as exc:
                    refusals.append(f"skipped {name}: {exc}")
                    continue
                out.append(target)
        finally:
            try:
                zf.close()
            except Exception:
                pass
    elif ext in (".tar", ".tgz", ".gz", ".bz2", ".xz"):
        mode = "r:*"
        try:
            tf = tarfile.open(path, mode)
        except tarfile.TarError as exc:
            raise IngestRefused(f"{os.path.basename(path)}: not a valid tar ({exc})")
        try:
            total = 0
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                if len(out) + len(refusals) >= MAX_ARCHIVE_MEMBERS:
                    refusals.append(f"stopped at {MAX_ARCHIVE_MEMBERS} members")
                    break
                total += member.size
                if total > MAX_ARCHIVE_BYTES:
                    refusals.append(
                        f"stopped: uncompressed size over "
                        f"{MAX_ARCHIVE_BYTES // (1024**3)} GB")
                    break
                safe = _safe_member_path(member.name)
                if safe is None:
                    refusals.append(f"skipped {member.name}: escapes the archive folder")
                    continue
                target = os.path.join(dest_dir, safe)
                os.makedirs(os.path.dirname(target) or dest_dir, exist_ok=True)
                try:
                    src = tf.extractfile(member)
                    if src is None:
                        continue
                    with src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                except Exception as exc:
                    refusals.append(f"skipped {member.name}: {exc}")
                    continue
                out.append(target)
        finally:
            tf.close()
    else:
        raise IngestRefused(f"{os.path.basename(path)}: not an archive")

    if refusals:
        logger.info("archive %s: %d refusal(s): %s", os.path.basename(path),
                    len(refusals), "; ".join(refusals[:3]))
    return out, refusals


# ---------------------------------------------------------------------------
# The entry point
# ---------------------------------------------------------------------------
def ingest_file(path: str, *, jail_dir: Optional[str] = None,
                caption: bool = True) -> Document:
    """One file -> one Document. The only entry point (§4.1).

    Raises ``IngestRefused`` for a file that will not be read, with a sentence
    a person can act on. A partially readable file returns a Document whose
    ``refusals`` list says what was skipped -- never a silent partial.
    """
    doc = Document(source_path=str(path))
    kind = sniff(path)
    doc.kind = kind
    ext = Path(path).suffix.lower()
    doc.meta["size"] = os.path.getsize(path)

    if ext in ARCHIVE_EXT or kind in ("gzip", "bzip2", "xz"):
        # Archives are handled by ingest_paths, which owns the recursion. A
        # direct call is a mistake worth reporting rather than half-doing.
        raise IngestRefused(
            f"{doc.name}: archives are unpacked by ingest_paths(), not ingested "
            f"directly")

    extractor = _EXTRACTORS.get(ext)
    if extractor is None:
        if ext in IMAGE_EXT:
            extractor = _extract_image
        elif ext in AUDIO_EXT:
            extractor = _extract_audio
        elif ext in TEXT_EXT:
            extractor = _extract_text
        else:
            raise IngestRefused(f"{doc.name}: no extractor for {ext}")

    if extractor is _extract_pdf:
        try:
            extractor(doc, str(path), caption)
        except IngestRefused:
            raise
        except Exception as exc:
            # A corrupt or truncated PDF raises from deep inside pypdf, and the
            # message names neither the file nor the reason a person can act on
            # ("Stream has ended unexpectedly"). Wrap it so the caller gets a
            # sentence -- §4.1's rule that a refusal is a sentence, not a
            # traceback.
            raise IngestRefused(
                f"{doc.name}: could not be read as a PDF "
                f"({type(exc).__name__}: {exc}). It may be truncated or "
                f"password-protected.") from exc
    else:
        try:
            extractor(doc, str(path), caption)
        except IngestRefused:
            raise
        except Exception as exc:
            raise IngestRefused(
                f"{doc.name}: could not be read as {doc.kind} "
                f"({type(exc).__name__}: {exc})") from exc

    # Stage 5's per-document cap, and it is reported when it bites.
    total = 0
    capped_blocks = []
    for loc, text in doc.blocks:
        if total + len(text) > MAX_DOC_CHARS:
            room = max(0, MAX_DOC_CHARS - total)
            if room > 200:
                capped_blocks.append((loc, text[:room]))
                total += room
            doc.refusals.append(
                f"text capped at {MAX_DOC_CHARS} chars; the rest of {doc.name} "
                f"is not searchable")
            break
        capped_blocks.append((loc, text))
        total += len(text)
    doc.blocks = capped_blocks

    # Stage 4, for every format that carries images.
    if doc.images:
        see(doc, jail_dir or os.path.dirname(str(path)), caption=caption)

    doc.meta["chars"] = doc.total_chars()
    return doc


def ingest_paths(paths: Iterable[str], *, jail_dir: Optional[str] = None,
                 caption: bool = True,
                 on_document: Optional[Callable] = None) -> list:
    """Many files (and archives) -> many Documents.

    Archives recurse here rather than in ``ingest_file`` so the depth counter
    and the extracted-files lifetime live in one place. ``on_document`` is the
    stage-8 hook: it is called once per document so the caller can emit a
    progress event, and it is called for refusals too.
    """
    docs: list = []
    for path in paths:
        path = str(path)
        ext = Path(path).suffix.lower()
        if ext in ARCHIVE_EXT:
            tmpdir = tempfile.mkdtemp(prefix="wandog_unpack_")
            try:
                members, refusals = unpack_archive(path, tmpdir)
                parent = Document(source_path=path)
                parent.kind = "archive"
                parent.meta["members"] = len(members)
                parent.refusals.extend(refusals)
                if on_document:
                    on_document(parent)
                for member in members:
                    m_ext = Path(member).suffix.lower()
                    if m_ext in ARCHIVE_EXT:
                        docs.extend(ingest_paths([member], jail_dir=tmpdir,
                                                 caption=caption,
                                                 on_document=on_document))
                        continue
                    try:
                        d = ingest_file(member, jail_dir=tmpdir, caption=caption)
                    except IngestRefused as exc:
                        skipped = Document(source_path=member)
                        skipped.kind = "skipped"
                        skipped.refusals.append(str(exc))
                        if on_document:
                            on_document(skipped)
                        continue
                    # The locator must name the archive the member came from,
                    # or a citation from inside a zip is unresolvable.
                    d.meta["archive"] = os.path.basename(path)
                    docs.append(d)
                    if on_document:
                        on_document(d)
            except IngestRefused as exc:
                bad = Document(source_path=path)
                bad.kind = "skipped"
                bad.refusals.append(str(exc))
                if on_document:
                    on_document(bad)
            finally:
                # The extracted copy is a temp dir inside the jail; the
                # documents' text is already out, so the bytes can go.
                shutil.rmtree(tmpdir, ignore_errors=True)
            continue

        try:
            doc = ingest_file(path, jail_dir=jail_dir, caption=caption)
        except IngestRefused as exc:
            doc = Document(source_path=path)
            doc.kind = "skipped"
            doc.refusals.append(str(exc))
        docs.append(doc)
        if on_document:
            on_document(doc)
    return docs


# ---------------------------------------------------------------------------
# Stage 6/7 -- write the text where the indexer will walk it
# ---------------------------------------------------------------------------
def write_text_corpus(docs: Iterable[Document], dest_dir: str,
                      on_event: Optional[Callable] = None) -> list:
    """Write each document's blocks as one .md beside its original.

    Why a text file and not a call into the index: §4.0. ``local_search`` walks
    its corpus directory and parses ``.md`` with ``_parse_text``, so a
    ``<name>.md`` in the corpus directory IS indexed, with locators preserved
    as ``## page 12`` headings. That is one ingest path, not two, and it
    survives a restart with no extra state.

    The heading is what carries the locator onto every chunk: OnIt's
    ``_parse_text`` returns one block with location ``""``, so the page markers
    have to live in the TEXT. They do, as ``## page 12``, and a citation can
    quote that.
    """
    os.makedirs(dest_dir, exist_ok=True)
    written = []
    for doc in docs:
        if not doc.blocks:
            continue
        stem = Path(doc.name).stem or "document"
        # A stable, collision-free name: the source stem plus a short hash of
        # the full path, so two "report.pdf" from different folders do not
        # overwrite each other's text.
        out_name = f"{_safe_stem(stem)}--{doc.id[:8]}.md"
        out_path = os.path.join(dest_dir, out_name)
        lines = [
            f"# {doc.name}",
            "",
            f"Source: {doc.source_path}",
            f"Type: {doc.kind}",
        ]
        if doc.meta.get("archive"):
            lines.append(f"Archive: {doc.meta['archive']}")
        # §4.6 rule 3: the origin URL is recorded so provenance survives. It has
        # to be written HERE, into the text, not only kept on the Document --
        # the corpus .md is what local_search indexes, so an origin that lives
        # only in memory is an origin no citation can ever name. Measured: a
        # file fetched from example.com produced a document with
        # meta["origin"] set and a corpus file with no trace of it.
        if doc.meta.get("origin"):
            lines.append(f"Origin: {doc.meta['origin']}")
        lines.append("")
        for loc, text in doc.blocks:
            if loc:
                lines += [f"## {loc}", "", text, ""]
            else:
                lines += [text, ""]
        try:
            Path(out_path).write_text("\n".join(lines), encoding="utf-8")
        except OSError as exc:
            logger.warning("could not write %s: %s", out_path, exc)
            continue
        written.append(out_path)
        if on_event:
            # The event name is passed positionally into the FIRST parameter of
            # whatever callback the caller supplied. That parameter must not be
            # named anything a document summary can carry: ``doc.summary()`` has
            # a "kind" key (the document type), and a callback declared as
            # ``on_event(kind, **fields)`` therefore raised
            #
            #   TypeError: got multiple values for argument 'kind'
            #
            # on the FIRST document of every ingest. IngestWorker used exactly
            # that signature, so no dashboard upload had ever completed -- the
            # worker caught the TypeError as a generic failure, emitted
            # ingest_failed, and the corpus stayed empty. Hence "I can't see the
            # file" even after a quarter of an hour.
            on_event("ingest_document", **doc.summary())
    return written


def _safe_stem(stem: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._ -]", "_", stem).strip()
    stem = re.sub(r"\s+", "_", stem)
    return (stem or "document")[:80]


# ---------------------------------------------------------------------------
# The bulk entry point: a folder, a zip, or one file
# ---------------------------------------------------------------------------
def ingest_dir(path: str, *, corpus_dir: str, jail_dir: Optional[str] = None,
               caption: bool = True,
               on_event: Optional[Callable] = None) -> dict:
    """Ingest a folder (or one file, or one archive) into ``corpus_dir``.

    This is what ``--ingest-dir`` calls and what the dashboard's upload calls,
    so there is one code path for both (§4.3: bulk is the biggest usability gap
    in ``file-upload``).

    Free space is checked before anything is written (§11), because a 200 MB
    upload on an 8 GB card is the one failure that cannot be undone by retrying.
    """
    src = Path(path).expanduser()
    if not src.exists():
        raise IngestRefused(f"{path}: no such file or folder")

    needed = MIN_FREE_BYTES
    if src.is_file():
        needed = max(needed, src.stat().st_size * 2)
    free = shutil.disk_usage(str(src.parent)).free
    if free < needed:
        raise IngestRefused(
            f"only {free / 1024**3:.1f} GB free; need {needed / 1024**3:.1f} GB "
            f"before ingesting (the file plus room to work)")

    if src.is_dir():
        candidates = []
        for root, _dirs, files in os.walk(src):
            for f in sorted(files):
                p = os.path.join(root, f)
                if Path(p).suffix.lower() in SUPPORTED_EXT:
                    candidates.append(p)
        skipped_unsupported = 0
    else:
        candidates = [str(src)]
        skipped_unsupported = 0

    started = time.time()
    # ``on_document`` and ``on_event`` are two different protocols and must not
    # share a callback. ingest_paths calls ``on_document(doc)`` with a Document
    # OBJECT as the only argument; write_text_corpus calls
    # ``on_event("ingest_document", **doc.summary())`` with an event NAME.
    #
    # Passing ``on_event`` straight through as ``on_document`` meant the
    # callback was handed a Document where it expected a string. With the old
    # signature ``on_event(kind, **fields)`` that silently made the event kind a
    # Document repr -- which then went into the event log, and (once the ingest
    # notice existed) into the model's context. The progress event is the
    # adapter's job, so it is spelled out here instead.
    def _on_document(doc) -> None:
        if on_event is None:
            return
        try:
            on_event("ingest_parsed",
                     file=getattr(doc, "name", "") or "",
                     kind=getattr(doc, "kind", "") or "",
                     blocks=len(getattr(doc, "blocks", []) or []))
        except Exception as exc:  # noqa: BLE001
            logger.debug("progress event failed: %s", exc)

    docs = ingest_paths(candidates, jail_dir=jail_dir, caption=caption,
                        on_document=_on_document)
    written = write_text_corpus(docs, corpus_dir, on_event=on_event)

    return {
        "source": str(src),
        "files_seen": len(candidates),
        "documents": len(docs),
        "indexed_files": len(written),
        "blocks": sum(len(d.blocks) for d in docs),
        "chars": sum(d.total_chars() for d in docs),
        "images": sum(len(d.images) for d in docs),
        "refused": [d.summary() for d in docs if d.kind == "skipped" or d.refusals],
        "corpus_dir": corpus_dir,
        "elapsed": round(time.time() - started, 2),
        "written": written,
        "unsupported_skipped": skipped_unsupported,
    }
