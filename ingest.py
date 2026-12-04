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
import datetime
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
import graphlite
import sheetgrid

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

# The file that marks a directory as THIS module's own picture output.
#
# ``ingest_file`` writes extracted pictures to ``<jail>/images/``, and a jail is
# routinely the folder being ingested (the dashboard uploads into the session
# jail; ``me4_qa`` passes ``jail_dir=corpus``). So the next walk of that folder
# found the 53 pictures it had just written, ingested each as a document of its
# own, and produced 395 chunks from a corpus that is 169 clean -- measured on
# ``me4_sample_data/``, where the nested ``me4_sample_data/images/`` had been
# re-read as 53 separate documents.
#
# A NAME cannot decide this: a user is entitled to a folder called ``images``
# holding 53 real photographs, and skipping it would silently lose them. So the
# writer marks its own output and the walk skips only a marked directory.
#
# The marker lives BESIDE ``images/``, not inside it. Inside, every reader that
# globs that directory counts it as a picture -- measured: five caption tests
# failed with "assert 5 == 4", the fifth file being the marker. A directory of
# pictures should contain only pictures.
IMAGE_DIR_MARKER = ".wandog-extracted-images"

# The marker's name inside a jail: "<jail>/.wandog-extracted-images" names the
# directory "<jail>/images" as this module's output.
def _marker_path(jail_dir: str) -> str:
    return os.path.join(jail_dir, IMAGE_DIR_MARKER)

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
# is reported when it bites (§4.7).
#
# 200k was measured wrong on the ME4 workbook: the file's own text is 351,668
# chars over 10 sheets, so the cap cut it at sheet "Inventory" and the four
# sheets after it -- Categories, Suppliers, Deliveries, Sales Analysis, Reorder
# Report, Cycle Count, Field Guide -- were never searchable. The agent was then
# asked "which category earns the most" and correctly said the file did not say.
#
# 2,000,000 chars is ~500k tokens, which is past any single-document question
# and still bounded: the cap exists so that a 200 MB CSV does not become an
# index of itself, and at 2M that is still true. 0 disables it entirely.
MAX_DOC_CHARS = int(os.environ.get("WANDOG_INGEST_MAX_CHARS", "2000000"))
# Per-sheet row cap. Matches OnIt's MAX_SHEET_ROWS so the two agree.
#
# 5,000 rows was a guess at "no real sheet is bigger"; the ME4 Inventory sheet
# is 1,556 rows and Mighty Mart's is 1,396, so it never bit -- but a 20,000-row
# export would have been silently cut at a quarter of itself. 200,000 is above
# the point where a sheet is a database rather than a sheet.
MAX_SHEET_ROWS = int(os.environ.get("WANDOG_INGEST_MAX_ROWS", "200000"))
# Archive guards (§4.3).
MAX_ARCHIVE_BYTES = int(os.environ.get("WANDOG_INGEST_MAX_ARCHIVE", str(2 * 1024**3)))
MAX_ARCHIVE_MEMBERS = int(os.environ.get("WANDOG_INGEST_MAX_MEMBERS", "20000"))
MAX_COMPRESSION_RATIO = float(os.environ.get("WANDOG_INGEST_MAX_RATIO", "200"))
MAX_ARCHIVE_DEPTH = 3
# Images per document that get a vision caption. A deck with 200 screenshots
# would otherwise cost 200 cloud calls (§11: "cap images per document").
#
# 60, not 24, and the difference is not a matter of taste. The cap is applied
# in slide order, so when it bites it does not thin a deck evenly -- it cuts
# the tail off. Measured on the ME4 deck (38 slides, 34 of them carrying a
# picture, 52 pictures over the 2048-byte floor): at 24 the pictures of slides
# 23 through 38 were dropped entirely, so 15 slides went from "has a figure"
# to "no figure" with no gap in the text to show it. That is the reported bug
# -- "the images are still not ingested" -- and it was arithmetic, not parsing:
# every one of the 52 was found, and 28 were then thrown away.
#
# 60 clears the ME4 deck with room to spare. The cost of raising it is paid
# only by the vision pass, which is off by default (WANDOG_INGEST_CAPTION_
# UPLOADS=0), so a fast ingest is unaffected; a captioning run now sees the
# whole deck instead of its first 24 pictures. Raise further for a deck of
# screenshots: WANDOG_INGEST_MAX_IMAGES.
MAX_IMAGES_PER_DOC = int(os.environ.get("WANDOG_INGEST_MAX_IMAGES", "60"))
# A picture smaller than this is a bullet, a rule or a spacer, not a figure.
# Named because four extractors each had their own copy of the number 2048.
MIN_IMAGE_BYTES = 2048
# Vector figures (a plot drawn with paths instead of embedded as a raster).
# A PDF whose chart is vector paths returns NOTHING from get_images(), so the
# page reads as "text only" and the figure is invisible to every later stage.
# Measured on the ME4 PDF: pages 2-18 carry 0 raster images and 1-59 vector
# paths each, and pages 4, 5, 9, 11, 14, 15 and 18 carry what a reader would
# call a figure. None of them were ever seen.
PDF_FIGURES = os.environ.get("WANDOG_PDF_FIGURES", "1").strip() not in ("0", "false", "no")
# A drawn path smaller than this in both directions is a glyph fragment: the
# sample PDF draws its maths with fills, so one line of text is 20-40 paths of
# 10-40 pt each. Clustering has to ignore those or a paragraph reads as a chart.
FIGURE_GLYPH_PT = 40.0
FIGURE_MIN_PT = 100.0
FIGURE_MIN_AREA = 12000.0
# Above this share of the region's area being covered by text spans, the
# region is a table or a paragraph that happens to have a box drawn round it,
# not a figure. Measured: the seven real figures in the sample PDF land at
# 0.20-0.66; a text-heavy region lands above 0.8.
FIGURE_MAX_TEXT_COVER = 0.70
FIGURE_DPI = int(os.environ.get("WANDOG_PDF_FIGURE_DPI", "150"))
MAX_PDF_FIGURES_PER_DOC = int(os.environ.get("WANDOG_PDF_MAX_FIGURES", "24"))
# get_drawings() on a CAD-grade page returns tens of thousands of paths and
# takes minutes. Past this many, say so instead of grinding.
PDF_DRAWINGS_GUARD = int(os.environ.get("WANDOG_PDF_MAX_DRAWINGS", "3000"))
# Free-space guard (§11: "a large upload fills the disk").
MIN_FREE_BYTES = int(os.environ.get("WANDOG_INGEST_MIN_FREE", str(2 * 1024**3)))


class IngestRefused(ValueError):
    """A file this module will not read, with a sentence a person can act on."""


# ---------------------------------------------------------------------------
# The Document
# ---------------------------------------------------------------------------
def _content_id(source_path: str, kind: str = "", meta: Optional = None) -> str:
    """A stable 16-hex-char id for a document, independent of where it sat.

    Content-addressed on purpose. The previous id was
    ``sha256(source_path)[:16]``, and an archive member's source path is the
    temp directory it was unpacked into -- different on every upload. Ten
    uploads of one zip produced ten corpus files for the same deck, 721 chunks
    between them, all ranked against each other; and because each is a
    different path, OnIt's per-file chunk cap never bound. Measured on session
    2026-11-30T1730-bf6c: 156 files for 77 documents, 93% of chunks duplicated.

    The basename is part of the hash as well as the bytes, so two documents with
    identical content but different names stay separate -- a question naming
    one of them must be able to reach it.

    Falls back to the old path-keyed hash when the file is unreadable (a caller
    holding only a path after the temp dir was cleaned), so nothing that worked
    before stops working.
    """
    meta = meta or {}
    name = os.path.basename(source_path or "")
    try:
        h = hashlib.sha256()
        h.update(name.encode("utf-8", "replace"))
        h.update(b"\0")
        with open(source_path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()[:16]
    except OSError:
        pass
    # No bytes available. An archive member still has its own name, which is
    # enough to make two different members differ; two uploads of the same
    # member will then also collide, which is what we want.
    key = f"{meta.get('archive', '')}/{name}" if name else (source_path or kind)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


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
    # The content id, computed ONCE while the source bytes still exist.
    #
    # ``id`` used to be a pure property that re-opened ``source_path`` on every
    # read. For a file unpacked from an archive that is fatal: ``ingest_paths``
    # deletes the unpack directory in a ``finally`` before ``write_text_corpus``
    # ever asks for the id, so the read raised OSError and ``_content_id`` fell
    # back to keying on the ARCHIVE's name -- which differs on every upload
    # ("me4_sample_data (3).zip"). One deck became ten corpus files.
    #
    # Measured on session 2026-11-30T1730-bf6c before this field existed: 1,838
    # chunks, 468 unique, and 1,458 redundant -- one deck stored 10 times, the
    # workbook 8. Reproduced directly: the same zip copied to two names wrote
    # ``02_Roots_of_Equations--0f429ecb.md`` and ``--74ec58a9.md``.
    #
    # Filled by ``ingest_file`` (and by ``ingest_paths`` for an archive member)
    # immediately after parsing. Empty means "not yet computed", and the
    # property falls back to the old behaviour so a hand-built Document in a
    # test still works.
    content_id: str = ""

    @property
    def id(self) -> str:
        """A name for this document that survives being re-uploaded.

        Content-addressed: the basename plus a hash of the bytes, captured at
        parse time in ``content_id``. See ``_content_id`` and the field note
        above for the duplicate corpus this replaces.
        """
        return self.content_id or _content_id(self.source_path, self.kind, self.meta)

    @property
    def name(self) -> str:
        return os.path.basename(self.source_path)

    def stale_corpus_files(self, dest_dir: str) -> list:
        """Corpus files for THIS document that this write does NOT own.

        A file whose stem matches but whose hash suffix differs is an older
        copy of the same document -- the residue of the path-keyed naming.
        Returned so a caller can report or prune them; never deleted here,
        because deleting corpus files is destructive and this property is
        called from places that must not have side effects.

        "Same document" is decided by the ``Doc:`` id the corpus header now
        carries, not by the filename stem. The stem is not an identity: two
        different files called ``deck.pptx`` share one, and pruning on it
        deleted a document that had just been ingested. Measured before this
        check existed -- upload ``deck.pptx``, then upload a DIFFERENT file
        with the same name, and the corpus went from two files back to one.
        A file with no ``Doc:`` line is residue from before the header carried
        an id, so it is still eligible; a file naming another id is not.
        """
        stem = _safe_stem(Path(self.name).stem or "document")
        keep = f"{stem}--{self.id[:8]}.md"
        out = []
        try:
            for p in Path(dest_dir).glob(f"{stem}--*.md"):
                if p.name == keep:
                    continue
                owner = _corpus_owner_id(str(p))
                if owner and owner != self.id:
                    # A different document that happens to share the name.
                    continue
                out.append(str(p))
        except OSError:
            return []
        return sorted(out)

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
    # SPACES only. A tab is a field delimiter in this corpus -- every table row
    # is tab-joined -- and this rule used to match `[ \t]{2,}`, so two adjacent
    # empty cells (`\t\t`) collapsed into one space and the field disappeared.
    #
    # Measured on me4.zip: the Inventory header survived at 35 fields while the
    # rows carried 20 or 21, and a row read `unit_cost 30.5 38` -- shelf
    # quantity glued into unit cost. 1,930 of 1,930 tabbed lines were shifted.
    # A silent wrong-column read that LOOKS like data is worse than a missing
    # row, and it disagreed with run_sql on the same file, which reads cells
    # directly and was correct.
    #
    # A tab inside a cell value would still fake a column, so the join sites
    # strip tabs from each cell (see _cell).
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def _cell(value) -> str:
    """One cell, as text that cannot fake a column.

    Rows are tab-joined, so a tab inside a value is indistinguishable from a
    field boundary -- a product name with a tab in it would shift every cell
    after it. The tab is replaced, not dropped, so the two words stay separate
    words rather than fusing into one.
    """
    if value is None:
        return ""
    return str(value).replace("\t", " ").replace("\n", " ").strip()


def _extract_pdf(doc: Document, path: str, want_images: bool) -> None:
    """page N blocks from pypdf; tables, raster images and vector figures from PyMuPDF.

    Three libraries' worth of job in one pass, and the third one is the point
    of this version:

      * pypdf gives the text layer, one block per page.
      * PyMuPDF's ``find_tables`` gives table blocks.
      * PyMuPDF's ``get_images`` gives raster images -- and returns NOTHING for
        a page whose chart is drawn with vector paths. Those pages used to read
        as "text only", so a figure a reader can see was invisible to the
        corpus. ``_pdf_figure_regions`` finds them and rasterises each one into
        the same image pipeline, which is why OCR and the vision caption work
        on a vector figure with no new code downstream.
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

    # Tables, images and vector figures. PyMuPDF is imported here so a missing
    # wheel degrades to "pypdf text only" instead of failing the whole ingest.
    try:
        import pymupdf
    except ImportError:
        try:
            import fitz as pymupdf                  # the deprecated alias
        except ImportError:
            pymupdf = None

    if pymupdf is not None:
        figures = 0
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
                            "\t".join(_cell(c) for c in row)
                            for row in rows if any(row))
                        body = _clean(body)
                        if body:
                            doc.blocks.append((f"page {i} table {t_i}", body))
                        # The cells as cells, for `tables.sqlite3`. Same reason
                        # as the docx path: a detected table is already a grid,
                        # and joining it to tabs to store it as text throws away
                        # the only thing a count question needs.
                        #
                        # The sheet name carries the page, so a table's
                        # provenance survives into `_catalog` and a citation is
                        # a lookup rather than a guess. Measured on me4.zip: the
                        # curriculum PDF detects 12 tables across 6 pages --
                        # 51 courses, 152 units, 38 prerequisite edges -- and
                        # none of them reached the database.
                        grid = [[_cell(c) for c in row] for row in rows
                                if any(row)]
                        if grid:
                            doc.meta.setdefault("grids", []).append(
                                {"sheet": f"page {i} table {t_i}",
                                 "rows": grid})
                    # An org chart is drawn, not ruled, so `find_tables` finds
                    # nothing in it and the hierarchy exists only as geometry.
                    # Measured on me4.zip's UAI_Org_Chart.pdf: 0 tables
                    # detected, 22 filled rectangles, and every question about
                    # it ("how many department chairs") had no queryable path.
                    boxes = _pdf_box_tree(page, i, pymupdf)
                    if boxes:
                        doc.meta.setdefault("boxes", []).extend(boxes)
                    if want_images:
                        _pdf_page_images(doc, page, i)
                        if PDF_FIGURES:
                            figures += _pdf_figure_regions(
                                doc, page, i, pymupdf, figures)
        except Exception as exc:
            doc.refusals.append(f"PyMuPDF: {type(exc).__name__}: {exc}")
        if figures:
            doc.meta["vector_figures"] = figures

    # Scanned pages: OCR, if there is an engine (\u00a74.4).
    if scanned and ocr_available():
        for i in scanned:
            text = _ocr_pdf_page(path, i)
            if text:
                doc.blocks.append((f"page {i}", text))
                doc.meta.setdefault("ocr_pages", []).append(i)


def _pdf_figure_regions(doc: Document, page, page_no: int, pymupdf,
                        already: int = 0) -> int:
    """Rasterise each vector figure on the page into doc.images. Returns the count.

    A figure drawn with paths has no entry in ``get_images``, so this is the
    only way to see it. The steps, and why each exists:

      1. Collect the rect of every drawn path. Drop the page background (a
         fill covering most of the page) -- a background is not a figure.
      2. Merge rects that touch or nearly touch, so one chart drawn as 38
         separate paths becomes one region instead of 38 slivers. This runs
         BEFORE the glyph filter, and the order matters: a chart drawn as
         line segments gives each segment a zero-width or zero-height rect
         (a straight horizontal line has no height), so filtering by size
         first threw every segment away and left nothing to merge. Measured
         both ways on a synthetic line chart: filter-then-merge found 0
         figures, merge-then-filter found 1. On the real sample PDF, whose
         charts are filled paths, both orders find the same 11.
      3. Drop regions made only of glyph fragments (a path smaller than
         FIGURE_GLYPH_PT in both directions), then keep regions that are big
         enough to be a figure and that are not mostly covered by text -- a
         table with a box round it is not a figure.
      4. Render each kept region to PNG at FIGURE_DPI and hand the bytes to the
         normal image pipeline, so OCR and the vision caption apply unchanged.

    Nothing is appended when the page has no figure, so a text-only page costs
    one get_drawings() call and nothing else.
    """
    if len(doc.images) >= MAX_IMAGES_PER_DOC:
        return 0
    try:
        drawings = page.get_drawings()
    except Exception:
        return 0
    if not drawings:
        return 0
    if len(drawings) > PDF_DRAWINGS_GUARD:
        doc.refusals.append(
            f"page {page_no}: {len(drawings)} vector paths, above the "
            f"{PDF_DRAWINGS_GUARD} guard, so no figures were extracted from it")
        return 0

    page_area = page.rect.width * page.rect.height
    if page_area <= 0:
        return 0

    rects = []
    for d in drawings:
        r = d.get("rect")
        if r is None or r.is_empty:
            continue
        # The page background: a fill covering essentially the whole page.
        if r.width * r.height > 0.85 * page_area:
            continue
        rects.append(r)
    if not rects:
        return 0

    # Merge touching rects. Union-find by repeated pass; the lists here are
    # small (tens of rects) so the quadratic shape is not worth optimising.
    gap = 8.0
    merged = list(rects)
    changed = True
    while changed:
        changed = False
        out = []
        while merged:
            a = merged.pop()
            hit = False
            for j, b in enumerate(out):
                if (a.x0 - gap <= b.x1 and b.x0 - gap <= a.x1
                        and a.y0 - gap <= b.y1 and b.y0 - gap <= a.y1):
                    out[j] = b | a
                    hit = changed = True
                    break
            if not hit:
                out.append(a)
        merged = out

    # Glyph fragments are dropped AFTER the merge, not before it: a straight
    # line has a zero-height rect, so a chart drawn as segments would be
    # filtered out entirely by a size test that ran first. A lone small path
    # that merged with nothing is still small after merging, so it is caught
    # here -- which is what keeps a page of drawn mathematics from reading as
    # one figure.
    regions = [r for r in merged
               if not (r.width < FIGURE_GLYPH_PT and r.height < FIGURE_GLYPH_PT)
               and r.width >= FIGURE_MIN_PT and r.height >= FIGURE_MIN_PT
               and r.width * r.height >= FIGURE_MIN_AREA]
    if not regions:
        return 0

    # Text coverage, so a boxed table is not mistaken for a figure.
    try:
        spans = []
        for blk in page.get_text("dict").get("blocks", []):
            for line in blk.get("lines", []):
                for span in line.get("spans", []):
                    spans.append(pymupdf.Rect(span["bbox"]))
    except Exception:
        spans = []

    kept = []
    for r in regions:
        area = r.width * r.height
        if area <= 0:
            continue
        if spans:
            covered = 0.0
            for s in spans:
                inter = r & s
                if inter and not inter.is_empty:
                    covered += inter.get_area()
            if covered / area > FIGURE_MAX_TEXT_COVER:
                continue
        kept.append(r)

    added = 0
    for r in sorted(kept, key=lambda q: -q.width * q.height):
        if len(doc.images) >= MAX_IMAGES_PER_DOC:
            doc.refusals.append(
                f"page {page_no}: further figures skipped (cap "
                f"{MAX_IMAGES_PER_DOC} images per document)")
            break
        if already + added >= MAX_PDF_FIGURES_PER_DOC:
            doc.refusals.append(
                f"page {page_no}: further figures skipped (cap "
                f"{MAX_PDF_FIGURES_PER_DOC} vector figures per document)")
            break
        try:
            zoom = FIGURE_DPI / 72.0
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom),
                                  clip=r, alpha=False)
            data = pix.tobytes("png")
        except Exception as exc:
            doc.refusals.append(
                f"page {page_no}: figure could not be rendered "
                f"({type(exc).__name__}: {exc})")
            continue
        if not data or len(data) < MIN_IMAGE_BYTES:
            continue
        added += 1
        doc.images.append({
            "locator": f"page {page_no}/fig {added}",
            "bytes": data,
            "ext": "png",
            "sha256": hashlib.sha256(data).hexdigest(),
            # Says why this image exists at all: it was drawn, not embedded.
            "source": "vector",
        })
    return added


def _pdf_box_tree(page, page_no: int, pymupdf) -> list:
    """The filled boxes on a page and the text inside each: a drawn hierarchy.

    Why geometry and not a table reader
    -----------------------------------
    An org chart is rectangles and lines. `find_tables` looks for ruling lines
    and finds none, so the whole page reaches the corpus as one flat paragraph
    of names in reading order -- which is why "how many department chairs" was
    answerable only by reading and counting by eye. Measured on
    UAI_Org_Chart.pdf: 0 tables detected, 22 filled boxes, 22/22 resolved.

    How a parent is found
    ---------------------
    By following the CONNECTOR LINES, with geometry only as a fallback.

    The first attempt used geometry alone -- "the nearest box above whose span
    covers this box's centre" -- and it is wrong here in a way that looks right.
    The 13 chairs sit on TWO rows, so row 2's chairs parented to row 1's chairs.
    That is geometrically true and hierarchically false: it produced a chain of
    chairs where the document says every chair reports to a dean. The connectors
    say so explicitly, so they are walked first (18 of 22 resolve), and the
    geometric rule covers the 4 whose connector is drawn as a polyline the walk
    does not stitch. Together: 21 of 22, the Chancellor correctly parentless.

    A box with no text is not a box. The chart also draws 7x7 squares as
    connector markers; requiring a minimum size AND resolved text is what keeps
    those out without hard-coding a size that only fits this one file.
    """
    try:
        drawings = page.get_drawings() or []
    except Exception:
        return []
    rects = []
    for d in drawings:
        if d.get("type") != "f":                       # filled shapes only
            continue
        r = d.get("rect")
        if r is None or r.width < 100 or r.height < 30:
            continue
        rects.append(r)
    if len(rects) < 2:                                 # one box is not a chart
        return []
    rects.sort(key=lambda r: (round(r.y0, 1), r.x0))

    try:
        blocks = page.get_text("blocks") or []
    except Exception:
        return []
    texts = []
    for b in blocks:
        try:
            x0, y0, x1, y1, txt = b[0], b[1], b[2], b[3], b[4]
        except Exception:
            continue
        if (txt or "").strip():
            texts.append((pymupdf.Rect(x0, y0, x1, y1), txt.strip()))

    boxes = []
    for r in rects:
        inside = []
        for tr, txt in texts:
            centre = pymupdf.Point((tr.x0 + tr.x1) / 2, (tr.y0 + tr.y1) / 2)
            if r.contains(centre):
                inside.append((tr.y0, tr.x0, txt))
        if not inside:
            continue
        inside.sort()
        joined = " ".join(t for _y, _x, t in inside)
        joined = " ".join(joined.split())
        if not joined:
            continue
        boxes.append({"rect": [round(r.x0, 1), round(r.y0, 1),
                               round(r.x1, 1), round(r.y1, 1)],
                      "text": joined,
                      "page": page_no})

    # Parent: follow the CONNECTORS first, geometry only as a fallback.
    #
    # "Nearest box above whose span covers this centre" was the first attempt
    # and it is wrong on this chart in a way that looks right. The 13 chairs sit
    # on TWO rows, so row 2's chairs parent to row 1's chairs -- geometrically
    # true, hierarchically false, and it produced a chain where the document
    # says every chair reports to a dean. The connectors say so explicitly.
    #
    # The walk: start at the segments touching this box's top edge, then keep
    # following segments that share an endpoint, and stop at the first box whose
    # BOTTOM edge one of them touches. Lines-first resolves 18 of 22 here; the
    # remaining 4 are boxes whose connector is drawn as a polyline this walk
    # does not stitch, and the geometric rule happens to be right for exactly
    # those (they are single-row boxes under their true parent). Together:
    # 21 of 22, with the Chancellor correctly parentless as the root.
    segments = _segments(page)
    for box in boxes:
        by_lines = _box_parent_by_lines(box, boxes, segments)
        if by_lines:
            box["parent"] = by_lines
            box["parent_by"] = "lines"
        else:
            box["parent"] = _box_parent_by_geometry(box, boxes)
            box["parent_by"] = "geometry" if box["parent"] else ""
    return boxes


# How close a segment endpoint must be to a box edge to count as touching it.
# In PDF points, and the chart draws its connectors on exact coordinates, so
# this only has to absorb float noise -- not a real gap.
_BOX_TOL = 10.0


def _segments(page) -> list:
    """The straight strokes on a page, as (x0,y0,x1,y1).

    Only axis-aligned ones. A connector is horizontal or vertical; a diagonal
    is a glyph or a decoration, and including it would let the walk hop between
    unrelated parts of the drawing.
    """
    out = []
    try:
        drawings = page.get_drawings() or []
    except Exception:
        return out
    for d in drawings:
        if d.get("type") != "s":
            continue
        r = d.get("rect")
        if r is None:
            continue
        if r.width < 0.6 or r.height < 0.6:
            out.append((r.x0, r.y0, r.x1, r.y1))
    return out


def _on_segment(px: float, py: float, seg, tol: float = _BOX_TOL) -> bool:
    x0, y0, x1, y1 = seg
    if abs(x0 - x1) < 0.6:                              # vertical
        return (abs(px - x0) <= tol
                and min(y0, y1) - tol <= py <= max(y0, y1) + tol)
    return (abs(py - y0) <= tol
            and min(x0, x1) - tol <= px <= max(x0, x1) + tol)


def _touches_edge(box, seg, edge: str, tol: float = _BOX_TOL) -> bool:
    x0, y0, x1, y1 = box
    edge_y = y0 if edge == "top" else y1
    for px, py in ((seg[0], seg[1]), (seg[2], seg[3])):
        if abs(py - edge_y) <= tol and x0 - tol <= px <= x1 + tol:
            return True
    return False


def _box_parent_by_lines(box, boxes, segments):
    """The parent found by walking connectors up from `box`'s top edge."""
    queue = [s for s in segments if _touches_edge(box["rect"], s, "top")]
    seen = set()
    while queue:
        seg = queue.pop(0)
        key = (seg[0], seg[1], seg[2], seg[3])
        if key in seen:
            continue
        seen.add(key)
        for other in boxes:
            if other is box:
                continue
            if _touches_edge(other["rect"], seg, "bottom"):
                return other["text"]
        for nxt in segments:
            if (nxt[0], nxt[1], nxt[2], nxt[3]) in seen:
                continue
            if any(_on_segment(px, py, seg)
                   for px, py in ((nxt[0], nxt[1]), (nxt[2], nxt[3]))):
                queue.append(nxt)
    return ""


def _box_parent_by_geometry(box, boxes):
    """The nearest box above whose span covers this box's centre."""
    x0, y0, x1, y1 = box["rect"]
    cx = (x0 + x1) / 2
    best = None
    for other in boxes:
        if other is box:
            continue
        ox0, oy0, ox1, oy1 = other["rect"]
        if oy1 > y0 + 1:                        # not above this box
            continue
        if not (ox0 - 1 <= cx <= ox1 + 1):      # does not cover its centre
            continue
        gap = y0 - oy1
        if best is None or gap < best[0]:
            best = (gap, other)
    return best[1]["text"] if best else ""


def _pdf_page_images(doc: Document, page, page_no: int) -> None:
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
        if not data:
            continue
        if len(data) < MIN_IMAGE_BYTES:              # bullets, rules, spacers
            # Counted, not silently dropped: "the parser cannot see the images"
            # is indistinguishable from "the images were filtered" otherwise.
            doc.meta["images_too_small"] = doc.meta.get("images_too_small", 0) + 1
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
        # The CELLS, kept as cells. The block below is the same table joined by
        # tabs, and the tab-join is lossy in the one way that matters: it is a
        # passage, so a question with an arithmetic answer ("how many branches
        # in Luzon") has to count it by reading, and the reader cannot see the
        # whole table.
        #
        # `grids` is the only thing `write_table_corpus` reads, so a table that
        # never lands here is in the markdown and in no database. Measured on
        # me4.zip: the 89-row branch roster and the 5-row island summary were
        # both fully parsed here and both absent from `_catalog`, which held the
        # two workbooks and nothing else -- 2 of 6 documents queryable by SQL.
        grid = []
        rows = []
        for row in table.rows:
            cells = [_cell(cell.text) for cell in row.cells]
            if any(cells):
                grid.append(cells)
                rows.append("\t".join(cells))
        if rows:
            doc.blocks.append((f"table {idx}", _clean("\n".join(rows))))
        if grid:
            doc.meta.setdefault("grids", []).append(
                {"sheet": f"table {idx}", "rows": grid})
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


# The two XML namespaces a slide's content lives in. Module-level because
# three functions need them and passing a dict through all three obscured
# which URI was which -- an early version of this file passed the bare URI
# without its braces, and elementtree then matched nothing at all while
# raising nothing: the parser returned zero pictures and zero text and
# reported success.
NS_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
NS_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
NS_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
# OMML -- the equation format. Its runs are ``m:t``, not ``a:t``, so a walk that
# only collects ``a:t`` returns the words around an equation and drops the
# equation. On the ME4 deck that was 10 of the 15 notes slides and every
# formula on them, which is the worst possible content to lose in a maths deck.
NS_M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"

# Namespace URIs, not the ``pptx.oxml.ns`` helpers, so a picture can be found
# in a deck without importing the namespace module at parse time. ``qn()`` from
# pptx is the usual route; spelling the two attributes out keeps this function
# callable on a shape that came from anywhere.
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def _pptx_slide_xml(part, ns):
    """The slide's own XML tree.

    Everything below walks this, not ``slide.shapes``. The reason is
    ``mc:AlternateContent``: PowerPoint writes a content placeholder that holds
    BOTH a picture and its fallback as

        <mc:AlternateContent>
          <mc:Choice Requires="a14">  <p:sp> ...text... </p:sp>  </mc:Choice>
          <mc:Fallback>               <p:sp> ...picture fill... </p:sp> </mc:Fallback>
        </mc:AlternateContent>

    python-pptx does not descend into ``mc:AlternateContent`` at all, so
    ``slide.shapes`` returns neither branch. Measured on the ME4 deck: 34
    AlternateContent elements across 29 slides, holding 59 image references and
    5,467 characters of body text. The parser saw 25 images and 1,937
    characters -- it was missing most of the deck's text as well as most of its
    pictures, and no error was raised for either.
    """
    return part._element


def _pptx_paragraphs(root, ns):
    """Text of every ``<a:p>`` under root, one line each.

    Walking paragraphs rather than shapes is what makes the AlternateContent
    text reachable: the ``<a:t>`` elements are inside branches python-pptx
    never visits. Both branches of an AlternateContent are read, and identical
    lines are dropped, because Choice and Fallback normally carry the same
    text and a doubled slide reads badly in a chunk.

    Equations are read too. An OMML run is ``m:t`` inside ``m:oMath``, and a
    walk that collects only ``a:t`` returns the sentence with a hole in it --
    "Solve for  in" -- which reads as a parser that gave up rather than as a
    formula that was dropped. Both are collected here, in document order, so
    an inline equation lands between the words that surround it.
    """
    seen = set()
    out = []
    for para in root.iter(ns["a"] + "p"):
        text = "".join(
            t.text or ""
            for t in para.iter(ns["a"] + "t", NS_M + "t")
        )
        text = text.strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def _pptx_notes(part, ns) -> str:
    """The speaker notes of one slide, read from the notes part's XML.

    The body fix in ``_pptx_slide_xml`` was never applied here, and the cost
    was almost the whole notes layer. ``slide.notes_slide.notes_text_frame``
    is a python-pptx convenience that returns the text of ONE placeholder --
    the notes body -- and that placeholder is exactly where PowerPoint puts
    the two things python-pptx will not descend into:

      * ``mc:AlternateContent`` -- an equation written once for a modern
        reader and once as a fallback picture. python-pptx sees neither
        branch, so the placeholder reads as empty.
      * ``m:oMath`` -- OMML, the equation format. Its runs are ``m:t``, not
        ``a:t``, so a text-frame walk returns the words around the equation
        and silently drops the equation.

    Measured on the ME4 deck: 15 slides carry notes, and ``notes_text_frame``
    returned text for exactly ONE of them -- 373 characters in total. Walking
    the part for ``a:t`` gives 2,440 characters, and 14 of the 15 slides come
    back. A lecturer's notes are usually the plain-language version of the
    slide, which is what a question actually gets answered from, so losing
    them made every "explain slide N" question answerable only from the
    bullet points.
    """
    paras = _pptx_paragraphs(part._element, ns)
    rows = _pptx_tables(part._element, ns)
    return _clean("\n".join(paras + rows))


def _pptx_tables(root, ns):
    """Rows of every ``<a:tbl>`` under root, as tab-joined lines."""
    out = []
    for tbl in root.iter(ns["a"] + "tbl"):
        for tr in tbl.iter(ns["a"] + "tr"):
            cells = []
            for tc in tr.iter(ns["a"] + "tc"):
                cells.append(_cell("".join(t.text or "" for t in tc.iter(ns["a"] + "t"))))
            if any(cells):
                out.append("\t".join(cells))
    return out


def _image_ext(partname, blob: bytes) -> str:
    """The picture's extension, from the part name, falling back to the bytes.

    ``partname`` is a ``PackURI``, not a ``pathlib.Path``, so it has no
    ``suffix``. Its ``str()`` is ``/ppt/media/image6.png``. The bytes are the
    second opinion because a part name is whatever the producer wrote, and a
    PNG called ``image1.emf`` would be handed to a vision call as EMF.

    Returns ``""`` when the bytes are not a raster image at all. That empty
    string is the important part. This used to end with ``return "png"``, so an
    EMF metafile -- which PowerPoint stores for charts, equations and grouped
    drawings -- was written to disk as ``...png``. It was then handed to the
    vision endpoint, which correctly rejected it:

        HTTP 400 invalid image: expected image mime type, got
        "application/octet-stream"

    and to OCR, which returned nothing. Measured on the ME4 deck: 1 of 46
    pictures was an EMF (slide 5, 679 KB) and it was the only caption that
    failed. A wrong extension is worse than no extension, because it turns
    "cannot read this format" into "this file is corrupt".
    """
    name = str(partname or "")
    dot = name.rfind(".")
    slash = name.rfind("/")
    named = ""
    if dot > slash and dot != -1:
        named = name[dot + 1:].lower()
        if named in ("png", "jpg", "jpeg", "gif", "bmp", "tif", "tiff", "webp"):
            return "jpeg" if named == "jpg" else named
    head = blob[:12] if blob else b""
    if head.startswith(b"\x89PNG"):
        return "png"
    if head.startswith(b"\xff\xd8"):
        return "jpeg"
    if head.startswith(b"GIF8"):
        return "gif"
    if head.startswith(b"BM"):
        return "bmp"
    # EMF begins 01 00 00 00 (EMR_HEADER) or with the " EMF" signature at
    # offset 40; WMF begins with a placeable header D7 CD C6 9A.
    if head.startswith(b"\xd7\xcd\xc6\x9a"):
        return "wmf"
    if head.startswith(b"\x01\x00\x00\x00") or blob[40:44] == b" EMF":
        return "emf"
    if head.startswith(b"II*\x00") or head.startswith(b"MM\x00*"):
        return "tiff"
    if blob[8:12] == b"WEBP":
        return "webp"
    if named:
        # The part name claimed a raster type the bytes do not support. Trust
        # the bytes: keep the claim out of the filename so nothing downstream
        # tries to decode it as what it is not.
        return ""
    return ""


def _carve_metafile(blob: bytes):
    """Extract an embedded raster from a WMF/EMF metafile, or return None.

    A PowerPoint chart, equation or grouped drawing is stored as a metafile
    whose *preview* is usually a plain device-independent bitmap. The container
    cannot be handed to a vision endpoint -- it answers HTTP 400 "expected image
    mime type" -- so the picture is written with no extension, never described,
    and its slide has an unreadable hole in it. Measured on the ME4 deck: slide
    5's only content is ``image2.wmf``, 678 KB, and it was the one picture out
    of 52 that no question could ever reach.

    The DIB is right there. A WMF records its raster in an META_STRETCHDIB
    record: a BITMAPINFOHEADER, an optional palette, then the pixel array. EMF
    puts the same structure in an EMR_STRETCHDIBITS. So: find the header, read
    the geometry it declares, and if the pixel array the header implies is
    actually present, wrap the three pieces in a BMP container and let Pillow
    decode it. That is not a guess -- the sizes have to agree or it is rejected.

    Returns ``(png_bytes, width, height)`` or ``None``. Never raises: a metafile
    that does not carve is exactly as readable as it was before.
    """
    if not blob or len(blob) < 64:
        return None
    head = blob[:4]
    is_wmf = head == b"\xd7\xcd\xc6\x9a" or head[:4] == b"\x01\x00\x09\x00"
    is_emf = head == b"\x01\x00\x00\x00" or blob[40:44] == b" EMF"
    if not (is_wmf or is_emf):
        return None
    try:
        import io
        import struct
        from PIL import Image
    except Exception:                                   # noqa: BLE001
        return None

    # Walk every offset at the natural 2-byte alignment looking for a
    # BITMAPINFOHEADER that describes a plausible image whose pixels are
    # actually there. The first one that decodes wins; a false positive fails
    # the size check or Pillow's own validation, not the caller.
    for off in range(0, min(len(blob) - 44, 4096), 2):
        try:
            hdr_size = struct.unpack_from("<I", blob, off)[0]
        except struct.error:
            break
        if hdr_size not in (40, 108, 124):
            continue
        try:
            width, height = struct.unpack_from("<ii", blob, off + 4)
            planes, bpp = struct.unpack_from("<HH", blob, off + 12)
        except struct.error:
            continue
        # 2, not 16: a small preview is still a picture, and the
        # real filter is the size check plus Pillow's decode below.
        if not (2 <= width <= 8192 and 2 <= abs(height) <= 8192):
            continue
        if planes != 1 or bpp not in (1, 4, 8, 16, 24, 32):
            continue
        palette = (1 << bpp) * 4 if bpp <= 8 else 0
        stride = ((width * bpp + 31) // 32) * 4
        need = stride * abs(height)
        pixel_at = off + hdr_size + palette
        if need <= 0 or pixel_at + need > len(blob):
            continue
        try:
            bmp = (b"BM" + struct.pack("<IHHI", 14 + hdr_size + palette + need,
                                       0, 0, 14 + hdr_size + palette)
                   + blob[off:off + hdr_size]
                   + blob[off + hdr_size:pixel_at]
                   + blob[pixel_at:pixel_at + need])
            with Image.open(io.BytesIO(bmp)) as im:
                im.load()
                out = io.BytesIO()
                im.convert("RGB").save(out, format="PNG")
            return out.getvalue(), im.width, im.height
        except Exception:                               # noqa: BLE001
            continue
    return None


def _pptx_pictures(root, part, ns) -> list:
    """Every picture reference under root, as [(sha256, blob, ext)].

    A picture reaches a slide in five ways and the old code tested for one of
    them (``shape.shape_type == 13``):

      1. ``<p:pic>`` -- an ordinary picture.
      2. a placeholder that holds a picture: shape_type PLACEHOLDER, but the
         shape still has ``.image``.
      3. an OLE object previewed by a picture: shape_type EMBEDDED_OLE_OBJECT,
         also still has ``.image``.
      4. an image used as a shape's FILL:
         ``<a:blipFill><a:blip r:embed="rIdN"/></a:blipFill>``.
      5. any of the above inside ``mc:AlternateContent``, which python-pptx
         does not expose as a shape at all.

    Rather than test five shapes, this walks the XML for ``<a:blip>`` and
    resolves each relationship id through the slide part. That covers all five
    by construction, because every one of them ends in a blip.
    """
    found = {}
    for blip in root.iter(ns["a"] + "blip"):
        rid = blip.get(ns["r"] + "embed") or blip.get(ns["r"] + "link")
        if not rid:
            continue
        try:
            target = part.rels[rid].target_part
            blob = target.blob
        except Exception:
            continue
        if not blob:
            continue
        sha = hashlib.sha256(blob).hexdigest()
        if sha in found:
            continue
        ext = _image_ext(target.partname, blob)
        if not ext:
            # A metafile. PowerPoint stores a chart, an equation or a grouped
            # drawing this way. The vision endpoint will not accept the
            # container -- it answers HTTP 400 "expected image mime type" -- so
            # before this the picture was saved with no extension, never
            # described, and its slide kept an unreadable hole. But the
            # container holds a plain DIB preview, which IS a raster image, so
            # carve it out here where everything downstream (persist, OCR,
            # caption, locator) can treat it as the picture it is.
            #
            # Measured on the ME4 deck: 51 of 52 pictures were readable and the
            # one that was not (slide 5's image2.wmf, 678 KB) was the ONLY
            # content on its slide, so a question about slide 5 had nothing to
            # find. With this, 52 of 52.
            carved = _carve_metafile(blob)
            if carved is not None:
                png, width, height = carved
                csha = hashlib.sha256(png).hexdigest()
                if csha in found:
                    continue
                found[csha] = (png, "png", {"carved_from": str(target.partname),
                                            "width": width, "height": height})
                continue
        found[sha] = (blob, ext, None)
    return [(sha, blob, ext, extra)
            for sha, (blob, ext, extra) in found.items()]


def _extract_pptx(doc: Document, path: str, want_images: bool) -> None:
    """slide N, with speaker notes, and every picture on the slide.

    New code -- OnIt has no pptx parser at all (\u00a74.2). The notes are included
    because a lecturer's notes are usually the plain-language version of the
    slide, which is what a question is answered from.

    Text, tables and pictures all come from the slide's XML rather than from
    ``slide.shapes``, so content inside ``mc:AlternateContent`` is reached --
    see ``_pptx_slide_xml``. On the ME4 deck that is the difference between
    1,937 and 7,404 characters of text and between 25 and 59 pictures.
    """
    from pptx import Presentation

    ns = {"a": NS_A, "r": NS_R}

    prs = Presentation(path)
    seen = {}
    too_small = 0
    capped = 0
    for i, slide in enumerate(prs.slides, 1):
        root = _pptx_slide_xml(slide.part, ns)

        lines = _pptx_paragraphs(root, ns) + _pptx_tables(root, ns)
        body = _clean("\n".join(lines))
        if body:
            doc.blocks.append((f"slide {i}", body))

        # Speaker notes: same slide locator, separate block, so a citation can
        # say "slide 7" without the answer having to say which half it came from.
        # Read from the notes part's XML, not from notes_text_frame -- see
        # _pptx_notes, which recovers 14 of the ME4 deck's 15 notes slides where
        # the convenience property returned one.
        try:
            notes = _pptx_notes(slide.notes_slide.part, ns) if slide.has_notes_slide else ""
        except Exception as exc:
            notes = ""
            doc.refusals.append(f"slide {i} notes: {type(exc).__name__}: {exc}")
        if notes:
            doc.blocks.append((f"slide {i} notes", notes))

        if not want_images:
            continue
        for sha, blob, ext, _extra in _pptx_pictures(root, slide.part, ns):
            if len(blob) < MIN_IMAGE_BYTES:
                too_small += 1
                continue
            if sha in seen:
                # The same picture on a second slide is not a second picture,
                # but that slide DOES show it, so the locator has to reach it.
                # Recorded here and turned into a short pointer block in see().
                seen[sha]["also_at"].append(f"slide {i}")
                continue
            if len(doc.images) >= MAX_IMAGES_PER_DOC:
                capped += 1
                continue
            rec = {
                "locator": f"slide {i}/img {len(doc.images) + 1}",
                "bytes": blob,
                "ext": ext,
                "sha256": sha,
                "also_at": [],
            }
            doc.images.append(rec)
            seen[sha] = rec

    doc.meta["slides"] = len(prs.slides)
    doc.meta["pictures"] = len(doc.images)
    # Reported, not swallowed. A picture dropped because it is small or because
    # the cap bit is otherwise indistinguishable from a picture that was never
    # found -- which is exactly the complaint this branch answers.
    if too_small:
        doc.meta["images_too_small"] = too_small
    if capped:
        doc.refusals.append(
            f"{capped} picture(s) skipped (cap {MAX_IMAGES_PER_DOC} images "
            f"per document; raise WANDOG_INGEST_MAX_IMAGES)")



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


# How many formulas are worth evaluating before the file is called too expensive.
# The ME4 workbook has 15,013 and evaluates in ~12 s; a 200,000-formula export
# would not, and an ingest that never finishes is worse than one that reports
# what it skipped.
MAX_FORMULAS_TO_EVALUATE = int(
    os.environ.get("WANDOG_INGEST_MAX_FORMULAS", "60000"))


def _workbook_report_date(path: str) -> Optional:
    """The workbook's own report date, as a date, or None.

    The computed columns are relative to it -- days-to-expiry, expiry status,
    days of cover. Recomputing against the wall clock would answer a different
    question every day, and the difference would be invisible in the corpus.
    """
    try:
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    except Exception:
        return None
    try:
        for sheet in wb.worksheets:
            try:
                sheet.reset_dimensions()
            except Exception:
                pass
            for row in list(sheet.iter_rows(values_only=True))[:30]:
                cells = list(row)
                for index, cell in enumerate(cells[:-1]):
                    label = str(cell or "").strip().lower()
                    if label not in ("report date", "as of", "as of date"):
                        continue
                    text = str(cells[index + 1] or "").strip()
                    if len(text) >= 10 and text[:4].isdigit():
                        try:
                            return datetime.date.fromisoformat(text[:10])
                        except ValueError:
                            continue
    finally:
        wb.close()
    return None


def _computed_cells(path: str, doc) -> dict:
    """Evaluate the workbook's formulas into a ``{sheet: {(row, col): value}}``.

    Returns ``{}`` -- an empty overlay, so nothing changes -- when the file has
    no formulas, when the evaluator is not importable, or when the formula count
    is past ``MAX_FORMULAS_TO_EVALUATE``. Every one of those is reported rather
    than silent, because "this workbook's numbers were not calculated" is the
    single fact that decides whether the corpus can answer anything about it.
    """
    try:
        import xlformula
    except Exception as exc:                          # noqa: BLE001
        logger.debug("formula evaluator unavailable: %s", exc)
        return {}

    report = _workbook_report_date(path)
    try:
        book = xlformula.Workbook.from_openpyxl(path, report_date=report)
    except Exception as exc:                          # noqa: BLE001
        doc.refusals.append(
            f"could not read the workbook's formulas ({type(exc).__name__}: "
            f"{exc}); computed columns will be empty")
        return {}

    total = 0
    for cells in book.sheets.values():
        for value in cells.values():
            if isinstance(value, str) and value.startswith("="):
                total += 1
    if not total:
        return {}
    if total > MAX_FORMULAS_TO_EVALUATE:
        doc.refusals.append(
            f"{total} formulas, above the {MAX_FORMULAS_TO_EVALUATE} limit, so "
            f"the computed columns were NOT evaluated and are empty here")
        return {}

    overlay = {}
    evaluated = 0
    for sheet, cells in book.sheets.items():
        for (row, col), raw in cells.items():
            if not (isinstance(raw, str) and raw.startswith("=")):
                continue
            value = book.value(sheet, row, col)
            evaluated += 1
            if isinstance(value, xlformula.Unevaluated):
                continue
            overlay.setdefault(sheet, {})[(row, col)] = value

    doc.meta["formulas_total"] = total
    doc.meta["formulas_evaluated"] = evaluated
    if report:
        doc.meta["report_date"] = report.isoformat()
    if book.circular:
        doc.refusals.append(
            f"circular references, so those cells were not calculated: "
            f"{', '.join(book.circular[:6])}")
    unresolved = len(book.unresolved)
    if unresolved:
        doc.meta["formulas_unevaluated"] = unresolved
        # A formula the evaluator cannot compute is a fact about the FILE, and
        # it has to reach the reader as one. Otherwise the cell is simply
        # absent, which is what "0" looks like.
        seen = {}
        for entry in book.unresolved:
            seen.setdefault(entry["why"], entry)
        sample = "; ".join(f"{w} (e.g. {e['cell']})"
                           for w, e in list(seen.items())[:4])
        doc.refusals.append(
            f"{unresolved} formula cell(s) could not be calculated and are "
            f"empty here: {sample}")
    return overlay


def _overlay_value(overlay: dict, row: int, col: int, current):
    """The computed value for one cell, or what openpyxl read for it.

    A computed value wins only where it exists AND the read value is empty --
    a cached value is the spreadsheet's own answer and is never second-guessed.
    """
    if current not in (None, ""):
        return current
    try:
        return overlay.get((row, col), current)
    except AttributeError:
        return current


def _grid_rows(sheet, overlay: Optional = None) -> list:
    """A sheet's cells as a list of rows, blanks as ``""``.

    ``_extract_xlsx`` reads each sheet twice already -- once with values for
    the blocks, once without them to tell "empty" from "unevaluated formula".
    This is the same read as the first one, kept as cells rather than joined
    into tab-separated text, because ``sheetgrid`` splits a sheet into bands
    and a band boundary is a COLUMN. Joining first and splitting on tabs after
    would make an empty cell indistinguishable from a missing one.

    ``reset_dimensions()`` is called again on purpose: it is idempotent, and a
    stale ``<dimension>`` hint is the defect that made five sheets read as one
    row each. Trusting that the earlier call in this loop still applies would
    reintroduce it the moment the order of statements changes.
    """
    try:
        sheet.reset_dimensions()
    except Exception:
        pass
    rows = []
    for row_num, row in enumerate(sheet.iter_rows(values_only=True), 1):
        if row_num > MAX_SHEET_ROWS:
            break
        # The computed values go in HERE as well as into the text blocks. The
        # table store is what run_sql reads, and it was reading the same empty
        # cells the text did: SUM(total_qty) was 0.0 against a truth of 77,609
        # long after the text corpus had the right number.
        if overlay:
            row = [_overlay_value(overlay, row_num, index, value)
                   for index, value in enumerate(row, 1)]
        # ``None`` is kept as ``None``, not turned into ``""``. The two mean
        # different things to SQL: a NULL column sums to NULL and fails every
        # comparison visibly, while an empty-string column sums to 0.0 and
        # returns zero rows with ``status: "success"``. See sheetgrid._value.
        rows.append(list(row))
    return rows


# A column is reported as unevaluated only when EVERY data cell in it is blank
# but the formula view says the cells hold formulas. One blank cell in a mostly
# populated column is an ordinary gap and not worth a sentence.
UNEVALUATED_MAX_COLUMNS = 40


def _unevaluated_columns(path: str, doc) -> list:
    """Columns whose formula has no cached value, per sheet.

    ``openpyxl`` in ``data_only=True`` mode does not evaluate anything: it reads
    the cached result the spreadsheet program last wrote into the cell. A
    workbook produced by a script -- or exported by a tool that did not
    recalculate -- carries the formula with an EMPTY value element, so every
    such cell reads as ``None``.

    That is indistinguishable from a genuinely empty cell unless the formula
    view is consulted, which is why this reads the file a second time with
    ``data_only=False``. It is cheap (no values, read-only) and it is the only
    way to tell "no data here" from "the answer was never stored".

    Returns ``[{sheet, column, header, formulas, rows}]``, empty when every
    formula in the workbook has a cached value.
    """
    try:
        import openpyxl
    except Exception:
        return []
    grids = {g.get("sheet"): g.get("rows") or []
             for g in (doc.meta.get("grids") or [])}
    if not grids:
        return []

    out = []
    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=False)
    except Exception as exc:  # noqa: BLE001 - never fail an ingest over this
        doc.refusals.append(
            f"could not re-read the workbook to check formula results "
            f"({type(exc).__name__}: {exc})")
        return []
    try:
        for sheet in wb.worksheets:
            rows = grids.get(sheet.title)
            if not rows:
                continue
            try:
                sheet.reset_dimensions()
            except Exception:
                pass
            # Formula count per column letter, and the first row each appears
            # on. That row is what separates the header (a label) from the data
            # (which is empty), so the column's name can be read from above it.
            per_col = {}
            first_at = {}
            for row in sheet.iter_rows(max_row=MAX_SHEET_ROWS):
                for cell in row:
                    value = getattr(cell, "value", None)
                    if not isinstance(value, str) or not value.startswith("="):
                        continue
                    key = cell.column_letter
                    per_col[key] = per_col.get(key, 0) + 1
                    first_at.setdefault(key, cell.row)
            for letter, count in sorted(per_col.items()):
                index = _column_index(letter)
                if index is None:
                    continue
                first_row = first_at.get(letter, 1)
                # Only the rows BELOW the first formula count as data. The
                # header sits above it and holds a label, so including it made
                # every column look populated and the whole check found nothing.
                body = rows[first_row:]
                if not _column_is_blank(body, index):
                    continue
                out.append({
                    "sheet": sheet.title,
                    "column": letter,
                    "header": _column_header(rows, index, first_row),
                    "formulas": count,
                    "rows": len(body),
                })
                if len(out) >= UNEVALUATED_MAX_COLUMNS:
                    return out
    finally:
        wb.close()
    return out


def _column_still_blank(entry: dict, doc) -> bool:
    """True when a column the formula check flagged is blank even after
    evaluation, so the warning is still true.

    The check reads the FILE, which knows only what was saved; the overlay knows
    what was computed. A column is worth warning about only when both agree it
    is empty -- otherwise the note tells the reader not to trust data the corpus
    does hold.
    """
    sheet = entry.get("sheet")
    index = entry.get("index")
    if index is None:
        letter = entry.get("column") or ""
        index = _column_index(letter) if letter else None
    if index is None:
        return True
    for grid in doc.meta.get("grids") or []:
        if grid.get("sheet") != sheet:
            continue
        for row in grid.get("rows") or []:
            if index - 1 < len(row):
                value = row[index - 1]
                if value not in (None, "") and not (
                        isinstance(value, str) and not value.strip()):
                    return False
        return True
    return True


def _column_index(letter: str) -> Optional[int]:
    """``"AH"`` -> 33 (0-based). ``None`` for anything that is not a letter run."""
    if not letter or not letter.isalpha():
        return None
    index = 0
    for char in letter.upper():
        index = index * 26 + (ord(char) - ord("A") + 1)
    return index - 1


def _column_is_blank(rows: list, index: int) -> bool:
    """True when no data cell in this column holds a value."""
    seen = False
    for row in rows:
        if index >= len(row):
            continue
        cell = row[index]
        if cell is None or (isinstance(cell, str) and not cell.strip()):
            continue
        seen = True
        break
    return not seen


def _column_header(rows: list, index: int, formula_row: int) -> str:
    """The header text above this column's first formula, if there is one.

    The header is what makes the sentence usable: "column J" costs the model a
    SELECT * round trip, "column J (total_qty)" does not.
    """
    for back in range(max(0, formula_row - 1), -1, -1):
        if back >= len(rows):
            continue
        row = rows[back]
        if index >= len(row):
            continue
        cell = row[index]
        if cell is None:
            continue
        text = str(cell).strip()
        if text:
            return text
    return ""


def _unevaluated_notes(columns: list) -> list:
    """The sentences written into the corpus file, grouped by sheet."""
    by_sheet = {}
    for entry in columns:
        by_sheet.setdefault(entry["sheet"], []).append(entry)
    notes = []
    for sheet, entries in by_sheet.items():
        names = []
        for entry in entries:
            label = entry["header"] or entry["column"]
            names.append(f"{entry['column']} ({label})")
        notes.append(
            f"sheet {sheet}: {len(entries)} column(s) hold formulas with no "
            f"stored result -- {', '.join(names)}. Their cells are EMPTY, not "
            f"zero: a SUM or a comparison over them returns nothing, so do not "
            f"report 0 and do not report the column as having no data. Say the "
            f"value was not calculated in this file.")
    return notes


# A date column that names a delivery the workbook calls received, but which
# has not happened yet, is a data error the agent must not paper over. The ME4
# workbook has two: PO-5105 and PO-5120 carry actual_delivery 2026-12-06 and the
# status "Received", two days after the report date. Summing received cost
# including them gives 278,154.60; excluding them gives 273,342.60, and neither
# the workbook nor the agent said which it had done.
FUTURE_DATE_COLUMNS = ("actual_delivery", "delivery_date", "received_date",
                       "date_received", "ship_date")


def _normalised_label(text) -> str:
    """A header cell as a comparable key: lower case, spaces and dots as '_'."""
    return "_".join(str(text or "").strip().lower().replace(".", " ")
                    .split())


def _future_dated_note(path: str, doc) -> Optional[str]:
    """One sentence when a workbook claims a future event already happened.

    Reads the grids the table writer already holds, so it costs no second parse
    of the file. Returns None when there is nothing to say, which is the usual
    case: this fires only on a real inconsistency.

    The report date is the workbook's own "Report Date" cell when it has one,
    because a workbook may be generated ahead of the machine's clock; the
    machine's date is the fallback.
    """
    grids = doc.meta.get("grids") or []
    if not grids:
        return None
    today = _report_date(grids) or time.strftime("%Y-%m-%d")
    hits = []
    for grid in grids:
        rows = grid.get("rows") or []
        if len(rows) < 2:
            continue
        header = None
        for index, row in enumerate(rows[:10]):
            cells = [_normalised_label(c) for c in row]
            if any(cell in FUTURE_DATE_COLUMNS for cell in cells):
                header = (index, cells)
                break
        if header is None:
            continue
        index, cells = header
        columns = [i for i, cell in enumerate(cells)
                   if cell in FUTURE_DATE_COLUMNS]
        future = 0
        for row in rows[index + 1:]:
            for col in columns:
                if col >= len(row):
                    continue
                text = str(row[col] or "").strip()
                if len(text) >= 10 and text[:10] > today:
                    future += 1
                    break
        if future:
            hits.append((grid.get("sheet") or "?", future, today))
    if not hits:
        return None
    parts = [f"sheet {sheet}: {count} row(s) dated after {when}"
             for sheet, count, when in hits]
    return ("future-dated rows: " + "; ".join(parts) +
            ". A date after the report date cannot be a completed delivery or "
            "a count that has happened yet. If a total depends on these rows, "
            "say which rows you included -- the answer differs depending on it.")


def _report_date(grids: list) -> str:
    """The workbook's own "Report Date" value, as YYYY-MM-DD, or ''."""
    for grid in grids:
        for row in (grid.get("rows") or [])[:30]:
            for index, cell in enumerate(row[:-1]):
                label = str(cell or "").strip().lower()
                if label in ("report date", "as of", "as of date"):
                    value = row[index + 1]
                    text = str(value or "").strip()
                    if len(text) >= 10 and text[:4].isdigit():
                        return text[:10]
    return ""


def _extract_xlsx(doc: Document, path: str, _want_images: bool) -> None:
    """Every sheet, as ``sheet <title>`` blocks, with the sheets that failed named.

    Three things this version does that the last one did not, all measured on a
    workbook with five sheets:

      1. ``reset_dimensions()``. In ``read_only=True`` mode openpyxl trusts the
         ``<dimension ref="A1:AN29"/>`` element at the top of each sheet and
         ``iter_rows()`` yields exactly that range. When the element is stale or
         under-reported -- which Google Sheets exports and some LibreOffice
         paths do -- every sheet reads as ONE row. Reproduced by rewriting the
         dimension of the sample workbook to ``A1:A1``: five sheets, 5 blocks,
         159 characters, and NO refusal, against 15 blocks and 34,384
         characters with the real dimension. The data was there the whole time;
         the parser believed a hint. ``reset_dimensions()`` makes openpyxl scan
         the sheet instead of trusting the hint.
      2. A sheet whose formulas were never evaluated is REPORTED. The old
         docstring promised this and the code did not do it: ``data_only=True``
         returns None for an unevaluated formula, the sheet produced no blocks,
         and the workbook simply looked smaller.
      3. A sheet that is empty is named, so "the sheet is missing" and "the
         sheet has nothing in it" are different answers.
    """
    import openpyxl

    # EVALUATE FIRST. `data_only=True` reads the value the spreadsheet program
    # last SAVED, and a workbook written by a script carries the formula with an
    # empty value element. Measured on me4.zip: 15,149 formulas and ZERO cached
    # values, so nine computed columns of the 7-11 Inventory sheet were NULL --
    # total_qty, stock_value, item_status, days_to_expiry, expiry_status,
    # supplier_name, days_of_cover, gross_margin, profit_per_unit. The workbook
    # looked complete and answered nothing: SUM(total_qty) was NULL against a
    # truth of 77,609.
    #
    # `computed` is a {sheet: {(row, col): value}} overlay, and it wins wherever
    # it has a number. It is built once per file, and an empty overlay (no
    # formulas, or a workbook whose formulas are all cached) costs nothing.
    computed = _computed_cells(path, doc)

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    produced = {}
    try:
        sheet_titles = [s.title for s in wb.worksheets]
        for sheet in wb.worksheets:
            # See (1) above: this is the whole multi-sheet fix.
            try:
                sheet.reset_dimensions()
            except Exception:
                pass
            overlay = computed.get(sheet.title) or {}
            numbered = []
            capped = False
            for row_num, row in enumerate(sheet.iter_rows(values_only=True), 1):
                if row_num > MAX_SHEET_ROWS:
                    capped = True
                    break
                if overlay:
                    row = [_overlay_value(overlay, row_num, index, value)
                           for index, value in enumerate(row, 1)]
                cells = [_cell(c) for c in row]
                if any(cells):
                    numbered.append((row_num, "\t".join(cells)))
            if capped:
                doc.refusals.append(
                    f"sheet {sheet.title}: stopped at {MAX_SHEET_ROWS} rows")
            blocks = _sheet_blocks(sheet.title, numbered)
            for locator, body in blocks:
                doc.blocks.append((locator, body))
            produced[sheet.title] = len(blocks)
            # The tabular copy. ``numbered`` holds (row number, tab-joined
            # cells) and the band split needs the cells, not the join, so the
            # rows are re-read here from the same sheet object -- one extra
            # pass over data already in memory, no second open of the file.
            if numbered:
                grid_rows = _grid_rows(sheet, overlay)
                if grid_rows:
                    doc.meta.setdefault("grids", []).append(
                        {"sheet": sheet.title, "rows": grid_rows})
    finally:
        wb.close()

    doc.meta["sheets"] = sheet_titles
    doc.meta["sheet_blocks"] = produced

    empty = [t for t, n in produced.items() if n == 0]
    if empty:
        # Distinguish "nothing in the cells" from "formulas that were never
        # calculated". data_only=True cannot tell them apart, so ask again
        # without it -- read_only, no cell values, cheap.
        formulas = {}
        try:
            wb2 = openpyxl.load_workbook(path, read_only=True, data_only=False)
            try:
                for sheet in wb2.worksheets:
                    if sheet.title not in empty:
                        continue
                    try:
                        sheet.reset_dimensions()
                    except Exception:
                        pass
                    n = 0
                    for row in sheet.iter_rows(max_row=MAX_SHEET_ROWS):
                        for cell in row:
                            v = getattr(cell, "value", None)
                            if isinstance(v, str) and v.startswith("="):
                                n += 1
                    if n:
                        formulas[sheet.title] = n
            finally:
                wb2.close()
        except Exception as exc:
            doc.refusals.append(
                f"could not re-read the empty sheet(s) for formulas "
                f"({type(exc).__name__}: {exc})")
        for title in empty:
            n = formulas.get(title)
            if n:
                doc.refusals.append(
                    f"sheet {title}: {n} formula cell(s) have no cached value, "
                    f"so the sheet reads as empty. Open and re-save it in "
                    f"Excel/LibreOffice to store the results.")
            else:
                doc.refusals.append(f"sheet {title}: no non-empty cells")

    # A sheet that produced blocks can still be mostly unevaluated formulas, and
    # that is the case this check missed.
    #
    # The check above is scoped to sheets that produced ZERO blocks. The ME4
    # workbook's Inventory sheet produces plenty of blocks -- only the cells
    # are blank -- so it never fired, and the 9 computed columns (total_qty,
    # stock_value_php, margin_pct, days_to_expiry, stock_status, ...) were
    # stored as SQL NULL with nothing anywhere saying why. Measured: SUM of
    # total_qty was NULL against a truth of 77,609, and the agent answered
    # "the inventory data is currently empty" about a 1,555-row table.
    #
    # So: widen it to every sheet, and report per COLUMN, naming the header so
    # the sentence is usable without a lookup.
    # Only the columns that are STILL blank. Once the evaluator has computed a
    # column there is nothing to warn about, and a warning that lists nine
    # columns the corpus actually holds is worse than none: it tells the reader
    # not to trust data that is correct.
    doc.meta["unevaluated"] = [c for c in _unevaluated_columns(path, doc)
                               if _column_still_blank(c, doc)]
    for note in _unevaluated_notes(doc.meta["unevaluated"]):
        doc.refusals.append(note)
    future = _future_dated_note(path, doc)
    if future:
        doc.refusals.append(future)


def _extract_xls(doc: Document, path: str, _want_images: bool) -> None:
    """Legacy .xls via xlrd -- 100 KB against LibreOffice's 277 MB.

    Uses the same ``_sheet_blocks`` split as .xlsx: a legacy workbook with five
    worked sheets was previously one block per sheet, so a question about one
    row competed with every other row in the sheet. The row cap is reported
    here too, which it was not.
    """
    import xlrd

    book = xlrd.open_workbook(path)
    for sheet in book.sheets():
        numbered = []
        capped = False
        for r in range(sheet.nrows):
            if r >= MAX_SHEET_ROWS:
                capped = True
                break
            cells = [_cell(sheet.cell_value(r, c)) for c in range(sheet.ncols)]
            if any(cells):
                numbered.append((r + 1, "\t".join(cells)))
        if capped:
            doc.refusals.append(
                f"sheet {sheet.name}: stopped at {MAX_SHEET_ROWS} rows")
        blocks = _sheet_blocks(sheet.name, numbered)
        for locator, body in blocks:
            doc.blocks.append((locator, body))
        if not blocks:
            doc.refusals.append(f"sheet {sheet.name}: no non-empty cells")
        grid_rows = [[sheet.cell_value(r, c) for c in range(sheet.ncols)]
                     for r in range(min(sheet.nrows, MAX_SHEET_ROWS))]
        if grid_rows:
            doc.meta.setdefault("grids", []).append(
                {"sheet": sheet.name, "rows": grid_rows})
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
            rows.append("\t".join(_cell(c) for c in row))
    if rows:
        if capped:
            doc.refusals.append(f"stopped at {MAX_SHEET_ROWS} rows")
        doc.blocks.append((f"sheet {Path(path).stem}",
                           _titled(Path(path).stem, _clean("\n".join(rows)))))
    doc.meta["rows"] = len(rows)
    # A CSV is already one table with a header, so the band splitter is a
    # no-op on it -- but it is the same reader, so it goes through the same
    # path rather than a second one that can disagree.
    if rows:
        doc.meta.setdefault("grids", []).append({
            "sheet": Path(path).stem,
            "rows": [row.split("\t") for row in rows]})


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


def _mark_image_dir(img_root: str) -> None:
    """Claim ``<jail>/images`` as this module's picture output, once.

    The marker is written beside the directory, and its content is the
    directory's own name, so a jail can be read without guessing which of its
    folders this module wrote. Cheap: after the first ingest this is a
    ``stat``.
    """
    marker = _marker_path(os.path.dirname(os.path.abspath(img_root)))
    if os.path.exists(marker):
        return
    try:
        with open(marker, "w", encoding="utf-8") as fh:
            fh.write(os.path.basename(img_root) + "\n")
            fh.write(
                "Pictures extracted by WanDog's ingester (ingest.py).\n"
                "That directory is a derived artifact, not input: it is "
                "skipped when a folder is ingested so the same pictures are "
                "not re-parsed as new documents.\n")
    except OSError as exc:
        logger.debug("could not mark the image directory: %s", exc)


def _is_extracted_image_dir(path: str) -> bool:
    """Is ``path`` a picture directory this module wrote?

    The marker beside it decides, not the name -- see ``IMAGE_DIR_MARKER``. A
    directory without one is somebody's own folder of pictures and is ingested
    normally.
    """
    marker = _marker_path(os.path.dirname(os.path.abspath(path)))
    if not os.path.exists(marker):
        return False
    try:
        with open(marker, "r", encoding="utf-8", errors="replace") as fh:
            named = fh.readline().strip()
    except OSError:
        return False
    # The marker names one directory. A jail with a marked "images/" must not
    # cause some other folder to be skipped.
    return named == os.path.basename(os.path.abspath(path))


def _safe_stem(text: str) -> str:
    """A filename fragment safe on every filesystem, and short.

    Locators look like ``slide 4/img 2`` or ``page 12/fig 3``. Slashes and
    spaces are the two that break a path, so both collapse to ``_``. Length is
    capped because a locator is not a filename and a 200-character one would
    hit PATH_MAX on a nested session directory.
    """
    keep = []
    for ch in str(text or ""):
        if ch.isalnum() or ch in "-_.":
            keep.append(ch)
        else:
            keep.append("_")
    out = "".join(keep).strip("_")
    while "__" in out:
        out = out.replace("__", "_")
    return (out or "image")[:60]


def _image_placeholder(img: dict, loc: str, path: str = "") -> str:
    """One line standing in for a picture that produced no text.

    Not a caption, and it must not read like one -- a model that mistakes this
    for a description will answer from it. It states what is known: a picture
    is at this locator, roughly how big it is, and that nothing read it.

    It also states WHERE the picture is. The earlier version told the model to
    "ask for captioning" and gave it no way to do so: there was no such tool,
    and with captioning off by default the bytes were never written to disk, so
    even a tool could not have found them. A promise nothing can keep is worse
    than silence, because it reads as an instruction the model failed to
    follow. Now the path is in the text, and ``caption_image`` takes it.
    """
    kb = max(1, len(img.get("bytes") or b"") // 1024)
    kind = img.get("source") or "embedded"
    origin = "drawn (vector)" if kind == "vector" else "embedded"
    raster = bool(img.get("ext"))
    where = f" Saved at {path}." if path else ""
    if not raster:
        # A metafile (EMF/WMF) or something else that is not a raster image. No
        # vision call can describe it and no OCR can read it, so saying "call
        # caption_image" would send the model to a tool that can only fail.
        return (f"[picture at {loc}: {origin}, {kb} KB. It is a vector metafile, "
                f"not a raster image, so it cannot be described or OCR'd. Its "
                f"content is not searchable.{where}]")
    how = (" Call caption_image with that path to describe it."
           if path else " It was not saved, so it cannot be described later.")
    return (f"[picture at {loc}: {origin}, {kb} KB. No text was read from it "
            f"and it was not described.{where}{how}]")


# How much of a slide's text to repeat at the top of each of its picture
# blocks. Long enough to identify the slide, short enough not to swamp the
# caption that follows it.
_PICTURE_LEAD_CHARS = 220

_PICTURE_LOC_RE = re.compile(r"^(?P<slide>[^/]+)/img (?P<n>\d+)$")


def _picture_heading(loc: str, ordinal: int, siblings: int) -> str:
    """The heading for a picture block: its slide, and which picture it is.

    ``slide 5/img 5`` becomes ``slide 5 (picture 1 of 1)`` -- see the module
    note above for why the locator is widened rather than kept. ``page 12/img
    3`` becomes ``page 12 (picture 2 of 2)`` by the same rule, so a PDF gets the
    same treatment without a second code path.

    ``ordinal`` is the position WITHIN the slide, not the picture's global
    index. Using the global index produced "slide 4 (picture 4 of 3)" on the
    real deck -- a slide with three pictures whose numbers happened to be 2, 3
    and 4 -- which is both wrong and obviously so to a reader.

    An unrecognised locator is returned unchanged: inventing a heading for a
    format this does not understand would be worse than leaving it alone.
    """
    m = _PICTURE_LOC_RE.match(loc or "")
    if not m:
        return loc
    slide = m.group("slide")
    if siblings > 1:
        return f"{slide} (picture {ordinal} of {siblings})"
    return f"{slide} (picture)"


def _slide_of(loc: str) -> str:
    """The slide/page a picture locator belongs to, or "" when there is none."""
    m = _PICTURE_LOC_RE.match(loc or "")
    return m.group("slide") if m else ""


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

    # Idempotent. ingest_file calls see(), and a caller that wants captions
    # after the fact calls it again on the same Document; running it twice
    # appended every block a second time. Measured: a 2-slide deck came back
    # with ('slide 1/img 1', ...) and ('slide 2 picture', ...) each present
    # twice, so the corpus carried a doubled pointer section and local_search
    # ranked the same sentence against itself. A second run has to REPLACE
    # what the first one wrote, not add to it -- so the index of the first
    # block written by the previous run is remembered, and everything from
    # there on is this pass's to rewrite.
    if doc.meta.get("_seen_at") is not None:
        doc.blocks = doc.blocks[: doc.meta["_seen_at"]]
        for img in doc.images:
            img.pop("ocr_chars", None)
            img.pop("caption_chars", None)
    doc.meta["_seen_at"] = len(doc.blocks)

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

    # Persist every extracted picture, whether or not a caption is being made
    # now. This is the difference between an image that can be captioned later
    # and one that is gone forever.
    #
    # Before this, the bytes were only written to disk inside the `have_vision`
    # branch, because the vision call reads a *path*. With captioning off by
    # default, the fast path wrote nothing: the picture was extracted, counted
    # in `images`, turned into a placeholder that said "ask for captioning" --
    # and then the bytes were dropped when the Document was garbage collected.
    # No later pass could recover them, so that promise was unkeepable by
    # construction, not just unimplemented. Measured: 34 images on disk in the
    # session's uploads/ after four ingests of a 46-image corpus.
    #
    # The name is stable across runs -- the same picture in the same document
    # gets the same path -- so a caption cache keyed on the path survives a
    # re-ingest of the same file.
    img_root = os.path.join(jail_dir, "images")
    try:
        os.makedirs(img_root, exist_ok=True)
        _mark_image_dir(img_root)
    except OSError:
        img_root = jail_dir
    stem = _safe_stem(Path(doc.source_path).stem) if doc.source_path else "doc"
    persisted = 0

    # How many pictures share each slide, so a heading can say "1 of 3", and a
    # running count so the ordinal is the position within the slide.
    _per_slide = {}
    for _img in doc.images:
        _s = _slide_of(_img.get("locator") or "")
        if _s:
            _per_slide[_s] = _per_slide.get(_s, 0) + 1
    _seen_on_slide = {}
    # The slide's own text, by locator, for the "On this slide" line. Read from
    # the blocks already built, before this loop appends any picture block.
    _slide_text = {}
    for _loc, _text in doc.blocks:
        _slide_text[_loc] = " ".join((_text or "").split())

    for idx, img in enumerate(doc.images, 1):
        data = img["bytes"]
        loc = img["locator"] or "image"
        # Every block this picture produces is headed by the SLIDE, with the
        # picture named in parentheses, and opens with the slide's own text.
        # See the module note: this is what lets one retrieved chunk answer
        # "what is on slide 5", under a two-chunks-per-file cap.
        _slide = _slide_of(loc)
        _seen_on_slide[_slide] = _seen_on_slide.get(_slide, 0) + 1
        head = _picture_heading(loc, _seen_on_slide[_slide],
                                _per_slide.get(_slide, 1))
        _lead = _slide_text.get(_slide, "") if _slide else ""
        if _lead:
            # Capped: the slide's full text is its own block, one hit away.
            # Repeating all of it into every picture block on the slide made a
            # six-picture slide carry 554 characters six times over, which
            # lengthens the chunk enough to depress its own BM25 score and
            # spends context the caption needs.
            if len(_lead) > _PICTURE_LEAD_CHARS:
                _lead = _lead[:_PICTURE_LEAD_CHARS].rsplit(" ", 1)[0] + " ..."
            _lead = f"On this slide: {_lead}"

        ocr_text = _ocr_bytes(data, img.get("ext", "png"))
        if ocr_text:
            doc.blocks.append((f"{head} -- text" if loc else "text",
                               (f"{_lead}\n{ocr_text}".strip()
                                if _lead else ocr_text)))
            img["ocr_chars"] = len(ocr_text)

        # Write first, caption second -- so the bytes exist either way.
        ext = img.get("ext") or ""
        # An empty ext means the bytes are not a raster image: an EMF or WMF
        # metafile, which PowerPoint uses for charts and equations. Saving it as
        # ".png" was the old behaviour and it poisoned everything downstream --
        # the vision endpoint rejects it, OCR reads nothing, and the file looks
        # corrupt rather than unsupported. Save it with its true extension (or
        # none) and say plainly that it cannot be described.
        if ext:
            out = os.path.join(img_root, f"{stem}--{_safe_stem(loc)}.{ext}")
        else:
            out = os.path.join(img_root, f"{stem}--{_safe_stem(loc)}")
        try:
            with open(out, "wb") as fh:
                fh.write(data)
            img["path"] = out
            persisted += 1
        except OSError as exc:
            doc.refusals.append(f"{loc}: could not save the picture to disk ({exc})")

        if not ext:
            # No raster bytes: nothing can read it, so do not spend an OCR or a
            # vision call finding that out.
            doc.blocks.append((head,
                               (f"{_lead}\n\n{_image_placeholder(img, loc, out)}"
                                .strip() if _lead
                                else _image_placeholder(img, loc, out))))
            continue

        if not have_vision:
            if not ocr_text:
                # Nothing searchable came out of this picture. Say it exists
                # anyway: without a block its locator never reaches the index,
                # so no question can find it and no answer can cite it -- the
                # picture is extracted, counted, and still invisible.
                doc.blocks.append((head,
                                   (f"{_lead}\n\n{_image_placeholder(img, loc, out)}"
                                    .strip() if _lead
                                    else _image_placeholder(img, loc, out))))
            continue

        if not img.get("path"):
            continue
        try:
            caption_text = llm.describe_image(img["path"])
        except Exception as exc:
            doc.refusals.append(f"{loc}: vision call failed ({exc})")
            if not ocr_text:
                doc.blocks.append((loc, _image_placeholder(img, loc, out)))
            continue
        if caption_text:
            doc.blocks.append((f"{head} -- description" if loc else "description",
                               (f"{_lead}\n\n{_clean(caption_text)}".strip()
                                if _lead else _clean(caption_text))))
            img["caption_chars"] = len(caption_text)
        elif not ocr_text:
            doc.blocks.append((loc, _image_placeholder(img, loc, out)))

    doc.meta["images_persisted"] = persisted

    # A picture shown on more than one slide. The bytes were deduplicated at
    # extract time -- one image, one vision call -- but the OTHER slides still
    # show it, and before this the only trace of it was under the first
    # slide's locator. A question about slide 22 then found nothing, because
    # nothing in the corpus said slide 22 had a figure on it. One short block
    # per repeat, pointing at the locator that holds the text.
    #
    # The locator must not be the slide's own name. It used to be: a repeat on
    # slide 5 was written as ``## slide 5``, which is also the heading of the
    # slide-5 text block. The corpus then held TWO ``## slide 5`` sections, the
    # second containing only the pointer. Measured on the ME4 deck: slides 5,
    # 13, 17, 18, 22 and 26 each had a duplicated heading, and on 13/17/18/22/26
    # -- slides that carry no text of their own -- the pointer was the only
    # thing under the name, so a question about that slide retrieved a sentence
    # saying the answer was somewhere else. ``slide N picture`` cannot collide
    # with a text block, because a text block's locator is ``slide N``.
    #
    # And it is only written when the slide has no block of its own. It usually
    # does: on the ME4 deck all 38 slides carry text, so "## slide 22" already
    # makes slide 22 findable and the pointer adds no reach -- while costing
    # real ranking. The pointers are near-identical short chunks, and BM25
    # rewards a short chunk that matches the query terms, so six of them took
    # the top six places for "is there a picture on slide 30" and pushed the
    # actual answer (slide 30/img 34) to eighth. Measured after removing the
    # redundant ones: that query now returns slide 30/img 34 first.
    have = {loc for loc, _t in doc.blocks}
    for img in doc.images:
        for other in img.get("also_at") or []:
            if other in have:
                continue
            doc.blocks.append((
                f"{other} picture",
                f"[the picture on {other} is the one described under "
                f"{img.get('locator', 'an earlier slide')}]"))
            have.add(other)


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
                caption: bool = True, images: Optional = None) -> Document:
    """One file -> one Document. The only entry point (§4.1).

    Raises ``IngestRefused`` for a file that will not be read, with a sentence
    a person can act on. A partially readable file returns a Document whose
    ``refusals`` list says what was skipped -- never a silent partial.

    ``caption`` and ``images`` are two different questions, and conflating them
    was a bug worth naming. The extractor used to be called as
    ``extractor(doc, path, caption)``, so ``caption=False`` did not mean "skip
    the vision call" -- it meant "do not even look for pictures". Measured on
    the ME4 sample: ``caption=False`` gave the deck 0 images and the PDF 0
    images; ``caption=True`` gave 22 and 4. A caller who wanted a fast ingest
    with no captions got a corpus with no images in it at all, and nothing said
    so. Now ``images=None`` means "follow caption" (the old behaviour, kept so
    no caller changes meaning), and ``images=True, caption=False`` is a fast
    ingest that still records every picture -- OCR runs, the vision call does
    not, and the refusal list says which.
    """
    doc = Document(source_path=str(path))
    kind = sniff(path)
    doc.kind = kind
    ext = Path(path).suffix.lower()
    doc.meta["size"] = os.path.getsize(path)
    # Capture the content id HERE, while the bytes are still on disk.
    #
    # An archive member's ``source_path`` is a temp directory that
    # ``ingest_paths`` deletes before the corpus is written, so a lazy id read
    # there fell back to hashing the archive's name -- and the archive is
    # re-named on every upload. Ten uploads of one zip wrote ten corpus files
    # for one deck. This is the one moment the bytes are guaranteed present.
    doc.content_id = _content_id(str(path), kind, doc.meta)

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

    # ``images`` decoupled from ``caption``: see the docstring. None keeps the
    # old meaning exactly, so no existing caller changes behaviour.
    want_images = caption if images is None else bool(images)

    if extractor is _extract_pdf:
        try:
            extractor(doc, str(path), want_images)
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
            extractor(doc, str(path), want_images)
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
                 on_document: Optional = None,
                 images: Optional = None) -> list:
    """Many files (and archives) -> many Documents.

    Archives recurse here rather than in ``ingest_file`` so the depth counter
    and the extracted-files lifetime live in one place. ``on_document`` is the
    stage-8 hook: it is called once per document so the caller can emit a
    progress event, and it is called for refusals too.
    """
    docs: list = []
    # Where extracted pictures are written. The archive temp dir is deleted at
    # the end of this loop, so a picture written there is gone before anyone can
    # caption it -- measured: a 46-image zip left 0 files on disk and 0 pending
    # captions. Persistent pictures belong in the caller's jail; the unpack
    # directory is for unpacking only.
    image_home = jail_dir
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
                        docs.extend(ingest_paths([member],
                                                 jail_dir=tmpdir,
                                                 caption=caption,
                                                 on_document=on_document,
                                                 images=images))
                        continue
                    try:
                        d = ingest_file(member, jail_dir=image_home or tmpdir,
                                        caption=caption, images=images)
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
            doc = ingest_file(path, jail_dir=jail_dir, caption=caption,
                              images=images)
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
def _corpus_owner_id(path: str) -> str:
    """The document id a corpus file names in its own header, or ``""``.

    Written by ``write_text_corpus`` as ``Doc: <id>``, the third line of every
    corpus file. It exists so that "which document is this file?" is a fact on
    disk rather than an inference from the filename -- the inference that let
    one ``deck.pptx`` delete another. Files written before the line existed
    return ``""``, which the prune treats as "unknown, still eligible".
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            head = fh.read(400)
    except OSError:
        return ""
    for line in head.splitlines()[:6]:
        if line.startswith("Doc: "):
            return line[len("Doc: "):].strip()
    return ""


def _is_our_corpus_file(path: str) -> bool:
    """Is this file a corpus .md this module wrote, rather than a user's file?

    The prune in ``write_text_corpus`` deletes, so it must be certain. Every
    file this module writes opens with ``# <name>``, a blank line, and
    ``Source: <path>``. Nothing else in a corpus directory has that shape, and
    a user's own ``report--draft.md`` does not.

    Only the first 400 bytes are read: the header is at the top, and a 300 KB
    deck should not be read twice to decide whether to delete it.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            head = fh.read(400)
    except OSError:
        return False
    lines = head.splitlines()
    if len(lines) < 3 or not lines[0].startswith("# "):
        return False
    return any(line.startswith("Source: ") for line in lines[1:5])


def _display_source(doc) -> str:
    """The path to print in the corpus header: readable, and still resolvable.

    An archive member's ``source_path`` is the temp directory it was unpacked
    into -- ``/home/<user>/sandbox/tmp/wandog_unpack_7tbziuku/me4/report.pdf``
    -- and that directory is deleted before the corpus is written. Measured on
    me4.zip: all 6 markdown headers carried a path that no longer existed, and
    in hybrid mode the model called ``bash`` to go looking for it. A citation
    that cannot be followed is worse than no citation, because it looks
    authoritative.

    So an archive member is named by what a person can act on: the member's
    name, inside the archive they uploaded. The absolute path is not lost --
    it stays on the Document, and the ``Archive:`` line still names the zip.
    """
    archive = doc.meta.get("archive") or ""
    if archive:
        return f"{doc.name} (from {archive})"
    path = str(doc.source_path or "")
    if not path:
        return doc.name or ""
    # A plain upload keeps its real path: it is inside the session, it exists,
    # and a person can open it.
    return path


def write_text_corpus(docs: Iterable[Document], dest_dir: str,
                      on_event: Optional[Callable] = None,
                      prune_stale: bool = True) -> list:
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
    pruned = []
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
            f"Source: {_display_source(doc)}",
            f"Type: {doc.kind}",
            # The document's own id, so "which document is this file?" is a
            # fact on disk. The prune used to answer it from the filename stem,
            # which two unrelated ``deck.pptx`` uploads share.
            f"Doc: {doc.id}",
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
        # What the parser could not do, written where the model will read it.
        #
        # doc.refusals already held the sentences -- "28 picture(s) skipped
        # (cap 24 images per document)", "vision captioning was not run" -- but
        # they were only ever shown in doctor output and the dashboard. The
        # corpus file, which is the ONLY thing local_search indexes and the only
        # thing the model reads, carried no trace of them. So the model was told
        # a 38-slide deck had 24 pictures and nothing told it the number had been
        # cut, which is why "the images are still not ingested" kept coming back
        # as a parser question when the parser had found all 52.
        if doc.refusals:
            # Its own section, not loose lines above the first heading. Loose
            # lines become part of the preamble, and the indexer folds the
            # preamble into the FIRST locator block -- which made slide 1 the
            # strongest chunk in the document. See the note in the branch
            # commit: "what is on slide 1" returned the title slide's
            # boilerplate ahead of slide 1's content.
            lines += ["## about this file", "",
                      "Incomplete: this file was only partly read."]
            for r in doc.refusals:
                lines.append(f"- {r}")
            lines.append("")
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
        # Prune the residue: corpus files for this same source document that
        # this write does not own.
        #
        # ``Document.stale_corpus_files`` was written to find these and was
        # called from NOWHERE (grep: only a test), so every id the broken lazy
        # lookup ever produced stayed on disk and stayed indexed. Measured on
        # the live session: one deck present as 10 corpus files, 721 chunks
        # between them, all ranked against each other -- and because each is a
        # different path, the per-file chunk cap never bound.
        #
        # Deleting is destructive, so the guard is narrow: only a file whose
        # own head is this module's corpus format is eligible, and only when
        # its stem matches this document's stem exactly. A user's own
        # ``report--notes.md`` in the corpus directory is left alone.
        if prune_stale:
            for stale in doc.stale_corpus_files(dest_dir):
                if _is_our_corpus_file(stale):
                    try:
                        os.remove(stale)
                        pruned.append(stale)
                    except OSError as exc:
                        logger.warning("could not prune %s: %s", stale, exc)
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
    # The caller wants to know the corpus got smaller as well as larger: a
    # silent prune is indistinguishable from a file that was never written.
    write_text_corpus.pruned = pruned
    return written


def _safe_stem(stem: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._ -]", "_", stem).strip()
    stem = re.sub(r"\s+", "_", stem)
    return (stem or "document")[:80]


def _corpus_source_names(dest_dir: str) -> set:
    """Which source documents the corpus still holds, by their own header.

    The corpus filename is NOT the source name: a workbook becomes
    ``RF_Q1--95290d66.md`` and the catalog records it as ``RF Q1.xlsx``. So a
    set built from ``*.md`` filenames matches nothing, and every call concluded
    the workbook was gone and dropped its tables -- measured: uploading a deck
    into a corpus that held the workbook emptied the catalog.

    The ``Source:`` line the corpus format already carries is the mapping, and
    it is the same header ``_is_our_corpus_file`` trusts before deleting.
    """
    names = set()
    for path in Path(dest_dir).glob("*.md"):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                head = fh.read(400)
        except OSError:
            continue
        for line in head.splitlines()[1:5]:
            if line.startswith("Source: "):
                # The header names an archive member as "report.pdf (from
                # me4.zip)", because the temp path it was unpacked to is gone by
                # the time anyone reads the corpus. The catalog keys tables by
                # the bare file name, so the suffix is stripped here -- without
                # this, every archive member looked like a source the corpus no
                # longer held, and its tables were dropped on the next upload.
                text = line[len("Source: "):].strip()
                text = text.split(" (from ")[0].strip()
                names.add(os.path.basename(text))
                break
    return names


# ---------------------------------------------------------------------------
# The tabular copy: one real table per (sheet, band)
# ---------------------------------------------------------------------------
def write_table_corpus(docs: Iterable, dest_dir: str) -> dict:
    """Write ``tables.sqlite3`` beside the markdown, one real table per band.

    Why a second artifact and not a replacement for the .md: the two answer
    different questions, and the corpus is the one that is already measured.
    ``local_search`` ranks passages and cites a locator ("sheet Bisection"),
    which is what a voice answer needs. A question with an arithmetic answer --
    "which iteration first brings the exit criterion under tol" -- has no
    passage that contains it, because the comparison is a column of 20 rows.
    Both artifacts are written from the same parse, so they cannot disagree
    about what the file contains.

    Rebuilt, not merged. The database is derived from the documents in this
    call; an upload that replaces a workbook must not leave the old sheet's
    rows queryable under the new file's name.

    A corpus with no spreadsheets gets no database at all -- and an existing
    one is removed, so a stale table cannot outlive the sheet it came from.
    """
    docs = list(docs)
    db_path = os.path.join(dest_dir, sheetgrid.TABLES_FILENAME)
    entries = []
    for doc in docs:
        for grid in doc.meta.get("grids") or []:
            entries.append({"source": doc.name,
                            "sheet": grid.get("sheet") or "",
                            "rows": grid.get("rows") or []})

    # The unit of replacement is the source document, not the database.
    #
    # A corpus holds several uploads, and each one is a separate ingest call.
    # Rebuilding the whole file on every call meant that uploading a deck after
    # a workbook deleted the workbook's tables -- measured, the deck removed
    # `bisection_b1` from a corpus that still held `RF Q1.xlsx`, and run_sql
    # then answered "no such table" about a file that was still there.
    #
    # So: drop and rewrite only the sources in THIS call, and drop any source
    # the corpus no longer holds. The corpus directory is the authority on what
    # is still there, which is why this walks it rather than trusting the
    # caller's list.
    live = _corpus_source_names(dest_dir)
    live.update(entry["source"] for entry in entries)

    if not entries and not os.path.exists(db_path):
        return {"db": "", "tables": [], "skipped": [], "size_bytes": 0,
                "documents_with_tables": 0}

    result = sheetgrid.write_sqlite(entries, db_path, rebuild=False,
                                    live_sources=live)
    result["documents_with_tables"] = len({e["source"] for e in entries})
    # The drawn hierarchy, and then the relation views over everything above.
    # Both run here rather than in a second pass, so `tables.sqlite3` is never
    # observable in a state where the catalog has a table and the views over it
    # do not exist.
    boxes = _write_org_positions(docs, db_path)
    result["org_positions"] = boxes
    try:
        import relations
        built = relations.build(db_path)
        result["relations"] = {"views": built.get("views") or [],
                               "skipped": built.get("skipped") or []}
    except Exception as exc:  # noqa: BLE001 - a view is an improvement, not a
        # dependency: a corpus whose tables are correct but whose views failed
        # must still answer `run_sql`.
        logger.warning("relation views not built: %s: %s",
                       type(exc).__name__, exc)
        result["relations"] = {"views": [], "skipped": [
            {"view": "*", "why": f"{type(exc).__name__}: {exc}"}]}
    return result


# The org chart's columns. Named here, not derived from a document header,
# because there is no header: the values come from the drawn boxes.
ORG_SCHEMA = """
CREATE TABLE IF NOT EXISTS org_position (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT,          -- "Dept. Chair, AI Systems"
    holder      TEXT,          -- "Dr. Noah F. Garcia"
    credentials TEXT,          -- "Ph.D. CS (CMU)"
    level       TEXT,          -- chancellor | vice chancellor | dean | chair
    parent_id   INTEGER,       -- the box above, by id
    reports_to  TEXT,          -- the parent's title, resolved
    source      TEXT,
    locator     TEXT,
    box         TEXT           -- x0,y0,x1,y1 -- the geometry, kept as evidence
);

-- Phase D: the people the document NAMES, which is a different set from the
-- positions it DRAWS. On UAI_Org_Chart.pdf the chart has 22 boxes and the
-- prose names 2 more who are explicitly "not expanded", so "how many people"
-- has three defensible answers: 13 chairs, 22 drawn, 24 named.
--
-- Kept as its own table rather than as rows in `org_position`, because a
-- person in a sentence has no box, no parent and no level -- putting them in
-- `org_position` would make them countable as positions and inflate the
-- hierarchy the chart actually draws.
CREATE TABLE IF NOT EXISTS org_named (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT,          -- "Grace U. Fuentes"
    title       TEXT,          -- "Dir., Research Ethics Board" when the prose says
    drawn       INTEGER,       -- 1 when a box in this document holds them
    source      TEXT,
    locator     TEXT
);
"""


def _write_org_positions(docs: Iterable, db_path: str) -> dict:
    """Write ``org_position`` from the box trees the PDF extractor found.

    Rebuilt per source, exactly like the tables: a chart that is re-uploaded
    with one fewer chair must not leave the missing chair queryable.

    The split into title / holder / credentials is a parse of one drawn string.
    It is deliberately conservative -- the title is everything before the first
    em dash or the first ``Dr.``/``Ms.``/``Mr.``, the rest is the holder and
    their credential -- and a box it cannot split keeps its whole text as the
    title rather than losing the row. A row that is a whole sentence is still
    countable; a dropped row is a wrong count.
    """
    import sqlite3 as _sqlite

    rows = []
    sources = set()
    for doc in docs:
        boxes = doc.meta.get("boxes") or []
        if not boxes:
            continue
        sources.add(doc.name)
        for idx, box in enumerate(boxes, 1):
            title, holder, cred = _split_position(box.get("text") or "")
            rows.append({
                "id": len(rows) + 1,
                "title": title,
                "holder": holder,
                "credentials": cred,
                "level": _position_level(title),
                "parent_text": box.get("parent") or "",
                "source": doc.name,
                "locator": f"page {box.get('page') or 1} box {idx}",
                "box": ",".join(str(v) for v in (box.get("rect") or [])),
            })

    if not os.path.exists(db_path):
        return {"written": 0, "sources": 0}

    conn = _sqlite.connect(db_path)
    try:
        conn.executescript(ORG_SCHEMA)
        for source in sorted(sources):
            conn.execute("DELETE FROM org_position WHERE source=?", (source,))
            conn.execute("DELETE FROM org_named WHERE source=?", (source,))
        # A source the corpus no longer holds must not keep its positions. The
        # same rule the tables follow, for the same reason.
        live = _corpus_source_names(os.path.dirname(db_path) or ".")
        for (source,) in conn.execute(
                "SELECT DISTINCT source FROM org_position").fetchall():
            if source not in live and source not in sources:
                conn.execute("DELETE FROM org_position WHERE source=?", (source,))
        for (source,) in conn.execute(
                "SELECT DISTINCT source FROM org_named").fetchall():
            if source not in live and source not in sources:
                conn.execute("DELETE FROM org_named WHERE source=?", (source,))
        if rows:
            # The id must NOT be a position in this call's list.
            #
            # It was `len(rows) + 1`, which is a per-call index written into a
            # table keyed on id -- so the first box of every chart in the corpus
            # claimed id 1. Measured: a second chart uploaded into the same
            # directory REPLACED the first chart's Chancellor and re-pointed its
            # Dean at the second chart's root. The corpus then held two charts
            # and answered about one of them.
            #
            # SQLite assigns the id now, and the parent is resolved by TITLE
            # WITHIN THE SAME SOURCE, which is what "the box above" means.
            conn.executemany(
                "INSERT INTO org_position "
                "(title,holder,credentials,level,reports_to,source,locator,box) "
                "VALUES (?,?,?,?,?,?,?,?)",
                [(r["title"], r["holder"], r["credentials"], r["level"],
                  _split_position(r["parent_text"])[0],
                  r["source"], r["locator"], r["box"]) for r in rows])
            # Second pass: the ids exist now, so a parent can be looked up.
            # Scoped by source, because two charts both draw a "Chancellor".
            for r in rows:
                parent_title = _split_position(r["parent_text"])[0]
                if not parent_title:
                    continue
                found = conn.execute(
                    "SELECT id FROM org_position WHERE source=? AND title=? "
                    "AND id <> (SELECT MAX(id) FROM org_position "
                    "           WHERE source=? AND title=? AND locator=?) "
                    "LIMIT 1",
                    (r["source"], parent_title, r["source"], r["title"],
                     r["locator"])).fetchone()
                if found is None:
                    found = conn.execute(
                        "SELECT id FROM org_position WHERE source=? AND title=? "
                        "LIMIT 1", (r["source"], parent_title)).fetchone()
                if found is not None:
                    conn.execute(
                        "UPDATE org_position SET parent_id=? "
                        "WHERE source=? AND title=? AND locator=?",
                        (found[0], r["source"], r["title"], r["locator"]))
            # The people the prose names but the chart does not draw.
            _write_named_people(conn, rows, sources)
        conn.commit()
        return {"written": len(rows), "sources": len(sources)}
    finally:
        conn.close()


def _write_named_people(conn, rows: Iterable, sources: Iterable) -> int:
    """Record everyone the chart NAMES, drawn or only described.

    Phase D's third count. The chart draws 22 boxes; its closing paragraph says

        "Also reporting to the Vice Chancellors (not expanded): ... Research
         Ethics Board (Dir. Dr. Grace U. Fuentes ...) ... IT Services (CIO:
         Mr. Leo M. Park ...)"

    so the document names 24 people while drawing 22 positions. Both are true,
    and a tool that knows only one of them cannot say which the caller meant.

    `drawn` marks which is which, because "how many people are on the chart" is
    a different question from "how many people does this document name".
    """
    # The box's holder keeps the honorific ("Dr. Noah F. Garcia"); the regex
    # strips it ("Noah F. Garcia"). Comparing the two as written marked every
    # drawn person as undrawn, which doubled the count to 46. The honorific is
    # therefore removed from BOTH sides before the comparison.
    drawn = set()
    for r in rows:
        holder = _person_key(r.get("holder") or "")
        if holder:
            drawn.add(holder)

    named = []
    for source in sorted(sources):
        text = _org_source_text(conn, source)
        for name in _named_people_in(text):
            key = _person_key(name)
            named.append({"name": name, "drawn": 1 if key in drawn else 0,
                          "source": source, "locator": "page 1 prose"})
        # A box's holder is named even when the prose never repeats them.
        already = {_person_key(n["name"]) for n in named}
        for holder in sorted(drawn):
            if holder not in already:
                named.append({"name": holder, "drawn": 1, "source": source,
                              "locator": "page 1 box"})
    if named:
        conn.executemany(
            "INSERT INTO org_named(name,title,drawn,source,locator) "
            "VALUES (?,?,?,?,?)",
            [(n["name"], "", n["drawn"], n["source"], n["locator"])
             for n in named])
    return len(named)


def _org_source_text(conn, source: str) -> str:
    """The prose of one source, from the corpus markdown beside the database.

    The box text is already in `org_position`; what this needs is the PARAGRAPH
    the boxes do not contain, and that lives in the `.md` the same ingest wrote.
    """
    corpus = os.path.dirname(conn.execute("PRAGMA database_list").fetchone()[2])
    if not corpus:
        return ""
    for path in Path(corpus).glob("*.md"):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                body = fh.read()
        except OSError:
            continue
        if f"Source: {source}" in body[:400]:
            return body
    return ""


def _person_key(name: str) -> str:
    """A person's name without the honorific, for comparing two spellings.

    "Dr. Noah F. Garcia" and "Noah F. Garcia" are one person, and the chart
    writes them both ways -- the box carries the honorific, the closing
    paragraph sometimes does too and sometimes does not.
    """
    name = " ".join((name or "").split())
    name = re.sub(r"^(?:Dr|Mr|Ms|Mrs|Prof|Atty|Engr)\.?\s+", "", name)
    return name.strip()


def _named_people_in(text: str) -> List[str]:
    """Names carrying an honorific, deduplicated, in first-appearance order.

    The honorific is required. Without it a title counts as a person: this
    chart's boxes read "Dept. Chair, AI Systems", and a bare capitalised-phrase
    match would put "AI Systems" on the list of people.
    """
    import relations

    seen: List[str] = []
    for name in relations.PERSON_NAME_RE.findall(text or ""):
        name = " ".join(name.split())
        if name and name not in seen:
            seen.append(name)
    return seen


def _split_position(text: str) -> tuple:
    """(title, holder, credentials) from one box's drawn text.

    The corpus writes a box as ``Title`` then ``Name -- Credentials``, often
    with the title wrapped over two lines and the name's own line ending in an
    em dash. Splitting on the dash alone leaves the title and half the name
    fused, which is why the honorific is also a boundary.
    """
    text = " ".join((text or "").split())
    if not text:
        return "", "", ""
    # An honorific starts the person. Everything before it is the title.
    m = re.search(r"\b(Dr|Mr|Ms|Mrs|Prof|Atty|Engr)\.\s", text)
    if m and m.start() > 0:
        title, rest = text[:m.start()].strip(), text[m.start():].strip()
    elif " \u2014 " in text:
        title, rest = text.split(" \u2014 ", 1)
        title, rest = title.strip(), rest.strip()
        return title, "", rest
    else:
        return text, "", ""
    if " \u2014 " in rest:
        holder, cred = rest.split(" \u2014 ", 1)
        return title, holder.strip(), cred.strip()
    return title, rest, ""


def _position_level(title: str) -> str:
    """The row of the chart a title sits on. Used to answer "how many chairs"."""
    t = (title or "").lower()
    if t.startswith("chancellor"):
        return "chancellor"
    if t.startswith("vice chancellor"):
        return "vice chancellor"
    if t.startswith("dean"):
        return "dean"
    if "chair" in t:
        return "chair"
    return "other"


# ---------------------------------------------------------------------------
# The cross-file copy: which documents mention what
# ---------------------------------------------------------------------------
def write_graph_corpus(docs: Iterable, dest_dir: str) -> dict:
    """Write ``graph.sqlite3`` beside the markdown: entities and their documents.

    A third artifact, for the same reason the second one exists -- the three
    answer different questions, and none of them replaces another:

        local_search   which PASSAGE is about this   (ranked, cited)
        run_sql        what the numbers ARE          (arithmetic)
        coverage       which DOCUMENTS mention this  (set, across files)

    The third is the one that cannot be derived from the first. Measured on the
    169-chunk clean corpus, ``local_search`` for "which documents mention
    Bisection" returns four chunks, all from the deck, and never names the
    workbook -- which holds four Bisection mentions and a Bisection sheet.
    Ranking passages cannot answer a question about documents, however large
    ``top_k`` is.

    The unit of replacement is the SOURCE, exactly as in ``write_table_corpus``:
    an upload must not delete another document's rows, and a document the
    corpus no longer holds must not leave its mentions behind.
    """
    docs = list(docs)
    db_path = os.path.join(dest_dir, graphlite.GRAPH_FILENAME)
    # The corpus directory is the authority on which documents are still there.
    live = _corpus_source_names(dest_dir)
    live.update(getattr(d, "name", "") or "" for d in docs)
    if not docs and not os.path.exists(db_path):
        return {"db": "", "entities": 0, "edges": 0, "mentions": 0,
                "size_bytes": 0}
    return graphlite.write_graph(docs, db_path, live_sources=live,
                                 rebuild=False)


# ---------------------------------------------------------------------------
# The bulk entry point: a folder, a zip, or one file
# ---------------------------------------------------------------------------
def _note_upload_in_session(path: Path) -> None:
    """Record this upload in the live session's ``meta.json`` and notes.

    Why here, in ``ingest_dir``, and not in the worker that calls it: the worker
    was the only caller that recorded anything, so the ``--ingest-dir`` path and
    every direct ``ingest.ingest_dir`` call left nothing behind. Measured: four
    successful ingests of me4.zip and ``meta.json`` still read ``"uploads": []``,
    so a resumed session could not say what it had been given. The thing that
    ingests is the thing that should record.

    Best effort, and silent by design: a session-less run (the tests, a CI
    runner) has nothing to record to, and a record that cannot be written must
    never fail an ingest that already succeeded.
    """
    try:
        sid = getattr(config, "SESSION_ID", "") or ""
        if not sid:
            return
        import session as session_mod
        name = path.name
        size = path.stat().st_size if path.is_file() else 0
        session_mod.note_upload(sid, name, size)
    except Exception as exc:  # noqa: BLE001
        logger.debug("could not note upload %s: %s", path, exc)


def ingest_dir(path: str, *, corpus_dir: str, jail_dir: Optional[str] = None,
               caption: bool = True,
               on_event: Optional[Callable] = None,
               images: Optional[bool] = None) -> dict:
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
        skipped_extracted = []
        for root, dirs, files in os.walk(src):
            # Do not walk back into this module's own picture output. The jail
            # is often the folder being ingested, so a second ingest of the
            # same folder found the pictures the first one wrote and made a
            # document out of each -- measured: 395 chunks from a corpus whose
            # clean size is 169. Pruned in place so os.walk does not descend.
            keep = []
            for d in sorted(dirs):
                path_d = os.path.join(root, d)
                if _is_extracted_image_dir(path_d):
                    skipped_extracted.append(path_d)
                else:
                    keep.append(d)
            dirs[:] = keep
            for f in sorted(files):
                p = os.path.join(root, f)
                if Path(p).suffix.lower() in SUPPORTED_EXT:
                    candidates.append(p)
        skipped_unsupported = 0
    else:
        candidates = [str(src)]
        skipped_extracted = []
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
                        on_document=_on_document, images=images)
    written = write_text_corpus(docs, corpus_dir, on_event=on_event)
    # After the markdown, from the same documents. A workbook that produced
    # no blocks is not written to the corpus, and it must not leave tables
    # behind either -- write_table_corpus removes a database no document
    # justifies.
    tables = write_table_corpus(docs, corpus_dir)
    # And the cross-file index, from the same parse. A document that produced
    # no blocks is not in the corpus, so it must not put entities in the graph
    # either -- write_graph_corpus removes a source the corpus no longer holds.
    graph = write_graph_corpus([d for d in docs if d.blocks], corpus_dir)
    # What this session was given, recorded where a resumed session will look.
    _note_upload_in_session(src)

    return {
        "source": str(src),
        "files_seen": len(candidates),
        "documents": len(docs),
        "indexed_files": len(written),
        "pruned_files": [os.path.basename(p)
                         for p in getattr(write_text_corpus, "pruned", [])],
        # Named, not silently dropped: a folder that was skipped is a fact the
        # caller may need, and "the pictures vanished" and "the pictures were
        # deliberately not re-ingested" look identical from the outside.
        "skipped_extracted_dirs": [os.path.basename(p) for p in skipped_extracted],
        "blocks": sum(len(d.blocks) for d in docs),
        "chars": sum(d.total_chars() for d in docs),
        "images": sum(len(d.images) for d in docs),
        "refused": [d.summary() for d in docs if d.kind == "skipped" or d.refusals],
        "corpus_dir": corpus_dir,
        "graph": {"entities": graph.get("entities", 0),
                  "edges": graph.get("edges", 0),
                  "bytes": graph.get("size_bytes", 0)},
        "tables": {"count": len(tables.get("tables") or []),
                   "db": os.path.basename(tables.get("db") or ""),
                   "bytes": tables.get("size_bytes", 0),
                   "skipped": tables.get("skipped") or []},
        "elapsed": round(time.time() - started, 2),
        "written": written,
        "unsupported_skipped": skipped_unsupported,
    }
