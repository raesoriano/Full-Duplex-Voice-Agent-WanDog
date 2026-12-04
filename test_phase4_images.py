"""The ingester must not re-ingest its own picture output.

Why this exists
---------------
``ingest_file`` writes extracted pictures to ``<jail>/images/``, and the jail is
routinely the folder being ingested -- the dashboard uploads into the session
jail, and ``me4_qa`` passes ``jail_dir=corpus``. So the NEXT walk of that folder
found the pictures the first walk had just written and made a document out of
each one.

Measured on ``me4_sample_data/``: a nested ``images/`` directory of 53 extracted
PNGs was re-read as 53 documents, and the corpus went from 169 chunks to 395 --
more than double, all of it the same pictures counted twice.

The fix is a marker BESIDE the picture directory, naming it, so the walk skips
only what this module wrote. It cannot be a name match: a user is entitled to a
folder called ``images`` holding real photographs, and skipping that would
silently lose them. Both directions are asserted below.

Run:  .venv/bin/python test_phase4_images.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("WANDOG_LLM_API_KEY", "sk-dummy-for-offline")

import ingest

_ok = True


def check(label: str, cond: bool, detail: str = "") -> None:
    global _ok
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + ("" if cond else f"  [{str(detail)[:400]}]"))
    if not cond:
        _ok = False


def _sample_dir() -> Path:
    """The ME4 sample folder, found rather than assumed.

    The sample set is not committed (6 MB of pptx), so it is either named by
    ``ME4_SAMPLE_DIR`` or discovered. The old body named one absolute path
    (``/home/raesoriano/sandbox/me4_sample_data``); the day that folder was
    cleared or the zip was unpacked somewhere else, three suites failed with
    "no such file or folder" -- a red test that said nothing about the code.
    So: probe the layouts that actually occur (unpacked in place, unpacked one
    level up, downloaded into a dated folder) and return the first that holds
    the workbook.
    """
    named = os.environ.get("ME4_SAMPLE_DIR")
    if named:
        return Path(named)
    here = Path(__file__).resolve().parent
    probes = [here / "me4_sample_data", here / "me4_sample_data" / "me4_sample_data"]
    probes += sorted(here.parent.glob("*/me4_sample_data"))
    probes += sorted(here.parent.glob("me4_sample_data*"))
    for p in probes:
        if (p / "RF Q1.xlsx").is_file():
            return p
    return here / "me4_sample_data"


def _fake_document(path: Path, name: str = "deck.pptx") -> Path:
    """A real image document, so the ingester writes a picture."""
    target = path / name
    target.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 400)
    return target


def test_second_pass_skips_images() -> None:
    print("\n1. a second ingest of the same folder does not re-read its pictures")
    src = _sample_dir() / "02 Roots of Equations.pptx"
    if not src.exists():
        check("sample deck present", False, str(src))
        return
    jail = Path(tempfile.mkdtemp(prefix="img1_")) / "jail"
    jail.mkdir()
    corpus = Path(tempfile.mkdtemp(prefix="img1c_"))
    (jail / "02 Roots of Equations.pptx").write_bytes(src.read_bytes())

    first = ingest.ingest_dir(str(jail), corpus_dir=str(corpus),
                              jail_dir=str(jail), caption=False, images=True)
    pictures = list((jail / "images").glob("*"))
    check("the first pass extracted pictures", len(pictures) > 10, len(pictures))
    check("the first pass saw one document", first["files_seen"] == 1,
          first["files_seen"])

    second = ingest.ingest_dir(str(jail), corpus_dir=str(corpus),
                               jail_dir=str(jail), caption=False, images=True)
    check("the second pass still sees ONE file, not one per picture",
          second["files_seen"] == 1, second["files_seen"])
    check("it reports the directory it skipped",
          second.get("skipped_extracted_dirs") == ["images"],
          second.get("skipped_extracted_dirs"))
    check("no picture became a document", second["documents"] == 1,
          second["documents"])

    # The marker must not live inside the picture directory, or every reader
    # that globs it counts the marker as a picture.
    check("the marker is beside the directory, not inside it",
          (jail / ingest.IMAGE_DIR_MARKER).exists()
          and not (jail / "images" / ingest.IMAGE_DIR_MARKER).exists(),
          sorted(p.name for p in (jail / "images").glob(".*")))


def test_user_images_folder_is_ingested() -> None:
    print("\n2. a user's own images/ folder is still ingested")
    jail = Path(tempfile.mkdtemp(prefix="img2_")) / "jail"
    jail.mkdir()
    corpus = Path(tempfile.mkdtemp(prefix="img2c_"))
    (jail / "images").mkdir()
    _fake_document(jail / "images", "photo1.png")
    _fake_document(jail / "images", "photo2.png")

    result = ingest.ingest_dir(str(jail), corpus_dir=str(corpus),
                               jail_dir=str(jail), caption=False, images=False)
    check("both photographs are documents", result["documents"] == 2,
          result["documents"])
    check("nothing was skipped", not result.get("skipped_extracted_dirs"),
          result.get("skipped_extracted_dirs"))


def test_marker_names_one_directory() -> None:
    print("\n3. the marker claims one directory, not every folder beside it")
    jail = Path(tempfile.mkdtemp(prefix="img3_")) / "jail"
    jail.mkdir()
    corpus = Path(tempfile.mkdtemp(prefix="img3c_"))
    (jail / ingest.IMAGE_DIR_MARKER).write_text("images\n", encoding="utf-8")
    # A DIFFERENT folder in the same jail is not claimed by that marker.
    (jail / "scans").mkdir()
    _fake_document(jail / "scans", "scan1.png")
    result = ingest.ingest_dir(str(jail), corpus_dir=str(corpus),
                               jail_dir=str(jail), caption=False, images=False)
    check("an unclaimed folder is still ingested", result["documents"] == 1,
          result["documents"])


def main() -> int:
    print("the ingester does not re-ingest its own pictures")
    test_second_pass_skips_images()
    test_user_images_folder_is_ingested()
    test_marker_names_one_directory()
    print()
    print("OK" if _ok else "FAILURES")
    return 0 if _ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
