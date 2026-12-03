"""ME4-mixed Phase 0: one source document, one corpus file.

Two defects, each pinned so it cannot come back silently:

1. A document's content id must be captured while its bytes exist. An archive
   member's source path is a temp directory that ``ingest_paths`` deletes
   before the corpus is written, so a lazy id fell back to hashing the
   ARCHIVE's name -- and the archive is renamed on every upload. Measured
   before the fix: one deck became ten corpus files, 721 chunks, 1,458 of
   1,838 chunks redundant across the session.

2. The residue of that bug must be pruned, and only when it is certain: a
   corpus file this module wrote, whose stem matches. A user's own .md in the
   corpus directory must survive.

Run:  .venv/bin/python test_phase0_dedupe.py
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("WANDOG_LLM_API_KEY", "sk-dummy-for-offline")

import ingest

_ok = True
SAMPLE_ZIP = HERE / "me4_sample_data.zip"


def check(label: str, cond: bool, detail: str = "") -> None:
    global _ok
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + ("" if cond else f"  [{str(detail)[:300]}]"))
    if not cond:
        _ok = False


def ingest_zip(zip_path: str, corpus: str) -> dict:
    os.makedirs(corpus, exist_ok=True)
    return ingest.ingest_dir(zip_path, corpus_dir=corpus, jail_dir=corpus,
                             caption=False, images=False)


# ---------------------------------------------------------------------------
# 1. the id survives the archive temp dir
# ---------------------------------------------------------------------------
def test_id_is_captured_at_parse_time(tmp: Path) -> None:
    print("\ncontent id: the same bytes under two archive names give one id")
    if not SAMPLE_ZIP.exists():
        check("sample zip present", False, str(SAMPLE_ZIP))
        return

    a = tmp / "me4_sample_data.zip"
    b = tmp / "me4_sample_data (1).zip"
    shutil.copyfile(SAMPLE_ZIP, a)
    shutil.copyfile(SAMPLE_ZIP, b)

    deck_a = None
    deck_b = None
    for i, z in enumerate((a, b)):
        corpus = str(tmp / f"corpus{i}")
        r = ingest_zip(str(z), corpus)
        names = [os.path.basename(p) for p in r["written"]
                 if os.path.basename(p).startswith("02_Roots")]
        if i == 0:
            deck_a = names
        else:
            deck_b = names

    check("the first ingest wrote the deck once", len(deck_a or []) == 1, deck_a)
    check("the second ingest wrote the same filename", deck_a == deck_b,
          f"{deck_a} vs {deck_b}")
    check("the id is not derived from the archive name",
          bool(deck_a) and deck_a[0].split("--")[1] != "0f429ecb.md",
          "0f429ecb is sha256('me4_sample_data.zip/02 Roots of Equations.pptx')")


# ---------------------------------------------------------------------------
# 2. a member's Document carries an id after its temp dir is gone
# ---------------------------------------------------------------------------
def test_member_id_survives_source_deletion(tmp: Path) -> None:
    print("\na member's Document still knows its id once the source is gone")
    if not SAMPLE_ZIP.exists():
        check("sample zip present", False, str(SAMPLE_ZIP))
        return

    work = tmp / "unpack"
    work.mkdir()
    src = work / "deck.pptx"
    # A small stand-in for the deck: any pptx-shaped file will do, and this
    # keeps the test off the 5 MB sample.
    with open(SAMPLE_ZIP, "rb") as fh:
        fh.seek(0)
        head = fh.read(4096)
    src.write_bytes(head)

    doc = ingest.Document(source_path=str(src))
    doc.kind = "pptx"
    doc.content_id = ingest._content_id(str(src), "pptx", {})
    before = doc.id
    src.unlink()
    after = doc.id
    check("the id does not change when the source disappears", before == after,
          f"{before} -> {after}")


# ---------------------------------------------------------------------------
# 3. stale corpus files are pruned, and only ours
# ---------------------------------------------------------------------------
def test_prune_stale_twins(tmp: Path) -> None:
    print("\nprune: an old copy goes, a user's own file stays")

    corpus = tmp / "corpus_prune"
    corpus.mkdir()

    src = tmp / "notes.txt"
    src.write_text("the answer is 42\n", encoding="utf-8")

    doc = ingest.ingest_file(str(src), jail_dir=str(corpus), caption=False)
    doc.content_id = ingest._content_id(str(src), doc.kind, doc.meta)
    written = ingest.write_text_corpus([doc], str(corpus), prune_stale=False)
    check("the current copy is written", len(written) == 1, written)

    # A residue of the old, path-keyed naming: same stem, different hash,
    # in this module's own format.
    stem = Path(doc.name).stem
    stale = corpus / f"{stem}--deadbeef.md"
    stale.write_text(f"# {doc.name}\n\nSource: /tmp/old/notes.txt\n"
                     f"Type: text\n\n## page 1\n\nold text\n", encoding="utf-8")

    # A user's own markdown that happens to share the stem. Not ours: no
    # Source: header. It must survive.
    user = corpus / f"{stem}--mine.md"
    user.write_text("# my own notes\n\nnothing to do with ingest\n",
                    encoding="utf-8")

    ingest.write_text_corpus([doc], str(corpus))
    check("the stale twin is gone", not stale.exists(), str(stale))
    check("the user's own file survives", user.exists(), str(user))
    check("the current copy survives", Path(written[0]).exists(), written[0])
    check("the prune is reported",
          os.path.basename(str(stale)) in
          [os.path.basename(p) for p in ingest.write_text_corpus.pruned],
          getattr(ingest.write_text_corpus, "pruned", None))


# ---------------------------------------------------------------------------
# 4. a re-ingest of the same folder does not grow the corpus
# ---------------------------------------------------------------------------
def test_reingest_is_stable(tmp: Path) -> None:
    print("\nre-ingest: the second pass adds no corpus file")
    if not SAMPLE_ZIP.exists():
        check("sample zip present", False, str(SAMPLE_ZIP))
        return

    corpus = str(tmp / "corpus_stable")
    os.makedirs(corpus, exist_ok=True)
    src = tmp / "sample.zip"
    shutil.copyfile(SAMPLE_ZIP, src)

    r1 = ingest_zip(str(src), corpus)
    n1 = len([f for f in os.listdir(corpus) if f.endswith(".md")])
    r2 = ingest_zip(str(src), corpus)
    n2 = len([f for f in os.listdir(corpus) if f.endswith(".md")])

    check("the first pass wrote corpus files", n1 > 0, n1)
    check("the second pass did not grow the corpus", n1 == n2, f"{n1} -> {n2}")
    check("the second pass pruned nothing of its own",
          r2.get("pruned_files") == [], r2.get("pruned_files"))


# ---------------------------------------------------------------------------
# 5. the prune is by document, not by filename
# ---------------------------------------------------------------------------
def test_prune_spares_a_same_named_document(tmp: Path) -> None:
    print("\nprune: a different file with the same name is not a stale twin")

    corpus = tmp / "corpus_samename"
    corpus.mkdir()

    def upload(blob: bytes, text: str):
        d = tempfile.mkdtemp(prefix="unpack_")
        path = os.path.join(d, "deck.pptx")
        with open(path, "wb") as fh:
            fh.write(blob)
        doc = ingest.Document(source_path=path, kind="pptx")
        doc.blocks.append(("slide 1", text))
        ingest.write_text_corpus([doc], str(corpus))
        return doc

    first = upload(b"pretend this is a deck", "text")
    n1 = len(os.listdir(corpus))
    check("the first deck is written", n1 == 1, os.listdir(corpus))

    # Same name, different bytes: a second document, not a newer copy of the
    # first. The stem matches, which is all the old prune looked at.
    second = upload(b"different bytes entirely", "other")
    files = sorted(os.listdir(corpus))
    check("the two decks have different ids", first.id != second.id,
          f"{first.id} vs {second.id}")
    check("uploading it does not delete the first",
          len(files) == 2, files)
    check("the first deck's corpus file survives",
          any(first.id[:8] in f for f in files), files)

    # The header carries the id, so "whose file is this" is answerable.
    keep = [f for f in files if first.id[:8] in f][0]
    check("a corpus file names its own document",
          ingest._corpus_owner_id(os.path.join(str(corpus), keep)) == first.id,
          ingest._corpus_owner_id(os.path.join(str(corpus), keep)))

    # A genuine stale twin -- same document, older id -- is still pruned.
    stale = corpus / f"deck--deadbeef.md"
    stale.write_text(f"# deck.pptx\n\nSource: /tmp/old/deck.pptx\n"
                     f"Type: pptx\nDoc: {first.id}\n\n## slide 1\n\nold\n",
                     encoding="utf-8")
    upload(b"pretend this is a deck", "text")
    check("an older copy of the SAME document is still pruned",
          not stale.exists(), str(stale))
    check("and the other document is still there",
          len(os.listdir(corpus)) == 2, sorted(os.listdir(corpus)))


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="phase0_"))
    try:
        test_id_is_captured_at_parse_time(tmp)
        test_member_id_survives_source_deletion(tmp)
        test_prune_stale_twins(tmp)
        test_prune_spares_a_same_named_document(tmp)
        test_reingest_is_stable(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\n" + ("all phase-0 tests passed" if _ok else "FAILURES above"))
    return 0 if _ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
