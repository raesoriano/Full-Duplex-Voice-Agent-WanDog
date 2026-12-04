"""WanDog -- offline tests for the retrieval path (ME4 §4.0 and §8).

These are the four defects the sample corpus found, each pinned so it cannot
come back silently. All four were invisible to the existing suite because the
suite tested *ingest* (does a file parse?) and not *retrieval* (can the answer
be found and cited?). A corpus of 5 documents and 141 chunks is enough to catch
all four, and needs no network.

Run:  .venv/bin/python test_retrieval.py
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config
import ingest
import mcp_bridge

_ok = True


def check(label: str, cond: bool, detail: str = "") -> None:
    global _ok
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + ("" if cond else f"  [{str(detail)[:300]}]"))
    if not cond:
        _ok = False


def load_toolkit():
    """The indexer OnIt's local_search server actually runs.

    Loaded by path rather than imported, because it lives in OnIt's tree and
    is not a package this venv can import. Loading the same FILE the server
    loads is the point: a test against a copy would prove nothing.
    """
    path = os.path.join(config.ONIT_REPO,
                        "src/mcp/servers/tasks/local/search/toolkit.py")
    spec = importlib.util.spec_from_file_location("toolkit_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Fixtures: a corpus shaped like the sample data, built here
# ---------------------------------------------------------------------------
DECK = """# lecture.pptx

Source: /home/somebody/sample/lecture.pptx
Type: pptx

## slide 1

Roots of Equations

## slide 2

Learning Outcomes
Use different methods of numerically solving for roots of equations.

## slide 32

Homework
Create a flowchart for each of the root-finding methods discussed.
Deadline: November 27, 2026

## slide 33

Any questions?
"""

PROBLEMS = """# problems.txt

Source: /home/somebody/sample/problems.txt
Type: txt

UNIFORM MOTION WORD PROBLEMS. Solve the following.

1.\tA pitcher throws at 160 km/hr. How long to reach home plate 18.4 m away?
Solution:

Final Answer:

2.\tJoey walks 2 km/h faster than Natasha. They are 30 km apart after 3 hours.
Solution:

Final Answer:

FREE FALL WORD PROBLEMS. Solve the following.

19.\tA stone is dropped from a cliff and hits the ground after 3.5 seconds.
Solution:

Final Answer:

20.\tHow long did King Kong take to fall from the Empire State Building?
Solution:

Final Answer:
"""

NOTES = """just a note with no headings at all
"""


def build_corpus(root: Path) -> None:
    """Build the corpus the way the pipeline does: ingest writes the markdown.

    Writing the .md by hand would test the indexer against a fixture that the
    real path never produces -- and it hid a bug on the first run, because the
    hand-written fixture had no per-problem headings while the ingested one
    did. Ingest first, then index what it wrote.
    """
    src = root / "source"
    src.mkdir(parents=True, exist_ok=True)
    (src / "lecture.pptx.txt").write_text(DECK, encoding="utf-8")
    (src / "problems.txt").write_text(PROBLEMS, encoding="utf-8")
    (src / "notes.txt").write_text(NOTES, encoding="utf-8")
    ingest.ingest_dir(str(src), corpus_dir=str(root / "corpus"),
                      jail_dir=str(root / "corpus"), caption=False)


def build_index(tk, corpus: Path, index_dir: Path):
    index_dir.mkdir(parents=True, exist_ok=True)
    idx = tk.LocalSearchIndex(str(index_dir))
    for path in sorted(corpus.glob("*.md")):
        idx._index_file(str(path), os.stat(path))
    idx.save()
    return idx


def corpus_file(corpus: Path, stem: str) -> Path:
    """The markdown ingest actually wrote for one source file.

    ``ingest`` names its output ``<stem>--<hash>.md`` so two uploads of the same
    name cannot overwrite each other. These tests used to look for
    ``lecture.md`` and broke the moment that naming landed -- the fixture was
    wrong, not the code, and a stale fixture that fails is at least honest. This
    helper keeps them honest without pinning a hash that changes with content.
    """
    matches = sorted(corpus.glob(f"{stem}--*.md")) or sorted(corpus.glob(f"{stem}*--*.md"))
    if not matches:
        raise FileNotFoundError(
            f"ingest wrote no {stem}--*.md in {corpus}; "
            f"found {[p.name for p in corpus.glob('*.md')]}")
    return matches[0]


# ---------------------------------------------------------------------------
# 1. The locator survives parsing
# ---------------------------------------------------------------------------
def test_locators(tk, corpus: Path) -> None:
    print("\nlocators (§4.0): a heading becomes a citable locator")
    blocks = tk.parse_document(str(corpus_file(corpus, "lecture.pptx")))
    locators = [loc for loc, _ in blocks]
    check("slide headings become locators", "slide 32" in locators, locators[:6])
    check("the slide 32 body is attached to it",
          any(loc == "slide 32" and "November 27" in text for loc, text in blocks),
          [t[:40] for loc, t in blocks if loc == "slide 32"])

    # D1, exactly: before this, every chunk carried location "".
    check("no chunk is left without a locator",
          all(loc for loc, _ in blocks), locators)

    # The ingest header is metadata, not content: it must not be its own block,
    # and its absolute path must not be searchable text.
    joined = " ".join(text for _loc, text in blocks)
    check("the ingest preamble is not its own block",
          not any(loc == "" for loc, _ in blocks), locators)
    check("the source path is not searchable text",
          "Source: /home" not in joined, joined[:120])
    check("the document title survives the fold",
          "lecture.pptx" in blocks[0][1], blocks[0][1][:80])

    plain = tk.parse_document(str(corpus_file(corpus, "notes")))
    check("a heading-free file stays one (\"\", text) block",
          len(plain) == 1 and plain[0][0] == "", plain)


# ---------------------------------------------------------------------------
# 2. A problem set splits per problem, with a locator naming the problem
# ---------------------------------------------------------------------------
def test_problem_split() -> None:
    print("\nproblem sets: one block per problem, locator names the section")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "problems.txt"
        path.write_text(PROBLEMS, encoding="utf-8")
        doc = ingest.ingest_file(str(path), caption=False)
    locators = [loc for loc, _ in doc.blocks]
    check("numbered items get a problem locator",
          any("problem 19" in loc for loc in locators), locators)
    check("the section name is part of the locator",
          any(loc.startswith("FREE FALL WORD PROBLEMS") for loc in locators),
          locators)
    check("the King Kong problem is its own block",
          any("problem 20" in loc and "King Kong" in text
              for loc, text in doc.blocks), locators)

    # A prose file with no numbering must not be shredded.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "prose.txt"
        path.write_text("A short note. Nothing numbered here.\n", encoding="utf-8")
        prose = ingest.ingest_file(str(path), caption=False)
    check("prose stays one block", len(prose.blocks) == 1, len(prose.blocks))


# ---------------------------------------------------------------------------
# 3. The locator is a searchable field
# ---------------------------------------------------------------------------
def test_location_scoring(tk, corpus: Path, tmp: Path) -> None:
    print("\nlocation field: 'slide 32' is reachable by asking for it")
    idx = build_index(tk, corpus, tmp / "idx_loc")
    hits = idx.search("what does slide 32 say about the deadline", top_k=3)
    check("a locator term retrieves its own chunk",
          any(h["location"] == "slide 32" for h in hits),
          [(h["location"], h["text"][:30]) for h in hits])


# ---------------------------------------------------------------------------
# 4. The per-file cap does not prefer a weak chunk from another document
# ---------------------------------------------------------------------------
def test_cap_displacement(tk) -> None:
    print("\ncap_per_file: the per-file cap holds, and displacement never breaks it")
    # These cases used to assert the OPPOSITE -- that a third chunk of a.pdf
    # (8.5) displaces b.pdf's (3.0) and the page comes back a,a,a. That cannot
    # be right, and it is worth being explicit about why, because the two
    # rules look compatible until you put them on this input.
    #
    # MAX_CHUNKS_PER_FILE exists for one measured failure: a corpus README
    # that catalogues every file mentions every topic in a hundred chunks, so
    # it took nearly the whole page and the document holding the answer sat
    # below the fold. A dominant document's chunks are ALWAYS the
    # higher-scoring ones -- that is what makes it dominant -- so a rule that
    # lets a stronger deferred chunk override the cap reinstates the exact
    # behaviour the cap was added to stop. The third case below is that
    # failure, and asserting readme.md*3 is asserting the bug.
    #
    # Displacement still earns its place: it decides WHICH chunks survive when
    # the cap allows a slot, so a weak match from an unrelated file does not
    # outrank the right page of the right file. It just cannot create a slot
    # the cap does not grant.
    items = [("a.pdf", 10.0), ("a.pdf", 9.0), ("a.pdf", 8.5),
             ("b.pdf", 3.0), ("c.pdf", 2.0)]
    kept = tk.cap_per_file(items, 3, lambda item: item[0])
    check("the cap holds against a stronger third chunk from the same file",
          [f for f, _ in kept] == ["a.pdf", "a.pdf", "b.pdf"], kept)

    items = [("a.pdf", 10.0), ("a.pdf", 9.0), ("b.pdf", 8.5), ("c.pdf", 3.0)]
    kept = tk.cap_per_file(items, 2, lambda item: item[0])
    check("but a genuinely lower-scoring document still loses",
          [f for f, _ in kept] == ["a.pdf", "a.pdf"], kept)

    items = [("readme.md", 10.0), ("readme.md", 9.5), ("readme.md", 9.0),
             ("a.pdf", 2.0)]
    kept = tk.cap_per_file(items, 3, lambda item: item[0])
    check("a dominant document does not take the page from a weaker one",
          [f for f, _ in kept] == ["readme.md", "readme.md", "a.pdf"], kept)

    items = [("a.pdf", 10.0), ("a.pdf", 9.0), ("a.pdf", 8.5)]
    kept = tk.cap_per_file(items, 3, lambda item: item[0])
    check("one document can still fill the page when it is all there is",
          len(kept) == 3, kept)


# ---------------------------------------------------------------------------
# 5. Query expansion: the corpus's vocabulary, not the asker's
# ---------------------------------------------------------------------------
def test_expansion() -> None:
    print("\nquery expansion: a question's words reach the document's words")
    cases = [
        ("What tolerance does it use?", "tol"),
        ("What is the iteration cap?", "max_iter"),
        ("What is the formula?", "f(x)"),
        ("What is the starting value?", "x_0"),
    ]
    for question, expected in cases:
        expanded = mcp_bridge._expand_local_query(question)
        check(f"{question!r} -> {expected!r}",
              expected in expanded, expanded)

    check("the original query is kept first",
          mcp_bridge._expand_local_query("What tolerance?").startswith("What tolerance?"))
    check("a query with nothing to expand is unchanged",
          mcp_bridge._expand_local_query("King Kong Empire State") ==
          "King Kong Empire State")
    check("expansion is bounded",
          len(mcp_bridge._expand_local_query(
              "tolerance formula answer converge diverge root").split()) <= 40)


# ---------------------------------------------------------------------------
# 6. End to end: the answer is found AND its locator is citable
# ---------------------------------------------------------------------------
def test_end_to_end(tk, corpus: Path, tmp: Path) -> None:
    print("\nend to end: a question retrieves a chunk that answers it, with a locator")
    idx = build_index(tk, corpus, tmp / "idx_e2e")

    expectations = [
        ("What is the deadline for the flowchart homework?", "slide 32", "2026"),
        ("How high is the cliff in problem 19?", "problem 19", "cliff"),
        ("How long did King Kong take to fall?", "problem 20", "King Kong"),
        ("How fast could the pitcher throw?", "problem 1", "pitcher"),
    ]
    for question, want_loc, want_text in expectations:
        query = mcp_bridge._expand_local_query(question)
        hits = idx.search(query, top_k=3)
        found = [h for h in hits
                 if want_loc in (h["location"] or "") and want_text.lower() in h["text"].lower()]
        check(f"{question!r} -> {want_loc}",
              bool(found),
              [(h["location"], h["text"][:40]) for h in hits])

    # Every result carries provenance, which is what verify.py needs.
    query = mcp_bridge._expand_local_query("What is the deadline?")
    hits = idx.search(query, top_k=3)
    check("every result carries a file and a locator",
          all(h["file"] and h["location"] for h in hits),
          [(h["file"], h["location"]) for h in hits])


def main() -> int:
    tk = load_toolkit()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        corpus = tmp / "corpus"
        corpus.mkdir()
        # build_corpus takes the PARENT: it creates root/source, ingests it,
        # and lets ingest create root/corpus. Passing corpus here made it write
        # into corpus/source and produce corpus/corpus/*.md, so every
        # corpus.glob("*.md") in this file found nothing.
        build_corpus(tmp)

        test_locators(tk, corpus)
        test_problem_split()
        test_location_scoring(tk, corpus, tmp)
        test_cap_displacement(tk)
        test_expansion()
        test_end_to_end(tk, corpus, tmp)

    print()
    print("all retrieval tests passed" if _ok else "SOME RETRIEVAL TESTS FAILED")
    return 0 if _ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
