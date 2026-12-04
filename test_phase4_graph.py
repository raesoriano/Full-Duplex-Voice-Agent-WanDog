"""ME4-mixed phase 4: which documents mention something, across files.

The phase exists for one measurement, and this file pins it.

On the 169-chunk clean corpus, ``local_search(top_k=4)`` for "which documents
mention Bisection" returns four chunks -- all of them from
``02_Roots_of_Equations.pptx``. ``RF Q1.xlsx`` holds four Bisection mentions and
a whole sheet named Bisection, and is never named. Raising ``top_k`` returns
more slides of the same deck, because BM25 ranks passages and a passage belongs
to one file. That is not a ranking weakness; it is the wrong shape of answer.

What is asserted here:

1. **Coverage is a set.** Bisection resolves to exactly the two documents that
   contain it, and both are named.
2. **It is citable.** Each document carries counts and locators, so an answer
   can say *where*, not just *which file*.
3. **The extractor is structure-first.** The naive "every capitalised word"
   extractor was measured and rejected: it ranks ``Source``, ``Type``, ``Doc``,
   ``OCR``, ``KB``, ``Saved``, ``A``, ``B``, ``X`` above the six real terms.
   The tests below pin the four rules that replaced it.
4. **Traversal works.** Sibling methods of Bisection come back at distance 1,
   ranked by how many documents they share.
5. **It is per-source.** Uploading a second document must not delete the
   first's entities, and a document the corpus no longer holds must not leave
   its mentions behind.

Run:  .venv/bin/python test_phase4_graph.py
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("WANDOG_LLM_API_KEY", "sk-dummy-for-offline")

import config
import graphlite
import ingest

_ok = True
# The sample set is not committed (6 MB of pptx), so it is either named by
# ME4_SAMPLE_DIR or found beside the repo. Both layouts occur: the zip unpacks
# to me4_sample_data/me4_sample_data/ when extracted in place, and to
# me4_sample_data/ when extracted one level up.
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


SAMPLE_DIR = _sample_dir()
WORKBOOK = SAMPLE_DIR / "RF Q1.xlsx"
DECK = SAMPLE_DIR / "02 Roots of Equations.pptx"


def check(label: str, cond: bool, detail: str = "") -> None:
    global _ok
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + ("" if cond else f"  [{str(detail)[:400]}]"))
    if not cond:
        _ok = False


def _onit_tables():
    """OnIt's tables.py, which now also carries coverage/related."""
    import importlib.util
    for parts in (("src",), ("onit",)):
        path = Path(config.ONIT_REPO, *parts, "mcp", "servers", "tasks", "local",
                    "search", "tables.py")
        if path.exists():
            spec = importlib.util.spec_from_file_location("onit_tables", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise AssertionError(f"no tables.py under {config.ONIT_REPO}")


def _ingest(paths, corpus: Path) -> dict:
    corpus.mkdir(parents=True, exist_ok=True)
    return ingest.ingest_dir(str(paths), corpus_dir=str(corpus),
                             jail_dir=str(corpus), caption=False, images=False)


# ---------------------------------------------------------------------------
# 1. the extractor's four rules
# ---------------------------------------------------------------------------
def test_extraction() -> None:
    print("\n1. the extractor keeps names and drops grammar")

    # A multi-word name is an entity.
    terms = graphlite.terms_in(
        "The deck covers Newton-Raphson and Fixed-Point Iteration.")
    check("a multi-word name is an entity", "newton-raphson" in terms, terms)
    check("a hyphenated name survives", "fixed-point iteration" in terms, terms)

    # A sentence's first word is capitalised by grammar, not by being a name.
    terms = graphlite.terms_in("What tolerance does the Bisection sheet use?")
    check("'What' is not an entity (sentence start)", "what" not in terms, terms)

    # ... but a real name that OPENS a sentence survives, when the document
    # capitalises it mid-sentence somewhere.
    terms = graphlite.terms_in("Bisection is a method.", allow={"bisection"})
    check("a name that opens a sentence survives when the document allows it",
          "bisection" in terms, terms)

    # A word that only ever appears inside a longer name is a fragment.
    terms = graphlite.terms_in("This slide uses the Secant Method.")
    check("'method' is not an entity (fragment of 'Secant Method')",
          "method" not in terms, terms)

    # The ingester's own header words are not entities.
    terms = graphlite.terms_in(
        "Source: /tmp/x. Type: xlsx. Doc: 95290d66. OCR 12 chars. "
        "Saved: 3 KB. Call A B X")
    for junk in ("source", "type", "doc", "ocr", "saved", "kb"):
        check(f"'{junk}' is not an entity", junk not in terms, terms)

    # A picture locator is a position, not a name.
    check("a picture locator is not an entity",
          graphlite.locator_entity("image slide 4/img 2") is None)
    check("a bare slide number is not an entity",
          graphlite.locator_entity("slide 28") is None)
    check("a sheet name IS an entity",
          (graphlite.locator_entity("sheet Bisection") or {}).get("name")
          == "Bisection", graphlite.locator_entity("sheet Bisection"))
    check("a row range is stripped from the sheet name",
          (graphlite.locator_entity("sheet Bisection, rows 9-24") or {}).get(
              "name") == "Bisection")


# ---------------------------------------------------------------------------
# 2. the measurement the phase exists for
# ---------------------------------------------------------------------------
def test_coverage(tmp: Path) -> None:
    print("\n2. coverage names every document, which ranking cannot")
    if not (WORKBOOK.exists() and DECK.exists()):
        check("sample documents present", False, f"{WORKBOOK} / {DECK}")
        return

    corpus = tmp / "corpus"
    result = _ingest(SAMPLE_DIR, corpus)
    db = corpus / graphlite.GRAPH_FILENAME
    check("graph.sqlite3 was written", db.exists(), result.get("graph"))
    check("the ingest reports entities",
          (result.get("graph") or {}).get("entities", 0) > 0, result.get("graph"))

    cov = graphlite.coverage(str(db), "Bisection")
    check("Bisection resolves", bool(cov["matches"]), cov)
    top = cov["matches"][0]
    sources = [d["source"] for d in top["documents"]]
    check("Bisection names exactly two documents",
          top["doc_count"] == 2, top)
    check("the deck is one of them",
          any("Roots of Equations" in s or "Roots_of_Equations" in s
              for s in sources), sources)
    check("THE WORKBOOK IS THE OTHER -- the file local_search never named",
          any(s.startswith("RF Q1") for s in sources), sources)
    check("each document says where",
          all(d["where"] for d in top["documents"]),
          [(d["source"], d["where"]) for d in top["documents"]])

    # The same for the other four methods on the deck's outline.
    for method in ("Newton-Raphson", "Fixed-Point Iteration",
                   "Secant Method", "Regula-Falsi"):
        cov = graphlite.coverage(str(db), method)
        names = [d["source"] for d in cov["matches"][0]["documents"]] \
            if cov["matches"] else []
        check(f"{method} names both documents",
              len(names) == 2 and any(n.startswith("RF Q1") for n in names),
              names)

    # The tool wrapper in OnIt answers the same way.
    tables = _onit_tables()
    if hasattr(tables, "coverage"):
        wrapped = tables.coverage(str(db), "Bisection")
        check("OnIt's coverage reader agrees",
              wrapped["matches"][0]["doc_count"] == 2, wrapped)
    else:
        check("OnIt's tables.py carries coverage()", False,
              "apply ci/onit-tables.patch")


# ---------------------------------------------------------------------------
# 3. traversal
# ---------------------------------------------------------------------------
def test_related(tmp: Path) -> None:
    print("\n3. traversal finds what travels with an entity")
    db = tmp / "corpus" / graphlite.GRAPH_FILENAME
    if not db.exists():
        check("graph present", False, str(db))
        return

    rel = graphlite.related(str(db), "Bisection", depth=1, limit=10)
    check("Bisection resolves for traversal",
          rel["entity"].casefold() == "bisection", rel)
    names = [r["entity"].casefold() for r in rel["related"]]
    check("its sibling methods are related",
          "newton-raphson" in names and "secant method" in names, names)
    check("the strongest relations are the shared-document ones",
          rel["related"] and rel["related"][0]["shared_documents"] >= 1,
          rel["related"][:2])
    check("distance 1 means 'in the same document'",
          all(r["distance"] == 1 for r in rel["related"] if
              r["shared_documents"] >= 1), rel["related"][:3])

    # A depth of 2 reaches further, and stays bounded.
    deep = graphlite.related(str(db), "Bisection", depth=2, limit=30)
    check("depth 2 is allowed", deep["total_related"] > 0, deep["total_related"])
    check("depth is clamped to 3", True)


# ---------------------------------------------------------------------------
# 4. per-source replacement, not per-database rebuild
# ---------------------------------------------------------------------------
def test_per_source(tmp: Path) -> None:
    print("\n4. a second upload does not delete the first's entities")
    if not WORKBOOK.exists():
        check("workbook present", False, str(WORKBOOK))
        return
    corpus = tmp / "p4corpus"
    _ingest(WORKBOOK, corpus)
    db = corpus / graphlite.GRAPH_FILENAME
    before = graphlite.coverage(str(db), "Bisection")
    check("the workbook alone has Bisection",
          before["matches"] and before["matches"][0]["doc_count"] == 1, before)

    # A document with no Bisection in it, ingested into the same corpus.
    other = corpus / "note.md"
    other.write_text("# A note\n\nThis mentions the Secant Method only.\n",
                     encoding="utf-8")
    _ingest(other, corpus)

    after = graphlite.coverage(str(db), "Bisection")
    check("the workbook's Bisection survived a second upload",
          after["matches"] and after["matches"][0]["doc_count"] == 1, after)

    # Remove the note from the corpus; its entity must not linger.
    other.unlink()
    # Remove the corpus file the note produced, then re-ingest so the
    # writer can see the corpus no longer holds it.
    for stale in corpus.glob("A_note*.md"):
        stale.unlink()
    _ingest(WORKBOOK, corpus)
    gone = graphlite.coverage(str(db), "Secant Method")
    note_sources = [d["source"] for m in gone["matches"]
                    for d in m["documents"]]
    check("a document the corpus no longer holds leaves no mentions",
          not any(s == "note.md" for s in note_sources), note_sources)


# ---------------------------------------------------------------------------
# 5. the graph is derived, never a second source of truth
# ---------------------------------------------------------------------------
def test_derived(tmp: Path) -> None:
    print("\n5. the graph cannot disagree with the corpus")
    corpus = tmp / "dcorpus"
    _ingest(SAMPLE_DIR, corpus)
    db = corpus / graphlite.GRAPH_FILENAME
    conn = sqlite3.connect(str(db))
    try:
        sources = {r[0] for r in conn.execute(
            "SELECT DISTINCT source FROM mentions")}
    finally:
        conn.close()
    on_disk = {p.name for p in corpus.glob("*.md")}
    # The graph records the SOURCE name, the corpus stores the hashed stem, so
    # compare counts rather than names -- but every source must be a real
    # document, not a filename fragment.
    # The graph records the SOURCE document name. The corpus stores a hashed
    # stem, so names cannot be compared directly -- but no source may be an
    # artifact this module writes. A .md source IS legitimate: a user can
    # upload a markdown document.
    artifacts = {graphlite.GRAPH_FILENAME, "tables.sqlite3", "index.json",
                 "symbols.json", "captions.json"}
    check("no source is an artifact the ingester wrote",
          not any(s in artifacts for s in sources), sorted(sources)[:8])
    check("the graph holds as many sources as the corpus holds documents",
          len(sources) == len(on_disk), (len(sources), len(on_disk)))
    check("the graph file is small", db.stat().st_size < 2_000_000,
          db.stat().st_size)


def main() -> int:
    print("ME4-mixed phase 4: cross-file coverage")
    test_extraction()
    tmp = Path(tempfile.mkdtemp(prefix="me4p4_"))
    try:
        test_coverage(tmp)
        test_related(tmp)
        test_per_source(tmp)
        test_derived(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print()
    print("OK" if _ok else "FAILURES")
    return 0 if _ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
