"""Cross-file entities, as two tables and a recursive CTE (ME4-mixed, Phase 4).

Why this exists, in one measurement
-----------------------------------
Ranked retrieval answers "which passage is about this". It cannot answer "which
documents mention this", and it fails that question in a way that looks like a
success. Measured on the 169-chunk clean corpus, ``top_k=4``:

    "Which documents mention Bisection?"
        local_search -> 4 chunks, all from 02_Roots_of_Equations.pptx.
                        RF Q1.xlsx, which holds four Bisection mentions and a
                        Bisection sheet, never appears.
        truth        -> 2 documents (deck 13 mentions, workbook 4).

Four hits, one document, and nothing in the reply says a document was missed.
The failure is structural: BM25 ranks passages, and a passage is one file's
text, so the answer is capped by whichever file repeats the word most. Asking
for a bigger ``top_k`` makes it worse, not better -- it returns more chunks of
the same deck.

That is what a graph is for, and it is the only thing this module is for.

What is in it
-------------
Three tables in ``graph.sqlite3``:

    entities(entity_id, key, name, kind, doc_count)
    mentions(entity_id, source, locator, count)
    edges(src_id, dst_id, weight)

``coverage()`` answers "which documents mention X, and where" from ``mentions``
in one query -- the question BM25 cannot answer at any ``top_k``.
``related()`` answers "what travels with X" by a recursive CTE over ``edges``,
which is the whole of "graph traversal" this corpus needs.

Entities are extracted from STRUCTURE, not from prose
-----------------------------------------------------
The obvious extractor -- every capitalised word -- was measured and rejected.
On this corpus it returns 54 terms appearing in two or more documents, and the
top of that list is ``Source``, ``Type``, ``Doc``, ``OCR``, ``KB``, ``Saved``,
``Call``, ``No``, ``False``, ``A``, ``B``, ``X``. Those are the ingester's own
header lines and the spreadsheet's column letters. Six real terms
(``Bisection``, ``Newton-Raphson``, ``Fixed-Point Iteration``, ``Secant
Method``, ``Regula-Falsi``, ``Learning Outcomes``) are buried under them, and
the tool would have been noise with a straight face.

So entities come from the three places this corpus states them on purpose:

  * the document title (``# RF Q1.xlsx``);
  * the locator names -- ``sheet Bisection``, ``sheet Bisection, rows 9-24``,
    ``slide 28``, ``problem 10`` -- with the kind word and the row range
    stripped, because "Bisection" is the entity and "rows 9-24" is where in it;
  * multi-word capitalised phrases in the body (``Fixed-Point Iteration``),
    which is the one prose shape that survives, because two capitalised words
    in a row is not something a header line or a column letter produces.

A purely numeric locator name (``slide 28``) is structure, not an entity, and
is skipped: nobody asks which documents mention slide 28.

No new dependency
-----------------
stdlib ``sqlite3``, the same file and the same read-only guard as
``tables.sqlite3``. ``networkx`` is installed on this box and is deliberately
not used: two tables plus ``WITH RECURSIVE`` is the traversal, and a graph
library would add a second in-memory representation of the same rows.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
from collections import deque
from typing import Any, Dict, Iterable, List, Optional


logger = logging.getLogger(__name__)
GRAPH_FILENAME = "graph.sqlite3"

# The kind words this corpus puts in front of a locator name. Only these are
# stripped: "sheet Bisection" names a sheet called Bisection, while
# "AVERAGE AND INSTANTANEOUS WORD PROBLEMS" is a name and must survive whole.
_LOCATOR_KINDS = {
    "sheet", "slide", "page", "table", "figure", "fig", "problem", "item",
    "section", "chapter", "part", "question", "exercise", "example", "image",
    "img", "picture", "audio", "rows", "row",
}

# Trailing position inside a locator: "sheet Bisection, rows 9-24" is still
# the entity "Bisection". Applied after the kind word is stripped.
_LOCATOR_TAIL = re.compile(
    r",?\s*(?:rows?|problems?|items?|figs?|figures?|images?|img|pages?|"
    r"slides?|lines?|paragraphs?|notes?|transcripts?|continued|cont\.?|"
    r"part\s+\d+|of\s+\d+)\s*[\d.\-–]+[\d.\-–\s]*$", re.I)

# A locator whose remainder is a position with a label on it: "slide 11 notes"
# is slide 11's notes, not an entity. The kind word is already stripped, so
# what is left starts with a number.
_POSITION_LABEL = re.compile(
    r"^[\d.\-–\s]+(?:notes?|transcripts?|continued|cont\.?|part|of|"
    r"img|image|fig|figure|table)?[\d.\-–\s]*$", re.I)

# Two or more capitalised words in a row. This is what finds "Fixed-Point
# Iteration" and "Learning Outcomes", and what keeps the extractor from
# picking up "Source" or "A".
_PHRASE = re.compile(r"\b([A-Z][a-z]+(?:[- ][A-Z][a-z]+)+)\b")

# A single capitalised word is only an entity when it is long enough to be a
# name rather than a column letter, and is not one of the words this corpus
# uses as a heading. Measured: without this list the top of the ranking is
# "Source", "Type", "Doc", "OCR", "KB", "Saved".
_STOPWORDS = {
    "source", "type", "doc", "ocr", "kb", "saved", "call", "incomplete",
    "false", "true", "the", "and", "for", "with", "this", "that", "from",
    "note", "notes", "page", "slide", "sheet", "table", "figure", "image",
    "problem", "problems", "answer", "answers", "solution", "solutions",
    "learning", "outcomes", "objectives", "introduction", "summary",
    "content", "contents", "title", "author", "date", "course", "section",
    "name", "student", "instructor", "score", "total", "final", "initial",
    "given", "required", "find", "solve", "calculate", "compute", "express",
    "determine", "evaluate", "using", "use", "if", "then", "else", "no",
    "yes", "all", "any", "each", "one", "two", "three", "four", "five",
}
_SINGLE = re.compile(r"\b([A-Z][A-Za-z][A-Za-z\-]{2,})\b")

# Locator names this module writes as boilerplate. "about this file" is a
# heading every captionless document carries; it appeared as the widest-reach
# entity in the corpus (7 documents) and means nothing.
_GENERIC_LOCATORS = {
    "about this file", "about this document", "document", "untitled",
    "contents", "table of contents", "references", "appendix", "notes",
    "header", "footer", "body", "text", "metadata", "summary",
}

# A sentence's first word is capitalised by grammar, not by being a name.
# Measured: without this, the corpus's recurring terms included "What", "Some",
# "Apply", "Example", "Find", "Solve" -- every one of them an artefact of
# sentence position.
#
# A NEWLINE IS NOT A SENTENCE BOUNDARY HERE. The corpus is markdown whose
# lines are often table rows: in the workbook "Bisection" opens a line because
# it is the first CELL of a setup region, not because it opens a sentence.
# Counting that as a sentence start made mid_sentence_words() return the empty
# set for the whole workbook, and Bisection's document count fell from 2 to 1.
# So only real punctuation ends a sentence.
_SENTENCE_START = re.compile(r"(?:^|[.!?:;]\s+)([A-Za-z\-]{2,})")

SCHEMA = """
CREATE TABLE IF NOT EXISTS entities (
    entity_id  INTEGER PRIMARY KEY,
    key        TEXT NOT NULL UNIQUE,
    name       TEXT NOT NULL,
    kind       TEXT NOT NULL,
    doc_count  INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS mentions (
    entity_id  INTEGER NOT NULL,
    source     TEXT NOT NULL,
    locator    TEXT,
    count      INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS edges (
    src_id     INTEGER NOT NULL,
    dst_id     INTEGER NOT NULL,
    weight     INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (src_id, dst_id)
);
CREATE INDEX IF NOT EXISTS idx_mentions_entity ON mentions(entity_id);
CREATE INDEX IF NOT EXISTS idx_mentions_source ON mentions(source);
CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src_id);
"""


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def norm_key(name: str) -> str:
    """The identity of an entity: casefolded, whitespace-collapsed.

    ``Bisection``, ``bisection`` and ``Bisection `` are one entity. The key is
    what a UNIQUE index holds, so two spellings cannot become two nodes.
    """
    return " ".join((name or "").split()).casefold()


def locator_entity(locator: str) -> Optional[Dict[str, str]]:
    """``sheet Bisection, rows 9-24`` -> ``{name: Bisection, kind: sheet}``.

    Returns None when the locator names a position rather than a thing
    (``slide 28``, ``page 3``), because "which documents mention slide 28" is
    not a question, and indexing those would triple the entity count with
    entries nothing can ask about.
    """
    text = " ".join((locator or "").split())
    if not text:
        return None
    kind = ""
    head = text.split(" ", 1)
    if len(head) == 2 and head[0].casefold() in _LOCATOR_KINDS:
        kind, text = head[0].casefold(), head[1]
    text = _LOCATOR_TAIL.sub("", text).strip(" ,;:-")
    # A picture locator is a POSITION inside a slide ("slide 4/img 2"), not a
    # name: the part before the slash is a slide number and the part after is
    # an ordinal. Left alone it produced the entity "slide 4/".
    if "/" in text:
        return None
    text = text.strip()
    if not text or len(text) < 3:
        return None
    if text.casefold() in _GENERIC_LOCATORS:
        return None
    if re.fullmatch(r"[\d.\-–\s]+", text) or _POSITION_LABEL.match(text):
        return None          # a position, not a name
    return {"name": text, "kind": kind or "section"}


def _fragment_spans(body: str):
    """Spans of the multi-word names in ``body`` -- the fragment test's input."""
    return [m.span() for m in _PHRASE.finditer(body)]


def _standalone_words(body: str, spans) -> Dict[str, int]:
    """Words, with how many of their occurrences stand alone.

    "Stands alone" means the occurrence is not inside a multi-word name. A word
    whose every occurrence is inside one ("method" in "Secant Method") is a
    fragment and returns 0.

    ONE PASS OVER THE BODY, not one pass per distinct word. The old form called
    `re.finditer` once for every word in the document and, inside that loop,
    walked every phrase span -- so a 351k-char workbook (the ME4 7-Eleven
    workbook, once MAX_DOC_CHARS stopped cutting it at 200k) took minutes and
    the ingest appeared to hang. `write_graph` never returned. Measured: the
    same corpus that ingested in 12 s under the 200k cap did not finish in 280 s
    without one. The spans are non-overlapping and sorted, so one pointer
    decides "inside" in constant amortised time and the whole pass is linear.
    """
    totals: Dict[str, int] = {}
    insides: Dict[str, int] = {}
    # A cursor over the sorted, non-overlapping spans, advanced only forward.
    # Each span is visited once for the whole body instead of once per word.
    remaining = deque(sorted(spans))
    cur = remaining.popleft() if remaining else None
    for m in _SINGLE.finditer(body):
        word = m.group(0)
        start, end = m.start(), m.end()
        while cur is not None and cur[1] <= start:
            cur = remaining.popleft() if remaining else None
        if cur is not None and cur[0] <= start and end <= cur[1]:
            insides.update({word: insides.get(word, 0) + 1})
        totals.update({word: totals.get(word, 0) + 1})
    return {w: max(0, c - insides.get(w, 0)) for w, c in totals.items()}


def mid_sentence_words(text: str) -> set:
    """Words this text capitalises somewhere OTHER than a sentence's start.

    This is the per-document half of the sentence-start rule. It has to be a
    separate pass because the rule is about a word's whole use in a document,
    not about one passage: in the workbook, ``Bisection`` opens the sentence
    "Bisection uses Fixed-Point Iteration" in one block and appears mid-
    sentence in another. Judged block by block the first block contributes
    nothing, and the entity's document count came out as 1 instead of 2 --
    measured. Judged per document it is plainly a name.
    """
    body = text or ""
    spans = _fragment_spans(body)
    standalone = _standalone_words(body, spans)
    stripped = _SENTENCE_START.sub(" ", body)
    stripped_spans = _fragment_spans(stripped)
    mid = _standalone_words(stripped, stripped_spans)
    return {norm_key(w) for w, n in mid.items() if n > 0
            and w.casefold() not in _STOPWORDS} - {
            norm_key(w) for w, n in standalone.items() if n == 0}


# A code: letters, one or two hyphen groups, then one space-or-hyphen and three
# or four digits. `AI 202`, `PHM-2640`, `BESO-0001`, `MM-HF-0002`.
#
# Why this exists at all: `terms_in` matches capitalised WORDS, and a code is
# not one. Measured on me4.zip before this rule, 0 of 1,415 graph entities
# contained a digit, so `document_coverage("AI 202")` returned [] on a corpus
# that names AI 202 on four pages. A code is the single most citable thing a
# catalogue document holds, and the word-bag could not see any of them.
#
# Two separators that must NOT be allowed:
#   a NEWLINE, because a table row is "UNITS\nAI 101" and that is two cells;
#   a TAB, because "SUP-005\t45" is a code and a quantity, not one token.
# Both were measured producing fused false codes before the character class
# was narrowed to [ \-].
_CODE = re.compile(
    r"(?<![\w\-/])([A-Z][A-Z0-9]{1,9}(?:-[A-Z0-9]{1,6}){0,2}[ \-]\d{3,4})(?![\w\-])")


def codes_in(text: str) -> Dict[str, int]:
    """Code-shaped identifiers in a passage, with counts. Keys are norm_keyed.

    Verified against the documents' own totals: the branch directory yields
    exactly 88 distinct codes (it lists 88 branches) and the curriculum yields
    exactly 51 (it lists 51 courses). A pattern that matched loosely produced
    1,866 codes in one workbook, which is a word list, not an index.
    """
    found: Dict[str, int] = {}
    for match in _CODE.finditer(text or ""):
        code = " ".join(match.group(1).split())
        key = norm_key(code)
        if not key:
            continue
        found[key] = found.get(key, 0) + 1
    return found


def terms_in(text: str, allow=None) -> Dict[str, int]:
    """Entity-shaped terms in a passage, with counts. Keys are ``norm_key``ed.

    Four rules, each one paid for by a measurement on this corpus:

    1. A multi-word capitalised phrase is a name ("Fixed-Point Iteration").
       A phrase made only of stopwords is a header artefact ("Saved Call").
    2. A single capitalised word counts only where it does NOT begin a
       sentence -- otherwise "What", "Some", "Apply" and "Find" all qualify,
       because English capitalises the first word of a sentence.
    3. A single word that never stands alone -- it only ever appears inside a
       longer name -- is a fragment. Without this, "method" and "methods" were
       among the widest-reach entities in the corpus, because every slide says
       "Secant Method".
    4. Rule 2 is overridable by ``allow``, the words the DOCUMENT capitalises
       mid-sentence somewhere. A passage may be the one place a name opens a
       sentence; the document is what decides whether it is a name.
    """
    found: Dict[str, int] = {}
    permitted = {norm_key(k) for k in (allow or ())}

    def add(name: str) -> None:
        name = " ".join(name.split()).strip(" ,;:-.")
        if len(name) < 3 or re.fullmatch(r"[\d.\-\u2013\s]+", name):
            return
        if name.casefold() in _STOPWORDS:
            return
        key = norm_key(name)
        found.update({key: found.get(key, 0) + 1})

    body = text or ""
    spans = _fragment_spans(body)

    # 1. phrases. Sentence starts are stripped first so "The Bisection method"
    #    does not yield the phrase "The Bisection".
    for phrase in _PHRASE.findall(_SENTENCE_START.sub(" ", body)):
        words = phrase.replace("-", " ").split()
        if all(w.casefold() in _STOPWORDS for w in words):
            continue
        add(phrase)

    # 2/3/4. single words, judged on the original text.
    standalone = _standalone_words(body, spans)
    stripped = _SENTENCE_START.sub(" ", body)
    mid = _standalone_words(stripped, _fragment_spans(stripped))
    for word, alone in standalone.items():
        if alone == 0:
            continue                      # rule 3: a fragment
        if mid.get(word, 0) == 0 and norm_key(word) not in permitted:
            continue                      # rule 2: only ever a sentence start
        add(word)
    return found


def document_entities(doc) -> Dict[str, Dict[str, Any]]:
    """Every entity one Document carries: ``{key: {name, kind, mentions}}``.

    ``mentions`` is ``[(locator, count)]`` -- where in this document the entity
    appears, which is what makes a coverage answer citable rather than a list
    of filenames.
    """
    out: Dict[str, Dict[str, Any]] = {}

    def bump(name: str, kind: str, locator: str, count: int = 1) -> None:
        key = norm_key(name)
        if not key:
            return
        entry = out.setdefault(key, {"name": name, "kind": kind,
                                     "mentions": {}})
        entry["mentions"][locator] = entry["mentions"].get(locator, 0) + count

    # 1. the document itself. A question like "which files did the deck come
    #    from" needs the title to be a node, not just a filename.
    #
    #    The title is bumped only when it differs from the filename. In the
    #    corpus the two are the same string ("# RF Q1.xlsx" in a document whose
    #    name is "RF Q1.xlsx"), and bumping both created two document entities
    #    for one file -- visible in the summary as a title and a name each
    #    reporting doc_count 1.
    name = getattr(doc, "name", "") or ""
    title = ""
    for locator, text in (doc.blocks or []):
        first = (text or "").strip().splitlines()
        if first and first[0].startswith("# "):
            title = first[0][2:].strip()
            break
    if title and norm_key(title) != norm_key(name):
        bump(title, "document", "")
    if name:
        bump(name, "document", "")

    # 2. locator names, and 3. the body's own phrases.
    #
    # The whole document's text decides which words it capitalises
    # mid-sentence; each block then reuses that decision. This is what keeps
    # "Bisection" when the workbook opens a sentence with it in one sheet and
    # uses it mid-sentence in another.
    whole = chr(10).join((text or "") for _loc, text in (doc.blocks or []))
    allowed = mid_sentence_words(whole)
    for locator, text in (doc.blocks or []):
        loc = " ".join((locator or "").split())
        entity = locator_entity(loc)
        if entity:
            bump(entity["name"], entity["kind"], loc)
        for key, count in terms_in(text or "", allow=allowed).items():
            entry = out.setdefault(key, {"name": key, "kind": "term",
                                         "mentions": {}})
            if entry["kind"] == "term":
                entry["mentions"].update(
                    {loc: entry["mentions"].get(loc, 0) + count})
        # 4. code-shaped identifiers, which are a kind of their own.
        #
        # `kind="code"` matters beyond labelling: the keep-rule below drops a
        # term that appears in only one document, and a code is the thing a
        # question most often names -- "which documents mention AI 202" is
        # answered by a code that appears in two. Marking it non-term keeps it
        # for the same reason a sheet name is kept.
        for key, count in codes_in(text or "").items():
            entry = out.setdefault(key, {"name": key, "kind": "code",
                                         "mentions": {}})
            entry["mentions"][loc] = entry["mentions"].get(loc, 0) + count
            if entry["kind"] == "term":
                entry["kind"] = "code"
    return out


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
# How many distinct blocks must relate two entities before the edge is kept.
# 1 keeps every co-occurrence; 2 keeps the pairings that recur.
EDGE_MIN_WEIGHT = 2
# How many edges each entity keeps, in each direction. A name that appears on
# every page touches every other name, and the tail of those pairings is noise.
#
# Lowered from 25 to 10 in Phase B, and the number is measured, not chosen.
# Indexing codes added 3,303 entities -- a catalogue's SKUs, which is the whole
# point of the change -- and the top-25 budget then spent 37,306 edges on them.
# Re-applying the cap on this corpus: K=25 -> 37,306 edges / 2.77 MB;
# K=12 -> 18,210 / 2.01 MB; K=10 -> 15,241 / 1.89 MB; K=8 -> 12,247 / 1.77 MB.
#
# K=10 is the largest budget that lands under the 2 MB target. The cost is only
# in `related` (which is built from edges); `coverage` -- the tool that answers
# "which documents mention AI 202" -- reads entities and mentions and is
# unaffected by this number.
EDGE_TOP_K = 10


def write_graph(docs: Iterable, db_path: str,
                live_sources: Optional[Iterable] = None,
                rebuild: bool = False) -> Dict[str, Any]:
    """Write ``graph.sqlite3`` from the documents in this call.

    The unit of replacement is the SOURCE, for the same reason it is in
    ``sheetgrid.write_sqlite``: a corpus is not one file, and rebuilding the
    whole database on every upload deleted the workbook's rows when a deck was
    uploaded after it.

    ``live_sources`` names the documents the corpus still holds. A source not
    in that list is gone, and its mentions go with it.
    """
    docs = list(docs)
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    if rebuild and os.path.exists(db_path):
        try:
            os.remove(db_path)
        except OSError:
            pass

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA)
        replacing = {getattr(d, "name", "") or "" for d in docs}
        for source in sorted(replacing):
            conn.execute("DELETE FROM mentions WHERE source=?", (source,))
        if live_sources is not None:
            live = {s for s in live_sources}
            for (source,) in conn.execute(
                    "SELECT DISTINCT source FROM mentions").fetchall():
                if source not in live:
                    conn.execute("DELETE FROM mentions WHERE source=?", (source,))

        # Collect every entity this call touches, keyed, before assigning ids.
        per_doc: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for doc in docs:
            source = getattr(doc, "name", "") or ""
            per_doc[source] = document_entities(doc)

        # A term is only worth keeping when it recurs across documents: that is
        # the whole point of a cross-file index, and it is what removes the
        # one-off capitalised words the extractor cannot help finding.
        doc_counts: Dict[str, int] = {}
        for source, entities in per_doc.items():
            for key in entities:
                doc_counts[key] = doc_counts.get(key, 0) + 1
        # ... except structural names, which are entities in one document and
        # must stay: a sheet name appears in one workbook and is still the
        # thing a question names.
        keep = {key for key, entry_list in
                ((k, v) for k, v in per_doc.items()) for key in entry_list}
        structural = set()
        for entities in per_doc.values():
            for key, entry in entities.items():
                if entry["kind"] != "term":
                    structural.add(key)
        keep = {key for key in keep
                if doc_counts.get(key, 0) >= 2 or key in structural}

        for source, entities in per_doc.items():
            for key, entry in entities.items():
                if key not in keep:
                    continue
                conn.execute(
                    "INSERT OR IGNORE INTO entities(key, name, kind, doc_count) "
                    "VALUES (?,?,?,?)",
                    (key, entry["name"], entry["kind"], doc_counts.get(key, 1)))
                (entity_id,) = conn.execute(
                    "SELECT entity_id FROM entities WHERE key=?", (key,)).fetchone()
                for locator, count in entry["mentions"].items():
                    conn.execute(
                        "INSERT INTO mentions(entity_id, source, locator, count) "
                        "VALUES (?,?,?,?)", (entity_id, source, locator, count))

        # doc_count is a fact about the corpus, so it is recomputed from
        # mentions rather than incremented -- an increment cannot go down when
        # a document is removed, and a count that only grows is a count that
        # lies.
        conn.execute(
            "UPDATE entities SET doc_count = ("
            "  SELECT COUNT(DISTINCT source) FROM mentions "
            "  WHERE mentions.entity_id = entities.entity_id)")

        # Edges: two entities that appear in the same BLOCK are related.
        #
        # Per document was the first rule, and at this corpus size it is not an
        # index -- it is a complete graph. Measured on me4.zip: 1,423 entities
        # and 883,420 edges, which is 87% of every possible pair, so "what
        # travels with X" returned almost everything and ranked nothing. A
        # relationship that holds between every pair is not a relationship.
        #
        # Per block (one locator: a page, a slide, a sheet band) is the unit
        # where two names actually appear together. The weight is how many
        # distinct blocks say so, so a pairing that shows up across a workbook
        # outranks one that happens once, and EDGE_MIN_WEIGHT drops the rest.
        #
        # Top-K per entity caps the other direction: a name that appears on
        # every page still touches every other name, and the tail of those
        # pairings is noise. Keeping each entity's strongest EDGE_TOP_K edges
        # makes the graph rankable at any corpus size.
        conn.execute("DELETE FROM edges")
        conn.execute(
            "INSERT OR REPLACE INTO edges(src_id, dst_id, weight) "
            "SELECT a.entity_id, b.entity_id, COUNT(DISTINCT a.source || '|' || a.locator) "
            "FROM mentions a JOIN mentions b "
            "  ON a.source = b.source AND a.locator = b.locator "
            " AND a.entity_id < b.entity_id "
            "GROUP BY a.entity_id, b.entity_id "
            "HAVING COUNT(DISTINCT a.source || '|' || a.locator) >= ?",
            (EDGE_MIN_WEIGHT,))
        # Keep each entity's strongest edges only. Done in SQL so the whole
        # table is never in Python memory: 883k rows was 38 MB on disk.
        conn.execute(
            "DELETE FROM edges WHERE rowid NOT IN ("
            "  SELECT rowid FROM ("
            "    SELECT rowid, ROW_NUMBER() OVER ("
            "      PARTITION BY src_id ORDER BY weight DESC, dst_id) AS rn"
            "    FROM edges) WHERE rn <= ?)",
            (EDGE_TOP_K,))
        conn.execute(
            "DELETE FROM edges WHERE rowid NOT IN ("
            "  SELECT rowid FROM ("
            "    SELECT rowid, ROW_NUMBER() OVER ("
            "      PARTITION BY dst_id ORDER BY weight DESC, src_id) AS rn"
            "    FROM edges) WHERE rn <= ?)",
            (EDGE_TOP_K,))
        conn.commit()

        (entity_count,) = conn.execute("SELECT COUNT(*) FROM entities").fetchone()
        (edge_count,) = conn.execute("SELECT COUNT(*) FROM edges").fetchone()
        (mention_count,) = conn.execute("SELECT COUNT(*) FROM mentions").fetchone()
        # Phase B: give the free pages back.
        #
        # The edges are DELETEd and re-INSERTed on every call, and mentions are
        # deleted per replaced source. SQLite keeps the freed pages in the file
        # -- measured on me4.zip, 7,943 of 8,509 pages were on the freelist, so
        # 34.8 MB of "graph" held 1.7 MB of data and 33 MB of holes. That is
        # where the 34.8 MB came from; it was never the edge count.
        #
        # One VACUUM costs 0.02 s on this corpus and took the file from
        # 34,852,864 to 1,736,704 bytes. It cannot run inside the transaction
        # that wrote the rows, hence the commit first.
        conn.commit()
        try:
            conn.execute("VACUUM")
        except sqlite3.OperationalError as exc:  # a lock is not a failure
            logger.warning("graph VACUUM skipped: %s", exc)
    finally:
        conn.close()

    return {"db": db_path, "entities": entity_count, "edges": edge_count,
            "mentions": mention_count,
            "size_bytes": os.path.getsize(db_path) if os.path.exists(db_path) else 0}


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def open_readonly(db_path: str) -> sqlite3.Connection:
    if not os.path.exists(db_path):
        raise ValueError(
            f"no entity graph at {db_path}; the corpus holds no indexed document")
    uri = "file:{}?mode=ro".format(os.path.abspath(db_path))
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA query_only=1")
    except sqlite3.DatabaseError:
        pass
    return conn


def coverage(db_path: str, query: str, limit: int = 50) -> Dict[str, Any]:
    """Which documents mention ``query``, with counts -- the answer BM25 loses.

    Exact key first, then a substring match so ``Bisection`` finds
    ``sheet Bisection``. Both are ranked by how many documents carry the
    entity, then by how often, because "which documents" is a question about
    documents and not about passages.
    """
    wanted = norm_key(query)
    if not wanted:
        raise ValueError("empty query")
    conn = open_readonly(db_path)
    try:
        rows = conn.execute(
            "SELECT entity_id, key, name, kind, doc_count FROM entities "
            "WHERE key = ? OR key LIKE ? "
            "ORDER BY (key = ?) DESC, doc_count DESC, name LIMIT ?",
            (wanted, f"%{wanted}%", wanted, max(1, min(int(limit or 50), 200)))
        ).fetchall()
        out = []
        for row in rows:
            sources = conn.execute(
                "SELECT source, locator, SUM(count) AS n FROM mentions "
                "WHERE entity_id=? GROUP BY source, locator "
                "ORDER BY n DESC, source LIMIT 40",
                (row["entity_id"],)).fetchall()
            by_doc: Dict[str, Any] = {}
            for s in sources:
                entry = by_doc.setdefault(s["source"], {"source": s["source"],
                                                        "count": 0, "where": []})
                entry["count"] += s["n"] or 0
                if s["locator"]:
                    entry["where"].append({"locator": s["locator"],
                                           "count": s["n"] or 0})
            out.append({"entity": row["name"], "kind": row["kind"],
                        "doc_count": row["doc_count"],
                        "documents": sorted(by_doc.values(),
                                            key=lambda d: -d["count"])})
        return {"query": query, "matches": out, "total_matches": len(out)}
    finally:
        conn.close()


def related(db_path: str, query: str, depth: int = 1,
            limit: int = 20) -> Dict[str, Any]:
    """Entities that travel with ``query``, by a recursive CTE over ``edges``.

    ``depth=1`` is "what else is in the same documents". Deeper is allowed and
    bounded, because a two-hop walk from a method name reaches the whole corpus
    and answers nothing.
    """
    wanted = norm_key(query)
    if not wanted:
        raise ValueError("empty query")
    hops = max(1, min(int(depth or 1), 3))
    conn = open_readonly(db_path)
    try:
        row = conn.execute("SELECT entity_id, name FROM entities WHERE key=?",
                           (wanted,)).fetchone()
        if row is None:
            loose = conn.execute(
                "SELECT entity_id, name FROM entities WHERE key LIKE ? LIMIT 1",
                (f"%{wanted}%",)).fetchone()
            row = loose
        if row is None:
            return {"query": query, "entity": "", "related": [],
                    "total_related": 0}
        sql = (
            "WITH RECURSIVE walk(id, dist) AS ("
            "  SELECT ?, 0"
            "  UNION"
            "  SELECT CASE WHEN e.src_id = walk.id THEN e.dst_id ELSE e.src_id END,"
            "         walk.dist + 1"
            "  FROM edges e JOIN walk ON e.src_id = walk.id OR e.dst_id = walk.id"
            "  WHERE walk.dist < ?"
            ") "
            "SELECT x.entity_id, x.name, x.kind, x.doc_count, MIN(w.dist) AS dist, "
            "       MAX(e.weight) AS weight "
            "FROM walk w "
            "JOIN entities x ON x.entity_id = w.id "
            "LEFT JOIN edges e ON (e.src_id = ? AND e.dst_id = w.id) "
            "                  OR (e.dst_id = ? AND e.src_id = w.id) "
            "WHERE w.dist > 0 "
            "GROUP BY x.entity_id ORDER BY dist, weight DESC, doc_count DESC LIMIT ?")
        rows = conn.execute(sql, (row["entity_id"], hops,
                                  row["entity_id"], row["entity_id"],
                                  max(1, min(int(limit or 20), 100)))).fetchall()
        return {"query": query, "entity": row["name"],
                "related": [{"entity": r["name"], "kind": r["kind"],
                             "distance": r["dist"], "doc_count": r["doc_count"],
                             "shared_documents": r["weight"]} for r in rows],
                "total_related": len(rows)}
    finally:
        conn.close()


def summary(db_path: str, limit: int = 40) -> Dict[str, Any]:
    """The entities with the widest reach -- what the corpus is about."""
    if not os.path.exists(db_path):
        return {"entities": [], "total_entities": 0}
    conn = open_readonly(db_path)
    try:
        rows = conn.execute(
            "SELECT name, kind, doc_count FROM entities "
            "ORDER BY doc_count DESC, name LIMIT ?",
            (max(1, min(int(limit or 40), 200)),)).fetchall()
        (total,) = conn.execute("SELECT COUNT(*) FROM entities").fetchone()
        return {"entities": [{"entity": r["name"], "kind": r["kind"],
                              "doc_count": r["doc_count"]} for r in rows],
                "total_entities": total}
    finally:
        conn.close()
