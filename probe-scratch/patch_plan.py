import io

p = 'docs/ME4-MIXED-PLAN.md'
src = io.open(p, encoding='utf-8').read()

old = '''### 4. The light graph, last

Two tables (`entities`, `edges`) plus `WITH RECURSIVE` answer "which files
mention this entity" without a new dependency or a new failure mode.
`networkx` is installed if traversal needs it; `rdflib` is not and is not
needed.

This is where "lightweight GraphRAG" usually becomes a second, worse index.
Do it after 1-3 show a real gap.
'''

new = '''### 4. The light graph

> **Landed, and it closed a gap that Phases 0-3 did not touch.**
>
> The plan said "do it after 1-3 show a real gap". They did, and it was
> measurable. On the 169-chunk clean corpus, `top_k=4`:
>
> ```
> "Which documents mention Bisection?"
>   local_search -> 4 chunks, all from 02_Roots_of_Equations.pptx
>   truth        -> 2 documents (deck 13 mentions, workbook 4)
> ```
>
> Four hits, one document, and nothing in the reply says a document was
> missed. Raising `top_k` returns more slides of the same deck, because BM25
> ranks passages and a passage belongs to one file. This is not a ranking
> weakness; it is the wrong shape of answer, and no amount of tuning fixes it.
>
> `document_coverage` answers from an entity index written at ingest time:
>
> ```
> Bisection -> 2 docs: 02 Roots of Equations.pptx (12), RF Q1.xlsx (2)
>                         where: sheet Bisection, sheet Bisection rows 9-24
> ```
>
> **The extractor is structure-first, and that was measured too.** The obvious
> rule -- every capitalised word -- returns 54 terms in two or more documents,
> and the top of that list is `Source`, `Type`, `Doc`, `OCR`, `KB`, `Saved`,
> `Call`, `A`, `B`, `X`. Those are the ingester's header lines and the
> spreadsheet's column letters; the six real terms were buried under them. So
> entities come from the document title, the locator names (`sheet Bisection`,
> with the row range stripped), and multi-word capitalised phrases. Four rules
> keep it clean, each pinned by a test:
>
> 1. a multi-word capitalised phrase is a name;
> 2. a single word counts only where the DOCUMENT capitalises it mid-sentence
>    (per document, not per block -- `Bisection` opens a sentence in one sheet
>    and appears mid-sentence in another, and judging block by block dropped
>    its document count from 2 to 1);
> 3. a word that only ever appears inside a longer name is a fragment
>    (`method` in `Secant Method` -- it was among the widest entities before);
> 4. a newline is not a sentence boundary. The corpus is markdown whose lines
>    are often table rows, so the first cell of a row looked like a sentence
>    start and the whole workbook's vocabulary was discarded.
>
> `related(depth=1)` is a `WITH RECURSIVE` over `edges`: the sibling methods of
> Bisection come back first, at weight 2 (shared by both documents). Depth is
> clamped to 3, because a two-hop walk from a method name reaches the corpus
> and answers nothing.
>
> Storage: two tables plus a mentions table, 45 KB for 12 documents, stdlib
> `sqlite3`. `networkx` is installed and deliberately unused -- a second
> in-memory representation of the same rows.

### 4b. The bug Phase 4 exposed

Writing the graph test surfaced a real ingestion defect that had been polluting
the corpus: **the ingester re-ingested its own picture output.**

`ingest_file` writes extracted pictures to `<jail>/images/`, and the jail is
routinely the folder being ingested. So the next walk found the 53 pictures the
first walk had just written and made a document of each. Measured: a nested
`images/` directory took the corpus from 169 chunks to 395.

The fix is a marker **beside** the picture directory, naming it, so the walk
skips only what this module wrote -- never by folder name, because a user is
entitled to a folder called `images` holding real photographs. Both directions
are asserted in `test_phase4_images.py`.

The marker is beside, not inside: inside, every reader that globs that
directory counts it as a picture, and five caption tests failed on exactly that
(`assert 5 == 4`).
'''

assert old in src
src = src.replace(old, new, 1)

# update the order-of-work table
src = src.replace(
    "| 4 | entities/edges tables + recursive CTE | deferred |",
    "| 4 | entities/edges tables + recursive CTE; `document_coverage` | **landed** |")
src = src.replace(
    "**Status:** Phase 0 in progress. Phases 1-4 planned, not started.",
    "**Status:** Phases 0-4 landed. See section 7 for the state of each.")

io.open(p, 'w', encoding='utf-8').write(src)
print('plan updated')
