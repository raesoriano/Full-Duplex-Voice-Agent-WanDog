# ME4-mixed: a router-based hybrid retrieval plan

**Branch:** `ME4-mixed` (from `main` = `90d394b1`, 2026-12-03)
**Status:** Phases 0-4 landed and tested. See section 7 for the state of each.
**Scope rule:** free tools only. No paid API, no PyTorch, no service that bills
per call. Every figure below was measured on this box (Pi 5, 8 GB, 4 cores, no
GPU) against the live session `2026-11-30T1730-bf6c`, not estimated.

---

## 0. Why a router, and why not a knowledge graph

The proposal was: standard vector RAG breaks structural integrity, a full
knowledge graph over every file is overkill, so route each format to a
specialist tool and keep a light graph across them.

That is the right shape, and the reason is measurable. Three facts about this
corpus decide the architecture:

| fact | measurement | what it rules out |
| ------------------- | ------------------------------------------ | -------------------------- |
| the corpus is already chunked and ranked | 1,838 chunks, BM25 over 3 fields | "one big markdown in context" |
| 74.5% of chunk text is duplicated | 1,838 chunks, 468 unique after normalising | any single index, unfixed |
| no embedding endpoint exists | `embedding_model: None`, 0 vectors | vector RAG as the primary path |

So the plan is not "replace RAG". It is:

1. **Normalise at ingestion** so a spreadsheet stays tabular and a source file
   stays whole.
2. **Route retrieval** to a tool that can answer the question's *shape*
   (a table question goes to SQL, a symbol question goes to an AST lookup).
3. **Fall back to the whole document** when a chunk cannot carry the answer.
4. **A light graph** for cross-file entities -- last, and only if 1-3 leave a
   gap.

A full knowledge graph is deferred, not rejected. Two sqlite tables and a
recursive CTE cover "which files mention this entity", which is what a voice
turn actually asks. Neo4j-class graph stores are the wrong shape for 8 GB.

---

## 1. What already exists (keep it; do not rebuild)

The repo is further along than the blueprint assumes. Four of the six pieces
are present and should be reused rather than replaced.

| blueprint piece | already in the repo | verdict |
| ----------------------------- | ------------------------------------------- | --------------- |
| route by MIME at ingestion | `ingest.sniff()` + 9 extractors | **keep** |
| tables stay tabular | tables become text blocks (`_sheet_blocks`) | extend, see Phase 1 |
| AST for source code | `grep` / `read_file` tools exist | extend, see Phase 2 |
| full-document fallback | `read_file(max_chars=100000)` | extend, see Phase 3 |
| hybrid vector + keyword | `local_search`, `method="hybrid"` | **BM25 only today** |
| light graph | **Phase 4** | `document_coverage`; BM25 cannot answer it |

Two existing defects block all of this and are Phase 0.

---

## 2. Phase 0 -- the two defects that make every later number wrong

### 2.1 One document, ten corpus files

**Symptom.** In the live session, one deck is 10 separate indexed documents
(721 chunks); the workbook is 8 (240 chunks). Of 1,838 chunks, **1,458 are
redundant** -- the same content stored again under a different path.

**Root cause, reproduced.** `ingest_paths` unpacks an archive into
`tempfile.mkdtemp(prefix="wandog_unpack_")`, parses the members, writes the
corpus, and deletes the temp dir in a `finally` (`ingest.py:2234`). But
`Document.id` is a property that calls `_content_id()`, which **re-opens
`source_path` and hashes its bytes** at the moment the id is read -- which is
during `write_text_corpus`, after the temp dir is gone. The `OSError` branch
then keys the id on `sha256(f"{archive}/{basename}")`, and the archive's name
differs on every upload (`me4_sample_data (3).zip`).

Reproduced end to end: the same zip, copied to two names, produced

```
me4_sample_data.zip        -> 02_Roots_of_Equations--0f429ecb.md
me4_sample_data (1).zip    -> 02_Roots_of_Equations--74ec58a9.md
```

The comment above `_content_id` claims this was fixed ("Ten uploads of one zip
produced ten corpus files"). It was not: the fix moved the hash from the path
to the bytes but left the *read* lazy.

**Why content-addressing by bytes is not enough either.** Two uploads of the
same deck produce different bytes, because the vision captions embedded in the
`.md` are not deterministic -- the same Octave plot came back as
`octave:2> lg2_1 ... x-axis runs from -3 to 4` in one copy and as
`line plot titled "plot of f(x) = -x^4 ..."` in another. Hashing bytes cannot
collapse those.

**Fix 1 (the real one).** Compute the id **at parse time**, while the bytes
exist, and store it on the Document. The archive temp dir then stops mattering.
This alone collapses 10 uploads of one zip into one document, because the
member's bytes are identical across them.

**Fix 2 (the residue).** Files already written by the broken path stay on disk
and stay indexed. `Document.stale_corpus_files()` already exists to find them
and is **called from nowhere** (`grep` finds only a test). Wire it into
`write_text_corpus` and prune, guarded so it only ever removes a file whose
head matches this repo's own corpus format (`# <name>` / `Source:` / `Type:`).

**Fix 2b (the prune was deleting live documents).** Wiring the prune in
exposed a worse bug than the residue it removes. "Stale twin" was decided by
the filename **stem**, and the stem is not an identity: two unrelated files
both called `deck.pptx` share it. Reproduced on `HEAD` before the fix --
upload `deck.pptx` (bytes A), then upload a *different* `deck.pptx` (bytes B),
and the corpus went from two files back to one, with the first document's text
deleted and nothing reported. That is silent data loss on an ordinary upload,
and it is worse than the duplication it was meant to fix.

The corpus header now carries the document's own id (`Doc: <id>`, third line,
written next to `Source:`/`Type:`), and `stale_corpus_files` keeps a candidate
only when that line is absent (residue from before the line existed) or names
this same document. `test_phase0_dedupe.py` pins both halves: a same-named
different document survives, and a genuine older copy of the *same* document
is still pruned.

**Acceptance.** Ingest one zip under three different filenames into one corpus
dir: exactly one `.md` per document, and one document in the index per source
file. Today it is three.

### 2.2 The result page is not sized to the budget

`local_search` returns `top_k` passages plus up to 6 document openings, and
WanDog then truncates the whole payload at `MCP_MODEL_RESULT_CHARS = 8000`.
The truncation keeps whole results and drops the tail -- so the model is told
"3 of 5" and never learns which two it lost.

Measured over 12 real questions against the live index:

| top_k | over 8,000 chars | worst payload |
| ----- | ---------------- | ------------- |
| 3 | **0 / 12** | 6,083 |
| 4 | 1 / 12 | 8,046 |
| 5 | 2 / 12 | 10,009 |
| 8 | 6 / 12 | 12,986 |

**Fix 3.** Derive `top_k` from the budget instead of defaulting to 5: 8,000
chars, minus a 2,000-char allowance for the openings, divided by the observed
chunk size, floored at 3 and capped at 20. On this corpus that yields **k=3**,
and three passages the model can read beat five with the last one cut in half.
The cap must also state what it dropped.

---

## 3. Phase 1 -- spreadsheets that stay tabular

> **Landed.** `sheetgrid.py` splits a sheet into column bands and writes
> `tables.sqlite3` beside the corpus markdown, one real table per
> (sheet, band), and OnIt's `run_sql` queries it read-only. Measured on
> `RF Q1.xlsx`: **15 tables, 0.038 s to parse, 0.015 s to write, 94 KB**,
> against a text corpus that is unchanged at 34,384 chars in 15 blocks. The
> arithmetic question this makes answerable -- "which iteration first brings
> the exit criterion under tol" -- returns `iteration 10, exit_crit 0.000512`,
> which no chunk of the markdown contains.
>
> Two things the measurement changed:
>
> * **The band gap is 1, not 2.** Secant Method gutters with a single blank
>   column where the other four sheets use two, so a threshold of 2 merged its
>   three tables into one 26-column table with `iteration` in the header three
>   times. Over-splitting yields two queryable tables; under-splitting yields
>   one wrong one.
> * **The unit of replacement is the source, not the database.** Rebuilding
>   `tables.sqlite3` on every ingest call meant uploading a deck deleted the
>   workbook's tables from a corpus that still held the workbook. The corpus
>   directory is now the authority: a source whose corpus file is gone loses
>   its tables, and every other source keeps them.


**The problem is not storage.** Loading `RF Q1.xlsx` into sqlite took 0.04 s
and 72 KB on stdlib `sqlite3` (3.53.1, FTS5 compiled in). `duckdb` is not
installed; its aarch64 wheel downloads fine (22 MB) but buys nothing at this
scale, so it is out.

**The problem is that the sheets are not tables.** Each sheet holds **three
problems side by side in column bands**:

```
Bisection       (0-11) (14-25) (28-39)
Newton-Raphson  (0-6)  (9-15)  (18-24)
```

`_sheet_blocks` concatenates them row-wise, so row 1 becomes three problem
statements run together and **no cell is addressable**. A band-splitter turns
the same file into 15 clean tables with real headers
(`iteration, a, b, f(a), ...`) in 0.04 s. Text-to-SQL on that is easy; on the
current blocks it is hopeless. This is the highest-value item in the plan.

**Work.**

- `ingest.py`: detect column bands (a run of blank columns separates problems),
  emit one block per band with its own header row and a locator
  (`sheet Bisection, problem 2, rows 9-33`).
- A `run_sql` tool: read-only, one sqlite file per ingested workbook, table
  names derived from sheet+band. No `bash` -- the command policy allowlists
  `python`/`sqlite3`, but a voice turn cannot audit what bash did.
- Tests: a question whose answer is a number in a band ("what tolerance does
  the Bisection sheet use") must return it by SQL, not by BM25.

**Effort:** 2-3 focused sessions. Not days of waiting -- see §6.

---

## 4. Phase 2 -- source code as symbols

> **Landed.** `tables.py: symbols_in_file` / `find_symbols`, exposed as
> `find_symbol`. Nested definitions carry their qualified name
> (`ToolBridgeProcessor._make_tool`), and a `def` inside an `if` -- the shape
> every conditionally-registered MCP tool in this repo uses -- is found rather
> than skipped. On `mcp_bridge.py`: 2,054 lines, **67 symbols**, `_cap_for_model`
> located with its line range, signature and docstring. A fragment ranks:
> "cap for model" finds it, and an exact name scores 100 against a fragment's
> 60, so a name beats a guess.


`ast` is in the standard library and is enough. 65 files → **951 symbols,
1.05 MB, 0.42 s**. Largest symbol 28.8 k chars, median 602.

- A symbol table: `(path, qualname, kind, start_line, end_line, docstring)`.
- A `find_symbol` tool that answers "where is `_cap_for_model` defined" as a
  lookup instead of a grep-and-guess.
- `grep` and `read_file` stay as they are for the retrieval half.

`tree-sitter` is optional and not added yet: it buys multi-language parsing
this repo does not need.

**Effort:** 1 session.

---

## 5. Phase 3 and 4

### 3. Whole-document fallback needs a range, not a flag

> **Landed.** `read_document(file, section=..., start=..., end=...)`. A section
> is a `## locator` heading -- the same string a search result cites -- so
> `section="sheet Bisection"` reads that whole part (701 chars) instead of the
> document's first 8,000. Exact title wins over substring (`sheet Bisection`
> never matches `sheet Bisection, rows 9-24`), an ambiguous name lists the
> candidates instead of guessing, and a clipped read carries `next_start` and
> says how much is left. `max_chars` is clamped to the caller's budget: a tool
> that promises more than the bridge will deliver is the silent truncation
> this reader exists to prevent.


Measured on the five real documents: 3 of 5 fit under the 8,000-char tool cap,
4 of 5 under ~32 k, and the workbook fits neither. So a `read_whole_document`
tool must take `section=` or `start/end`. A flag-only version works on small
files and silently fails on the ones that matter.

**Should the cap come off?** No -- and this was measured, not assumed. The
budget is now per tool (`config.result_chars_for`): 8,000 for a search page,
48,000 for a whole document, and the server derives its own page size from the
same variable so the tool cannot promise more than the bridge delivers. Running
all 38 QA questions through the real page builder gives a worst-case
`local_search` payload of **4,363 chars (Q12)** against an 8,000 ceiling -- **0
of 38 over**. The cap is not clipping anything the corpus produces. Removing it
would raise the cost of a long conversation against a ~1.5M-char endpoint
ceiling to buy headroom that nothing currently uses. What *was* wrong, and is
fixed, is a single ceiling applied to two differently-shaped results: the
workbook is 35,025 chars, so `read_document` bounded at 8,000 could never return
the file it was asked for.

### 4. The light graph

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

---

## 6. On "days" -- what the estimate actually meant

The earlier estimate was in **sessions**, and that was ambiguous. What it
should have said:

| what | machine time | why it is not zero |
| ------------------- | ------------- | ----------------------------------------------- |
| band-splitter + SQL | ~2 h of work | needs the band detector tested on 3 sheets |
| symbol table | ~1 h | plus a test that a real symbol is found |
| budget-derived k | ~30 min | plus re-running the 12-query sweep |
| **Phase 0** | **~1 h** | measured, reproduced, two fixes, tests |

The wall-clock cost is not typing. It is that every change here is checked
against a 1,838-chunk live index and a 38-question QA suite, and a wrong
ranking change is invisible until a question silently gets the wrong slide.
The 2-day figure was for **Phase 1 with tests on a real workbook**, which is
the one piece that genuinely needs iteration -- the band detector has to be
right on three different sheet layouts, not one.

Phase 0, by contrast, is mechanical and is being done now.

---

## 7. Order of work

| phase | work | state |
| ----- | ------------------------------------------------ | ------------ |
| 0 | stable document id; prune stale twins; budget-derived k | **landed** |
| 1 | band-splitter → sqlite; read-only `run_sql` | **landed** |
| 2 | AST symbol table; `find_symbol` | **landed** |
| 3 | `read_document(section=...)` fallback | **landed** |
| 4 | entities/edges tables + recursive CTE; `document_coverage` | **landed** |

Phase 0 is the gate: every number in Phases 1-4 is measured on an index that
was 74.5% duplicate. That gate is now passed -- re-ingesting the sample folder
adds no corpus file, and the second pass neither grows nor prunes.

---

## 8. Open question that Phase 0 cannot fix

**OnIt's local tree is not what CI tests.** CI clones the public pin
`11a70a2` and applies `ci/onit-locators.patch`. That patched pin is a
**superset** of the local working tree by 112 lines: it contains
`_promote_named_locator`, `LOCATOR_PROMOTE = 10.0`, `_explicit_locator` and
`_locator_matches`; the local `toolkit.py` contains **none of them**
(`grep` count 0 for each).

`test_retrieval.py` passes locally anyway because it does not exercise
named-locator promotion -- `me4_qa`'s Q10 and Q13 do. So a retrieval fix
verified here is not necessarily the code CI runs, and vice versa. This has to
be reconciled before Phase 1 changes ranking, or the two will drift further.
