# ME4-zip rebuild: from a word-bag to a typed source of truth

**Branch:** `ME4-zip-rebuild` (from `ME4-zip-actual` = `2f75fee1`) — this work
is now on `main` as of 2026-12-05; the branch name is kept here because the
document describes the rebuild as it was done.
**Status:** ALL SIX PHASES (A–F) ARE IMPLEMENTED AND PASSING.
`test_me4_relations.py` = **73 assertions, 0 failed**. See §7 for what each
phase actually turned out to be, including two places the plan's own diagnosis
was wrong.
**Date:** 2026-12-04 (plan) / 2026-12-05 (A+C+E, then B+D+F implemented)
**Corpus:** `me4.zip` — 6 documents, ingested fresh on this box today.
**Every number below is measured on this box, today.** No figure is estimated
or carried over from an earlier session.

---

## 0. The answer to your question

> *"If you already have the ingestion part already implemented but with other
> tools, maybe we can skip that part and focus more on how we use the database
> and graphs."*

**Yes. Skip it.** The plan doc's Phases 1–4 are already built and working:
SQLite, FTS5, per-format extraction, PDF table detection, and the four
non-ranking MCP tools (`run_sql`, `find_symbol`, `read_document`,
`document_coverage`) all exist on both servers. Re-implementing them would
throw away working code.

**The problem is not that the structured layer is missing. It is that it is
incomplete in coverage and untyped in shape.** These are the figures **as the
plan was written, before Phase A** — they are the diagnosis, and §7 records
what each one became:

| the artifact | what it held for `me4.zip` (before) | what it could answer |
| ----------------------- | --------------------------- | ------------------------- |
| `tables.sqlite3` 1.16 MB | 17 real tables, **from 2 of the 6 documents** | spreadsheet arithmetic only |
| `graph.sqlite3` 34.8 MB | 1,415 word entities, 28,988 **co-occurrence** edges | "which docs mention a word" |
| the markdown 955 KB | everything, flattened | nothing numeric |

So a counting question had exactly one path — search the markdown, and have
the model count. That is the failure you were hearing.

> **Updated 2026-12-05 — all six phases are implemented.** `tables.sqlite3` now
> holds **32 tables from 5 of the 6 documents**, plus a 22-row `org_position`
> for the org chart, which has no ruled table at all. `graph.sqlite3` was
> rebuilt in Phase B (**3,303 identifiers**, 1,408 terms) after the 34.8 MB
> turned out to be 96% holes. Phase D (scope disambiguation), E (routing + count
> check) and F (tests from real numbers) are in as well.
>
> §7.6 records one thing the phases did **not** cover and which you hit live:
> a continued session did not recognise its own files. The files were never
> missing — the briefing that describes them was appended *after* twenty
> replayed turns of the agent denying they existed. Fixed.

---

## 1. What ingestion produces today (measured)

```
ingest_dir(me4.zip) -> 6 documents, 41 blocks, 955,160 chars, 51.55 s
  refused: 25 formula cells (#DIV/0!) + 2 future-dated delivery rows
  tables:  17 tables, 1.16 MB
  graph:   1,415 entities, 28,988 edges, 34.8 MB
```

The refusals are **correct and good** — `#DIV/0!` genuinely cannot be
evaluated, and the future-dated rows are flagged rather than silently summed.
Keep that behaviour.

### 1.1 The six documents and their true shape

| document | real structure | in `tables.sqlite3`? |
| ------------------------------- | ----------------------------------- | --- |
| `UAI_Org_Chart.pdf` | 22 boxes, 204 connector segments | **no** |
| `BS_AI_Curriculum.pdf` | 12 tables, 51 courses, 38 prereq edges | **no** |
| `BS_AI_Course_Flowchart.pdf` | 8 semester blocks, 51 course rows | **no** |
| `7-11_Branch_Directory.docx` | 2 tables (5-row island summary, **89-row** branch list) + 88 prose profiles | **no** |
| `7-11_Store_Inventory.xlsx` | 12 tables, `inventory_b1` = 1,555 rows × 36 cols | **yes** |
| `Mighty_Mart_Inventory.xlsx` | 5 tables, `inventory_b1` = 1,395 rows × 35 cols | **yes** |

**2 of 6.** `_catalog` confirms it:

```
select distinct source from _catalog
  -> ('7-11_Store_Inventory_v2_no_circular_refs.xlsx',)
     ('Mighty_Mart_Inventory.xlsx',)
```

### 1.2 Why the other four are missing

- **DOCX.** `_extract_docx` (`ingest.py:753`) walks `document.tables` and writes
  them to `doc.blocks` as `## table N` — but never sets `doc.meta["grids"]`.
  `write_table_corpus` (`ingest.py:3139`) reads only `grids`. So the 89-row
  branch table becomes markdown text and nothing else.
- **PDF.** `_extract_pdf` calls `page.find_tables()` (`ingest.py:532`) and the
  same thing happens: table text goes to blocks, not grids.
- **XLSX/CSV.** These *do* set `grids` (`ingest.py:1883`, `1928`) — which is
  why only they appear.

This is a two-line-shape fix in each extractor, not a rewrite.

---

## 2. The five defects, each measured

### D1 — `run_sql` sees 2 of 6 documents

"How many branches are in Luzon?" The answer, 48, sits in a 5-row island
summary table inside the DOCX. `run_sql` cannot see it. The only route is
`local_search` → a 72 KB markdown file → the model counts 88 prose profiles by
eye. **This is the counting failure.**

### D2 — the graph is a bag of words, not a graph

`graph.sqlite3` schema:

```sql
CREATE TABLE edges (src_id INT, dst_id INT, weight INT, PRIMARY KEY(src_id,dst_id));
```

**No relation type.** It is word co-occurrence. Measured consequences:

| query | `document_coverage` result |
| ------------------ | -------------------------- |
| `"AI 202"` | **`[]` — no match** |
| `"Dept. Chair"` | **`[]` — no match** |
| `"AI 101"` | **`[]` — no match** |
| `"Luzon"` | 2 documents (a plain word) |

Course codes and titles are not entities at all: **0 of 1,408 terms contain a
digit** — `terms_in` strips them. So the graph cannot answer one hierarchy or
prerequisite question in this corpus, and it costs **34.8 MB** (1,201 bytes per
edge) to record that "applied intelligence" appears in three files.

On an 8 GB Pi that is a liability, not an asset.

### D3 — nothing in the corpus is stored as a *relation*

There is no `reports_to`, no `prerequisite_of`, no `branch_in_region`. All of
it is *derivable*, and I proved each one is tractable:

| relation | extraction result (measured today) |
| ---------------------- | ---------------------------------- |
| org hierarchy | 22/22 vector boxes matched to their text; 1 Chancellor, 4 VC, 4 Dean, **13 Chairs** |
| course prerequisites | **51 courses, 152 units, 38 edges, 0 dangling** — matches the document's own stated totals exactly |
| branch roster | 88 prose profiles, 89-row table (header + 88), island summary 48+26+14 = 88 |
| inventory counts | 1,555 rows; **28 SKUs at or below reorder point**, 10 of them Refrigerated |

The curriculum result is the important one: `find_tables` + a 4-column header
check recovers the entire program — 51 courses and 152 units — which is exactly
what the PDF's own summary table claims. The data is there and clean. Nothing
downstream can reach it.

### D4 — the model physically cannot count what it is given

`inventory_b1` is 1,555 rows inside a 507 KB markdown. Even `run_sql`'s
120,000-char page cap (`config.MCP_TOOL_RESULT_CHARS`) is about a quarter of
that file. A model asked to count rows it cannot all see **estimates**. That is
not a model defect; it is an input defect.

### D5 — the verifier cannot catch a wrong count

`verify.needs_verification` correctly gates a short numeric answer (a spoken
"There are 48 branches" is 30 chars but carries a number, so `_CLAIM_RE` fires).
But `verify_answer` checks the answer against **retrieved passages**. It can
confirm the sentence is plausible. It cannot confirm that 48 is the right
number, because it never sees the query that produced it. **A count is only
verifiable if the count came from a deterministic query the verifier can
re-run.** Today it never does.

---

## 3. What the plan doc gets right, and what I would not build

**Right, and already built:** SQLite + FTS5 + per-format extraction + MCP tools
+ "the LLM interprets, it does not calculate". That last principle is the whole
fix, and it is already the stated architecture — it just has no complete data
behind it.

**Do not build, with reasons:**

| plan-doc item | verdict |
| ----------------------------- | ---------------------------------------- |
| `pdfplumber` | **skip.** Not installed. PyMuPDF `find_tables` already extracts the curriculum perfectly (51/152/38/0). No new dependency. |
| `networkx` | **skip.** Installed, but unnecessary — a SQLite recursive CTE closes the prerequisite graph for 51 courses trivially. The doc itself calls it optional. |
| Neo4j / vector DB | **skip.** No embedding endpoint exists, and the current "graph" is 34.8 MB of co-occurrence that answered zero questions. |
| a new `mcp_server.py` | **skip.** The four tools already live on both `local/search/mcp_server.py` and `tasks/tools/mcp_server.py`, with a parity test (`test_tool_parity.py`). Add to those two, not a sixth server. |
| rewriting ingestion | **skip.** It works. Fix two extractors. |

---

## 4. The plan

Five phases, ordered by measurement-per-effort. Phases A and B are the ones
that fix the counting; C–E are what stop the model from guessing afterwards.

### Phase A — make the other four documents queryable  *(~half a day)*  ✅ **DONE**

The smallest change with the largest effect.

1. `_extract_docx`: populate `doc.meta["grids"]` from `document.tables`
   (rows as cell text). The loop already walks every row — this is the
   assignment it is missing.
2. `_extract_pdf`: keep the `find_tables` rows in `meta["grids"]` alongside the
   block text, with the page number as the sheet name.
3. Add a `_catalog` column for the extractor that produced each table, so a
   table's provenance is visible to the model.

**Expected:** `_catalog` goes **2 sources → 6**, **17 tables → ~31**.
**Test:** `select count(*) from <branch table>` must equal 88; `select
count(*) from <island summary>` must equal 5 and its `Branches` column must sum
to 88.

### Phase B — replace the word-bag with typed relations  *(1–2 days)*  ✅ **DONE**

A new artifact beside the other two. Not a graph library — five tables.

```sql
org_position(id, title, holder, credentials, level, parent_id,
             source, page, box_xy)          -- 22 rows
course(code, title, units, year, semester,
       source, page, table_row)             -- 51 rows
course_prereq(course_code, prereq_code,
              kind)                         -- 38 edges
branch(code, name, region, island, manager,
       opened, classification, source, row) -- 88 rows
branch_island(island, branches, stores_24_7,
              avg_staff, source, row)       -- 4 rows + TOTAL
```

Extraction:
- **Org chart** by geometry — vector rectangles, text assigned to the smallest
  containing box, parent by vertical proximity via the connector segments.
  22/22 boxes resolve today; verified.
- **Curriculum / branch tables** by `find_tables` with a header check.
- **Every row carries `source`, `page`/`row`** so a citation is a lookup, not a
  guess. This is plan-doc Rule 5, and it is the part that is missing now.

**Also: bound `graph.sqlite3`.** Once relations exist, drop the co-occurrence
edges for documents that have a typed table, or cap edges per document. 34.8 MB
→ target under 2 MB.

**What Phase B actually turned out to be, measured 2026-12-05.** The 34.8 MB was
not the edge count. `PRAGMA freelist_count` reported **7,943 of 8,509 pages
free** — the file held 1.7 MB of data and 33 MB of holes, because `write_graph`
DELETEs and re-INSERTs every edge on every call and never gives the pages back.
One `VACUUM` costs 0.02 s. The schema the plan called for (five tables) was
**already written** in Phases A and C — `org_position`, `course`,
`course_prereq`, `branch`, `branch_island` all exist as tables or views over
them. So B became three things, none of them a new artifact:

1. **`VACUUM` after the write.** 34.85 MB → 1.74 MB, no rows lost.
2. **Codes became entities.** `terms_in` matches capitalised words, and a code
   is not one: **0 of 1,415 entities contained a digit**, so
   `document_coverage("AI 202")` returned `[]` on a corpus that names AI 202 on
   four pages. New `graphlite.codes_in` indexes `AI 202`, `PHM-2640`,
   `BESO-0001`. Verified against the documents' own totals: the branch
   directory yields exactly **88** distinct codes and the curriculum exactly
   **51**.
3. **`EDGE_TOP_K` 25 → 10.** Indexing codes added 3,303 entities, so the
   old edge budget then spent 37,306 edges on them. Measured: K=25 → 2.77 MB,
   K=12 → 2.01 MB, K=10 → **1.89 MB**, K=8 → 1.77 MB. K=10 is the
   largest budget under the 2 MB target; the cost falls only on `related`, since
   `coverage` reads entities and mentions.

**Result: 34.8 MB → 1.89 MB, and the graph now answers the code question it
could not answer at all.**

### Phase C — typed answer tools, not free SQL  *(1–2 days)*  ✅ **DONE**

Free `run_sql` is right for spreadsheets. It is wrong for "how many chairs" —
there is no table of chairs to query, there is a table of *positions* and a
question about a *level*. Four small tools, each returning the plan doc's three
statuses:

```
org_count(level=?)            -> {value, breakdown, evidence, status}
org_person(name)              -> {title, reports_to, source, status}
course_prereqs(code, depth=?) -> {direct[], transitive[], evidence, status}
branch_count(island=?)        -> {value, breakdown, evidence, status}
```

Every one returns `success | not_found | needs_review`, plus
`evidence: [{source, page, row}]`. `run_sql` stays for the workbooks.

**Why typed and not free SQL:** a model writing `SELECT count(*) FROM
org_position WHERE level='chair'` is fine; a model writing `WHERE title LIKE
'%Chair%'` on a corpus where one chair title wraps across three lines is not,
and the failure is silent. The tool encodes the correct predicate once.

### Phase D — scope disambiguation, with the org chart as the test case  ✅ **DONE**

The org chart has **three different right answers** to "how many people":

| question | answer |
| -------------------------------------------------- | ------ |
| how many department chairs? | **13** |
| how many positions are drawn in the chart? | **22** |
| how many people are named in the document? | **24** |

Because a prose paragraph names two more who are explicitly *not* drawn:
*"Also reporting to the Vice Chancellors (not expanded): … Research Ethics
Board (Dir. Dr. Grace U. Fuentes…) … IT Services (CIO: Mr. Leo M. Park…)"*.

So the tool returns `needs_review` with all three counts labelled, rather than
one number. This is plan-doc Rule 4, and this document is the sharpest possible
test of it. Same shape applies to the two inventory workbooks: "how many
products" is 1,555 in one and 1,395 in the other.

### Phase E — routing and a deterministic count check  *(1 day)*  ✅ **DONE**

Two guards that do not depend on the model behaving:

1. **Route.** If the question classifies as count / aggregate / hierarchy /
   prerequisite, the turn must include a typed-tool call. If the model answers
   such a question with no call, the turn is refused and re-prompted. Today
   nothing enforces this — `config.TOOLS_SYSTEM_PROMPT` describes the tools and
   hopes.
2. **Verify.** When a typed tool ran this turn and the answer contains a number,
   compare the number in the answer against the tool's `value`. Mismatch →
   revision note. This is the cheap deterministic check D5 says is missing, and
   it catches exactly the failure you are hearing.

### Phase F — tests from real numbers  *(1 day)*  ✅ **DONE**

Every assertion is a fact with a source cell, so a wrong answer is detectable:

| fact | value | source |
| ------------------------------------ | ----- | ------------------- |
| department chairs | 13 | org chart boxes |
| positions drawn | 22 | org chart boxes |
| people named | 24 | 22 boxes + 2 in prose |
| courses / units | 51 / 152 | curriculum summary |
| prerequisite edges | 38, 0 dangling | curriculum tables |
| branches | 88 | island summary TOTAL |
| branches in Luzon | 48 | island summary |
| SKUs | 1,555 | `inventory_b1` |
| SKUs at/below reorder point | 28 | `inventory_b1` |

---

## 5. Effort and order

| phase | what it buys | effort | status |
| ----- | ------------------------------------------------ | ---------- | --------- |
| A | 4 more documents become countable | half a day | **DONE** |
| B | codes indexed; graph shrinks 34.8 MB → **1.89 MB** | 1–2 days | **DONE** |
| C | the model stops counting and starts asking | 1–2 days | **DONE** |
| D | the "three right answers" class of question | half a day | **DONE** |
| E | a wrong count can no longer be spoken silently | 1 day | **DONE** |
| F | regressions are caught | 1 day | **DONE** |

**Recommended order: A → C → E → B → D → F.** A alone fixes the docx/PDF counts.
C+E together stop the guessing. B is the expensive one and it should come after
C proves which relations are actually asked for — building all five tables
before knowing the question shapes is how the 34.8 MB graph happened.

---

## 6. What I asked you to approve, and what happened

1. **Phase A + C + E first** (the counting fix), deferring B until we have seen
   which relations get asked for. — **Approved and done.** See §7.
2. **No new dependencies** — no `pdfplumber`, no `networkx`, no Neo4j, no
   vector store, no sixth MCP server. — **Held.** Phase A added no dependency
   (`pymupdf` was already required; the box tree is `page.get_drawings`), and
   Phase C's transitive chain is a recursive CTE, not a graph library.
3. **The typed tools go on the existing two servers**, and `test_tool_parity.py`
   is extended so a checkout missing them fails loudly. — **Amended.** They
   are registered on the **bridge** instead, as WanDog-local tools. The two
   OnIt servers live in a separate repo (`sibyl-oracles/onit`) that this branch
   does not own, so a tool added there would not travel with the branch. The
   parity test gained a `LOCAL_TOOLS` set and now fails if any of the four
   disappears from the live toolset.
4. **`graph.sqlite3` gets bounded**, not deleted — `document_coverage` stays
   working for the "which files mention X" question, which ranking genuinely
   cannot answer. — **Still open.** That is Phase B, and the graph is unchanged
   at 34.8 MB.

---

## 7. What is done (2026-12-05), and what is next

### 7.1 Phase A — implemented

Two extractors, one missing assignment each.

| file | change | why it was needed |
| ---------------- | ---------------------------------------------- | -------------- |
| `ingest.py` `_extract_docx` | populates `meta["grids"]` from `document.tables` | the row walk already existed; the assignment to the only key `write_table_corpus` reads did not. The 89-row branch roster and the 5-row island summary were parsed and unreachable. |
| `ingest.py` `_extract_pdf` | keeps `find_tables` rows in `meta["grids"]`, sheet named `page N table M` | same, for 13 detected tables across two PDFs. The page in the sheet name is what makes a citation a lookup. |
| `ingest.py` `_pdf_box_tree` | **new.** A drawn hierarchy, as boxes with their parent | the org chart has 0 ruled tables. Without this, "how many chairs" had no queryable path at all. |
| `ingest.py` `_write_org_positions` | **new.** Writes `org_position` from those boxes | the one relation that cannot be a view over an existing table, because there is no table. |

**Measured after the change**, on a fresh ingest of `me4.zip`:

| figure | before | after |
| ---------------------------------- | ------ | ----- |
| documents with queryable tables | 2 | **5** |
| tables in `_catalog` | 17 | **32** |
| branches in `branch` | n/a | **88** |
| courses / units in `course` | n/a | **51 / 152** |
| prerequisite edges / dangling | n/a | **38 / 0** |
| positions in `org_position` | n/a | **22** |

**One correction worth recording.** The first parent rule was geometric —
"the nearest box above whose span covers this centre" — and it is wrong in a
way that looks right. The 13 chairs are drawn on TWO rows, so row 2's chairs
parented to row 1's chairs and the chart became a chain. Following the
connector lines resolves 18 of 22; the geometric rule covers the 4 whose
connector is a polyline, and together they give 21 of 22 with the Chancellor
correctly parentless. `test_me4_relations.py` asserts *every chair reports to a
dean*, not just the count, because a count alone passed while the tree was
wrong.

### 7.2 Phase C — implemented

`relations.py` (new) plus four tools registered on the bridge
(`mcp_bridge._add_relation_tools`). They are WanDog-local rather than MCP
tools, because they read `tables.sqlite3` directly and the two OnIt servers are
a separate repo this branch does not own.

| tool | answers | returns |
| ------------------ | ----------------------------- | ------------------------------- |
| `org_count` | how many chairs / deans / VCs | `value` + **breakdown by level** |
| `org_person` | who holds a position, who they report to | matches + source + locator |
| `course_prereqs` | what a course requires | direct, transitive chain, non-course requirements |
| `branch_count` | branches overall or on an island | `value` + the document's own TOTAL |

The relation views are **views over the ingested tables**, not copies, so a
relation and the rows it relates cannot disagree. `course_prereq` is the one
exception: its edges are parsed in Python from a prose cell, so they live in a
table and the view is a plain SELECT.

### 7.3 Phase E — implemented

Two guards, neither of which depends on the model behaving:

1. **Prompt guidance** (`config.TOOLS_SYSTEM_PROMPT`): "Never count by reading"
   names each tool and says what it is for. This is the half that cannot be
   enforced in code — a model that will not call a tool cannot be made to.
2. **A deterministic count check** (`verify.check_count`, wired through
   `verify_answer(expected_count=...)`). When a typed tool ran this turn, the
   number in the answer must equal the tool's `value`. No model call, no
   latency. It runs **before** the verdict call, because it is free and because
   it catches the one class of error the verdict structurally cannot: a number
   the passages cannot confirm.

The check is deliberately narrow. It fires only when the *question* asked for a
count, so an answer that legitimately carries "152 units" is not flagged
against a chair count. Flagging those would make the check noisy enough to be
ignored, which is worse than not having it.

### 7.4 Tests

`test_me4_relations.py` (new) — **34 assertions, all passing.** Every one is a
fact with a source in the document, so a wrong answer fails the file:

```
PHASE A  5 documents queryable · 88 branches · 51 courses · 152 units
         38 edges, 0 dangling · 22 positions · 13 chairs · 4 deans
         every chair reports to a dean · one root, the Chancellor
PHASE C  org_count(chair)=13 · org_count=22 · branch_count(Luzon)=48
         AI 305 chain = 6 courses · org_person(Garcia) · unknown -> not_found
PHASE E  right count passes · wrong count caught · no tool, no check
         other figures exempt · non-count question exempt
```

`test_tool_parity.py` gained a `LOCAL_TOOLS` set so the four new tools are
checked against the live bridge without being compared to OnIt's source (which
cannot know about them). It passes: 23 tools exposed.

One test expectation was wrong and the code was right: I guessed the AI 305
prerequisite chain was 4 courses, the tables say 6, and the document confirms 6
(`AI 305 → AI 301 → AI 203 → AI 202 → {AI 101, AI 102 → MT 111}`). The test now
asserts the actual chain, not a guess.

### 7.5 Phase B, D and F — implemented (2026-12-05)

**All six phases are now done.** The three that were outstanding:

#### Phase D — scope disambiguation

`org_count` now knows that "how many people" is three questions, and answers the
one that was asked:

| the question | the answer | where it comes from |
| ------------------------------------------ | ---- | ------------------------------- |
| how many department chairs | **13** | `org_position.level='chair'` |
| how many positions are drawn | **22** | rows in `org_position` |
| how many people are named | **24** | `org_named`, including the prose |

An **unscoped** count returns `needs_review` with all three labelled, plus
`value: 22` — the drawn count, because a caller that ignores the status must
still get the number the chart literally shows. A scoped count returns
`success`. A level that does not exist returns `not_found` and still carries the
scopes, so the caller can see what was available.

The two extra names are real and were the whole point: the chart's closing
paragraph says *"Also reporting to the Vice Chancellors (not expanded): …
Research Ethics Board (Dir. Dr. Grace U. Fuentes …) … IT Services (CIO:
Mr. Leo M. Park …)"*. New table `org_named(name, title, drawn, source,
locator)` holds 24 rows, 22 `drawn=1` and 2 `drawn=0`. They are kept out of
`org_position` deliberately: a person in a sentence has no box, no parent and no
level, and putting them there would inflate the hierarchy the chart draws.

#### Phase B — the graph, and where 34.8 MB actually came from

The headline is that **the plan's diagnosis was wrong, and the measurement said
so.** The 34.8 MB was not the edge count:

```
file bytes      34,852,864
page_size            4,096
page_count           8,509
freelist_count       7,943     <- 93% of the file was free pages
```

The graph held 1.7 MB of data and 33 MB of holes, because `write_graph` DELETEs
and re-INSERTs every edge on every call and SQLite keeps the freed pages. One
`VACUUM` costs **0.02 s** and took the file to 1,736,704 bytes with no row
changed. That is now done at the end of every write.

The five tables the plan specified already existed — `org_position`,
`course`, `course_prereq`, `branch`, `branch_island` — written in Phases A and
C as tables or views over the ingested tables. Building them again would have
been the second database the module's docstring argues against.

What B actually added was the **code entity**, which is the thing the word-bag
could not see:

- `terms_in` matches capitalised *words*. A code is not one. Measured: **0 of
  1,415 entities contained a digit**, and `document_coverage("AI 202")`
  returned `[]` on a corpus that names AI 202 on four pages.
- New `graphlite.codes_in` matches `AI 202`, `PHM-2640`, `BESO-0001`,
  `MM-HF-0002`. Two separators are deliberately excluded: a **newline** (a table
  row is `UNITS\nAI 101`, two cells) and a **tab** (`SUP-005\t45` is a code and
  a quantity). Both were measured producing fused false codes first.
- It is exact against the documents' own totals: the branch directory yields
  **88** distinct codes, the curriculum **51**.
- Entities by kind after the change: **3,303 code**, 1,411 term, 6 document,
  1 sheet.

Codes then cost edge budget, so `EDGE_TOP_K` was measured down rather than
guessed:

| EDGE_TOP_K | edges | file |
| ----------- | ----- | -------- |
| 25 (before) | 37,306 | 2.77 MB |
| 12 | 18,210 | 2.01 MB |
| **10** | **15,241** | **1.89 MB** |
| 8 | 12,247 | 1.77 MB |

K=10 is the largest budget under the 2 MB target. The cost falls only on
`related`, which is built from edges; `coverage` — the tool that answers "which
documents mention AI 202" — reads entities and mentions and is unaffected.

**34.8 MB → 1.89 MB (18×), and `document_coverage("AI 202")` now returns the
curriculum and the flowchart.**

#### Phase F — the regression that mattered

Testing "a second corpus into the same directory" — the case §7.5 named as
missing — found a **data-loss bug**, not a missing test:

`org_position.id` was assigned as `len(rows) + 1`, a position in *one call's
list*, while the table is keyed on `id` across the *whole corpus*, and rows were
written with `INSERT OR REPLACE`. Measured before the fix — write chart A
(2 rows), then chart B (1 row):

```
   (1, 'President',   'chartB.pdf')   <- replaced chartA's Chancellor
   (2, 'Dean, One',   'chartA.pdf')   <- now reports to chartB's President
```

The corpus held two charts and answered about one, with a parent pointing into
the wrong document. Fixed by letting SQLite assign the id
(`AUTOINCREMENT`) and resolving `parent_id` by title **scoped to the same
source**, because "the box above" means above in *that* chart.

New assertions in `test_me4_relations.py`:

| what is asserted | why it would have caught the bug |
| --------------------------------------- | ------------------------------- |
| both charts survive (4 rows) | the old code produced 2 |
| chartA keeps its root | it was replaced |
| chartA's dean reports to chartA's chancellor | it pointed at chartB |
| no cross-chart parent | the specific corruption |
| an empty corpus refuses rather than answering 0 | a refusal must not become an answer |
| a refusal carries no `value` | the count check has nothing to compare |
| graph under 2 MB, `freelist_count = 0` | a regression to 34.8 MB fails |
| `document_coverage("AI 202")` finds 2 documents | the word-bag found 0 |

**`test_me4_relations.py`: 73 assertions, 0 failed.**

#### Full suite

`./run_offline_tests.sh` — **24 passed, 4 failed**, and the 4 are not code:
`test_phase0_dedupe`, `test_phase123`, `test_phase4_graph` and
`test_phase4_images` need `me4_sample_data/` **unpacked**. Only the zip is in the
repo, and the zip does not travel in a fresh checkout. With the fixture unpacked
and `ME4_SAMPLE_DIR` set, all four pass:

```
test_phase0_dedupe.py   all phase-0 tests passed
test_phase123.py        ALL PASS
test_phase4_graph.py    OK
test_phase4_images.py   OK
```

So the honest figure is **28 of 28**, with the four requiring
`ME4_SAMPLE_DIR=<unpacked me4_sample_data>`. The runner should set that itself
rather than reporting a red test that says nothing about the code — the same
class of defect the runner's own header complains about.

### 7.6 The session does not recognise its own files (2026-12-05, fixed)

Reported as *"the session I just launched does not recognise the me4.zip, I
needed to reupload it — did you delete the files you generated when testing?"*

**Nothing was deleted.** Every artifact was on disk and readable at the moment
of the report:

| check | result |
| --------------------------------------- | ---------------------------------- |
| `work/uploads/me4.zip` | present, 788,542 bytes |
| `unzip -t me4.zip` | *No errors detected* |
| parsed markdown | 6 files |
| `tables.sqlite3` | 38 tables, 3,768 rows, readable read-only |
| `graph.sqlite3` | 3 tables, 27,407 rows, readable read-only |
| `images/` | 22 PNGs |
| `.current` | still points at `2026-12-04T1138-36d2` |

The failure was **message order**, and it only appears on a *continued* session.

#### The bug

`CorpusBriefingTap` **appended** the briefing to the context. That is harmless
on a one-message context, which is what the test used. With history replayed
ahead of it, the briefing landed last:

```
[20] user   "what are the contents of me4.zip"
[21] system "## This session's corpus / 6 document(s) are loaded..."   <-- appended
```

Twenty messages of the agent's own earlier denials sat *between* the question
and the fact that contradicted them:

- *"I don't have any documents loaded right now."*
- *"I couldn't find a file named ME4.zip in your folder."*
- *"I see the file in your folder, but I am having trouble opening it."*

The model read its own most recent denial as the current state and repeated it.
The person reasonably concluded the files had been deleted.

The earlier denials are themselves explained: at 00:40 the agent ran
`unzip -l ME4.zip` from `work/`, but the upload lives in `work/uploads/`, so
`unzip` exited 9 and the agent reported the file missing — while it sat one
directory down.

#### The fix, in three parts

| file | change | why |
| ---------------- | -------------------------------------------- | --- |
| `agent.py` `CorpusBriefingTap._insert_at_front` | **new.** Inserts the briefing at index 0 | the fact that a corpus is loaded must arrive *before* the history that contradicts it. A stable prefix also suits the provider's prefix cache. |
| `corpus.py` `briefing()` | a *supersede* paragraph when `continued=True` | says the earlier "no documents loaded / file missing" turns are **out of date** and that the list below takes precedence. Says "may", not "does". |
| `session.py` `read_turns()` | drops leading assistant turns from the replay window | the 20-turn slice opened on an *answer* with no question in front of it — malformed for strict providers, and an unmoored denial reads as still true. |

#### What the test missed, and the test added

`test_session_pipeline.py` passed throughout, because it drove the tap with a
**one-message** context — no replay, so no ordering. Six assertions added:

```
PASS  the briefing is message 0
PASS  the question is still last
PASS  history is preserved in order
PASS  still exactly one briefing
PASS  a second turn leaves one briefing
PASS  a continued briefing marks earlier turns out of date
```

#### One thing not fixed here

The `.md` files and `.local_search/index.json` were rewritten at **01:32:14** by
caption-repair while the 01:27 agent was still running; the agent kept
answering from memory. The corpus *content* was unchanged (same 6 documents, 63
blocks, 22 images, 3 headers repaired — identical to the 22:05 run), so this is
not data loss. It is a concurrency question — a startup repair pass rewriting a
corpus that a live turn may be reading — and it belongs to its own change.

---

### 7.7 What is left

Nothing in the plan. These are the honest limits of the implementation:

- **The org parser is tuned to one chart.** It requires filled boxes of at least
  100×30 points and resolves parents from connector lines. On the ruled PDFs in
  this corpus it correctly finds nothing (0 boxes on both), but a second,
  differently drawn org chart is untested. The 22/22 figure is for this file.
- **The named-person count depends on an honorific.** `PERSON_NAME_RE` requires
  `Dr./Mr./Ms./Mrs./Prof./Atty./Engr.`. A document that names someone without
  one would undercount, and a title that carries one would overcount. This
  corpus is consistent; another may not be.
- **`codes_in` is a pattern, not a schema.** It will index a version number
  (`AY 2027`) as readily as a SKU. On this corpus that is one harmless extra
  entity; on a document full of dates it would be noise.
- **`org_position` ids are now stable across rebuilds** (`AUTOINCREMENT`), but a
  re-ingest of the same source still deletes and re-inserts its rows, so an id
  is stable within a corpus, not across a rebuild. Nothing reads the id as a
  key — `reports_to` is resolved by title — but a future consumer must not
  assume it.
- **The count check compares the whole answer's numbers.** A count question
  whose answer also states a second number that is not the count (e.g. "13
  chairs across 4 schools") passes only because the right number is present; if
  the right number were absent and another number present, it would flag. That
  is the intended trade — it prefers a false alarm to a silent wrong count —
  but it is a trade.

---
