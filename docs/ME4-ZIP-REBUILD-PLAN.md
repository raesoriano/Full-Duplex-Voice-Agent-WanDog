# ME4-zip rebuild: from a word-bag to a typed source of truth

**Branch:** `ME4-zip-rebuild` (from `ME4-zip-actual` = `2f75fee1`)
**Status:** PHASES A, C AND E ARE IMPLEMENTED AND PASSING. B, D and F are
outstanding. See §7 for what is done, what was measured after the fact, and
what is next.
**Date:** 2026-12-04 (plan) / 2026-12-05 (A+C+E implemented)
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

> **Updated 2026-12-05:** Phase A is implemented. `tables.sqlite3` now holds
> **32 tables from 5 of the 6 documents**, plus a 22-row `org_position` for the
> org chart, which has no ruled table at all. `graph.sqlite3` is **unchanged** —
> that is Phase B, still open. See §7.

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

### Phase B — replace the word-bag with typed relations  *(1–2 days)*  — *not started*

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

### Phase D — scope disambiguation, with the org chart as the test case  — *not started*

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

### Phase F — tests from real numbers  *(1 day)*  — *partly done*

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
| B | real relations; graph shrinks 34.8 MB → <2 MB | 1–2 days | not started |
| C | the model stops counting and starts asking | 1–2 days | **DONE** |
| D | the "three right answers" class of question | half a day | not started |
| E | a wrong count can no longer be spoken silently | 1 day | **DONE** |
| F | regressions are caught | 1 day | **partly** |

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

### 7.5 What is next

| phase | status | why it is still worth doing |
| ----- | ---------- | ------------------------------------------------------------ |
| **B** | not started | The graph is still 34.8 MB of word co-occurrence and answers none of these questions. B would replace it with typed relations **and** shrink it below 2 MB. **A+C made it less urgent, not unnecessary**: `document_coverage` still works, and nothing yet needs the co-occurrence edges. Do it when a question needs "which documents mention X" to be better than a word match — or when 34.8 MB per corpus becomes a real cost on the Pi. |
| **D** | not started | Scope disambiguation. The org chart has three defensible answers to "how many people" — **13** chairs, **22** positions drawn, **24** people named (the prose adds two who are explicitly "not expanded"). Today `org_count` returns the breakdown, which is most of D's value; D adds the `needs_review` status that says *which* scope the question meant. **This is the next one to do** — it is half a day and it is the sharpest test of scope discipline in this corpus. |
| **F** | **partly done** | `test_me4_relations.py` covers the counting facts. Not yet covered: the ingest of a *second* corpus into the same directory (does `org_position` drop a source correctly?), and a regression test that the typed tools refuse rather than invent when the corpus has no such document. |

**Recommended next: D → B → F.** D is cheap and closes the class of question
where three answers are all right. B is the expensive one and should follow the
evidence about which relations actually get asked for — which A+C+E now make it
possible to collect.

### 7.6 Known limits of this implementation

- **The org parser is tuned to one chart.** It requires filled boxes of at least
  100×30 points and resolves parents from connector lines. On the ruled PDFs in
  this corpus it correctly finds nothing (0 boxes on both), but a second,
  differently drawn org chart is untested. The 22/22 figure is for this file.
- **`org_position` has no `id` stability across rebuilds.** Ids are assigned in
  document order, so a chart with one fewer chair renumbers the rest. Nothing
  reads the id as a stable key — `reports_to` is resolved by title — but a
  future consumer must not assume it is stable.
- **The count check compares the whole answer's numbers.** A count question
  whose answer also states a second number that is not the count (e.g. "13
  chairs across 4 schools") passes only because the right number is present;
  if the right number were absent and another number present, it would flag.
  That is the intended trade — it prefers a false alarm to a silent wrong
  count — but it is a trade.
- **`graph.sqlite3` is unchanged.** Still 34.8 MB. Phase B.

---
