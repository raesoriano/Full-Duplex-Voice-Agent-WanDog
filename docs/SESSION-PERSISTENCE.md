# Session persistence — uploads and parsed files across a restart

Status: **implemented** on `ME4-zip-rebuild`. Tests: `test_session_persistence.py`
(46 assertions), `test_session_pipeline.py` (9), `test_session_ingest_e2e.py` (20).

## What was asked

> make it such that the uploaded file as well as the parse and other generated
> files survive and are readable or in the context when I start the voice agent
> unless I use the `--restart-session` flag to make a fresh session

## What was actually wrong

Three of the four pieces already worked. The one that did not is the one that
made the others invisible.

| piece | state before | why |
| --- | --- | --- |
| Files on disk | **already worked** | `session.activate()` follows `.current`; without the flag it continues the same folder |
| `--restart-session` flag | **broken** | `session.wants_restart()` scanned for it, but `agent.py`'s argparse never declared it, so the process died with `exit 2: unrecognized arguments` before a session was resolved |
| Conversation in context | **never happened** | `context_kwargs = {"messages": []}` — `session.replay_messages()` existed and was called from exactly one place, a test |
| Corpus described to the model | **never happened** | nothing told the model what the corpus held, so it had no reason to query the databases instead of the markdown |

The last row is the one that matters for the reported symptom. A restarted
agent sat in front of six documents, 32 tables and a 3,303-identifier graph and
was told about none of them.

## The four changes

### 1. `--restart-session` is a real flag (`agent.py`)

Declared in `_early_cli`'s argparse. This changes no behaviour — `session.py`
still does the scan at `import config` time, which is before the parse — it
just stops argparse from killing the process. It is also now in `--help`.

`doctor` is excluded: `agent.py doctor --restart-session` used to mint an empty
session and move `.current` to it, so the next real launch continued an empty
session and the user's corpus looked lost. `doctor` is pointed at a scratch
`WANDOG_DASHBOARD_LOG` so `activate()` treats the session as already resolved
and mints nothing.

### 2. A continued session replays its turns (`agent.py`)

```python
replay = session.replay_messages(config.SESSION_ID)   # unless --restart-session
context_kwargs = {"messages": replay}
```

`read_turns` stops at the most recent `cleared` event, so Clear still means what
it says. Tool calls and results are not replayed: they are not cleanly
rebuildable as messages, and a replayed tool result would be evidence for a turn
that has already been answered.

### 3. The model is told what the corpus holds (`corpus.py`, `CorpusBriefingTap`)

`corpus.manifest(dir)` reads the corpus and returns what is there — each
document with its type and citable-locator count, every table with row totals,
the graph's entity counts by kind. `corpus.briefing()` renders it as the few
sentences a model can act on. Measured cost on the ME4 corpus: **~2 ms**
(0.45 ms markdown heads + 0.70 ms `_catalog` + 0.82 ms entity counts).

`CorpusBriefingTap` inserts it as a system message before the LLM and removes it
by identity afterwards — the same pattern `IngestNoticeTap` already used. It
re-reads the manifest every turn and re-renders only when the corpus signature
moves, so the message is stable between ingests and the provider's prefix cache
is not thrashed.

Pipeline position, measured through the real pipeline:

```
LLMUserAggregator -> CorpusBriefingTap -> IngestNoticeTap -> ClockedLLMService
```

The stable facts sit further from the turn; the transient "still reading that
file" sits adjacent to the LLM, which `test_upload_fix.py` asserts and which is
the right shape.

What the model actually receives after ingesting `me4.zip`:

```
## This session's corpus

6 document(s) are loaded and indexed. This session continued an earlier run, so
a file uploaded then is still here -- do not tell the person it is missing
without searching first.
- 7-11_Branch_Directory.docx (docx, 3 citable locator(s))
- 7-11_Store_Inventory_v2_no_circular_refs.xlsx (xlsx, 10 citable locator(s))
- BS_Applied_Intelligence_Course_Flowchart.pdf (pdf, 8 citable locator(s))
- BS_Applied_Intelligence_Curriculum.pdf (pdf, 31 citable locator(s))
- Mighty_Mart_Inventory.xlsx (xlsx, 5 citable locator(s))
- UAI_Org_Chart.pdf (pdf, 6 citable locator(s))

**Tables:** 32 queryable table(s), 3,640 rows, in `tables.sqlite3`.
- 7-11_Store_Inventory_v2_no_circular_refs.xlsx: 12 table(s), 1,987 rows
- Mighty_Mart_Inventory.xlsx: 5 table(s), 1,444 rows
- BS_Applied_Intelligence_Curriculum.pdf: 12 table(s), 109 rows
- 7-11_Branch_Directory.docx: 2 table(s), 92 rows
- BS_Applied_Intelligence_Course_Flowchart.pdf: 1 table(s), 8 rows
Use `run_sql` for counts and sums over these. The markdown of a spreadsheet is
a flattened dump and its numbers are not reliable -- the table is the source of
truth for any figure.

**Graph:** `graph.sqlite3` -- 3,303 identifier(s), 1,408 term(s), 6 document(s),
1 sheet(s).
Use `document_coverage` to ask WHICH documents mention something -- the answer
keyword search loses -- and pass `depth=1` for what travels with it.

For a number, prefer the structured source over prose: `run_sql` over
`tables.sqlite3`, `local_search` for passages, `search_document` for one file.
A count from a table or a typed tool is citable; a count recalled from a passage
is not. Cite the locator you used.
```

### 4. An empty corpus stops claiming to have documents (`agent.py`)

`has_corpus` was `os.path.isdir(MCP_DOCUMENTS_PATH)`. That folder exists for
every session — it holds `.local_search/` and nothing else until something is
ingested — so a session with zero documents was handed the docs-mode block
("answer only from the documents, cite the locator, refuse when the corpus is
silent"), which is an instruction to refuse every question. It is the manifest
now, and the withholding is logged rather than silent.

## Usage

```bash
.venv/bin/python agent.py                  # continue: files, databases, history
.venv/bin/python agent.py --restart-session  # fresh folder, empty corpus
```

A fresh session gets a new folder; the old one is untouched on disk and
`list_sessions()` still sees it.

## Where things live

```
<repo>/../wandog-sessions/
  .current                       the live session id
  2026-12-04T1138-36d2/
    meta.json  events.jsonl
    notes/session.md             outside work/, so no tool can rewrite it
    work/uploads/                the corpus: the upload, its .md, tables.sqlite3,
                                 graph.sqlite3, images/, .local_search/
```

## Two things the briefing deliberately does not do

- **It does not say "widest reach" entities.** Measured: the non-term entities
  are the six documents themselves at `doc_count` 1, and the widest terms are
  "units", "address", "data". True and useless, and a briefing line the model
  can only repeat reads as a finding.
- **It does not name a tool that does not exist.** An early draft cited
  `graph_coverage` and `list_tables`; the real tool list has
  `document_coverage` and `run_sql`. `test_session_persistence.py` asserts the
  invented names stay absent.

## Test coverage

| file | proves |
| --- | --- |
| `test_session_persistence.py` | manifest and briefing on a real corpus and an empty one; both briefing variants; the tap inserts one message and does not stack; replay, Clear truncation, corrupt-line tolerance; the flag parses; `--restart-session` mints and the old session keeps its files |
| `test_session_pipeline.py` | the tap is in the real pipeline, after the aggregator and before the LLM, with the notice adjacent to the LLM; a turn carries the briefing and leaves the user turn intact |
| `test_session_ingest_e2e.py` | ingest the real `me4.zip`, then read the briefing it produces: 6 documents, 32 tables, 3,640 rows; a fresh session's corpus is empty while the old one keeps its six documents |

## Known gap (pre-existing, not this change)

`test_phase123.py`, `test_phase4_graph.py` and `test_phase4_images.py` need
`me4_sample_data/` **unpacked**; only the zip is committed. With it unpacked the
suite is **28 of 28**. The runner should set that fixture up itself rather than
showing red tests that say nothing about the code.
