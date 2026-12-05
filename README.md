# Full-Duplex Voice Agent: WanDog

WanDog is a local, full-duplex voice command agent designed to run on resource-constrained hardware (e.g., Raspberry Pi 5). It provides a low-latency "listen-think-speak" loop with native support for barge-in (interruptions) and extensible tool use via MCP.

> **Status (2026-12-05):** working on the Pi and on a laptop. Streaming partials
> appear while you speak, the turn closes ~0.9 s after you stop, and the reply is
> about the question just asked. Uploads survive a restart, are parsed into a
> searchable corpus plus two SQLite databases, and the model is told what they
> hold before it answers. Branch `ME4-zip-rebuild`.

## 🙋 OnIt — the agent harness underneath

WanDog is a voice front end. The agent — the thing that owns tools, a working
directory, and a memory of what it has already done — is **OnIt**, by **Rowel
Atienza** ([`sibyl-oracles/OnIt`](https://github.com/sibyl-oracles/OnIt),
Apache-2.0).

> *OnIt* — the AI is working on the given task and will deliver the results
> shortly. OnIt is an agent harness: it hands a language model a set of tools —
> shell, file editing, web search, weather, search over your own documents — a
> working directory, and a memory of what it has already done, then runs the loop
> until the task is finished. The same agent is reachable from a terminal, a
> browser, or a native macOS app.

WanDog does **not** reimplement any of that. It spawns OnIt's own stdio MCP
servers as subprocesses and speaks the MCP protocol to them, so OnIt's AST
command allowlist, approval gate, and `DATA_PATH` file jail all run inside the
spawned process and apply to every call the voice agent makes:

```
WanDog LLM  --function call-->  ToolBridgeProcessor  --MCP-->  OnIt server (stdio)
                                                                      |
                                                              bash / read_file /
                                                              local_search / run_sql
                                                              (policy + jail here)
```

That choice is what makes the rest of this README possible. The index and the
retrieval toolkit are OnIt's — `index_documents`, `local_search`, BM25 plus
optional dense retrieval, modelled on
[Mistral's Search Toolkit](https://mistral.ai/news/search-toolkit/). WanDog
contributes three things: the *ingest* that feeds that index, four readers that
ranked retrieval structurally cannot do (`run_sql` for an arithmetic answer,
`find_symbol` for a definition, `read_document` for a whole file,
`document_coverage` for "which documents mention this" — carried here as
patches under `ci/`), and the voice loop around it.

| what WanDog needs from OnIt | how it gets it |
| --- | --- |
| the MCP servers, spawnable | `ONIT_PYTHON`, then `python -m src.mcp.servers.run --stdio` with a `--profile` of `local` or `net` |
| a **locator** on every `local_search` hit | `ci/onit-locators.patch` — not in any public commit |
| the four readers above | `ci/onit-tables.patch` |
| an empty corpus is an empty page, not an error | `ci/onit-empty-corpus.patch` |
| API keys, in the keychain | `onit setup` writes service `onit`; `config.tool_secret_env()` reads it back and hands each key only to the subprocess that needs it |

`ONIT_REPO` resolves to `$ONIT_REPO`, then a sibling `onit/` beside this repo,
then `~/onit`. CI clones OnIt at a pinned commit and applies the three patches;
see [ci/README.md](ci/README.md) for why they cannot be upstreamed yet.

## 🏗️ System Architecture

WanDog is built on the **Pipecat** framework, utilizing a linear pipeline that transforms raw audio into spoken responses.

### The Voice Loop
`Mic` $\rightarrow$ `VAD (Silero ONNX)` $\rightarrow$ `ASR (streaming zipformer + whisper final pass)` $\rightarrow$ `LLM (+ OnIt tools)` $\rightarrow$ `TTS (Piper)` $\rightarrow$ `Speaker`

The LLM is any OpenAI-compatible endpoint (`ONIT_LLM_BASE_URL`, `ONIT_LLM_MODEL`;
defaults to Ollama cloud with `gemma4:31b-cloud`), so a DGX running vLLM, Ollama
and OpenRouter all work without a code change. OnIt is not the model: it is the
harness that gives the model its tools, and it sits beside the LLM rather than in
the audio path.

- **VAD (Voice Activity Detection):** `SileroVADAnalyzer` over ONNX runtime, so no
  PyTorch is needed to decide that someone is talking.
- **ASR (Speech-to-Text):** Streams by default, so text appears while you are
  still talking. See the Streaming ASR section below.
- **LLM:** `ClockedLLMService`, an `OpenAILLMService` that re-reads the clock on
  every inference.
- **TTS (Text-to-Speech):** Uses **Piper** with the **`en_US-ryan-medium`**
  voice, a fast local neural TTS that generates high-quality speech in
  real-time on CPU. The 61 MB ONNX model and its `.onnx.json` config are
  fetched into `~/.piper` on first use.
- **Barge-in:** `LLMUserAggregator` plus `VADUserTurnStartStrategy`. When the VAD
  hears the user while the bot is talking, an `InterruptionFrame` is broadcast and
  the TTS stops mid-word.

## 📥 The document pipeline

Four stages, in the order the code runs them. Every stage is a real function in
this repo; nothing here is aspirational.

```
(1) ingest          (2) storage         (3) retrieve        (4) answer
upload -> parse     .md + 2 x sqlite    OnIt local_search   brief, cite, verify
ingest.py           ingest.py           toolkit.py (OnIt)   agent.py + verify.py
```

### 1. Ingest — a file becomes citable blocks

An upload arrives through the dashboard, or through `--ingest-dir` before the
pipeline starts listening. Both reach the same function, `ingest.ingest_dir()`,
so there is one code path and one set of failure modes.

| step | code | what it decides |
| --- | --- | --- |
| land | `dashboard.save_upload()` | writes into `work/uploads/`, never outside it |
| queue | `IngestWorker` (`ingest_worker.py`) | one worker thread, bounded queue (`WANDOG_INGEST_QUEUE`, 4); a full queue refuses out loud |
| acknowledge | `ACK_UPLOAD` | fixed text ("Got it. Reading that now."), spoken immediately — a model round trip would make the first thing you hear a two-second silence |
| guard | `ingest_dir()` | free space before anything is written: 2 GB, or twice the file's size, whichever is larger |
| unpack | `unpack_archive()` | `.zip/.tar/.gz/.bz2/.xz/.tgz/.7z/.rar`, recursively, to a temp dir that is deleted after |
| sniff | `ingest.sniff()` | magic bytes, so `report.pdf` that is really a zip is caught |
| extract | `_extract_pdf` / `_docx` / `_pptx` / `_xlsx` / `_xls` / `_csv` / `_text` / `_image` / `_audio` | one `Document` per file |

A `Document` is the contract: `blocks` is a list of `(locator, text)` pairs.
The locator is `page 12` for a PDF page, `slide 7` for a slide, `sheet
Bisection` for a spreadsheet — it is what a spoken citation quotes, and it is
what the index carries onto every chunk.

Everything a parser *cannot* do is reported in `doc.refusals` as a sentence —
a picture dropped for being under 2 KB, a cap that bit, a sheet whose formulas
were never evaluated. Nothing is dropped silently, because "the file had no
images" and "I skipped the images" must not look the same from the outside.

Ingestion runs off the voice thread. The 12-document / 33-image sample zip takes
~11 s without captions and ~278 s with them, because every caption is a vision
call against the same endpoint the conversation is using. So captions are
**opt-in** (`WANDOG_INGEST_CAPTION=1`, or `--caption-uploads`): the pictures are
still extracted and saved, and a background pass fills the descriptions in
behind the conversation.

### 2. Storage — one folder, six artifacts

Everything lands in the session's corpus, `wandog-sessions/<sid>/work/uploads/`,
side by side with the upload it came from. There is no separate database
directory and no sidecar manifest: the files *are* the manifest.

| artifact | written by | what it is |
| --- | --- | --- |
| `<stem>--<id8>.md` | `write_text_corpus()` | one file per document, locators as `## page 12` headings, so a chunk inherits them |
| `tables.sqlite3` | `write_table_corpus()` (`sheetgrid.py`) | `_catalog` + `_setup` + one real table per (sheet, column band); `relations.build()` adds four SQL views over them |
| `graph.sqlite3` | `write_graph_corpus()` (`graphlite.py`) | `entities`, `mentions`, `edges` — what mentions what, and where |
| `images/` | `see()` | every extracted picture, named for its document and locator, whether or not anything captioned it |
| `.local_search/index.json` | OnIt's `LocalSearchIndex` | chunks and BM25 statistics; dotted so the ingest walk does not descend into the index it is writing |
| `captions.json` | `captions.CaptionCache` | caption per picture hash, so a re-ingest does not re-describe |

The markdown and both databases are written from **one parse**, in one call, so
they cannot disagree about what a file contains. Each is **rebuilt, not
merged**: an upload that replaces a workbook must not leave the old sheet's rows
queryable under the new name. A corpus with no spreadsheet gets no
`tables.sqlite3` at all, and an existing one is removed.

Three ways to read the same corpus, because they answer different questions.

```
local_search        which PASSAGE is about this     (ranked, cited)
run_sql             what the numbers ARE            (arithmetic)
document_coverage   which DOCUMENTS mention this    (a set, across files)
```

Measured on this repo's own session (`2026-12-04T1138-36d2`, one 788 KB zip):

| artifact | size | contents |
| --- | --- | --- |
| 6 `.md` files | 978 KB | 6 documents, 63 locators |
| `tables.sqlite3` | 1.2 MB | 32 catalog entries, 3,640 rows, plus `relations.build()`'s four views |
| `graph.sqlite3` | 37 MB | 1,422 entities, 2,863 mentions, 882,091 edges |
| `.local_search/index.json` | 1.5 MB | 729 chunks at 1600/200, `embedding_model: null` |
| `images/` | 22 files | one PNG per picture |

### 3. Retrieval — OnIt's index, WanDog's query

The bridge pins `ONIT_DOCUMENTS_PATH` to the session's `uploads/`, so OnIt's
search server builds its shared index **inside the corpus it describes**
(`uploads/.local_search/`), and `ONIT_DATA_PATH` pins the file jail to `work/`.
Two things follow, and both are load-bearing: the jail is per session, so one
session cannot read another's files, and the corpus the model searches is the
corpus that session was given.

`local_search` walks the corpus on every call — `index_directory()` re-parses
only files whose mtime or size moved, and rewrites `index.json` only when one
did. A corpus walked within `ONIT_SEARCH_REFRESH_INTERVAL` (30 s) is left alone;
an explicit `path` re-indexes immediately. So a file dropped in after the agent
started is visible on the next question, not on the next restart.

Ranking is `bm25` (Okapi, pure Python) with optional `dense` over any
OpenAI-compatible `/embeddings` endpoint, fused by reciprocal rank when both
exist (`hybrid`, the default). With no embedding endpoint configured — the
case here, `embedding_model` is `null` in the index — hybrid falls back to
BM25 and says so.

Three corrections stand between the question and the ranking. None of them
touches what a document says — only how it is asked about and how much comes
back:

- **Query expansion** (WanDog, `mcp_bridge._expand_local_query`). The workbook
  writes `tol`, `max_iter`, `x_0`; a person says "tolerance", "iteration cap",
  "starting value". The document-side vocabulary is appended to the *query
  only*, at most 6 terms. Measured: the correct chunk for one Bisection question
  ranked 30th before and 1st after.
- **Locator scoring** (OnIt, `LOCATION_WEIGHT = 0.5`). The locator is scored as
  its own BM25 field, below the filename, so "which sheet has the tolerance"
  can match a sheet name instead of only prose.
- **Result shaping.** A page is capped at 2 chunks per file, `top_k` at 20, and
  the whole page at `WANDOG_MCP_MODEL_RESULT_CHARS` (32,000) — except
  `read_document` (48,000) and `run_sql` (120,000), which are legitimately
  larger than a search page. The full result still goes to the dashboard and
  the session folder; only the model's copy is cut.

### 4. Answering — what the model is told, and what is checked

A turn reaches the LLM through this chain. `build_pipeline` builds it, and
`agent.pipeline_stage_names()` returns it so a test can assert the order
without starting a microphone:

```
LocalAudioInputTransport -> AudioResampleProcessor -> MicControlWatcher
  -> VADProcessor -> SherpaStreamingSTTService -> PartialTranscriptTap
  -> DashboardControlWatcher -> LLMUserAggregator
  -> CorpusBriefingTap -> IngestNoticeTap -> ClockedLLMService
  -> PiperTTSService -> RecoveringAudioOutputTransport
  -> LLMAssistantAggregator -> WanDogLogger
```

That order is asserted by `test_dashboard_controls.py`, because it is not
cosmetic: `LLMAssistantAggregator` consumes `LLMTextFrame`, so placing it
between the LLM and the TTS makes the agent silent; `DashboardControlWatcher`
pushes frames downstream, so placing it after the aggregator that handles them
makes Send a no-op.

Two frame processors exist purely to put facts in the context that the model
cannot otherwise know, and both are removed and re-added by identity each turn
so nothing accumulates:

- **`CorpusBriefingTap`** puts a briefing at **index 0** — first, ahead of any
  history. It says how many documents are loaded, how many tables and rows, how
  many entities, and that the databases are the source of truth for numbers. On
  a continued session it also says plainly that earlier "I have no documents"
  turns are out of date. `corpus.signature()` (name, size, mtime of every file in
  the corpus) is checked each turn; `corpus.manifest()` is re-read only when that
  moves, which is ~2 ms when it does.
- **`IngestNoticeTap`** says a file is *being read right now* — name, seconds
  elapsed, stage — and for a few minutes after it finishes, that it is indexed
  and searchable.

Whether the session counts as having documents is `corpus.manifest()`, not
`os.path.isdir(uploads/)`: the folder exists for every session and holds only
`.local_search/` until something is ingested, and telling the model it has
documents when it has none is an instruction to refuse every question.

The mode (`docs` | `hybrid` | `open`, default `hybrid`) is enforced in two
places, because a prompt is not enforcement:

1. **`modes.filter_tools()`** withholds `fetch_content` and `github_repo` from
   the local server's list in `docs` mode — and the net server is never spawned
   at all, so `search` and `get_weather` do not exist in the process. A switch
   back to hybrid re-applies the full list, which is why `ModeState` keeps it.
2. **`modes.prompt_block()`** tells the model what to do with the constraint:
   cite the locator, refuse when the corpus is silent, never recite a fact from
   its own weights into a documents session. With no corpus at all it returns
   an empty block rather than a rule that could only produce refusals, and the
   launch logs that as the mistake it is.

Last, `verify.py` checks the draft against the passages the turn actually
retrieved (`bridge.passages`, a per-turn `PassageSet`):

1. a deterministic **count check** first — if a typed tool returned `value`
   this turn, the number in the answer must equal it. Free, and the one check a
   passage cannot do, because a passage holds a table and the verifier does not
   count it;
2. skip when the draft asserts nothing checkable, or when every figure already
   appears verbatim in a passage — a correct quote costs nothing to confirm;
3. otherwise one verdict call under a wall-clock deadline;
4. correct **by note**, never by rewrite.

It fails open on every path: an unparseable verdict, a deadline trip, a failed
call all return the draft unchanged. A correction is appended to the record and
announced; it never blocks or re-generates the spoken answer.

## 🧠 Context & Prompt Engineering

### System Prompt
WanDog's persona is defined in `config.py`. It is designed for **spoken** interaction:
- **Persona:** Friendly, upbeat, and concise.
- **Owner:** `config.OWNER_PROMPT` tells the model it is speaking with **Ron Andrei
  Soriano** (GitHub `raesoriano`), so "who am I", "what did I push" and "my
  repos" resolve to him instead of "I don't know your name".
- **Constraints:** Replies are limited to 1-2 short sentences. No markdown, bullet points, or emojis.
- **Clock:** The prompt states the current date *and time* (`config.clock_line()`), and `ClockedLLMService` re-reads it on every inference so a long-running agent cannot drift. It is placed on the service's `system_instruction` only — putting it in the context as well sends it twice.
- **Tool Awareness:** When MCP tools are enabled, a secondary prompt is appended, instructing the model on how to call tools, handle approvals, and report refusals without "routing around" them.

### Context Management
- **Input:** The agent consumes audio/text turns.
- **State:** One `LLMContext` shared by both aggregators. Two contexts is the bug
  that made the agent answer the *previous* question: the user half pushes the
  frame, the assistant half writes replies into its own copy, so every prompt
  became a stack of unanswered user turns with no assistant turns and no tools.
- **Persistence:** A continued session replays its last 20 turns
  (`session.replay_messages()`), stopping at the most recent Clear. Tool calls
  and results are deliberately not replayed — a replayed tool result is evidence
  for a turn already answered, and the verifier would check the next question
  against it.
- **Per-turn facts:** `CorpusBriefingTap` and `IngestNoticeTap` insert and remove
  their messages by identity each turn, so what the corpus holds and what is
  being read right now are stated without accumulating.
- **Tool Integration:** Tool results are fed back into the LLM context, which then generates a concise spoken summary for the user.

## 🛠️ MCP Services (Model Context Protocol)

WanDog extends its capabilities through a bridge to **OnIt's MCP servers**, allowing the voice agent to interact with the local system and the web.

| Server | Profile | Capabilities |
|---|---|---|
| `ToolsLocalMCPServer` | `local` | Bash shell execution, file system R/W, local document search, `run_sql`, `find_symbol`, `read_document`, `document_coverage` |
| `ToolsNetMCPServer` | `net` | Web search (Ollama/DuckDuckGo/Tavily), weather updates |

Twenty-three tools reach the model in `hybrid` or `open` mode. Eighteen come
from OnIt's own `@mcp.tool` inventory and five are WanDog's, live on the bridge.
`test_tool_parity.py` compares the live bridge against a fixed list, so a tool
that disappears fails the test instead of quietly shrinking what the agent can
do.

`docs` mode withholds exactly four of the twenty-three, and each is withheld for
a reason that is about this mode rather than about safety in general:

| withheld | why in `docs` mode |
| --- | --- |
| `search`, `get_weather` | the `net` server is never spawned, so neither exists in the process |
| `fetch_content` | a URL would let the model answer from a page the user never gave it |
| `github_repo` | acts under a user token and can delete repositories |

The remaining nineteen are what a documents session is for.

| what it is for | tools | from |
| --- | --- | --- |
| the corpus | `index_documents`, `local_search`, `search_document`, `read_document`, `read_file` | OnIt |
| the databases | `run_sql` over `tables.sqlite3`, `document_coverage` over `graph.sqlite3` | OnIt (patched) |
| a definition in source | `find_symbol` | OnIt (patched) |
| a counted answer | `org_count`, `org_person`, `course_prereqs`, `branch_count` | WanDog (`relations.py`) |
| one picture, on demand | `caption_image` | WanDog (`captions.py`) |
| shell and files | `bash`, `serve`, `write_file`, `edit_file`, `grep`, `send_file` | OnIt |
| the web | `search`, `fetch_content`, `get_weather` | OnIt |
| repositories | `github_repo` | OnIt |

The four typed tools are the answer to "never count by reading". Asked how many
department chairs there are, a model reads a passage of 24 names and counts them
by eye; `org_count` runs a query instead, and `verify.check_count` compares the
number that was spoken against the one it returned. Measured on the org chart in
the sample corpus, three counts are all defensible — 13 chairs, 22 positions
drawn, 24 people named — so an unscoped question returns `needs_review`, the
count **and** the breakdown, and the tool says which three answers it has instead
of picking one. All four read the SQL views `relations.build()` creates over
`tables.sqlite3`, and each reports `status` plus its own evidence rows, so a
refusal ("no org chart in this corpus") is a sentence rather than a zero.

**Security & Guardrails:**
- **Jailroot:** File tools are restricted to the session's `work/`
  (`MCP_DATA_PATH`), and the search server refuses any `data_path` outside it, so
  one session cannot read a sibling's folder. The corpus it searches is
  `work/uploads/`, exported to it as `ONIT_DOCUMENTS_PATH` at spawn.
- **Command allowlist:** `ONIT_COMMAND_ALLOWLIST=1` is pinned on for every spawned
  server. WanDog never loosens it: an allowlisted command runs, anything else is
  refused.
- **Human-in-the-loop:** A command the allowlist will not decide alone returns a
  `needs_approval` ticket — single use, bound to that exact command.
  `mcp_bridge.Guard` hands it to a person and waits. The mic is muted for at most
  `WANDOG_APPROVAL_MUTE_MAX` (20 s), so a pending approval cannot make the agent
  deaf; the approval itself keeps its longer timeout.

### Tool secrets (API keys)

The MCP servers are separate processes, so a key reaches them only through the
environment the bridge hands to `stdio_client`. Each key resolves in this order,
first hit wins:

| # | Source | Notes |
|---|---|---|
| 1 | `secrets.yaml` in this repo | per-project override; git-ignored, template is `secrets.example.yaml` |
| 2 | OS keychain, service `onit` | exactly what `onit setup` writes, so a provisioned machine needs no file |
| 3 | unset | that one tool degrades; the agent still runs |

Because the keychain is consulted second, **deleting `secrets.yaml` must change
nothing** on a machine already set up — `test_tool_secrets.py` asserts this.

```bash
cp secrets.example.yaml secrets.yaml
chmod 600 secrets.yaml
$EDITOR secrets.yaml          # quote every value
```

| Key | Env var | Tool that needs it |
|---|---|---|
| `openweathermap_api_key` | `OPENWEATHERMAP_API_KEY` | `get_weather` |
| `tavily_api_key` | `TAVILY_API_KEY` | `search` (first tier; else DuckDuckGo) |
| `ollama_api_key` | — not forwarded | LLM endpoint only; never a tool |
| `github_token` | `GITHUB_TOKEN` | `github_repo`, `git push` |
| `huggingface_token` | `HF_TOKEN` | HuggingFace model downloads |

### News freshness

`search` with `type="news"` is the path for anything current. WanDog tunes it
on its own side, because OnIt's news branch takes no time filter and orders by
relevance rather than date:

| Env var | Default | What it does |
|---|---|---|
| `WANDOG_MCP_NEWS_OVERFETCH` | `10` | results to request before trimming |
| `WANDOG_MCP_NEWS_SORT` | `1` | sort newest-first and add an `age` field |
| `WANDOG_MCP_NEWS_REFRESH_RETRIES` | `2` | extra calls when the newest hit is stale |
| `WANDOG_MCP_NEWS_REFRESH_BUDGET` | `4.0` | seconds the refresh may spend |
| `WANDOG_MCP_NEWS_FRESH_DAYS` | `0` | newest age that counts as fresh |
| `WANDOG_MCP_NEWS_BACKEND` | `tavily` | `tavily` = Tavily first, ddgs fallback; `onit` = always ddgs |
| `WANDOG_MCP_NEWS_TAVILY_DAYS` | `1` | Tavily's recency window (1-7 days) |
| `WANDOG_MCP_NEWS_TAVILY_DEPTH` | `advanced` | Tavily search depth for news |

Results now reach the model newest-first and carry `age` ("today", "3 days
ago") beside `date`, so the agent says "as of today" only when that is true.
Set `WANDOG_MCP_NEWS_SORT=0` to restore the server's own ordering.

#### Why news does not go to OnIt's news branch by default

OnIt's `search(type="news")` calls ddgs and nothing else — it never reaches the
Tavily tier its own *web* branch uses. ddgs' news engine is Bing-backed
(`ddgs/engines/duckduckgo_news.py`, `provider = "bing"`). Measured on 17 Nov
2026, newest published date per provider, same four queries:

| Query | ddgs (Bing) | Tavily `topic=news, days=1` |
|---|---|---|
| Alaska US Senate election results | 15 Nov | 17 Nov |
| Alaska Senate race Peltola Sullivan | 17 Nov | 17 Nov |
| US Senate election results 2026 | 14 Nov | 17 Nov |
| latest news Jensen Huang Nvidia | 15 Nov | 17 Nov |

ddgs was 0-3 days behind; Tavily was same-day on all four, and it returns a real
`published_date` plus honours a `days` window. So with a Tavily key present,
news is served by Tavily and falls back to OnIt's ddgs branch on failure or an
empty page. Without a key the setting is inert and news stays on ddgs.

Both providers return the same payload shape, so the date sort, the `age`
labels and the model cap are unchanged whichever one answers.

#### Why apnews.com is not the same source here

Google surfaces AP's **live results project** pages, e.g.
`https://apnews.com/projects/elections-2026/alaska-us-senate-results`. Those are
JavaScript applications: the HTML is 142 KB but the visible text is ~3.8 KB and
contains no candidate names and no tallies, so `fetch_content` on one returns
boilerplate. AP has not published a new *dated* Alaska article recently, which
is why no dated news provider — ddgs or Tavily — returns one. ddgs does carry AP
when the query is site-scoped (`... site:apnews.com` returns 10 AP rows), but
they are all older than the race's last article.

`ollama_api_key` is deliberately kept out of the spawned servers' environment.
OnIt's search chain is Tavily → DuckDuckGo and has no Ollama tier, while
Ollama's web search is metered per call — a forwarded key would be a cost
liability with no benefit. See `FORBIDDEN_TOOL_SECRETS` in `config.py`.

Secrets are injected into the spawned subprocess only — never into WanDog's
own process, and an ambient `export` still wins over both sources. Startup
logs one line per key with its source and length, never its value. Note that
the `bash` tool runs as you, so it can read `secrets.yaml`; keep high-value
tokens in the keychain.

## 📈 Evaluation & Benchmarking

To ensure "full-duplex" performance, WanDog is evaluated using the `fd-benchmark` suite.

### Key Challenges & Metrics
- **Barge-in Latency:** Measuring the delta between user speech start and bot silence.
- **Turn-Taking:** Evaluating the smoothness of transitions between user and assistant.
- **VAD Accuracy:** Tuning `VAD_MIN_VOLUME` to prevent false triggers from background noise while remaining sensitive to human speech.
- **End-to-End Latency:** Tracking the time from the end of user speech to the first audio byte of the response.

## 🎙️ Streaming ASR

The ASR streams, so text appears **while you are still talking** instead of after you stop.

| measurement | segmented whisper `small` | streaming (default) |
|---|---|---|
| first words on screen | never | **0.4–0.7 s** after speech start |
| final transcript after you stop | 4.7–4.9 s | **0.86 s** |
| turn submitted to the LLM | 5.2 s | **0.93 s** |

Two models run together:

- **sherpa-onnx streaming zipformer** (int8, RTF ≈ 0.10) decodes 20 ms chunks as they arrive and drives the live partials. It is fast but weak on numbers (`"2 plus 2"` → `"TOO PLUS"`).
- **faster-whisper `tiny.en`** produces the authoritative final text from the same buffered audio, so accuracy does not regress. The final pass is skipped when the streaming model found no words, which stops Whisper hallucinating sentences out of noise.

Both are configurable: `WANDOG_ASR_BACKEND` (`streaming` | `whisper`), `WANDOG_ASR_FINAL` (`whisper` | `none`), `WANDOG_ASR_FINAL_MODEL`, `WANDOG_TURN_STOP`.

**The model weights (321 MB) are not in the repo** — `models/` is gitignored. Download once per machine:

```bash
mkdir -p models && cd models
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2
tar xf sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2
```

The service names this exact command in its error message if the directory is missing. Set `WANDOG_ASR_BACKEND=whisper` to skip the download and use the old segmented path.

## 🚀 Quick Start

1. **Clone** (the benchmark suite is a submodule):
   ```bash
   git clone --recurse-submodules \
     https://github.com/raesoriano/Full-Duplex-Voice-Agent-WanDog.git
   cd Full-Duplex-Voice-Agent-WanDog
   ```
2. **Install OnIt** — WanDog has no tools of its own. Clone it, install it in
   its own venv, and tell WanDog where it is:
   ```bash
   git clone https://github.com/sibyl-oracles/OnIt.git ~/onit
   cd ~/onit && uv venv --python 3.12 && uv pip install -e '.' && cd -
   export ONIT_REPO=~/onit          # default: $ONIT_REPO, then ../onit, then ~/onit
   ```
   Without it the agent still talks — `build_bridge()` logs one line and starts
   with no tools, so a missing `ONIT_PYTHON` is a quiet degradation, not a crash.
3. **Setup Keys:** Run `onit setup` to store API keys in the OS keychain.
4. **Environment:**
   ```bash
   python -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```
5. **ASR model** (321 MB, one time — see Streaming ASR above).
   **TTS voice** (`en_US-ryan-medium`, 61 MB) needs no step: Piper downloads
   it into `~/.piper` the first time `agent.py` starts.
6. **Run:**
   ```bash
   .venv/bin/python agent.py                       # hybrid mode, continues last session
   .venv/bin/python agent.py --mode docs          # documents only, no web tools
   .venv/bin/python agent.py --ingest-dir ~/docs  # ingest before the mic opens
   .venv/bin/python agent.py --restart-session    # fresh session folder
   ```

### Sessions: what survives a restart

One run is one **session folder** under `wandog-sessions/`, beside the checkout.
Everything the pipeline produced sits in `work/uploads/`, beside the upload it
came from — there is no separate database directory:

```
wandog-sessions/<sid>/
  meta.json                     id, mode, model, upload log
  events.jsonl                  the dashboard tails this
  notes/session.md              the handover record
  work/
    uploads/                    <- the corpus; ONIT_DOCUMENTS_PATH points here
      me4.zip                   the upload, untouched
      *.md                      one parsed file per document, 63 locators
      tables.sqlite3            32 catalog entries, 3,640 rows, 4 views
      graph.sqlite3             1,422 entities, 2,863 mentions, 882k edges
      images/                   22 PNGs, one per picture
      captions.json             caption per picture hash
      .local_search/index.json  729 chunks (OnIt's index)
    created/  tool-results/     created per session; the voice loop leaves them empty
    tmp/                        scratch for the bash tool (git credentials)
```

`work/` is the file jail: it is exported as `ONIT_DATA_PATH` to every spawned
server, and OnIt's search server refuses a `data_path` that escapes it.
`uploads/` inside it is the corpus, exported as `ONIT_DOCUMENTS_PATH`.

Launching the agent again **continues** the last session: the files are still
there, the model is told what the corpus holds, and the last 20 turns are
replayed into its context. Use the flag only when you want a clean slate:

```bash
.venv/bin/python agent.py --restart-session   # fresh folder, empty corpus
```

The previous session is not deleted — it stays on disk with its files. See
[docs/SESSION-PERSISTENCE.md](docs/SESSION-PERSISTENCE.md).

## 🧪 Tests

Run the suite with the venv interpreter; every file is standalone (`python test_x.py`).

| test | proves |
|---|---|
| `test_endtoend_answer.py` | a real pipeline turn produces `bot_text` — the regression test for the silent agent |
| `test_tap_forward.py` | the partial-transcript tap forwards frames instead of stalling the pipeline |
| `test_turn_context.py` | both aggregators share one `LLMContext`, so answers reach history |
| `test_stream_asr.py` | streaming partials arrive before speech ends |
| `test_pipeline_asr.py` | long questions (3.5 s, 5.6 s) still close their turn |
| `test_vad_shared_state.py` | the VAD gate matches its config — one analyzer per consumer, not one shared (sharing halves every gate) |
| `test_tool_result.py` | every tool handler settles its call via `result_callback`, including on error and timeout — the regression test for tools that run but are never spoken |
| `test_tool_parity.py` | the bridge exposes OnIt's full toolset (18 tools plus WanDog's 5), compared against a fixed list |
| `test_ingest.py` / `test_image_pdf_pptx.py` | every parser produces the blocks and pictures it claims, and a refusal is a sentence |
| `test_retrieval.py` | `local_search` returns a **locator** on every chunk — the property the OnIt patch exists to add |
| `test_phase123.py` / `test_phase4_graph.py` / `test_phase4_images.py` | `run_sql`, `find_symbol`, `read_document`, `document_coverage` answer from `tables.sqlite3` / `graph.sqlite3` |
| `test_me4_relations.py` | the four typed count tools agree with the tables they read |
| `test_verify.py` / `test_refusal_not_invention.py` | the count check and the refusal prompt: a wrong number is caught, an empty corpus refuses instead of reciting |
| `test_mode_filter.py` | docs mode really withholds the web tools, and a switch back restores them |
| `test_session_persistence.py` / `test_session_pipeline.py` / `test_session_ingest_e2e.py` | files, databases and the last 20 turns survive a restart; the briefing is message 0, ahead of any earlier denial |
| `test_tool_secrets.py` | tool-key resolution: file overrides keychain, deleting the file falls back to the keychain, blanks are omitted, YAML retyping is coerced (offline) |
| `test_tool_secrets_live.py` | the key actually reaches the MCP subprocess — calls `get_weather` end to end (network) |
| `test_bargein.py` / `test_guard.py` / `test_eventbus.py` | barge-in wiring, tool guardrails, dashboard events |
| `test_dashboard_ui.py` | the dashboard's controls write the right control files: Send writes the typed text and clears the box, Send becomes Stop while a turn is in flight, Stop writes the stop file, the mic toggle flips (8 checks, via Streamlit's AppTest) |
| `test_dashboard_controls.py` | the agent side of those controls: a typed message reaches the LLM context as a user turn, the control file is consumed so it is never answered twice, Stop broadcasts exactly one interruption, and the watcher really is upstream of the aggregator in `build_pipeline` |

## 🖥️ Dashboard

A dark chat interface, modelled on the Ollama chat window, that drives the agent
by voice **or** by typing. It is a separate process:

```
WANDOG_DASHBOARD=1 .venv/bin/python agent.py          # terminal 1
WANDOG_DASHBOARD_LOG=/tmp/wandog_events.jsonl \
  .venv/bin/python -m streamlit run dashboard.py       # terminal 2
```

The two talk only through files next to the event log, so either can restart
without taking the other down:

| control | file | what the agent does |
|---|---|---|
| Mic toggle | `<log>.mic_control.json` | pushes `STTMuteFrame` to the ASR (barge-in still works) |
| Send (typed text) | `<log>.typed.json` | appends the message to the LLM context and runs inference — the reply is spoken like any other |
| Stop | `<log>.stop.json` | broadcasts an `InterruptionFrame`: the same path a barge-in takes, so it stops the LLM mid-generation and cuts the TTS |

The composer is pinned to the bottom, with the mic on the left (where Ollama
puts web search), the text box in the middle, and Send — which becomes Stop
while a turn is in flight — on the right. File upload works: the file is
written into the session's `work/uploads/`, the agent is told its path, and the
ingest runs on a worker thread so the voice pipeline never stalls. Model
selection is still a disabled placeholder, kept so the layout is already final.

### Uploading a file

The uploader is asynchronous, and three things about that are worth knowing:

| | |
|---|---|
| Acknowledgement | Fixed text, spoken immediately ("Got it. Reading that now.") — not a model turn |
| Progress | `upload_received` → `ingest_start` → `ingest_done` (or `ingest_failed`) on the dashboard |
| Speed | ~7 s for the 12-document / 33-image sample zip, without captions |
| Captions | **Off during the upload, then filled in behind the conversation.** The pictures are extracted, saved, and described by a background pass; see below |
| On demand | `caption_image` — the model can describe one picture the moment a question needs it |

### Pictures are described after the upload, not during it

Captioning every image inline costs 278 s for the sample zip, because each one is
a vision call on the same model the conversation is using. Leaving it off
entirely is worse: the corpus then holds a placeholder per picture, the model
reads "No text was read from it", and answers that it cannot see the image — which
is exactly what was reported.

So an upload does three things in order:

1. **Extract and save** every picture to `uploads/images/<document>--<locator>.png`.
   This happens whether or not anything is captioned, because a picture that is
   not on disk cannot be captioned later.
2. **Index** the text immediately (~7 s). Placeholders stand in for the pictures.
3. **Describe** the pictures on a background thread, a few at a time, writing
   each caption into the corpus file as it arrives. The text is searchable within
   seconds; the images fill in over the next few minutes.

Captions are cached by content hash in `uploads/local_search/captions.json`, so
re-uploading the same file, or the same deck with one slide changed, costs
nothing for the pictures that did not change.

`caption_image` closes the loop for the gap between step 2 and step 3: when a
question arrives while a picture is still a placeholder, the model can call it
with the path the placeholder names and get a description for that turn.

A picture that is not a raster image — an EMF or WMF metafile, which PowerPoint
uses for charts and equations — is saved without a fake extension and its
placeholder says plainly that it cannot be described. It is never offered to
`caption_image`, because that call could only fail.

### The picture cap, and why 24 was wrong

`MAX_IMAGES_PER_DOC` defaults to 60. It was 24, and that number was the reason a
38-slide deck kept reading as "the images are still not ingested" after the
parser had been fixed to find them.

The cap is applied in **slide order**, so when it bites it does not thin a deck
— it cuts the tail off. Measured on the ME4 deck: 38 slides, 34 of them carrying
a picture, 52 pictures over the 2,048-byte floor. At 24, every picture on slides
**23 through 38** was dropped, so fifteen slides went from "has a figure" to "no
figure" with nothing in the text to show it. All 52 were found; 28 were then
thrown away.

| | cap 24 | cap 60 |
|---|---|---|
| pictures recorded | 24 | 52 |
| slides with a picture but no record | 15 | 0 |
| files written to `uploads/images/` | 24 | 52 |
| corpus chars | 14,377 | 23,371 |

The cost of raising it is paid only by the vision pass, which is off during an
upload anyway, so a fast ingest is unaffected and a captioning run now sees the
whole deck instead of its first 24 pictures. Raise it further for a deck of
screenshots with `WANDOG_INGEST_MAX_IMAGES`.

A cap that does bite now says so **in the corpus file**, not only in doctor
output. `doc.refusals` was always populated — "28 picture(s) skipped (cap 24
images per document)" — but `write_text_corpus` never wrote it, and the corpus
`.md` is the only thing `local_search` indexes and the only thing the model
reads. So the model was told a 38-slide deck had 24 pictures and nothing told it
the number had been cut. The corpus now carries an `Incomplete:` header above
the first block listing every refusal.

### Speaker notes are read from the part, not the text frame

`slide.notes_slide.notes_text_frame` is a python-pptx convenience that returns
the text of one placeholder, and that placeholder is exactly where PowerPoint
puts the two things python-pptx will not descend into:

- `mc:AlternateContent` — an equation written once for a modern reader and once
  as a fallback picture. python-pptx sees neither branch.
- `m:oMath` — OMML, the equation format. Its runs are `m:t`, not `a:t`, so a
  text-frame walk returns the words around the equation and drops the equation.

Measured on the ME4 deck: 15 slides carry notes, and `notes_text_frame` returned
text for **one** of them — 373 characters in total. Walking the notes part for
`a:t` and `m:t` gives **2,440 characters** and 14 of the 15 slides. A lecturer's
notes are usually the plain-language version of the slide, which is what a
question actually gets answered from, so losing them made every "explain slide
N" question answerable only from the bullet points.

The same OMML gap was in `_pptx_paragraphs`, which is what reads the **slide**
body — so equations on the slides were being dropped too, leaving sentences like
"Solve for  in" with a hole in them.

### A repeated picture does not take the slide's locator

A picture shown on several slides is stored once and given a short pointer block
on each repeat, so a question about slide 22 finds something. That pointer used
to be written under the slide's own name — `## slide 22` — which is also the
heading of the slide-22 text block. The corpus then held two `## slide 22`
sections, and on a slide with no text of its own the pointer was the only thing
under the name, so a question about that slide retrieved a sentence saying the
answer was somewhere else. The pointer is now `## slide 22 picture`, which
cannot collide with a text block.

`see()` is also idempotent now. `ingest_file` calls it, and a caller that wants
captions after the fact calls it again on the same Document; running it twice
appended every block a second time, so a two-slide deck came back with each
locator present twice.

The pointer is only written for a slide that has **no block of its own**. On the
ME4 deck all 38 slides carry text, so `## slide 22` already made slide 22
findable and the pointer bought no reach — while costing real ranking: six
near-identical short chunks took the top six places for "is there a picture on
slide 30" and pushed the actual answer, `slide 30/img 34`, to eighth. BM25
rewards a short chunk that matches the query terms, and a pointer block is
nothing but query terms. With the redundant ones gone that query returns
`slide 30/img 34` in the top three.

### A dense picture needs the retry, not a bigger budget

The vision role runs with thinking on, and a thinking model bills its reasoning
to the same token budget. A dense slide — a spreadsheet screenshot, an annotated
plot — can therefore spend the whole 4,800-token budget reasoning and return an
**empty string**, which `complete()` reports as a success because reasoning was
not empty. That is what left 5 of 23 pictures in the sample deck as
placeholders while the parser had extracted all 23 correctly.

`describe_image` now retries with thinking off when the first call returns no
text. Measured on the four slides that failed: 0 chars with thinking on, then
1,446–1,763 chars in ~2.3 s each with it off. A caption that works first time
still costs one call.

### Approvals do not mute the microphone

A command that needs a person is a tool call held open, and Pipecat's function-call
mute strategy suppresses user frames — VAD included — for as long as any call is
in flight. Left unbounded, an approval request made the agent deaf for the whole
`MCP_APPROVAL_TIMEOUT` (120 s), which reads as "the audio stopped working".

Two things bound it. The dashboard's `approval_requested` row renders **Allow
once / Allow for session / Deny**, writing `<log>.decision.json` — the file
`eventbus.request_approval` polls, and which nothing used to write. And
`agent.BoundedFunctionCallMute` stops reporting "muted" after
`APPROVAL_MUTE_MAX_SECS` (20 s), so the mic returns while the command keeps
waiting. The approval keeps its own longer timeout: stepping away costs nothing,
standing there costs nothing either.

### A clipped document keeps its outline

The model sees at most `MCP_MODEL_RESULT_CHARS` (8,000) of a tool result. A
35 KB corpus file was being clipped to its first 4,000 characters, which landed
inside the *second* of five spreadsheet sheets — and the model, with no sign the
file continued, answered "I can only find the Bisection sheet" three times.

When a clipped string carries `##` headings, the cap now keeps the opening plus
a list of every section, so the model can see the other sheets exist and ask for
one by name. Plain text is still head-sliced, and search results are untouched.

### What each parser can see

Reported on this branch: *"the parser cannot identify the images within the pdf
or pptx files. it can't handle xlsx files with multiple sheets as well."* All
three were real, and all three were silent -- the file parsed, produced fewer
blocks than it should, and reported success.

| Format | Before | After |
|--------|--------|-------|
| `.pptx` | 25 of 59 pictures, 1,937 of 7,404 chars of text | 59 pictures, all the text |
| `.pdf`  | 4 of 15 images | 15, including 11 vector figures |
| `.xlsx` | 5 sheets x 1 row, if `<dimension>` was stale | every sheet, every row |
| captions off | **no pictures extracted at all** | pictures extracted, no vision call |

Measured on the ME4 sample corpus. The causes, because they are the kind that
come back:

- **PPTX.** PowerPoint writes a content placeholder that holds a picture *and*
  its text fallback as `<mc:AlternateContent>` with a `<mc:Choice>` branch and
  a `<mc:Fallback>` branch. python-pptx does not descend into it, so
  `slide.shapes` returns neither branch: 34 of them across 29 slides, holding
  59 image references and 5,467 characters of body text. The parser now walks
  the slide XML for `<a:blip>` and `<a:p>`, which also covers a picture inside
  a placeholder, a picture previewing an OLE object, and an image used as a
  shape's fill.
- **PDF.** A chart drawn with vector paths returns nothing from
  `page.get_images()`, so a page carrying a figure read as "text only". Pages
  2-18 of the sample have 0 raster images and 1-59 drawn paths each. The
  parser now clusters drawn paths into regions, drops glyph fragments and
  text-covered boxes, and rasterises each figure into the normal image
  pipeline -- so OCR and the vision caption work on it unchanged.
- **XLSX.** In `read_only=True` mode openpyxl trusts the sheet's
  `<dimension ref=...>` element, and a stale one makes `iter_rows()` yield a
  single row. `reset_dimensions()` makes it scan instead. A sheet whose
  formulas were never evaluated is now reported by name rather than read as
  empty.
- **`caption=False`** was handed to the extractor as its `want_images`
  argument, so "skip the vision call" meant "do not look for pictures". The two
  are now separate: `images=True, caption=False` is a fast ingest that still
  records every picture.

Every limit is reported in the document's `refusals` list -- a picture dropped
for being under 2 KB, a cap that bit, a sheet with no cached formula values.
Nothing is dropped silently.

While an ingest runs, the agent is told so on each turn — the file name, how
many seconds it has been, and the current stage — so it says "still reading
that" instead of "I can't see a file". For a few minutes after it finishes it is
told the file is indexed and searchable, which stops it repeating the earlier
answer. Both notes are removed from the context as soon as they stop being true.

To skip the wait entirely, ingest before you start listening:

```bash
.venv/bin/python agent.py --ingest-dir /path/to/files --no-caption
```

The mic is blue while the agent is accepting audio and monochrome while muted.
`tools/shot.py` screenshots the running page after it hydrates (plain
`chromium --screenshot` captures Streamlit's blank shell instead).

## 📚 References

**OnIt**, the agent harness this voice front end drives — by Rowel Atienza,
Apache-2.0 — is the reference for the MCP servers, the document index and the
retrieval toolkit described above:

- **OnIt:** [github.com/sibyl-oracles/OnIt](https://github.com/sibyl-oracles/OnIt)
- **Mistral Search Toolkit:** [mistral.ai/news/search-toolkit](https://mistral.ai/news/search-toolkit/) —
  the parse → chunk → BM25/dense/hybrid pipeline OnIt's `toolkit.py` follows
- **Pipecat:** [github.com/pipecat-ai/pipecat](https://github.com/pipecat-ai/pipecat)
- **Piper TTS:** [github.com/rhasspy/piper](https://github.com/rhasspy/piper)
- **Silero VAD:** [github.com/snakers4/silero-vad](https://github.com/snakers4/silero-vad)
- **Internal docs:** `WanDog-Notes.md` (development log), `docs/SESSION-PERSISTENCE.md`,
  `docs/ME4-ZIP-REBUILD-PLAN.md`, `ci/README.md` (why the OnIt patches exist)
