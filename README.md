# Full-Duplex Voice Agent: WanDog

WanDog is a local, full-duplex voice command agent designed to run on resource-constrained hardware (e.g., Raspberry Pi 5). It provides a low-latency "listen-think-speak" loop with native support for barge-in (interruptions) and extensible tool use via MCP.

> **Status (2026-11-17):** working on the Pi. Streaming partials appear while you
> speak, the turn closes ~0.9 s after you stop, and the reply is about the
> question just asked. Commit `f4836c85`, verified from a fresh clone.

## 🏗️ System Architecture

WanDog is built on the **Pipecat** framework, utilizing a linear pipeline that transforms raw audio into spoken responses.

### The Voice Loop
`Mic` $\rightarrow$ `VAD (Silero ONNX)` $\rightarrow$ `ASR (streaming zipformer + whisper final pass)` $\rightarrow$ `LLM (OnIt/vLLM)` $\rightarrow$ `TTS (Piper)` $\rightarrow$ `Speaker`

- **VAD (Voice Activity Detection):** Uses `SileroVADAnalyzer` (ONNX runtime) to detect speech without requiring heavy PyTorch dependencies.
- **ASR (Speech-to-Text):** Streams by default, so text appears while you are
  still talking. See the Streaming ASR section below.
- **LLM:** Connects to an OpenAI-compatible endpoint (typically a DGX cluster running vLLM) using `OpenAILLMService`.
- **TTS (Text-to-Speech):** Uses **Piper** with the **`en_US-ryan-medium`**
  voice, a fast local neural TTS that generates high-quality speech in
  real-time on CPU. The 61 MB ONNX model and its `.onnx.json` config are
  fetched into `~/.piper` on first use.
- **Barge-in:** Implemented via `LLMUserAggregator` and `VADUserTurnStartStrategy`. When the VAD detects the user speaking while the bot is talking, an `InterruptionFrame` is broadcast to immediately silence the TTS.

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
- **State:** Managed by Pipecat's pipeline state.
- **Tool Integration:** Tool results are fed back into the LLM context, which then generates a concise spoken summary for the user.

## 🛠️ MCP Services (Model Context Protocol)

WanDog extends its capabilities through a bridge to **OnIt's MCP servers**, allowing the voice agent to interact with the local system and the web.

| Server | Profile | Capabilities |
|---|---|---|
| `ToolsLocalMCPServer` | `local` | Bash shell execution, file system R/W, local document search |
| `ToolsNetMCPServer` | `net` | Web search (Ollama/DuckDuckGo), weather updates |

**Security & Guardrails:**
- **Jailroot:** File tools are restricted to a specific `MCP_DATA_PATH` (e.g., `/tmp/onit/data`).
- **Human-in-the-Loop:** Critical commands trigger an approval request. The agent notifies the user it is "asking a person" and waits for a decision via the dashboard or API.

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
2. **Setup Keys:** Run `onit setup` to store API keys in the OS keychain.
3. **Environment:**
   ```bash
   python -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```
4. **ASR model** (321 MB, one time — see Streaming ASR above).
   **TTS voice** (`en_US-ryan-medium`, 61 MB) needs no step: Piper downloads
   it into `~/.piper` the first time `agent.py` starts.
5. **Run:**
   ```bash
   .venv/bin/python agent.py
   ```

### Sessions: what survives a restart

One run is one **session folder** under `wandog-sessions/`, beside the checkout.
It holds the uploads, the parsed `.md` of each document, `tables.sqlite3`,
`graph.sqlite3`, the extracted images and the search index — all in
`work/uploads/`.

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
| `test_tool_parity.py` | the bridge exposes OnIt's full toolset (14 tools), compared against a fixed list |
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
- **Framework:** [Pipecat](https://github.com/pipecat-ai/pipecat)
- **TTS:** [Piper](https://github.com/rhasspy/piper)
- **VAD:** [Silero VAD](https://github.com/snakers4/silero-vad)
- **Internal Docs:** `WanDog-Notes.md` (Detailed development log)
