# ME4 — Voice Agent with Validated Answers

**Plan for branch `file-val` (created from `main` @ `0dee38e`, 2026-11-25).**
Nothing in this document has been implemented yet. It is the step list, in order,
with the acceptance test for each step.

**Revision 2 (2026-11-25):** added §3 — the model layer. ME4 runs on
`deepseek-v4.1-flash:cloud` as the primary model, with `gemma4:31b-cloud` as a
same-endpoint fallback, and uses DeepSeek's vision to read images and the images
embedded in documents. §3.5 is the part to read before trusting any of it: the
`vision` capability flag on that model has been wrong within the last three
months.

---

## 0. The problem, stated precisely

ME4 is ME3 plus one constraint: **the answer must rest on facts that live in the
reference documents, and the agent must be able to say which document.**

A zip folder of mixed-format files is handed over on the day. The agent answers
from it, may add the web, and must not invent. Four things have to be true:

1. **Ingest** — every file in that folder becomes text the agent can search,
   whatever its format, including images, scanned pages, audio, and archives.
2. **Constrain** — when the user says "only from the documents", the agent
   physically cannot reach the web.
3. **Verify** — the answer is checked against the retrieved passages before it
   is spoken, and the source is named.
4. **See** — charts, scans, and images embedded in the Office and PDF files
   carry facts that no text extractor reaches. This is a *model* question, not a
   parsing question, so it is settled in §3 before any ingestion code is
   written — and it is why the primary model changes for ME4.

Today WanDog has none of the four. `main` has no upload at all — the attach
button in `dashboard.py:1416` is a disabled "coming soon" placeholder.

## 1. What already exists, and what is reused

### From `origin/file-upload` @ `8ca5e8e` — reuse the design, re-derive the code

The branch is 4 ahead / 16 behind `main` and conflicts in `agent.py`,
`config.py`, `dashboard.py`, `mcp_bridge.py`. It is **not** merged. Its four
ideas are lifted and re-implemented against current `main`:

| Reuse from `file-upload`                         | Becomes in `file-val`                   |
| ------------------------------------------------ | --------------------------------------- |
| `session.py` root/pointer/per-session folder     | `session.py`, kept nearly verbatim      |
| per-session file jail via injected `data_path`   | unchanged mechanism                     |
| `strict`/`session`/`expanded` tiers, enforced by | replaced by `docs` mode (§5)            |
| removing tools from the LLM context              |                                         |
| fixed-phrase mode switching (`mode_from_text`)   | kept — deterministic, not model-decided |
| refusal as a spoken sentence                     | kept, extended with new reasons         |
| 6 test files (`test_session*`, `test_upload*`)   | ported, then extended                   |

Nothing in the branch touches the model, so §3 is new work either way. Its
`UPLOAD_EXTENSIONS` list is the thing to *replace*, not extend — it has no
Office, no archive, no audio, no image.

The 727-line `session.py` is the single largest reusable asset and the least
conflicted, since it is a new file.

### From OnIt (`/mnt/d/AI/sandbox/onit_dev`) — reference, not import

- **`src/model/serving/verify.py`** (811 lines) — the validated-answers
  machinery: two-stage check, trusted-source pass, claim-token comparison,
  verdict JSON, correction-by-note. This is the model for §7.
- **`src/mcp/servers/tasks/local/search/toolkit.py`** — `parse_document`,
  `chunk_text`, BM25 + embeddings + RRF, `index.json`. Handles pdf/md/txt/csv/
  docx/xlsx only. This is the model for §4, and the gap list for §4.2.
- **`mcp_server._apply_profile`** — precedent for enforcing a mode by removing
  tools at the server. §5 follows it.
- **`chat.py:2131-2135` and `chat.py:2369`** — how an image is actually put in
  front of a model: a `content` list with a `text` part and an `image_url` part
  carrying a base64 data URL. `chat.py:1364` `_extract_base64_file` is the
  tool-returns-an-image path. §3.4 copies this shape rather than inventing one.
- **`balancer.py`** — endpoint tiers by `priority`, `FAILURE_COOLDOWN = 60.0`,
  and `_autodetect_fallback_model` re-querying a host after a 404. §3.2 ports
  the idea at model granularity.

**Important finding:** OnIt does *not* do OCR, audio, or archives. `easyocr`
appears only inside a test fixture string; `pyproject.toml` ships `pypdf`,
`PyMuPDF`, `python-docx`, `openpyxl` and nothing for vision, speech, or zip.
So §4.2 and §4.3 are new work, not ports. Do not plan around "OnIt already
does this."

## 2. Step 1 — Branch scaffold and the port of `session.py`

1. `session.py` from `file-upload`, with the upload allowlist and cap removed
   from it (they move to `ingest.py`, §4) so one module owns "what is a
   document" rather than two.
2. `config.py`: adopt `SESSION_DIR` / `SESSION_ID` / `SESSION_WORK_DIR`,
   `MCP_DATA_PATH = session.root()`, `DASHBOARD_LOG` → session `events.jsonl`.
   These hunks are small and conflict only cosmetically — take them by hand.
3. Do **not** port the branch's `agent.py` upload handler; it is rewritten in
   §6. Port only `apply_search_mode`'s *idea*.
4. Port `test_session*.py` unchanged (they are new files) and confirm they pass
   before writing new code. This is the regression floor.

**Acceptance:** `python test_session.py && python test_session_jail.py &&
python test_session_launch.py && python test_session_replay.py` all pass on the
Pi, and `main`'s existing 30 tests still pass.

## 3. Step 1b — Models: what changes for ME4, and how vision actually works

Today `config.py:234-235` is a single pair: one endpoint, one model.

```
LLM_BASE_URL = "https://ollama.com/v1"
LLM_MODEL    = "gemma4:31b-cloud"
```

ME4 raises two new demands on that: **harder reasoning over retrieved text** (the
verification pass) and **looking at images**. Both are met by changing models, not
by changing the pipeline — but the two jobs want *different* settings, so one
`LLM_MODEL` is no longer enough.

### 3.1 Three roles, two models, one endpoint

Both models are on the same Ollama cloud endpoint, so this is configuration and a
thin router — no new service, no new key.

| role       | model                       | why                                  | thinking |
| ---------- | --------------------------- | ------------------------------------ | -------- |
| `voice`    | `deepseek-v4.1-flash:cloud` | the stronger reasoner; primary for   | off      |
|            |                             | spoken turns                         |          |
| `fallback` | `gemma4:31b-cloud`          | same endpoint, already proven in the | off      |
|            |                             | bench, cheaper                       |          |
| `vision`   | `deepseek-v4.1-flash:cloud` | reads images (§3.4)                  | on       |
| `verify`   | `deepseek-v4.1-flash:cloud` | one short verdict call (§7)          | on,      |
|            |                             |                                      | bounded  |

What the two models actually are, from their Ollama pages:

| property     | deepseek-v4.1-flash:cloud   | gemma4:31b-cloud         |
| ------------ | --------------------------- | ------------------------ |
| parameters   | 763 B                       | 31 B                     |
| context      | 1 M tokens                  | 256 K tokens             |
| capabilities | vision, tools, thinking     | vision, tools, thinking, |
|              |                             | audio                    |
| price /1M    | $0.30 in / $1.20 out (peak) | $0.14 in / $0.40 out     |
|              | $0.15 / $0.60 (off-peak)    |                          |

Three things follow, and each one is a decision:

1. **DeepSeek is ~2× the price and ~25× the parameters.** For a spoken turn that
   emits 40 tokens, the absolute cost is still a fraction of a cent, so price is
   not the constraint — latency is. DeepSeek is the better *reader*, and ME4 is a
   reading task. Keep it as primary.
2. **Gemma4 has an audio encoder; DeepSeek does not.** Relevant to §4.5: if audio
   files ever need *understanding* rather than transcription, `gemma4` is the only
   one of the two that can do it. Transcription still goes through the repo's own
   faster-whisper (§4.5) — cheaper and already measured.
3. **Both are thinking models.** That is a latency problem for voice and a
   quality benefit for verification. Handled explicitly in §3.3.

### 3.2 The fallback, concretely

`gemma4:31b-cloud` is the fallback *for the same endpoint*, so the failure modes
that matter are per-model, not per-host: a model retired from the cloud catalogue
(Ollama publishes a lifecycle page and does retire tags — `deepseek-v4-flash:0731`
is already listed as superseded by `deepseek-v4.1-flash`), a 404 for a model name,
a 5xx, a rate limit, or a stream that dies mid-answer.

WanDog has no fallback mechanism at all today; OnIt does (`balancer.py`, tiers by
`priority`, `FAILURE_COOLDOWN = 60.0`, and an `_autodetect_fallback_model` that
re-queries the host after a 404). Port the **idea**, not the file:

- `config.py` gains `LLM_MODEL_FALLBACK = os.environ.get(..., "gemma4:31b-cloud")`
  and keeps `LLM_MODEL` as the primary. Same `LLM_BASE_URL`, same key.
- A `ModelRouter` in a new small `llm.py`: try primary; on a *model-level* failure
  (404/410 model gone, 5xx, timeout, or an empty stream) retry the same turn once
  on the fallback and log which model answered.
- **Circuit breaker, not a retry storm.** After N consecutive primary failures,
  route to the fallback directly for a cooldown (OnIt uses 60 s), then probe the
  primary again. A voice agent that re-discovers a dead model on every turn adds
  a full timeout to every turn.
- **Do not fail over on a bad answer, only on a failed request.** Falling back
  because the model said something unhelpful would double the latency of the
  turns that most need to be fast.
- The active model must be **visible in the log and on the dashboard** — a
  silent fallback makes a latency regression unexplainable, which is the exact
  class of bug this repo's comments were written to prevent.

**Acceptance:** with the primary name set to a model that does not exist, one
spoken turn still completes (answered by `gemma4`), the log names the fallback,
and the next three turns do not re-pay the primary timeout.

### 3.3 Thinking: off for speech, on for the two side-jobs

A thinking model emits its reasoning into a separate `message.thinking` field and
the answer into `message.content`. For a spoken turn that reasoning is pure
latency: the user hears nothing while it happens.

- **`voice` → thinking off.** The existing intent in `agent.py:826-833` is
  already right — it sets `extra_body.chat_template_kwargs.enable_thinking=False`
  so the agent "actually gets text to speak". But that is a **vLLM** knob, and
  `LLM_BASE_URL` is `ollama.com/v1`. On Ollama's OpenAI-compatible surface the
  documented control is `reasoning_effort` (and `reasoning.effort`), where
  `"none"` maps to `false` on a boolean model; `think` is the native
  `/api/chat` spelling. **Verify which one this endpoint honours before relying
  on it** — send `reasoning_effort: "none"` and check that `message.content` is
  non-empty and `message.thinking` is absent. If the endpoint 400s on the field,
  fall back to stripping a ` thinking…</think>` block from the stream, which
  OnIt already does in three places.
- **`verify` → thinking on, hard deadline.** The verdict call in §7 benefits from
  reasoning and nobody is listening to it. Bound it by wall-clock, not tokens.
- **`vision` → thinking on.** Describing a chart is exactly where a reasoning
  pass pays.

### 3.4 Vision — how it actually works

Vision is **not a mode the model switches into**. It is a message shape: a user
message whose `content` is a *list* of parts, one `text` and one `image_url`
carrying the image as a base64 data URL. On the native API the same thing is an
`images: [<base64>]` array beside a plain string `content`. Ollama documents both
(`/v1/chat/completions` with `{'type':'image_url','image_url':'data:image/png;base64,…'}`,
and `images` on `/api/chat`), and OnIt already builds exactly this shape twice:
`chat.py:2369` for a direct image turn, and `chat.py:2131-2135` when a **tool**
returns an image — it detects `file_data_base64`, writes the file, and injects the
image part into the tool-result message so the model can see what the tool
returned.

That second pattern is the one to copy, and it settles the architecture:

**The voice model never carries an image. A vision side-call turns each image into
text at ingest time, and the voice turn only ever sees that text.**

Why this and not "make the voice model multimodal":

- **Latency.** An image is expensive in prompt tokens, and a vision pass plus a
  reasoning pass is seconds. Putting that inside a live turn means the user waits
  in silence. Ingest happens once, in the background, before anyone asks.
- **Cost.** Every turn would re-send the image. Ingest pays for it once.
- **Provenance.** A caption produced at ingest becomes a text block with a
  locator (`p.12/img3`, `slide:7`), so it can be *cited* like any other passage.
  An image inside a live turn cannot be cited, only described.
- **Determinism.** The caption is stable and inspectable; a live description
  changes with the phrasing of the question.

So `describe_image(path, prompt)` in `ingest.py` is a **one-shot, non-streaming
call with `role=vision`, thinking on, a token cap and a timeout**, returning text
that is stored as a `text_block` under the image's locator. Two prompts are
useful and both are cheap: *"Transcribe all text exactly"* and *"Describe what
this shows, including any numbers, axes, labels and units"* — the second is what
OCR cannot reach.

Images **inside** documents are the same call, per extracted image (§4.4).

### 3.5 The capability flag lies — probe, do not trust

This is the single most important operational fact in this section.

`deepseek-v4.1-flash:cloud` advertises `vision` in its capabilities, and for
roughly a week in September 2026 it **silently discarded every image while still
advertising vision** (ollama/ollama#18527). No error; the model simply answered as
if no image had been sent — "I don't see an image attached to your message." The
reporter isolated it by `prompt_eval_count`: a 2500×2000 image added **+2 tokens**
where a working model adds hundreds. It was fixed on a backend deploy (2026-09-19,
delta +186), **regressed on the next build** (2026-09-25, delta back to +2), and
was closed as fixed on 2026-09-27. In the same sweep, `gemma4:31b` read the image
correctly (+290) — so the fallback model is a genuine second opinion here.

The lesson for the plan: **a `vision` badge is metadata about a catalogue entry,
not a guarantee about a deployment.** WanDog must probe:

1. At startup (and via a `doctor` subcommand, §9), send a tiny synthetic image —
   a few-pixel PNG with one word drawn on it — and read `prompt_eval_count` with
   and without the image.
2. **Delta of a few tokens means the image was dropped.** Refuse to claim vision,
   degrade to OCR only, and *say so* when asked about an image (§4.4).
3. If the primary fails the probe, probe the fallback (`gemma4:31b-cloud`) before
   giving up — it is a different model with its own encoder.
4. Cache the verdict for the process, and re-probe on the next start rather than
   forever: this exact regression returned after being fixed.

A second, separate trap: Ollama's cloud models have historically **rejected image
input on the Anthropic-compatible `/v1/messages` route** even when image-capable,
while the same model and image work on `/api/chat` (ollama/ollama#17398, still
open). WanDog uses `/v1/chat/completions`, which is the documented vision route,
so it should be fine — but if a 400 says "does not support image input", the fix
is the route, not the model. Note it in the error path so the next reader does
not chase the wrong cause.

### 3.6 What this costs a turn

Rough, and to be measured in Step 6 rather than assumed:

| turn                           | prompt             | output | est. cost (peak) |
| ------------------------------ | ------------------ | ------ | ---------------- |
| spoken answer, deepseek        | ~2 000 tok         | ~40    | ~$0.0007         |
| spoken answer, gemma4 fallback | ~2 000 tok         | ~40    | ~$0.0004         |
| one image captioned at ingest  | ~1 200 tok + image | ~250   | ~$0.001          |
| verify verdict, thinking on    | ~1 500 tok         | ~120   | ~$0.0006         |

The budget is not the issue; **the per-turn latency ceiling in the bench is**
(E2E < 4.00 s, mean 2.07 s). So the measurement that matters in Step 6 is: does
`deepseek-v4.1-flash` as `voice` keep TTFT under the 1.50 s target that
`gemma4:31b` currently meets at 0.63 s mean? If it does not, the correct answer is
**`gemma4` for `voice` and `deepseek` for `verify` and `vision`** — a split that
costs nothing to try, because the roles are already separate in the config. Do not
decide this by reputation; decide it by the bench.

### 3.7 Config surface

```
ONIT_LLM_BASE_URL          https://ollama.com/v1      (unchanged)
ONIT_LLM_MODEL             deepseek-v4.1-flash:cloud (was gemma4:31b-cloud)
ONIT_LLM_MODEL_FALLBACK    gemma4:31b-cloud
ONIT_LLM_MODEL_VISION      (defaults to ONIT_LLM_MODEL)
ONIT_LLM_MODEL_VERIFY      (defaults to ONIT_LLM_MODEL)
ONIT_LLM_THINKING          0                          (voice; unchanged meaning)
```

Keep every one of them overridable by env var, and keep the old default working:
`ONIT_LLM_MODEL=gemma4:31b-cloud` must restore today's behaviour exactly, because
the committed benchmark was produced with it and the bench is the regression floor.

## 4. Step 2 — Ingestion: formats, archives, bulk, remote

### 4.1 New module `ingest.py`

One entry point, one place that decides what a file is:

```
ingest_file(path) -> Document
  Document: id, source_path, kind, text_blocks[(locator, text)], images[], meta
```

`locator` is the provenance key — `p.12` for a PDF page, `sheet:Budget!A1:D40`
for a spreadsheet, `slide:7` for a deck, `t=00:03:12` for audio. Everything
downstream (chunking, citation, verification) keys off it. **Build this first;
retrofitting provenance later is the expensive mistake.**

### 4.2 Format matrix — the minimum set, plus what "other file types" means

Required by the brief: `txt csv pdf md ppt pptx doc docx xls xlsx`.
Plus: audio, images, and images *inside* documents.

| Format                            | Library                     | Notes                         |
| --------------------------------- | --------------------------- | ----------------------------- |
| txt/md/rst/log/html/xml/json/yaml | stdlib                      | detect encoding, fail loudly  |
| csv/tsv                           | stdlib `csv`                | quote-aware, header preserved |
| pdf (text)                        | `pypdf`                     | page = locator                |
| pdf (tables)                      | `PyMuPDF`                   | reuse OnIt's approach         |
| pdf (scanned)                     | OCR, §4.4                   | page image → text             |
| docx                              | `python-docx`               | paragraphs **+ tables +       |
|                                   |                             | images**                      |
| doc (legacy)                      | `antiword` or LibreOffice   | binary .doc needs a converter |
| xlsx/xlsm                         | `openpyxl` (read_only)      | cap rows, sheet = locator     |
| xls (legacy)                      | `xlrd` (2.x, .xls only)     | or LibreOffice                |
| pptx                              | `python-pptx`               | slide text **+ speaker notes  |
|                                   |                             | + embedded images**           |
| ppt (legacy)                      | LibreOffice headless → pptx | then as above                 |
| images                            | OCR + caption, §4.4         | jpg/png/tiff/webp/bmp         |
| audio                             | ASR, §4.5                   | mp3/wav/m4a/ogg/flac/aac      |
| video                             | ffmpeg → audio → ASR        | mp4/mov/mkv (stretch goal)    |

**Legacy binary Office formats** (`.doc .xls .ppt`) are the sharp edge. Two
options: depend on `libreoffice --headless --convert-to` (heavy, but one
dependency covers all three and is already on most Pi images), or per-format
converters (`antiword`, `xlrd`). Decide by what is installed on the Pi; make it
a **detected capability** with a spoken refusal when absent, never a crash.
Prefer LibreOffice — one path, three formats.

### 4.3 Archives and bulk ingest

- `zipfile`, `tarfile` (gz/bz2/xz), `py7zr` for `.7z`, `rarfile` for `.rar`.
- **Zip-slip protection**: reject absolute paths and `..` on extract; extract
  to a temp dir inside the session jail, then ingest from there.
- **Zip-bomb guard**: cap uncompressed total (e.g. 2 GB), cap member count
  (e.g. 20 000), cap compression ratio (e.g. 200:1). Refuse with a sentence.
- Archives **recurse**: a zip containing a zip is unpacked, depth-capped at 3.
- **Bulk**: `--ingest-dir <path>` and a dashboard "ingest folder" action, so a
  whole extracted ME4 folder lands in one step rather than 40 attach clicks.
  This is the single biggest usability gap in `file-upload`.

### 4.4 Images — OCR and interpretation

Two distinct jobs, both required by the brief:

1. **Text in images** — OCR. `tesseract` via `pytesseract` (lighter, fine on a
   Pi 5) or `easyocr` (better on odd layouts, pulls torch — conflicts with
   WanDog's deliberate no-torch stance). **Choose tesseract**, and say why in
   the comment.
2. **Meaning in images** — a chart, a photo, a diagram has content OCR cannot
   reach. This is the `vision` role from §3.4: a one-shot `describe_image()`
   call to `deepseek-v4.1-flash:cloud` (fallback `gemma4:31b-cloud`, which also
   reads images), **at ingest time**, returning text stored as a `text_block`
   under the image's locator. Never in a live turn.

   **Gate it on the probe, not the badge** (§3.5): the `vision` capability
   string has been wrong on this exact model within the last three months — it
   silently dropped every image for a week, was fixed on 2026-09-19, and
   regressed on the next build. If the probe fails on both models, degrade to
   OCR + filename and **say so when asked about an image** rather than
   describing an image that was never seen.

   Order matters: run OCR **first** and pass its text into the vision prompt.
   The caption then covers what the OCR missed instead of re-typing it, and the
   two blocks stay separate so a citation can point at either.

**Images inside documents** are the same two jobs applied per locator:
`python-docx` inline shapes, `python-pptx` picture shapes, `PyMuPDF`
`get_images()` for PDF. Each extracted image is ingested as its own block with
locator `p.12/img3` so a spoken answer can say "the chart on page 12."

### 4.5 Audio

Route through the **ASR already in the repo** (`streaming_asr.py`,
faster-whisper `small`/`tiny.en`) rather than adding a second engine. Transcribe
with timestamps; locator is `t=mm:ss`. Long files are the risk: a 40-minute
recording must not block a voice turn — transcribe in the background, speak
"transcribing, one moment", then answer. Cap duration (e.g. 30 min) with a
spoken refusal above it.

Why not the model's own audio: `gemma4:31b-cloud` carries an audio encoder and
`deepseek-v4.1-flash` does not (§3.1), so a *model* audio path exists — but it
would be the fallback model, over the network, per minute of audio, where
faster-whisper is already installed, already measured on the Pi, and already
feeding the live pipeline. Use the model's ears only for the residue
transcription is bad at: a recording whose *meaning* depends on tone, or a
sound event with no words. That is a stretch goal, not the plan — and note the
capability is on the model that is **not** primary, so it is not a thing to
depend on.

### 4.6 Remote sources — GitHub, Google Drive, Hugging Face

The brief says files may arrive from the internet. Keep this **out of the
upload path** and make it a fetch-then-ingest step:

| Source       | Mechanism                     | Auth                |
| ------------ | ----------------------------- | ------------------- |
| GitHub       | `github_repo` (already in the | token from keychain |
|              | toolset) + codeload tarball   |                     |
| Hugging Face | `huggingface_hub.             | optional HF token   |
|              | snapshot_download`            |                     |
| Google Drive | share link → direct download; | OAuth, or public-   |
|              | API for private               | link only           |
| Generic URL  | `fetch_content` (already      | none                |
|              | present)                      |                     |

Rules: fetch to a quarantine dir inside the jail, run the **same** `ingest_file`
on it, record the origin URL in `Document.meta` so provenance survives, and
enforce a byte cap before download (check `Content-Length` first). Public-link
Drive only, unless OAuth is already configured — do not make the demo depend on
an OAuth dance on the day.

### 4.7 The cap

Raise 2 MB → **1 GB per upload, multiple files per turn**. But 1 GB is a
*transfer* cap, not a *read* cap:

- Stream to disk, never `read_bytes()` into memory.
- Hash while streaming (`sha256`) for dedupe.
- **Per-document text cap** stays (e.g. 200 000 chars per document into the
  index) — a 1 GB CSV is millions of rows and the model sees a summary, not
  the file.
- Background ingest with progress events on the existing event bus, so the
  voice loop never blocks. This is the real work in "raise the cap": the
  number is trivial, the non-blocking pipeline is not.

**Acceptance for Step 2:** a folder containing one of each of the 14 formats
plus a zip, a nested zip, a scanned PDF, a PNG chart, a `.docx` with an
embedded image, and a 3-minute MP3 is ingested in one command, with every
document carrying a resolvable locator, and no single ingest blocking the
voice pipeline.

## 5. Step 3 — A new mode, not the old three

`file-upload` offered `strict` / `session` / `expanded`. That ladder assumed the
upload was *one file* and the question was *"may I look elsewhere?"*. ME4 is
different: a **corpus** arrives, and the question is *"must the answer be
traceable to it?"*

Proposed mode set — a **new `docs` mode** alongside the old three:

| mode     | corpus         | web | behaviour                          |
| -------- | -------------- | --- | ---------------------------------- |
| `docs`   | session corpus | no  | **answer only from the documents,  |
|          |                |     | cite locator, refuse when absent** |
| `hybrid` | session corpus | yes | documents first, web to fill gaps, |
|          |                |     | **labelled**                       |
| `open`   | none           | yes | ME3 behaviour, unchanged           |

`docs` is the default when a corpus exists; `open` when it does not. Enforcement
follows `file-upload`'s proven approach and OnIt's `_apply_profile`: **remove
`search`, `fetch_content`, `get_weather`, `github_repo` from the LLM context** in
`docs` mode. A prompt is not enforcement. Re-filter from the bridge's full tool
list on every switch (the one-way-door bug the branch already fixed).

In `hybrid`, the answer must mark which sentences came from the web — that is
what makes "documents plus external sources" auditable rather than blurred.

**Acceptance:** in `docs` mode, asking something only the web knows produces a
refusal, and the tool list handed to the model provably lacks the web tools.

## 6. Step 4 — Wire it into the agent and dashboard

1. `agent.py`: `_handle_upload` → enqueue ingest, speak a fixed acknowledgement,
   never block the pipeline. Port the branch's shape, not its code.
2. `dashboard.py:1416`: replace the disabled placeholder with a real
   `st.file_uploader(accept_multiple_files=True)` + a folder/zip path, progress
   from the event bus.
3. System prompt gains a `docs`-mode block: cite locator, refuse when the
   corpus is silent, never blend web into a document claim.
4. Spoken citations must be short — "page 12 of the budget PDF", not a URL read
   aloud. Full provenance goes to the event log and the dashboard.

## 7. Step 5 — Validated answers (the actual ME4 requirement)

Port the design of OnIt's `verify.py` — **not the file**, which is coupled to
OnIt's transcript model — into `verify.py` for WanDog, adapted to a voice turn.

**Stage 1 (the user is waiting, ≤ ~1 s):**
1. Free local pass: every figure/date/name in the draft that appears *verbatim*
   in a retrieved passage is cleared with no call at all
   (`covered_by_trusted_sources`).
2. At most **one** small verdict call on what is left, under a hard deadline.
   That call uses the `verify` role (§3.1) — `deepseek-v4.1-flash:cloud`
   with thinking **on**, since accuracy is the whole point and nobody is
   listening to it. The deadline is wall-clock, not a token cap: a thinking
   model will happily reason for 20 s, and OnIt measured exactly that
   (0.19 s with the thinking switch honoured, 15–21 s without).
3. Correct **by note**, never by rewrite — `append_note(...,
   CORRECTION_PREFIX)`. A rewritten answer can be worse than the draft.

**Stage 2 (behind the answer):** lookups for uncovered claims; report only if
it finds something and the user has not moved on.

**Adaptations for voice, which OnIt does not need:**
- `MIN_ANSWER_CHARS = 80` is wrong for speech — a voice answer may be 40 chars.
  Lower it, or gate on claim density instead of length.
- The deadline must be tighter (a spoken pause is worse than a written one).
- **Fail open, always.** An unparseable verdict, a failed call, or a revision
  that comes back gutted returns the draft. A fact-checker that can turn a good
  answer into a worse one is not worth having — OnIt's own docstring says this;
  keep it.

**What "source of truth verified" means here, concretely:**

- **Tier the sources.** `TRUSTED_TOOLS` = the ingestion and search tools; their
  passages are authoritative. Web results are trusted only from
  `DEFAULT_TRUSTED_DOMAINS` (`.gov .edu`, wikipedia, arxiv, github, …), which
  OnIt already enumerates and which should be copied, not invented.
- **Provenance is structural, not prose.** Because every block carries a
  locator (§4.1), the check can compare a claim against *the specific passage*
  that was retrieved, and the citation is derived, not written by the model.
- **Two failure classes, kept distinct:** `contradicted` (the document says
  otherwise — must fix) and `unsupported` (no passage covers it — must
  attribute or refuse). In `docs` mode an `unsupported` claim is not a footnote,
  it is a refusal.
- **Every answer logged** with: draft, verdict, citations, and which tier each
  sentence came from. That log is what a grader can inspect.

**Acceptance:** a question whose answer is in the corpus gets a cited answer; a
question whose answer is *not* in the corpus gets a refusal in `docs` mode and a
labelled web answer in `hybrid`; a deliberately corrupted draft (right source,
wrong number) is caught and corrected in a spoken note.

## 8. Step 6 — Tests, and the thing `file-upload` got wrong

The branch's tests are good but Pi-only, like `main`'s 30. For ME4 that is not
enough, because ingestion is pure-Python and *can* be tested anywhere.

- **Offline suite** (runs in CI, no Pi, no audio): `test_ingest.py` per format,
  `test_archives.py` (zip-slip, bomb, nested), `test_verify.py` (claim tokens,
  trusted pass, verdict parse, fail-open), `test_mode_filter.py` (tool removal).
  These need only the parser libraries.
- **Model tests** (§3): `test_model_router.py` — primary fails with a 404,
  the turn still completes on the fallback, the breaker opens and the next turns
  do not re-pay the timeout. `test_vision_probe.py` — a stubbed response with a
  **+2 token** delta must be classified as *no vision*, not as success. That
  single assertion is the regression guard for ollama/ollama#18527, which
  shipped, was fixed, and regressed again inside three months.
- **Bench re-run, and it decides §3.1:** `fd-benchmark` against
  `deepseek-v4.1-flash` as `voice`. If TTFT breaches the 1.50 s target that
  `gemma4:31b` meets at 0.63 s mean, split the roles (gemma4 for `voice`,
  deepseek for `verify`/`vision`) instead of arguing about it.
- **Pi-only suite**: upload → speak → barge-in, unchanged in spirit.
- Add `pytest` + a `conftest.py` that skips hardware tests, plus a GitHub
  Actions job for the offline set. (This is the one item from the earlier
  review that also serves ME4 directly.)

**Acceptance:** `pytest -m "not hardware"` is green on a clean laptop.

## 9. Step 7 — Day-of readiness

- `--ingest-dir` on launch, so the grader's folder is one command.
- Pre-set the mode via `--mode docs`; do **not** require a spoken tier question
  before answering (the branch's spoken gate costs a turn — wrong for a timed
  check).
- A `doctor` subcommand: which parsers loaded, is OCR present, is the vision
  probe green, is LibreOffice available. Capability gaps should be visible
  *before* the zip is opened, not discovered mid-demo.
- Pin the new deps (`pypdf`, `PyMuPDF`, `python-docx`, `python-pptx`,
  `openpyxl`, `xlrd`, `pytesseract`, `py7zr`, `rarfile`, `huggingface_hub`) to
  exact versions, and delete the dead FastAPI block in `requirements.txt` while
  in there.

## 10. Order of work, and why

```
model roles + fallback     → tiny, and it gates the bench and the vision probe
vision probe               → decides whether images are a caption or an OCR-only
session.py port            → regression floor, no new deps
ingest.py + locators       → everything downstream depends on provenance
formats (text→office→pdf)  → highest value first
archives + bulk ingest     → makes the ME4 folder usable
images (OCR then vision)   → two jobs, OCR first
audio                      → reuses existing ASR
remote sources             → last of the ingestion work
docs/hybrid mode + filter  → small, but it is what "only from files" means
verify.py port             → the actual ME4 requirement
tests + CI                 → runs alongside, offline suite early
```

Rationale: provenance before volume, volume before intelligence, constraint
before verification. Doing `verify.py` first would have nothing to verify
against.

The model work comes **first** despite being the smallest item, for one reason:
the vision probe decides whether §4.4 is "OCR plus a caption" or "OCR only", and
that changes what the image path in `ingest.py` has to be. Discovering on the day
that the advertised `vision` capability does not actually work would strand the
image work. Probe on day one, build to the answer.

The `voice` model choice, by contrast, is **not** decided up front — it is decided
by the Step 6 bench re-run (§3.6), because a latency regression on the spoken
path is the one thing this project cannot absorb.

## 11. Risks

| Risk                          | Mitigation                                   |
| ----------------------------- | -------------------------------------------- |
| Pi 5 8 GB cannot run OCR +    | measure each; ingest is background and       |
| ASR + LLM concurrently        | one-shot, voice is the live path             |
| LibreOffice slow/heavy on ARM | detect, and refuse with a sentence if        |
|                               | absent rather than degrade silently          |
| Vision unavailable at all     | probe at startup, degrade to OCR, say so     |
| **`vision` advertised but     | probe by `prompt_eval_count` delta, not by   |
| silently drops images** —     | the capability string; a few-token delta     |
| #18527 shipped, fixed         | means dropped; re-probe each start           |
| 09-19, regressed 09-25        |                                              |
| Image input rejected by a     | it is the route, not the model (#17398:      |
| cloud model                   | `/v1/messages` refuses, `/api/chat` works);  |
|                               | WanDog uses `/v1/chat/completions`           |
| `deepseek-v4.1-flash` too     | bench decides (§3.6); split roles —          |
| slow for a spoken turn        | gemma4 for `voice`, deepseek for the rest    |
| Primary model retired from    | fallback model + circuit breaker (§3.2);     |
| the cloud catalogue           | Ollama publishes a lifecycle page            |
| Thinking-on verdict blows     | wall-clock deadline, fail open, free local   |
| the spoken deadline           | pass first                                   |
| Cost creep from vision over   | cap images per document, dedupe by sha256,   |
| a large corpus                | caption once at ingest                       |
| 1 GB upload starves the       | stream to disk, background ingest,           |
| voice loop                    | per-document text cap                        |
| Ported `verify.py` too slow   | stage 1 deadline, free pass first, fail open |
| Merge debt from `file-upload` | do not merge; port by hand, keep the branch  |
|                               | as design reference                          |

## 12. Open questions for the user

1. **Settled by this revision:** the vision model is
   `deepseek-v4.1-flash:cloud`, with `gemma4:31b-cloud` as fallback on the same
   endpoint. Both advertise `vision`. Neither is trusted without the probe
   (§3.5) — the open question is now *"does the probe pass today"*, answered
   by `doctor`, not by a decision from you.
2. Is LibreOffice acceptable as a dependency on the Pi for legacy
   `.doc/.xls/.ppt`?
3. For Google Drive, is a public share link sufficient, or is OAuth needed?
4. Should `docs` mode be the hard default whenever a corpus exists, or should
   the user still be asked once?

---

## 13. What changed in revision 2, and what it costs

| change                       | where                | effort              |
| ---------------------------- | -------------------- | ------------------- |
| primary → deepseek, fallback | §3.1, §3.2,          | small               |
| → gemma4                     | `config.py`+`llm.py` |                     |
| thinking off for voice, on   | §3.3                 | small, but must be  |
| for verify and vision        |                      | verified against    |
|                              |                      | the endpoint        |
| images read by a vision call | §3.4, §4.4           | medium — changes    |
| at ingest, never in a turn   |                      | the image path      |
| capability **probe** rather  | §3.5                 | small, and it is    |
| than trusting the badge      |                      | working vs silently |
|                              |                      | blind               |
| bench re-run to decide the   | §3.6, §8             | one run, plus the   |
| `voice` model                |                      | cost of reading it  |
|                              |                      | honestly            |

The one thing that does **not** change: the pipeline, the VAD, the ASR, the TTS,
the jail, and the tool-removal enforcement. ME4 is still ME3 plus ingestion plus
constraint plus verification. The model swap buys the reading and the seeing; it
does not restructure the agent.

---

*Status: plan only. No code written, nothing committed. Branch `file-val`
exists at `main`'s tip and is otherwise untouched.*
