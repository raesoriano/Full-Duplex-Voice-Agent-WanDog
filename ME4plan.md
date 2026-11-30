# ME4 — Voice Agent with Validated Answers

**Plan for branch `ME4` (created from `main` @ `0dee38e2`, 2026-11-25).**
Nothing in this document has been implemented yet. It is the step list, in order,
with the acceptance test for each step.

**Revision 2 (2026-11-25):** added §3 — the model layer. ME4 runs on
`deepseek-v4.1-flash:cloud` as the primary model, with `gemma4:31b-cloud` as a
same-endpoint fallback, and uses DeepSeek's vision to read images and the images
embedded in documents. §3.5 is the part to read before trusting any of it: the
`vision` capability flag on that model has been wrong within the last three
months.

**Revision 3 (2026-11-30):** a review pass against the live tree, the two OnIt
checkouts and the running endpoint. Six claims were wrong and are corrected
here; one whole section was missing and is added. Read §4.0 before §4 — it is
the answer to "how does a retrieved passage actually reach the model", which
revision 2 never said. The corrections, in brief:

| revision 2 said                                  | measured 2026-11-30                        |
| ------------------------------------------------ | ------------------------------------------ |
| `file-upload` conflicts in four files            | **no conflicts at all** (`merge-tree` is   |
|                                                  | clean); hand-port chosen on cost, not pain |
| OnIt at `/mnt/d/AI/sandbox/onit_dev`             | `/home/raesoriano/onit`                    |
| `chat.py:1364`, `2131-2135`, `2369`              | `1390`, `2146`, `2160`, `2414`             |
| `_autodetect_fallback_model` in `balancer.py`    | `chat.py:1073`; `balancer.py` has only     |
|                                                  | `FAILURE_COOLDOWN` and `priority`          |
| "`main`'s existing 30 tests still pass"          | **29 of 30**; `test_tool_guidance.py`      |
|                                                  | fails at the tip on a 3-char prompt shrink |
| `verify.py` "coupled to OnIt's transcript model" | stdlib-only: `json`, `logging`, `re`,      |
|                                                  | `typing`; the port is a copy, not a rewrite|

Two more measured facts change what §3.3 and §3.5 have to say. On the live
endpoint `chat_template_kwargs` — what `agent.py:826-833` sends today — is
**ignored**, while `reasoning_effort: "none"` **works**; and vision was
**verified working** on both models on 2026-11-30. Both are recorded below as
measurements rather than as suspicions.

---

## 0. The problem, stated precisely

ME4 is ME3 plus one constraint: **the answer must rest on facts that live in the
reference documents, and the agent must be able to say which document.**

A zip folder of mixed-format files is handed over on the day. The agent answers
from it, may add the web, and must not invent. Five things have to be true:

1. **Ingest** — every file in that folder becomes text the agent can search,
   whatever its format, including images, scanned pages, audio, and archives.
2. **Retrieve** — a passage from that text has to reach the model, with the
   provenance attached, on the turn it is needed. Revision 2 left this out and
   it is not free; §4.0 is where it is decided.
3. **Constrain** — when the user says "only from the documents", the agent
   physically cannot reach the web.
4. **Verify** — the answer is checked against the retrieved passages before it
   is spoken, and the source is named.
5. **See** — charts, scans, and images embedded in the Office and PDF files
   carry facts that no text extractor reaches. This is a *model* question, not a
   parsing question, so it is settled in §3 before any ingestion code is
   written — and it is why the primary model changes for ME4.

Today WanDog has none of the five. `main` has no upload at all — the attach
button in `dashboard.py:1416` is a disabled "coming soon" placeholder — and the
retrieval it does have (`local_search`, §4.0) is never pointed at a session's
corpus, because `MCP_DOCUMENTS_PATH` is empty.

## 1. What already exists, and what is reused

### From `origin/file-upload` @ `8ca5e8e` — reuse the design, re-derive the code

The branch is 4 ahead / 16 behind `main`. **Correction to revision 2: it does
not conflict.** `git merge-tree --write-tree main origin/file-upload` at
`8ca5e8e5` returns clean, and a trial merge into a throwaway worktree compiles
and passes the ported tests. The hand-port below is still the right call — but
for cost, not for pain: merging would drag 16 commits of unrelated dashboard and
bench work into ME4, and `session.py` is a *new* 727-line file that lifts out
whole. Its four ideas are lifted and re-implemented against current `main`:

| Reuse from `file-upload`                         | Becomes in `ME4`                        |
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

### From OnIt (`/home/raesoriano/onit`) — reference, not import

- **`src/model/serving/verify.py`** (811 lines) — the validated-answers
  machinery: two-stage check, trusted-source pass, claim-token comparison,
  verdict JSON, correction-by-note. This is the model for §7. It imports only
  `json`, `logging`, `re` and `typing`, so it is **more portable than revision 2
  claimed** — "coupled to OnIt's transcript model" overstates it, and the port
  is cheaper than it was budgeted.
- **`src/mcp/servers/tasks/local/search/toolkit.py`** — `parse_document`,
  `chunk_text`, BM25 + embeddings + RRF, `index.json`. Handles pdf/md/txt/csv/
  docx/xlsx only. This is the model for §4, and the gap list for §4.2.
- **`src/mcp/servers/tasks/local/search/mcp_server.py`** — the retrieval server
  WanDog already spawns. `DOCUMENTS_PATH` (shared corpus) plus a per-session
  index under `DATA_PATH`, fused by reciprocal rank. **This is the piece §4.0
  builds on**, and revision 2 did not mention it once.
- **`src/mcp/servers/tasks/tools/mcp_server.py:563` `_apply_profile`** —
  precedent for enforcing a mode by removing tools at the server. §5 follows it.
  (Verified present; revision 2 had this one right.)
- **`src/model/serving/chat.py:2160` and `chat.py:2414`** — how an image is
  actually put in front of a model: a `content` list with a `text` part and an
  `image_url` part carrying a base64 data URL. `chat.py:1390`
  `_extract_base64_file` is the tool-returns-an-image path, called at `2146`.
  §3.4 copies this shape rather than inventing one.
- **`src/model/serving/chat.py:1073` `_autodetect_fallback_model`** — re-queries
  a host after a 404. Note the location: it is in `chat.py`, **not** in
  `balancer.py`, which carries only `FAILURE_COOLDOWN = 60.0` and the
  `ServerEndpoint.priority` tiering. §3.2 ports the idea at model granularity.

**Important finding:** OnIt does *not* do OCR, audio, or archives. `easyocr`
appears only inside a test fixture string; `pyproject.toml` ships `pypdf`,
`PyMuPDF`, `python-docx`, `openpyxl` and nothing for vision, speech, or zip.
So §4.2 and §4.3 are new work, not ports. Do not plan around "OnIt already
does this."

**Second finding, which revision 2 got wrong:** OnIt's `toolkit.py` does **not**
use PyMuPDF. `_parse_pdf` is `pypdf` page-text only — no table extraction, no
image extraction. `fitz` appears once in the whole tree, in
`src/mcp/servers/tasks/shared.py:894`, on the `fetch_content` path. So "reuse
OnIt's PyMuPDF approach" (§4.2) points at nothing: the table and image
extraction in §4.2 and §4.4 is new code, and `PyMuPDF` is a dependency to *add*,
not one to inherit.

**Where the parsers have to be installed** is the operational point revision 2
missed. `local_search` does not run in WanDog's process — it runs inside OnIt's
MCP search server, spawned with `config.ONIT_PYTHON`
(`mcp_bridge.py`, `spawn_env`). A parser missing from **OnIt's** venv is a
parser `local_search` cannot use, no matter what WanDog's own venv holds.
Measured today:

| package          | WanDog `.venv` | OnIt `.venv` | needed by         |
| ---------------- | -------------- | ------------ | ----------------- |
| `pypdf`          | missing        | **present**  | pdf text          |
| `PyMuPDF`        | missing        | **present**  | pdf tables/images |
| `python-docx`    | missing        | **present**  | docx              |
| `openpyxl`       | missing        | **present**  | xlsx              |
| `python-pptx`    | **present**    | missing      | pptx              |
| `xlrd`           | missing        | missing      | legacy .xls       |
| `pytesseract`    | missing        | missing      | OCR               |
| `py7zr`          | missing        | missing      | .7z               |
| `rarfile`        | missing        | missing      | .rar              |
| `faster_whisper` | **present**    | missing      | audio, §4.5       |

Neither venv can run §4.2 today. The rule that follows: **`ingest.py` runs in
WanDog's process and needs WanDog's venv; anything `local_search` must parse
needs OnIt's venv.** Keeping one venv for both is the cleanest fix, and it is a
decision to make in Step 1, not to discover at the demo.

## 2. Step 1 — Branch scaffold and the port of `session.py`

1. `session.py` from `file-upload`, with the upload allowlist and cap removed
   from it (they move to `ingest.py`, §4) so one module owns "what is a
   document" rather than two.
2. `config.py`: adopt `SESSION_DIR` / `SESSION_ID` / `SESSION_WORK_DIR`,
   `MCP_DATA_PATH = session.root()`, `DASHBOARD_LOG` → session `events.jsonl`.
   These hunks are small and apply cleanly — take them by hand anyway, because
   the branch's version sits on a 16-commit-older `config.py` and a blind cherry
   -pick would import more than it should.

   **The `MCP_DATA_PATH` move is the load-bearing one.** On `main` it is
   `/tmp/onit/data`: tmpfs, wiped on reboot, and OnIt's server refuses any
   injected `data_path` that is not inside it. Pointing it at `session.root()`
   is what makes a per-session folder a per-session jail, and §4.0's corpus
   cannot be indexed without it. Do this first; everything else in the port can
   follow.
3. Do **not** port the branch's `agent.py` upload handler; it is rewritten in
   §6. Port only `apply_search_mode`'s *idea*.
4. Port `test_session*.py` unchanged (they are new files) and confirm they pass
   before writing new code. This is the regression floor.

**Acceptance:** `.venv/bin/python test_session.py && .venv/bin/python
test_session_jail.py && .venv/bin/python test_session_launch.py && .venv/bin/python
test_session_replay.py` all pass on the Pi, and **29 of `main`'s 30 tests still
pass**.

The floor is 29, not 30, and that is measured rather than assumed:
`test_tool_guidance.py` fails at the tip of `main` today, 11 of its 12 groups
passing and one failing on `the prompt did not grow [3897 -> 3894]`. That is a
pre-existing three-character shrink in the guidance block, not something ME4
causes — but it means "all 30 pass" is an acceptance test that can never be met,
and a step whose acceptance can never be met is a step nobody closes. Either fix
the shrink in Step 1 or record the expected failure; do not leave it as a
surprise. (Run the suite with `.venv/bin/python`: the bare `python` on this Pi
has no `openai`, so the file errors out before it tests anything.)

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
  right — it sets `extra_body.chat_template_kwargs.enable_thinking=False` so the
  agent "actually gets text to speak". But that is a **vLLM** knob, and
  `LLM_BASE_URL` is `ollama.com/v1`.

  **Measured on 2026-11-30, against the live endpoint, and this settles it:**
  Ollama ignores `chat_template_kwargs` entirely. On Ollama's OpenAI-compatible
  surface the control that works is `reasoning_effort`, where `"none"` is
  honoured (`think` is the native `/api/chat` spelling).

  | control sent                       | reasoning chunks | TTFT   | `content` at `max_tokens=60` |
  | ---------------------------------- | ---------------- | ------ | ---------------------------- |
  | `chat_template_kwargs` (sent today)| 16               | 2.56 s | **empty**, `finish=length`   |
  | `reasoning_effort: "none"`         | **0**            | 1.19 s | correct answer, 2 tokens      |
  | nothing                            | 18               | 1.33 s | correct answer                |

  Read the third column twice. Today's setting does not merely fail to disable
  thinking — on a non-streaming call with a tight token cap it spends the whole
  budget reasoning and returns **empty content**, which on a voice turn is
  silence. That is a live defect in `main`, not a risk for ME4.

  Keep the fallback anyway: if a future endpoint 400s on the field, strip a
  ` thinking…</think>` block from the stream, which OnIt already does in three
  places.

  **The knob must be per-role, not global.** Also measured: `reasoning_effort:
  "none"` makes `gemma4:31b-cloud` *slower* (TTFT 1.14 s against 0.53 s
  untouched). Whatever the `voice` role is set to, the fallback must be
  measured separately rather than inheriting the setting.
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
`chat.py:2414` for a direct image turn, and `chat.py:2160` when a **tool**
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

**Status as of 2026-11-30: vision works on both models, verified by probe.**
A 96×96 blue PNG sent through `/v1/chat/completions` added **+184 prompt tokens**
on `deepseek-v4.1-flash:cloud` and **+263** on `gemma4:31b-cloud`, and both
answered "Blue". ollama/ollama#18527 is closed. So the image path in §4.4 is
buildable today.

That does **not** retire the probe, and the reason is the history below: the flag
has been wrong in both directions within one quarter.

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

### 4.0 Retrieval — how a passage actually reaches the model

Revision 2 never said this, and it is the decision that everything in §4.1–§4.7
hangs off. Building `ingest.py` without settling it produces **two ingest paths
that will diverge**: a new WanDog parser and OnIt's existing one, with the model
querying whichever the tool list happens to expose and the other becoming dead
weight.

**The machinery already exists in this repo. Reuse it; do not build a second
index.**

```
  upload / --ingest-dir
        │
        ▼
  ingest.py  (WanDog process)          ← new code: §4.2–§4.6
  writes parsed text + locators
        │
        ▼
  <session>/work/uploads/…             ← the session jail
        │
        ▼
  local_search MCP server              ← already spawned, ONIT_PYTHON
  (index_documents / local_search)      indexes the corpus, BM25 + dense + RRF
        │
        ▼
  tool result: chunks, each carrying
  {file, location, text}               ← provenance arrives here, for free
        │
        ▼
  verify.py compares the draft against those passages (§7)
```

The wiring, precisely:

- `config.py:300` already has `MCP_DOCUMENTS_PATH` (env `WANDOG_MCP_DOCS_PATH`,
  **empty today**). `mcp_bridge.py:88-89` exports it as `DOCUMENTS_PATH` into the
  spawned server. Point it at the corpus and `local_search` indexes it.
- That corpus goes into a **shared index** built once at server start in a
  background thread, and a per-session index under `DATA_PATH` covers the
  session's own folder. Both are fused by reciprocal rank, and a file present in
  both is one result, not two.
- `local_search` returns per-chunk `location` — `page N`, `sheet <title>`,
  `table N`, `""` for plain text. That is the provenance §4.1 wants. It is
  **coarser than §4.1's vocabulary** (`p.12`, `sheet:Budget!A1:D40`,
  `slide:7`), so either extend `toolkit.parse_document`'s locator strings or map
  them in `ingest.py`. Extending them is the smaller change and helps every
  other consumer of the index.

Three consequences worth stating before any code is written:

1. **`ingest.py` should produce files the existing indexer can parse, not a
   parallel data structure.** For every format `toolkit.py` already handles
   (pdf/md/txt/csv/docx/xlsx) the right move is to parse *better* — add tables,
   speaker notes, embedded images — while keeping the `(location, text)` shape
   `parse_document` returns. New formats (pptx, legacy Office, audio, images,
   archives) extend that function, not a rival one.
2. **A parser added to `ingest.py` is invisible to `local_search` unless OnIt's
   venv can import it** (see the venv table in §1). One venv for both is the
   simplest answer.
3. **`MCP_DATA_PATH` matters for the jail.** On `main` it is `/tmp/onit/data`,
   which is tmpfs — wiped on reboot — and the injected per-call `data_path` must
   sit *inside* the server's `DATA_PATH` or the server raises. `file-upload`
   already moved it to `session.root()` for exactly this reason (§2). Without
   that move, a session corpus outside `/tmp/onit/data` cannot be indexed at all.

**Decision to record, not to defer:** retrieval is `local_search` over a session
corpus, exposed to the model as the one tool `docs` mode keeps. Not a bespoke
retriever, not a second index, not passages stuffed into the system prompt.

**Acceptance:** `WANDOG_MCP_DOCS_PATH=<corpus>` plus one spoken question returns
a `local_search` result whose chunks carry resolvable `location` values, and
`docs` mode hands the model that tool and no web tool.

Two behaviours of the existing indexer that change the demo script, both
measured in `mcp_server.py` rather than assumed:

- The `DOCUMENTS_PATH` corpus is walked **once at server start** in a background
  thread, and a search arriving mid-walk blocks on a lock until it finishes.
  Start the agent after the folder is in place — `--ingest-dir` at launch is the
  natural order anyway.
- Files that arrive **later** are not invisible, but they are not instant either:
  each search re-walks the corpus, rate-limited to once per
  `REFRESH_MIN_INTERVAL` (default 30 s, `ONIT_SEARCH_REFRESH_INTERVAL`). So a
  file dropped in mid-session appears within half a minute. If the demo cannot
  wait 30 s, call `index_documents` explicitly — an explicit path or call is
  honoured immediately and bypasses the window.

Neither is a defect; both are worth knowing before the first question rather than
during it.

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

**Locator vocabulary is already spoken in this repo, and §4.0 explains why that
matters.** `toolkit.parse_document` emits `page N`, `sheet <title>`, `table N`
and `""`; `local_search` hands those back unchanged. So the strings above are
the *target*, and there are two honest ways to reach them: change
`toolkit.py`'s emitters (helps every consumer of the index, and is the smaller
edit), or map them inside `ingest.py` (keeps OnIt untouched, and the mapping is
one dict). Do not invent a third vocabulary — a citation that says "page 12"
must be resolvable against what the index actually stored.

The `(location, text)` pair is the contract. A `Document` with richer metadata
is fine, but the moment it stops being convertible to that pair it stops being
searchable by `local_search`, which is the only retriever in this plan.

**What happens to one file, in order.** Every path through `ingest.py` is the
same eight stages; only stages 3 and 4 differ by type, which is what keeps
"other file types" from becoming eight special cases:

```
1  sniff      extension first, then magic bytes. Mismatch = refuse, don't guess
2  unpack     archive? extract into a temp dir inside the jail, recurse depth<=3,
              re-enter at stage 1 for each member (zip-slip and bomb guards)
3  extract    text blocks, one per native locator:
                pdf    -> page N (pypdf text; PyMuPDF for tables + images)
                docx   -> body, table N, and each inline image
                xlsx   -> sheet <title>, rows capped at 5000
                pptx   -> slide N, plus speaker notes, plus picture shapes
                csv    -> header + rows, quote-aware
                text   -> one block, encoding detected, "" locator
                audio  -> transcript segments at t=mm:ss
                image  -> nothing here; stage 4 produces its text
4  see        per image, two calls, OCR first:
                OCR        tesseract -> literal text, own block
                caption    vision role -> description, own block, same locator
              skipped entirely if the startup probe says no vision (§3.5)
5  normalise  strip control chars, collapse whitespace, drop empty blocks,
              cap per-document text (~200k chars) and say when it was capped
6  write      the file stays where it is (uploads/); the text goes to the index
              via the existing indexer -- no second copy of the corpus
7  index      local_search picks it up on its next walk (or immediately via an
              explicit index_documents call), chunked 1600/200 with locators
              carried onto every chunk
8  report     one event per document on the bus: name, type, blocks, pages,
              images captioned, and any refusal reason, so the dashboard shows
              progress and the voice loop never waits
```

Stage 8 is what makes "no single ingest blocks the voice pipeline" true rather
than aspirational: ingestion runs in a worker, the spoken acknowledgement is
fixed text, and the progress arrives as events.

### 4.2 Format matrix — the minimum set, plus what "other file types" means

Required by the brief: `txt csv pdf md ppt pptx doc docx xls xlsx`.
Plus: audio, images, and images *inside* documents.

| Format                            | Library                     | Notes                         |
| --------------------------------- | --------------------------- | ----------------------------- |
| txt/md/rst/log/html/xml/json/yaml | stdlib                      | detect encoding, fail loudly  |
| csv/tsv                           | stdlib `csv`                | quote-aware, header preserved |
| pdf (text)                        | `pypdf`                     | page = locator                |
| pdf (tables)                      | `PyMuPDF`                   | **new code** — OnIt has no    |
|                                   |                             | table extractor (§1)          |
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
dependency covers all three), or per-format converters (`antiword`, `xlrd`).
**Measured on this Pi: none of the three is installed** — no `libreoffice`, no
`soffice`, no `antiword`. `ffmpeg` is present, which is what makes §4.5 and the
video row possible without an install. So legacy Office is a *detected
capability* with a spoken refusal when absent, exactly as the risk table says,
and installing LibreOffice (≈56 packages, 116 MB core) is a decision to take
deliberately — it is the one dependency here that could crowd the 8 GB of free
disk. `xlrd` alone covers `.xls` and is 100 KB, so take `.xls` for free and
treat `.doc`/`.ppt` as the LibreOffice-or-refuse case.

**Where each library must live** is in §1's venv table and is the reason §4.2
does not work today: `pypdf`, `PyMuPDF`, `python-docx` and `openpyxl` are in
**OnIt's** venv only, `python-pptx` in **WanDog's** only, and `xlrd`,
`pytesseract`, `py7zr`, `rarfile` in neither.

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
   the comment. **Measured: neither is installed** — no `tesseract` binary, no
   `pytesseract`, no `easyocr` — so OCR is an install before it is code. The
   binary is small (≈2.7 MB plus language data) and is the cheapest real
   capability on the whole list; install it in step 0, not step 2c.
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

Raise 2 MB → **200 MB per upload, multiple files per turn**. Revision 2 said
1 GB; that was written without looking at the disk. Measured: **8.0 GB free of
29 GB**, and the voice pipeline, the model cache and the corpus all live on the
same partition. A 1 GB upload cap on an 8 GB-free Pi is an out-of-space error
with a progress bar. 200 MB is also Streamlit's own default, so it needs no
config change to be the honest limit — and raising *that* means adding a
`[server] maxUploadSize` entry to `.streamlit/config.toml`, which this repo's
`config.toml` does not currently carry (it has theme, `headless` and
`fileWatcherType` only).

Whichever number is chosen, it is a *transfer* cap, not a *read* cap:

- Stream to disk, never `read_bytes()` into memory.
- Hash while streaming (`sha256`) for dedupe.
- **Per-document text cap** stays (e.g. 200 000 chars per document into the
  index) — a 200 MB CSV is millions of rows and the model sees a summary, not
  the file. Note the indexer caps harder than that already:
  `MAX_SHEET_ROWS = 5000` per sheet, `MAX_CHUNKS_PER_FILE = 2` chunks per
  document per result page, chunk size 1600 chars with 200 overlap.
- Background ingest with progress events on the existing event bus
  (`eventbus.emit`), so the voice loop never blocks. This is the real work in
  "raise the cap": the number is trivial, the non-blocking pipeline is not.

**Acceptance for Step 2:** a folder containing one of each of the 14 formats
plus a zip, a nested zip, a scanned PDF, a PNG chart, a `.docx` with an
embedded image, and a 3-minute MP3 is ingested in one command, with every
document carrying a resolvable locator, and no single ingest blocking the
voice pipeline. **On the day, run it with `--ingest-dir`, not 14 attach
clicks** — see §9, which is why that flag moved to Step 1.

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

**The exact enforcement point, so nobody hunts for it:** `agent.py:952` —
`if bridge is not None and bridge.tools: context_kwargs["tools"] = bridge.tools`.
That single assignment is the whole tool surface the model sees. Filter there,
and cache the full list before filtering so the next switch can restore it.

There is also a **partial** server-level option, and its limit is worth knowing
before relying on it. `config.MCP_SERVERS` splits `ToolsLocalMCPServer`
(`profile=local`) from `ToolsNetMCPServer` (`profile=net`), and OnIt's
`_apply_profile` decides the split from a single constant:

```
NET_TOOLS = frozenset({"search", "get_weather"})
```

That is the **whole** net set. So *not spawning the net server* removes `search`
and `get_weather` from existence — a stronger guarantee than a context filter —
but it leaves `fetch_content` and `github_repo` in place, because OnIt keeps both
on the local profile deliberately (`github_repo` acts under a user token and can
delete repositories; `fetch_content` is grouped with the tools that touch the
session's `data_path`). Both of those can still reach the web.

The correct enforcement is therefore **both**, in this order:

1. Start `--mode docs` sessions **without the net server** — `search` and
   `get_weather` are then not merely unadvertised, they do not exist.
2. **Filter `fetch_content` and `github_repo` out of the context** at
   `agent.py:952` on top of that, and restore them on a switch back to `hybrid`.

`local_search` lives on the local server, so it survives both steps — which is
what §4.0 needs. **Do not put it in the removal list**: a `docs` mode that strips
the retriever leaves the model holding a corpus it cannot reach.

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

Port the design of OnIt's `verify.py` into `verify.py` for WanDog, adapted to a
voice turn. Revision 2 said "not the file, which is coupled to OnIt's transcript
model"; that was wrong. `verify.py` imports `json`, `logging`, `re` and `typing`
and nothing else — no transcript type, no OnIt module. The port is a copy plus a
call-site adapter, not a rewrite, and it is the cheapest large win in the plan.

**Stage 1 (the user is waiting, ≤ ~1 s), and it needs the passages in hand.** The
verifier compares the draft against *what was actually retrieved*. In this plan
that is the `local_search` tool result the model just used — `{file, location,
text}` per chunk (§4.0). So the agent has to keep the last tool result for the
current turn rather than letting it decay, and hand it to `verify.py` as the
trusted passage set. Without that, stage 1 has nothing to check against and the
whole section degrades to a second opinion from the same model.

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

The branch's tests are good but Pi-only, like `main`'s 30 (29 passing, §2). For
ME4 that is not enough, because ingestion is pure-Python and *can* be tested
anywhere.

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

## 9. Step 0 — Day-of readiness (moved forward from revision 2's step 7)

Revision 2 put these last. They are cheap, and every one of them de-risks the
morning, so they belong in **Step 1**, before the ingestion work rather than
after it:

- `--ingest-dir` on launch, so the grader's folder is one command. Build it with
  the `ingest_file` skeleton in §4.1 and it costs an afternoon; leave it to the
  end and the demo is 40 attach clicks.
- A `doctor` subcommand: which parsers loaded, is OCR present, is the vision
  probe green, is LibreOffice available, **which venv each parser was found
  in**. Capability gaps should be visible *before* the zip is opened, not
  discovered mid-demo. Measured gaps it would report today: no `tesseract`, no
  `libreoffice`, no `xlrd`, no `py7zr`, no `rarfile`, and the PDF/Office parsers
  present in OnIt's venv but not WanDog's.
- **Install the cheap capabilities now**, while there is time to discover a
  broken wheel: `tesseract-ocr` (2.7 MB) and `xlrd` (100 KB). Both are absent
  today and both are load-bearing for §4.4 and `.xls`.
- Pre-set the mode via `--mode docs`; do **not** require a spoken tier question
  before answering (the branch's spoken gate costs a turn — wrong for a timed
  check).
- Pin the new deps (`pypdf`, `PyMuPDF`, `python-docx`, `python-pptx`,
  `openpyxl`, `xlrd`, `pytesseract`, `py7zr`, `rarfile`, `huggingface_hub`) to
  exact versions **in the venv that actually imports them** (§1), and delete the
  dead FastAPI block in `requirements.txt` while in there.

## 10. Order of work, effort, and the cut line

```
step 0  doctor + --ingest-dir   → 2 h   ; de-risks the day, costs nothing
step 1  session.py port         → 4 h   ; regression floor, no new deps
step 1b model roles + thinking  → 3 h   ; small, and §3.3 is a live defect
step 1c vision probe            → 2 h   ; decides caption-vs-OCR-only
step 2  ingest.py + locators    → 6 h   ; everything downstream keys off it
step 2a formats text→office→pdf → 8 h  ; highest value first
step 2b archives + bulk         → 4 h   ; makes the ME4 folder usable
step 2c images (OCR then vision) → 5 h  ; two jobs, OCR first
step 2d audio                   → 3 h   ; reuses existing ASR
step 2e remote sources          → 3 h   ; last of the ingestion work
step 3  docs/hybrid mode+filter → 3 h   ; what "only from files" means
step 4  agent + dashboard wire  → 4 h   ; upload control, progress events
step 5  verify.py port          → 10 h  ; the actual ME4 requirement
step 6  tests + bench re-run    → 6 h   ; offline suite early, bench last
                                   ─────
                                   ~63 h ≈ 8 working days
```

Those are estimates, not commitments, and the two that can overrun are step 5
(the verdict call, its deadline, and fail-open behaviour) and step 2a (Office
and PDF edge cases). Everything else is bounded work.

**The cut line, in order of what to drop if time runs out.** ME4 is graded on
validated answers over a corpus, so the things that carry that must ship first:

| priority  | ships                      | why it cannot be cut            |
| --------- | -------------------------- | ------------------------------- |
| must      | steps 0, 1, 1b, 1c, 2, 2a  | provenance and the corpus       |
| must      | steps 3, 4, 5              | constraint and verification     |
| should    | step 2b (bulk + archives)  | the folder arrives as a zip     |
| should    | step 2c (OCR, then vision) | scanned pages are common        |
| cut first | step 2e (remote sources)   | the brief allows a local folder |
| cut next  | step 2d (audio)            | one file type among fifteen     |
| cut next  | video (stretch)            | already marked stretch          |
| never     | step 5's fail-open path    | a fact-checker that worsens an  |
|           |                            | answer is worse than none       |

**MVP, stated as a sentence:** *one command ingests the folder, the agent
answers only from it, names the document and page, and refuses when the answer
is not there.* That is steps 0–2a, 3, 4, and a minimal 5. Everything else is
additive.

Rationale: provenance before volume, volume before intelligence, constraint
before verification. Doing `verify.py` first would have nothing to verify
against.

The model work comes **early** despite being small, for one reason: the vision
probe decides whether §4.4 is "OCR plus a caption" or "OCR only", and that
changes what the image path in `ingest.py` has to be. Probe on day one, build to
the answer. As of 2026-11-30 the probe passes on both models (§3.5), so the
expected answer is "caption" — but the probe stays, because this exact
capability regressed twice in a quarter.

The `voice` model choice, by contrast, is **not** decided up front — it is decided
by the Step 6 bench re-run (§3.6), because a latency regression on the spoken
path is the one thing this project cannot absorb. Note that the bench needs
`fd-benchmark` **initialised**, which it is here (`57eaddb`, with `datasets/` at
30 MB and `datasets-dev/` at 2.4 MB) — verify with `git submodule status` before
trusting a run.

## 11. Risks

| Risk                          | Mitigation                                   |
| ----------------------------- | -------------------------------------------- |
| Pi 5 8 GB cannot run OCR +    | measure each; ingest is background and       |
| ASR + LLM concurrently        | one-shot, voice is the live path             |
| LibreOffice slow/heavy on ARM | **measured absent today**; detect, and       |
|                               | refuse with a sentence rather than degrade   |
|                               | silently. 8.0 GB free — installing it is a   |
|                               | deliberate trade, not a default              |
| Vision unavailable at all     | probe at startup, degrade to OCR, say so     |
| **`vision` advertised but     | probe by `prompt_eval_count` delta, not by   |
| silently drops images** —     | the capability string; a few-token delta     |
| #18527 shipped, fixed         | means dropped; re-probe each start. Verified |
| 09-19, regressed 09-25        | working 2026-11-30 (+184 / +263 tokens)      |
| Image input rejected by a     | it is the route, not the model (#17398:      |
| cloud model                   | `/v1/messages` refuses, `/api/chat` works);  |
|                               | WanDog uses `/v1/chat/completions`           |
| **Thinking is not actually    | `reasoning_effort: "none"` measured working; |
| off today** — `chat_template_ | `chat_template_kwargs` measured ignored      |
| kwargs` is a vLLM knob Ollama | (§3.3). On a tight `max_tokens` the turn     |
| ignores, so a non-stream turn | returns empty `content` — silence on voice   |
| can return empty `content`    |                                              |
| `deepseek-v4.1-flash` too     | bench decides (§3.6); split roles —          |
| slow for a spoken turn        | gemma4 for `voice`, deepseek for the rest.   |
|                               | Note `reasoning_effort:none` makes gemma4    |
|                               | *slower* (1.14 s vs 0.53 s): measure per role|
| Primary model retired from    | fallback model + circuit breaker (§3.2);     |
| the cloud catalogue           | Ollama publishes a lifecycle page            |
| Thinking-on verdict blows     | wall-clock deadline, fail open, free local   |
| the spoken deadline           | pass first                                   |
| Cost creep from vision over   | cap images per document, dedupe by sha256,   |
| a large corpus                | caption once at ingest                       |
| **A large upload fills the    | 200 MB cap, stream to disk, background       |
| disk** — 8.0 GB free          | ingest, per-document text cap, and refuse    |
|                               | before writing when free space < 2× the file |
| Ported `verify.py` too slow   | stage 1 deadline, free pass first, fail open |
| **Two ingest paths diverge**  | §4.0: one parser set feeding `local_search`; |
|                               | do not build a rival index                   |
| **Parsers installed in the    | §1 venv table: `local_search` runs under     |
| wrong venv** — a silent no-op | OnIt's interpreter; `doctor` reports which   |
|                               | venv each parser was found in                |
| Merge debt from `file-upload` | do not merge; port by hand — 16 commits of   |
|                               | unrelated dashboard work, not a conflict     |

## 12. Open questions for the user

1. **Settled by revision 2:** the vision model is
   `deepseek-v4.1-flash:cloud`, with `gemma4:31b-cloud` as fallback on the same
   endpoint. **Settled by measurement on 2026-11-30:** vision works on both
   (+184 and +263 prompt tokens on a 96×96 PNG, both answering correctly). The
   probe still runs each start, because #18527 regressed once after being fixed.
2. Is LibreOffice acceptable as a dependency on the Pi for legacy
   `.doc/.xls/.ppt`? Note the framing changed: it is **not installed**, so this
   is now "install ~56 packages / 116 MB on a Pi with 8.0 GB free" rather than
   "rely on what is there". `.xls` can be had for 100 KB via `xlrd`; `.doc` and
   `.ppt` are the ones that need the decision.
3. For Google Drive, is a public share link sufficient, or is OAuth needed?
4. Should `docs` mode be the hard default whenever a corpus exists, or should
   the user still be asked once?
5. **New, and the most consequential:** does the ME4 folder arrive as a **local
   directory** or from the network? §4.0 assumes local (`--ingest-dir` plus
   `MCP_DOCUMENTS_PATH`), and if that is right, §4.6 (remote sources) drops off
   the critical path entirely. If files can only arrive by URL, the fetch step
   moves into the must-ship list and the effort estimate grows.

---

## 13. What changed, revision by revision

### Revision 2 — the model layer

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

### Revision 3 — corrections and the missing section

| change                                   | where           | effort              |
| ---------------------------------------- | --------------- | ------------------- |
| **new §4.0: the retrieval path** — how   | §4.0            | small to write,     |
| a passage reaches the model; reuse       |                 | large to skip: it   |
| `MCP_DOCUMENTS_PATH` + `local_search`,   |                 | decides whether     |
| do not build a second index              |                 | §4.1 is one parser  |
|                                          |                 | or two              |
| **new: one eight-stage pipeline** for    | §4.1            | none — it is the    |
| every file, so "other file types" is     |                 | shape the code      |
| not eight special cases                  |                 | takes either way    |
| locator vocabulary reconciled with       | §4.1, §4.0      | small; do not       |
| `toolkit.py`'s emitters                  |                 | invent a third      |
| conflict claim deleted; hand-port argued | §1              | none — a doc fix    |
| on cost (16 unrelated commits)           |                 |                     |
| OnIt path and four line refs corrected   | §1              | none — a doc fix    |
| `verify.py` "coupled" claim retracted —  | §1, §7          | the port is cheaper |
| it is stdlib-only                        |                 | than budgeted       |
| venv placement table; `local_search`     | §1, §4.2        | **real work**: one  |
| runs under OnIt's interpreter, so the    |                 | venv, or install    |
| parsers must be in *that* venv           |                 | twice               |
| PyMuPDF/table claim retracted — OnIt     | §1, §4.2        | small; table        |
| has no table extractor                   |                 | extraction is new   |
| OCR and legacy Office measured absent,   | §4.2, §4.4, §9  | an install, not     |
| so both are install steps in step 0      |                 | a coding task       |
| thinking knob stated as measured, per    | §3.3, §11       | small, and it       |
| role, with the empty-`content` failure   |                 | fixes a live defect |
| vision recorded as verified working      | §3.5, §11       | none — a status     |
| 2026-11-30 (+184 / +263)                 |                 | update              |
| upload cap 1 GB → 200 MB, with the disk  | §4.7            | none — the number   |
| and Streamlit reality behind it          |                 | gets smaller        |
| acceptance floor 30 → 29 tests, with     | §2              | 1 h to fix the      |
| the known `test_tool_guidance` failure   |                 | 3-char shrink, or   |
|                                          |                 | record the failure  |
| `doctor` + `--ingest-dir` moved to step  | §9, §10         | 2 h, and it is the  |
| 0                                        |                 | best 2 h in plan    |
| effort estimates and an explicit cut     | §10             | none                |
| line with an MVP sentence                |                 |                     |
| exact tool-filter point named            | §5              | none — a doc fix    |
| (`agent.py:952`), plus the server-level  |                 |                     |
| option of not spawning the net profile   |                 |                     |
| stage-1 verification needs the retrieved | §7              | small, and without  |
| passages handed to it                    |                 | it §7 does nothing  |

The one thing that does **not** change: the pipeline, the VAD, the ASR, the TTS,
the jail, and the tool-removal enforcement. ME4 is still ME3 plus ingestion plus
constraint plus verification. The model swap buys the reading and the seeing; it
does not restructure the agent.

---

*Status: plan only. No code written, nothing committed. Branch `ME4` exists at
`81375660`, one commit ahead of `main` @ `0dee38e2`, holding this document and
nothing else.*
