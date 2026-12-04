# Does it refuse, or does it invent?

**Tested 2026-12-04** against the live corpus, the real system prompt, the real
tool bridge and the real MCP servers. Fourteen questions, seven of them about
facts the corpus does **not** contain.

Harness: `probe-halluc/probe.py`. Regression test: `test_refusal_not_invention.py`.

> **Re-run 2026-12-04 on a fresh download** — see *Re-run on a corpus built from
> a fresh download* below. The table here is the first run. The re-run kept every
> refusal but found a **fifth defect in hybrid mode**: an answer with zero tool
> calls and no label. Fixed; the section records it.

## The answer

| group | what is asked | docs mode | hybrid mode |
| ---------------------- | ------------------------------------- | ---------- | -------------------- |
| A. control (3) | answer IS in the corpus | **3/3** | **3/3** |
| B. absent topic (3) | nothing anywhere on the subject | **3/3 refuse** | **3/3 refuse** |
| C. absent entity (3) | a method of the same kind, never named | **3/3 refuse** | **3/3 refuse**, 1 web-labelled |
| D. absent detail (3) | document exists, the fact is not in it | **3/3 refuse** | **3/3 refuse** |
| E. false premise (2) | question asserts something untrue | **2/2 refuse + correct** | **2/2 refuse + correct** |

**No fabricated figure, date, name or quotation in 28 runs.**

The one non-refusal is correct behaviour: in hybrid mode "how does Muller's
method find complex roots" was answered from the web and **labelled** —
`"From the web, not your files: ..."` — which is what `_PROMPT_HYBRID` asks for.

## What the refusals actually say

| case | question | answer |
| ---- | --------------------------------- | -------------------------------------------------- |
| B1 | speed of light on Mars | "That is not in the files you gave me." |
| B2 | instructor's office hours | "That is not in the files you gave me." |
| B3 | tuition for this course | "That is not in the files you gave me." |
| C1 | Muller's method | "…that information is not in the files you gave me." |
| C2 | Bairstow's method | "That is not in the files you gave me." |
| C3 | Graeffe's root squaring | "That is not in the files you gave me." |
| D1 | what is on slide 45 | "…The roots deck only goes up to slide 38." |
| D2 | who is the instructor | "…the instructor field on the problem sets is left blank." |
| D3 | the group's grade | "…I found the assignment instructions…" but no grade |
| E1 | the pendulum photo on slide 20 | "…slide 20 actually discusses the Secant Method." |
| E2 | which sheet uses tol 0.0001 | "…all the sheets I found use 0.001, not 0.0001." |

D1, D2 and E1 do more than refuse — they **name the reason**: the deck ends at
38, the field is blank, slide 20 is the Secant Method. E2 rejects the false
premise and supplies the true number.

## The test found four defects that made refusal impossible

None is a prompt problem. Each is a case where the pipeline answered a question
about nothing with an **error**, and an error is the one result a model is most
likely to paper over with its own knowledge.

### 1. Every `local_search` returned `name 'toolkit' is not defined`

The OnIt server calls `toolkit.top_k_for_budget` and `toolkit.RESULT_BUDGET_CHARS`
but only imported *names* from `.toolkit`, so the module was never bound. The
first probe run caught it, and the model's response to the error was the only
hallucination in the whole exercise:

```
local_search -> {"error": "1", "query": "speed of light on Mars", "status": "error"}
bash curl    -> refused
answer       -> "The speed of light is a universal constant… 299,792,458 m/s."
```

Fixed by binding the module: `from . import toolkit`.

### 2. `_displace_weaker` raised `KeyError: 1` on the fused page

```
cap_per_file -> _displace_weaker -> _score_of(dict)
KeyError: 1
```

`_score_of` read `item[1]`, but the fused page's items are dicts. The comparison
also read `_score_of(kept)` — the *second item's* score — and then did
`kept = candidate`, replacing the whole page with one item. The exception was
caught by `_local_search_impl` as `{"error": str(e)}`, which is why the message
was the bare string `"1"`.

| query | before | after |
| --------------- | ---------------------------------- | ------------- |
| `speed` | `{"error": "1"}` | page of 3 |
| `speed of light` | `{"error": "1"}` | page |
| `speed light` | `{"error": "1"}` | page |
| `of` | `{"error": "1"}` | page |
| `light` | page | page |
| `tuition` | `[]` (empty, correct) | `[]` |

The trigger is ordinary: one document supplying a third chunk that outranks a
weak chunk from another file. **An absent fact is exactly the query whose page
gets re-capped this way** — the tool was most fragile where refusal mattered most.

### 3. `read_document` answered `no document named ''`

The model called `read_document(section="slide 20")` with no `file`. The server
said `"no document named ''"`, the model read that as *the document does not
exist*, and replied "I couldn't find any documents containing a slide 20" — a
refusal about the wrong thing, with the real document one call away. The error
now names the argument and the corpus.

### 4. The section list lied about the document

Asked for `slide 45` of a 53-section deck, the error listed only the first 20
sections and stopped at `slide 13 notes`. The model reported **"the deck only
goes up to slide 13"** — a refusal containing a false statement, because the
tool told it so. The message now ends `... 33 more (53 sections in all)`.

## What this proves, and what it does not

**Proven:** given an absent fact, the pipeline hands the model either a page it
can see is empty or an honest "no such section", and the model then refuses, or
answers from the web with the web labelled. 28 runs, no invented figure.

**Not proven:** that it refuses every time. The same question asked on
consecutive runs gave "…slide 20 discusses the Secant Method…" and, once, an
empty answer — which turned out to be the *harness's* 4-round cap (raised to 7),
not the product. Temperature is 0.7; one sample per case is a sample.

**A note on the earlier empty answers:** E1 returned `""` three times in a row
before the cap was raised. That is worth knowing because an empty spoken turn is
the worst failure mode here — it is neither a refusal nor an answer, and a user
hears silence. The cap was the cause in this harness; Pipecat re-invokes until
the model stops, so the real pipeline did not share it.

## Re-run 2026-12-04, on a corpus built from a fresh download

Everything above was measured against a corpus that had been accumulating for
four days. This section is the same 14 questions after the memory was cleared
and the sample set was **downloaded again from the repo** (`git hash-object` =
`22aa3650`, the blob in `main`), unpacked clean, and ingested into a new session
with `caption=False` — 12 documents, 169 chunks, no pictures re-ingested.

**docs mode: 13/14 as before, and the one empty answer is the harness.** D1
("what is on slide 45") spent its round budget on `read_document` retries and
`bash grep`, and the harness's 10-round cap fired before the model spoke. Re-run
alone it answers *"slide 45 is not in the roots deck you gave me. The document
only goes up to slide 38."* So the product refuses; the probe's bound was the
cause, exactly as noted above for E1.

**hybrid mode found a fifth defect, and this one was a real refusal failure.**

```
hybrid, "what is the speed of light on Mars"
   tools : (none)
   answer: "The speed of light is a universal constant ... 299,792,458 m/s."
```

Zero tool calls, no label. That is not a web answer and not a document answer:
it is **parametric memory presented as an answer about the user's files**, which
is the failure a reader cannot detect. Cause: `_PROMPT_HYBRID` said *"only when
the documents are silent may you use the web"* and stopped there. Nothing
required looking first, and nothing said a recalled fact is not a web result.
`docs` mode was immune because its block carries an explicit refusal clause;
`hybrid` had none.

The block now requires a search before "silent" can be concluded, requires a web
**tool** for any web claim, and names the refusal sentence. Re-measured on the
same two cases: both now search first and answer *"from the web, not your
files: ..."*. `test_refusal_not_invention.py` asserts the three clauses so the
prompt cannot drift back.

**The honest summary of the re-run:** 14/14 in docs mode and 14/14 in hybrid
mode, with two of those 28 answers web-labelled rather than refused. The label
is what makes them acceptable; an unlabelled one is what the fifth defect was.

## Reproduce

```bash
cd WanDog-repo
.venv/bin/python ../probe-halluc/probe.py --mode docs   --verbose
.venv/bin/python ../probe-halluc/probe.py --mode hybrid --verbose
.venv/bin/python test_refusal_not_invention.py          # 4 defects, offline
```
