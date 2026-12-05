# CI pins OnIt to a public commit, then applies this repo's own patch

`offline-tests.yml` clones [sibyl-oracles/onit](https://github.com/sibyl-oracles/onit)
at a pinned commit and runs WanDog's offline suite against it. Three of the
seventeen suites do not merely *use* OnIt, they assert properties of it:

| suite | what it needs from OnIt |
| -------------------------- | ------------------------------------------------ |
| `test_retrieval.py` | `LocalSearchIndex` that emits a per-chunk locator |
| `test_step0.py` | OnIt's stdio MCP servers, spawnable |
| `test_tool_parity.py` | the `@mcp.tool` inventory in `mcp_server.py` |

## Why a patch file exists at all

The locator and ranking work that `test_retrieval.py` and `me4_qa/run_qa.py`
depend on is **not in any public OnIt commit**. It lives in an uncommitted
working tree. Against the public pin, every chunk comes back with
`location: ""` and `test_retrieval.py` fails on twelve assertions that are all
the same assertion.

That is a true statement about public OnIt and a false one about this repo, so
CI applies the patch rather than skipping the suite or deleting the assertions.

## The pin is pre-rename on purpose

`mcp_bridge.py` spawns:

```
python -m src.mcp.servers.run --stdio --name ... --module tasks.tools
```

OnIt commit `7a5dfd5` renamed the package `src/` → `onit/`. So the pin is
`85d8163` (and the patch base, `11a70a2`), both from before the rename. **Bumping
`ONIT_COMMIT` past `7a5dfd5` is a code change to `mcp_bridge.py`, not a version
bump** — the `-m` target and the `toolkit.py` path in `test_retrieval.py` and
`me4_qa/run_qa.py` all change with it.

## What the patch contains

`onit-locators.patch` is the working-tree diff of
`src/mcp/servers/tasks/local/search/toolkit.py` at `11a70a2`, verbatim:

- a `location` field in the BM25 index, weighted `LOCATION_WEIGHT = 0.5`
- `## heading` lines become locators instead of being folded into the body
- `cap_per_file` displaces a weaker kept chunk with a stronger deferred one
- `_promote_named_locator` treats an explicit destination in the question
  (`slide 5`, `page 12`, `figure 4`) as a key rather than a topical hint
- `_explicit_locator` also reads a **sheet name** (`the Bisection sheet`) as
  that same kind of key
- `_locator_matches` is a boundary match, so `slide 5` does not match `slide 50`
- a promoted document opening carries **its own** score, instead of inheriting
  the score of the chunk that earned the document its rank
- `LOCATOR_PROMOTE = 10.0`, not 6.0

It applies cleanly to `11a70a2` (`git apply --check` verified) and **not** to
`85d8163` — the toolkit changed between them. The job therefore checks out
`11a70a2` when the patch is applied.

### The last three entries, and the measurement behind them

`me4_qa/run_qa.py` scores 36/38 before them and 38/38 after, on the 169-chunk
corpus the CI job builds. Both failures were retrieval, and both had a distinct
cause:

**Q13 — "Which of the Fixed-Point sheet's three problems fails to converge?"**
The promoted opening was appended *before* the chunk whose score it borrowed,
so on a tie it won. The deck's opening chunk is 48 characters
(`# 02 Roots of Equations.pptx` / `Roots of Equations`); it tied at 33.861 with
slide 28's convergence passage and took the slot. Scoring the opening on its
own text moves it to where it belongs.

**Q10 — "What tolerance and iteration cap do the Bisection sheet's tables use?"**
The deck's four method slides say "Set the tolerance and maximum iterations" and
contain no numbers; the workbook's Bisection sheet holds `tol 0.001` and
`max_iter 1000000`. BM25 ranked the deck slides first because they repeat the
question's words. The sheet name is the key, and `LOCATOR_PROMOTE` decides
whether it wins. Measured margin for the named sheet against the top-3 cut:

| LOCATOR_PROMOTE | 169-chunk CI corpus | 395-chunk local corpus |
| --------------- | ------------------- | ---------------------- |
| 6.0 | −0.262 fail | (not run) |
| 8.0 | +1.610 pass | −0.432 **fail** |
| 10.0 | +3.610 pass | +1.387 pass |
| 12.0 | +5.610 pass | (not run) |

8.0 passes the corpus CI builds and fails the larger one a developer has
locally, so 10.0 is the first value with headroom on both.

## `onit-empty-corpus.patch` -- an empty corpus is an empty page

Applied **third**, after `onit-tables.patch`, to the same `11a70a2` checkout.
One hunk in `local/search/mcp_server.py`.

With no documents indexed, `local_search` returned

    {"error": "Search index is empty. Run index_documents first, ...",
     "status": "error"}

The **shape** is the defect, not the message. A model handed an error has
nothing to refuse *from*, so it answers from its own weights, and that answer
is indistinguishable from one found in a file. Measured on a cleared session --
the state the Clear button leaves -- "what is the speed of light on Mars"
answered `299,792,458 m/s` after one tool call that errored.

The patch returns the shape a corpus with no matching chunk already returns
(`results: []`, `status: success`) plus `indexed_documents: 0` and a `note`, so
"you gave me nothing" is distinguishable from "your files do not say". The
prompt half lives in this repo (`modes.py`, `_PROMPT_DOCS`): the page alone was
not enough -- with the server fixed and the prompt not, the same question still
answered from memory.

`test_refusal_not_invention.py` asserts both halves offline.

## `onit-page-cap.patch` -- the page cap holds, and displacement cannot break it

Applied **fourth**, after `onit-empty-corpus.patch`, to the same `11a70a2`
checkout. One helper and one guard in `local/search/toolkit.py`.

`MAX_CHUNKS_PER_FILE` exists for one measured failure: a corpus README that
catalogues every file mentions every topic in a hundred chunks, so it took
nearly the whole page and the document holding the answer sat below the fold.

The cap counts correctly, but `_displace_weaker` -- added so a weak match from
an unrelated file cannot outrank the right page of the right file -- let a
capped-out chunk take a slot **the cap had not granted**:

    items = [(a.pdf, 10.0), (a.pdf, 9.0), (a.pdf, 8.5), (b.pdf, 3.0)]
    cap_per_file(items, 3)   ->  a, a, a     (should be a, a, b)

That cannot be right, and the reason is worth stating: a dominant document's
chunks are *always* the higher-scoring ones -- that is what makes it dominant
-- so "a stronger deferred chunk may displace a weaker one" reinstates exactly
the behaviour the cap was added to stop. Displacement still earns its place: it
decides **which** chunks survive when the cap allows a slot. It just cannot
create one.

The guard skips a candidate whose document already holds its share
(`_count_from(kept, cand_path, file_of) >= MAX_CHUNKS_PER_FILE`), leaving the
swap loop otherwise untouched. `test_retrieval.py::test_cap_displacement`
asserts all four cases; the fix is the same one in local OnIt `bf9d568`, which
is not pushed upstream.

## When this file can be deleted

Once **all four** patches' work is committed to OnIt upstream:

1. bump `ONIT_COMMIT` to that commit,
2. delete the "apply the patch" step from the workflow,
3. delete this directory.

They are four separate pieces of work and may land separately, so the honest
version of this is per patch: the day `onit-page-cap` lands upstream, delete
its two `git apply` lines and keep the rest. Until then each is the only way CI
can test retrieval against the checkout this laptop actually runs.

Until then it is the only way CI can test retrieval without testing a checkout
that is not what this laptop runs.

## `onit-tables.patch` -- the four readers that are not ranked retrieval

Applied **after** `onit-locators.patch`, to the same `11a70a2` checkout, because
both touch `local/search/mcp_server.py`. It adds one module and four tools:

| file | what |
| ----------------------------------------- | ---------------------------------------------- |
| `local/search/tables.py` (new) | `run_sql`'s guard + connection, the AST symbol scan, and the section/range reader |
| `local/search/mcp_server.py` | `_result_budget`, the three implementations, the three registrations |
| `tasks/tools/mcp_server.py` | the same three tools on the consolidated server WanDog spawns |

`test_tool_parity.py` lists the three names in `EXPECTED`, so a checkout without
this patch fails parity loudly instead of silently serving fourteen tools.

Why the tools exist, in one line each:

* `run_sql` -- a spreadsheet ingested as text cannot answer "which iteration
  first comes under tol": the answer is a comparison across a column, and no
  chunk contains it. The ingester writes `tables.sqlite3` beside the markdown,
  one table per (sheet, column band). Read-only in three layers: a statement
  guard, `mode=ro`, and `PRAGMA query_only`.
* `find_symbol` -- `grep` answers "where is this name used"; a symbol table
  answers "where is it defined" with a line range, a signature and a docstring.
* `read_document` -- retrieval names a document; this reads it whole, by
  section (`## page 12`, `## sheet Bisection`) or by offset range. A read that
  is cut says where it stopped and carries `next_start`, which is the
  difference between a partial answer and a wrong one.
* `document_coverage` -- "which DOCUMENTS mention X", which `local_search`
  cannot answer at any `top_k`: it ranks passages, and a passage belongs to one
  file. Measured on the 169-chunk CI corpus, `top_k=4` for "which documents
  mention Bisection" returns four chunks from the deck and never names the
  workbook, which holds four mentions and a Bisection sheet. Coverage answers
  from `graph.sqlite3`, written at ingest time, as a set with counts and
  locators. `depth=1` adds a recursive walk over co-occurrence edges.

The budget is read from `WANDOG_MCP_MODEL_RESULT_CHARS`, which
`mcp_bridge.py` now sets in the spawned server's environment, so a page cannot
be sized to one number and cut at another.
