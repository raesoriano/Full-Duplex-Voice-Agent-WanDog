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

The locator work in `test_retrieval.py` (heading split, `LOCATION_WEIGHT`, the
locator BM25 field) is **not in any public OnIt commit**. It lives in an
uncommitted working tree. Against the public pin, `test_retrieval.py` fails on
twelve assertions that are all the same assertion: every chunk comes back with
`location: ""`.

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

It applies cleanly to `11a70a2` (`git apply --check` verified) and **not** to
`85d8163` — the toolkit changed between them. The job therefore checks out
`11a70a2` when the patch is applied.

## When this file can be deleted

Once the locator work is committed to OnIt upstream:

1. bump `ONIT_COMMIT` to that commit,
2. delete the "apply the patch" step from the workflow,
3. delete this directory.

Until then it is the only way CI can test retrieval without testing a checkout
that is not what this laptop runs.
