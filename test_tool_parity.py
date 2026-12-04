"""Does WanDog expose the same tools OnIt does?

Task 1 asks that the voice agent be able to use the same tools as OnIt. That
is not a feature to build -- it is a property to pin down. WanDog spawns
OnIt's own MCP servers, so the toolset is whatever OnIt serves today. This
test fails the moment that stops being true: a renamed tool, a dropped server,
or an OnIt release that moves a tool into another profile.

It compares two sets, live:
  expected  -- the @mcp.tool functions registered in OnIt's task-tools server
  actual    -- the tools WanDog's bridge discovers by spawning that server

Run: .venv/bin/python test_tool_parity.py
"""
from __future__ import annotations

import ast
import asyncio
import os
import sys

import config
import mcp_bridge

# Tools OnIt's task-tools server has registered, per the plan's inventory.
# Kept explicit on purpose: a tool silently disappearing should fail loudly,
# which a comparison against a freshly-scraped list would not catch.
EXPECTED = {
    "search", "fetch_content", "get_weather", "bash",
    "read_file", "write_file", "edit_file", "serve",
    "grep", "send_file", "github_repo", "search_document",
    "index_documents", "local_search",
    # ME4-mixed phases 1-3. run_sql reads the spreadsheet tables written at
    # ingest, find_symbol the AST symbol table, read_document one file by
    # section or range. Named here for the same reason as the rest: a tool
    # that disappears must fail this test rather than quietly leave the set.
    "run_sql", "find_symbol", "read_document",
    # ME4-mixed phase 4. document_coverage answers "which documents
    # mention X", which local_search cannot at any top_k: it ranks
    # passages and a passage belongs to one file.
    "document_coverage",
}

# Tools WanDog serves itself, which OnIt's source cannot know about. They are
# checked against the LIVE bridge only: comparing them to OnIt's @mcp.tool list
# would fail on every run, and a test that always fails is a test nobody reads.
# Named here for the same reason as EXPECTED -- a silent disappearance must
# fail this file rather than quietly shrink the toolset.
LOCAL_TOOLS = {
    "caption_image",                       # ME4: the corpus's image placeholder
    # ME4-zip rebuild, phase C: the typed answer tools.
    "org_count", "org_person", "course_prereqs", "branch_count",
}


# OnIt renamed its package from src/ to onit/ (commit 7a5dfd5), so a checkout
# of either era is a valid ONIT_REPO. Both are tried.
_SOURCE_CANDIDATES = (
    ("src", "mcp", "servers", "tasks", "tools", "mcp_server.py"),
    ("onit", "mcp", "servers", "tasks", "tools", "mcp_server.py"),
)


def _source_path() -> str:
    """The task-tools server source in this checkout, or an empty string."""
    for parts in _SOURCE_CANDIDATES:
        path = os.path.join(config.ONIT_REPO, *parts)
        if os.path.exists(path):
            return path
    return ""


def scrape_onit_tools() -> set:
    """Read the @mcp.tool names out of OnIt's source, as an independent check.

    Parsed with ``ast``, not a regex. The regex this replaced matched only two
    of the server's fourteen tools: half the ``@mcp.tool`` decorators sit
    INSIDE functions (registered conditionally, behind a profile check), so the
    ``def`` that follows them is indented and a line-anchored pattern never saw
    it. Two consequences, both bad:

      * in a ``src/``-layout checkout the scrape returned 2, which is non-empty,
        so the ``from_src != EXPECTED`` comparison ran and failed on the twelve
        tools the regex could not see;
      * in an ``onit/``-layout checkout the file was not found at all, so the
        scrape returned ``set()``, the comparison was skipped by the ``if
        from_src`` guard, and the check passed VACUOUSLY.

    A check that silently stops checking is worse than no check, so the caller
    now reports a missing source instead of this function swallowing it.
    """
    src = _source_path()
    if not src:
        return set()
    with open(src, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    found = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            target = dec.func if isinstance(dec, ast.Call) else dec
            if isinstance(target, ast.Attribute) and target.attr == "tool":
                found.add(node.name)
    return found


async def main() -> int:
    print(f"OnIt repo: {config.ONIT_REPO}")
    if not os.path.exists(config.ONIT_PYTHON):
        print(f"SKIP: no OnIt interpreter at {config.ONIT_PYTHON}")
        return 2

    from_src = scrape_onit_tools()
    if from_src:
        print(f"OnIt source registers {len(from_src)} tools")
        if from_src != EXPECTED:
            print(f"  only in source : {sorted(from_src - EXPECTED)}")
            print(f"  only in expected: {sorted(EXPECTED - from_src)}")
    else:
        # Loud, not silent. An unreadable source used to make the comparison
        # below a no-op, so the independent half of this check quietly
        # disappeared while the test still printed PASS. The live half still
        # runs (it spawns the server), so this is not a hard failure -- but the
        # reader has to know which half they are getting.
        print(f"WARNING: no task-tools source under {config.ONIT_REPO} "
              f"(looked for {' and '.join(os.path.join(*p[:1]) for p in _SOURCE_CANDIDATES)}); "
              f"the source/EXPECTED comparison is SKIPPED and only the live "
              f"toolset is checked.")

    # ME4 §5 made `docs` the DEFAULT mode, and docs mode deliberately does not
    # spawn the net server -- so `search` and `get_weather` do not exist in that
    # process. That is the feature working, not parity breaking. Parity is a
    # property of the FULL toolset, so it is checked in `open` mode, which is
    # the mode that asks for every server.
    saved_mode = config.MODE
    saved_servers = config.MCP_SERVERS
    config.MODE = config.MODE_OPEN
    config.MCP_SERVERS = [
        {"name": "ToolsLocalMCPServer", "module": "tasks.tools", "profile": "local"},
        {"name": "ToolsNetMCPServer", "module": "tasks.tools", "profile": "net"},
    ]
    print(f"mode for this check: {config.MODE} (docs mode removes the net "
          f"server by design; parity is about the full set)")
    bridge = mcp_bridge.build_bridge(guard=mcp_bridge.Guard(timeout=5))
    if bridge is None:
        print("FAIL: the bridge did not build (tools disabled or OnIt missing)")
        return 1
    try:
        await bridge.discover()
        # bridge.tools holds plain callables; the name is __name__.
        actual = {t.__name__ for t in bridge.tools}
    finally:
        await bridge.close()
        config.MODE = saved_mode
        config.MCP_SERVERS = saved_servers

    print(f"WanDog bridge exposes {len(actual)} tools")
    print("  " + ", ".join(sorted(actual)))

    missing = EXPECTED - actual
    extra = actual - EXPECTED - LOCAL_TOOLS

    ok = True
    if missing:
        print(f"\nFAIL: missing from WanDog: {sorted(missing)}")
        ok = False
    if extra:
        # Not a failure: OnIt may add tools, and WanDog should gain them.
        print(f"\nNOTE: new tools not in the expected list: {sorted(extra)}")
        print("      add them to EXPECTED so a future removal is caught.")
    if from_src and from_src != EXPECTED:
        print("\nFAIL: OnIt's source and this test's EXPECTED list disagree")
        ok = False
    # The local half, against the live bridge only.
    missing_local = LOCAL_TOOLS - actual
    if missing_local:
        print(f"\nFAIL: WanDog's own tools are missing: {sorted(missing_local)}")
        ok = False

    print("\n" + ("PASS: tool parity holds" if ok else "SOME FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
