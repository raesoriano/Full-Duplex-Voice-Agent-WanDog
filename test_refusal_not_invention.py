"""Refusal, not invention: the three defects that made a refusal impossible.

Every case here is an ABSENT fact -- something the corpus does not contain.
A retrieval tool that errors, or a page that comes back empty, does not make
the model refuse; it makes it answer from its own knowledge, which reads
exactly like a correct answer. So the thing under test is not "does the model
refuse" (that is prompt behaviour, measured separately by
probe-halluc/probe.py) but "does the pipeline hand the model a page it can
see is empty".

The three defects, in the order they were found:

1. ``llm.complete`` read ``tool_calls`` off the CHOICE instead of the MESSAGE.
   A pure tool-call reply (content "", no reasoning) therefore looked like an
   empty stream: the primary model tripped the breaker and every tool-using
   turn answered on the fallback. Verified by the body sent on the wire.

2. ``toolkit._displace_weaker`` compared ``_score_of(kept)`` -- the score of
   the page's SECOND item -- and then did ``kept = candidate``, replacing the
   whole page with one item. On the fused page, whose items are dicts, that
   raised KeyError: 1 inside cap_per_file, which ``_local_search_impl``
   caught and returned as ``{"error": "1", "status": "error"}``. So a query
   about an absent fact could come back as an ERROR rather than an empty page.

3. The local_search server module called ``toolkit.top_k_for_budget`` and
   ``toolkit.RESULT_BUDGET_CHARS`` while only importing NAMES from
   ``.toolkit`` -- so ``toolkit`` was never bound and EVERY local_search
   returned ``{"error": "name 'toolkit' is not defined"}``. That one is in the
   OnIt checkout and its CI patch, not in this repo; it is asserted here so a
   regression on either side is caught by the same test.

Run:  .venv/bin/python test_refusal_not_invention.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

FAILURES = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


# ---------------------------------------------------------------------------
# 1. llm.complete: a tool-call reply is not an empty stream
# ---------------------------------------------------------------------------
def test_tool_call_is_not_an_empty_stream() -> None:
    """The body/response pair that used to trip the breaker, replayed offline.

    No network: ``_post`` is replaced with a canned response whose shape is the
    one the endpoint actually returns (measured 2026-12-04: finish_reason
    "tool_calls", content "", tool_calls on message). The assertion is on the
    returned dict, which is what every caller reads.
    """
    print("\n1. a pure tool-call reply is an answer, not an empty stream")
    import llm

    canned = {
        "choices": [{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1", "index": 0, "type": "function",
                    "function": {"name": "local_search",
                                 "arguments": '{"query": "x"}'},
                }],
            },
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    calls = []

    def fake_post(url, body, key, timeout):
        calls.append(body)
        return canned

    original = llm._post
    llm._post = fake_post
    llm._breaker.record_ok()
    try:
        r = llm.complete([{"role": "user", "content": "q"}],
                         tools=[{"type": "function",
                                 "function": {"name": "local_search",
                                              "parameters": {"type": "object",
                                                             "properties": {}}}}],
                         max_tokens=100)
    finally:
        llm._post = original

    check("no fallback was taken", r["fell_back"] is False,
          f"model={r['model']}")
    check("one tool call was returned", len(r["tool_calls"]) == 1,
          str(r["tool_calls"])[:80])
    check("the call carries its name",
          (r["tool_calls"] or [{}])[0].get("function", {}).get("name")
          == "local_search")
    check("only the primary was called", len(calls) == 1, f"{len(calls)} post(s)")


# ---------------------------------------------------------------------------
# 2. cap_per_file / _displace_weaker: a page, never an error
# ---------------------------------------------------------------------------
def test_cap_per_file_returns_a_page() -> None:
    print("\n2. re-capping a fused page keeps the page")
    import importlib.util

    tk_path = _toolkit_path()
    spec = importlib.util.spec_from_file_location("toolkit_under_test", tk_path)
    tk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tk)

    # The shape mcp_server actually passes: result DICTS, descending score,
    # with the same file appearing three times (the trigger).
    fused = [
        {"file": "a.md", "score": 0.9, "text": "1"},
        {"file": "a.md", "score": 0.8, "text": "2"},
        {"file": "a.md", "score": 0.7, "text": "3"},
        {"file": "b.md", "score": 0.2, "text": "4"},
        {"file": "c.md", "score": 0.1, "text": "5"},
    ]
    try:
        page = tk.cap_per_file(fused, 3, lambda r: r["file"])
        err = ""
    except Exception as exc:                      # noqa: BLE001
        page, err = [], f"{type(exc).__name__}: {exc}"

    check("no exception", not err, err)
    check("a full page of 3", len(page) == 3, f"{len(page)}")
    # The cap holds here. This used to assert the opposite -- that a.md's
    # third chunk (0.7) takes b.md's slot (0.2), giving a,a,a -- and that is
    # the behaviour MAX_CHUNKS_PER_FILE exists to prevent. A dominant
    # document's chunks are the high-scoring ones by definition, so a rule
    # that lets a stronger deferred chunk override the cap restores the
    # failure: the catalogue README took the page and the file holding the
    # answer sat below the fold.
    #
    # What this case is really testing is that re-capping does not collapse
    # the page to one item or raise -- the KeyError: 1 that made "speed of
    # light" return {"error": "1"}. Size and a page, not a count per file.
    check("the page keeps its size", len(page) == 3,
          str([r["file"] for r in page]))
    check("the per-file cap holds",
          sum(1 for r in page if r["file"] == "a.md") == tk.MAX_CHUNKS_PER_FILE,
          str([r["file"] for r in page]))

    # The cap itself must still hold when no deferred chunk beats a kept one.
    capped = [
        {"file": "a.md", "score": 0.9, "text": "1"},
        {"file": "a.md", "score": 0.8, "text": "2"},
        {"file": "a.md", "score": 0.7, "text": "3"},
        {"file": "b.md", "score": 0.85, "text": "4"},
        {"file": "c.md", "score": 0.80, "text": "5"},
    ]
    page3 = tk.cap_per_file(capped, 3, lambda r: r["file"])
    check("with no stronger deferred chunk the cap holds",
          sum(1 for r in page3 if r["file"] == "a.md") == tk.MAX_CHUNKS_PER_FILE,
          str([r["file"] for r in page3]))

    # The other shape: (index, score) pairs from the index's own ranking.
    pairs = [(0, 3.0), (1, 2.0), (2, 1.0), (3, 0.9), (4, 0.5)]
    paths = {0: "a", 1: "a", 2: "a", 3: "b", 4: "c"}
    try:
        page2 = tk.cap_per_file(pairs, 3, lambda it: paths[it[0]])
        err2 = ""
    except Exception as exc:                      # noqa: BLE001
        page2, err2 = [], f"{type(exc).__name__}: {exc}"
    check("pairs: no exception", not err2, err2)
    check("pairs: a full page of 3", len(page2) == 3, str(page2))


# ---------------------------------------------------------------------------
# 3. the local_search server binds `toolkit`
# ---------------------------------------------------------------------------
def _toolkit_path() -> str:
    import config
    for parts in (("src",), ("onit",)):
        p = os.path.join(config.ONIT_REPO, *parts, "mcp", "servers", "tasks",
                         "local", "search", "toolkit.py")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"no toolkit.py under {config.ONIT_REPO}/src or /onit")


def test_local_search_server_binds_toolkit() -> None:
    """``toolkit.<name>`` is used, so the module must be imported, not its names."""
    print("\n3. the local_search server binds the toolkit module")
    import config
    for parts in (("src",), ("onit",)):
        p = os.path.join(config.ONIT_REPO, *parts, "mcp", "servers", "tasks",
                         "local", "search", "mcp_server.py")
        if os.path.exists(p):
            break
    else:
        check("mcp_server.py found", False, config.ONIT_REPO)
        return

    src = Path(p).read_text(encoding="utf-8")
    uses_module = "toolkit." in src
    binds_module = ("from . import toolkit" in src
                    or "\nimport toolkit" in src
                    or "    import toolkit" in src)
    check("uses toolkit.<name>", uses_module,
          "no toolkit. reference -- this test is stale")
    check("therefore binds the module", binds_module,
          "toolkit. is used but only names are imported")


# ---------------------------------------------------------------------------
# 4. an absent query is an empty page, not an error
# ---------------------------------------------------------------------------
def test_absent_query_is_an_empty_page() -> None:
    """End to end through the real server: the state a model must refuse from.

    Runs the live MCP server because the defect lived in the server, not in a
    library the test could import. Skips when the corpus is not there.
    """
    print("\n4. a question about nothing returns an empty page, not an error")
    import config
    corpus = config.MCP_DOCUMENTS_PATH
    if not corpus or not os.path.isdir(corpus):
        check("corpus present", False, f"{corpus!r} -- skipped, not failed")
        FAILURES.pop()          # a missing corpus is not a defect
        return

    script = r'''
import asyncio, json, sys
sys.path.insert(0, ".")
import config, mcp_bridge

ABSENT = ["speed of light on Mars", "tuition", "office hours",
          "Muller method", "Bairstow", "speed", "speed light", "of"]

async def main():
    servers = [mcp_bridge.OnItMCPServer(s["name"], s["module"], s.get("profile"))
               for s in config.MCP_SERVERS if s.get("profile") == "local"]
    b = mcp_bridge.ToolBridgeProcessor(servers)
    await b.discover()
    srv = b._tool_server["local_search"]
    out = {}
    for q in ABSENT:
        text = await srv.call_tool("local_search", {"query": q, "top_k": 3})
        try:
            payload = json.loads(text)
        except Exception:
            payload = {"status": "unparseable", "raw": text[:120]}
        out[q] = payload.get("status")
    for s in servers:
        await s.close()
    print(json.dumps(out))

asyncio.run(main())
'''
    try:
        res = subprocess.run([sys.executable, "-c", script], cwd=str(HERE),
                             capture_output=True, text=True, timeout=280)
    except subprocess.TimeoutExpired:
        check("server answered within 280s", False, "timed out")
        return

    line = ""
    for candidate in reversed((res.stdout or "").splitlines()):
        if candidate.strip().startswith("{"):
            line = candidate.strip()
            break
    if not line:
        check("server produced a status report", False,
              (res.stderr or res.stdout or "")[-200:])
        return
    statuses = json.loads(line)
    bad = {q: st for q, st in statuses.items() if st != "success"}
    check("every absent query is status=success", not bad, str(bad)[:200])
    check("the server was reached at all", bool(statuses), str(statuses)[:120])


# ---------------------------------------------------------------------------
# 5. an EMPTY corpus is an empty page, not an error
# ---------------------------------------------------------------------------
def test_empty_corpus_is_an_empty_page() -> None:
    """The state a Clear button leaves: no documents at all.

    Measured 2026-12-04 after clearing the session: every absent query came
    back ``{"error": "Search index is empty...", "status": "error"}``. The
    shape is the defect -- a model handed an error has nothing to refuse from,
    so it answers from its own weights. The probe caught it: "what is the
    speed of light on Mars" answered ``299,792,458 m/s`` with one tool call
    that errored.

    Two halves, because fixing only one leaves the failure in place:
      * the SERVER returns an empty page carrying ``indexed_documents: 0``;
      * the PROMPT says what that means, since a note alone was not enough --
        with the page fixed and the prompt not, B1 still answered from memory.

    Offline and fast: the server module is read as text, so this runs on a
    machine with no corpus and no network.
    """
    print("\n5. an empty corpus is an empty page, not an error")
    import config
    p = Path(config.ONIT_REPO) / "src/mcp/servers/tasks/local/search/mcp_server.py"
    if not p.is_file():
        check("mcp_server.py found", False, str(p))
        return
    src = p.read_text(encoding="utf-8")
    check("an empty corpus no longer returns status=error",
          '"error": "Search index is empty' not in src,
          "the empty-corpus branch still returns an error")
    check("it returns results: [] instead",
          '"results": []' in src and '"indexed_documents": 0' in src,
          "no empty page with a document count")
    check("the note says not to answer from memory",
          "Do not answer" in src and "own knowledge" in src,
          "the page does not say what an empty corpus means")

    import modes
    docs = modes.prompt_block(modes.MODE_DOCS, has_corpus=True).lower()
    check("docs mode explains an empty page",
          "indexed_documents" in docs and "no documents at all" in docs,
          "the prompt never mentions the empty-corpus case")
    check("docs mode forbids reciting a general fact",
          "however" in docs and "own knowledge" in docs,
          "nothing stops a well-known fact being recited")


# ---------------------------------------------------------------------------
# 5. hybrid mode is not a licence to answer from memory
# ---------------------------------------------------------------------------
def test_hybrid_prompt_forbids_unlabelled_recall() -> None:
    """The hybrid block must name the refusal, not only the web label.

    Measured 2026-12-04 on a freshly downloaded corpus: "what is the speed of
    light on Mars" in hybrid mode came back ``299,792,458 m/s`` with **zero
    tool calls** and no label. The model had not searched and had not fetched
    anything, so the answer was parametric memory presented as an answer about
    the user's documents -- the one failure a reader cannot detect.

    The old block said "only when the documents are silent may you use the
    web", which quietly licenses recall: nothing in it says the documents must
    be LOOKED AT first, and nothing says a memory is not a web result. So this
    asserts the three clauses that close it, in the block the model is given.
    """
    import modes
    block = modes.prompt_block(modes.MODE_HYBRID, has_corpus=True)
    low = block.lower()
    check("hybrid block exists", bool(block.strip()))
    check("it demands a search before 'silent'",
          "search the documents before" in low, "no look-first clause")
    check("it requires a web TOOL for a web claim",
          "did not call a web tool" in low, "recall still looks like the web")
    check("it names the refusal", "not in the files you gave me" in low,
          "no refusal sentence to fall back on")
    # And it must not have been pasted over docs mode, which is stricter.
    docs = modes.prompt_block(modes.MODE_DOCS, has_corpus=True).lower()
    check("docs mode keeps its own refusal clause",
          "not in the" in docs and "do not fill the gap" in docs)


def main() -> int:
    print("Refusal, not invention -- the pipeline must not hide an empty page")
    test_tool_call_is_not_an_empty_stream()
    test_cap_per_file_returns_a_page()
    test_local_search_server_binds_toolkit()
    test_absent_query_is_an_empty_page()
    test_empty_corpus_is_an_empty_page()
    test_hybrid_prompt_forbids_unlabelled_recall()

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} -- {', '.join(FAILURES)}")
        return 1
    print("PASSED: all checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
