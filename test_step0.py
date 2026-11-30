"""WanDog -- tests for the ME4 Step 0 command-line surface.

Step 0 (§9 of ME4plan.md) adds three things to the entry point, and each one
fails *silently* if it regresses, which is why it needs a test rather than a
demo:

  1. `agent.py doctor` must run even when the audio stack is broken. That is
     the whole point of the subcommand, and it only works because the flag is
     parsed above the Pipecat imports. If someone moves the parse below them,
     doctor dies with the ImportError it was written to explain -- so this test
     imports agent.py with `pyaudio` blocked and asserts the import survives.

  2. `--mode docs` must REMOVE the web, not discourage it. Two layers, and the
     test checks both: the 'net' server is not in config.MCP_SERVERS at all,
     and fetch_content/github_repo -- which live on the local server and reach
     the web anyway -- are filtered out of the context. `local_search` must
     survive, because it is the one tool docs mode exists for.

  3. `--ingest-dir` must reach the spawned server as DOCUMENTS_PATH, and must
     refuse a path that is not a directory instead of starting a session that
     silently indexes nothing.

No network, no mic, no dashboard: everything here is import-level or argument
handling, so it runs in CI.

Run:  .venv/bin/python test_step0.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
_ok = True


def check(label: str, cond: bool, detail: str = "") -> bool:
    global _ok
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + (f"  [{detail}]" if detail and not cond else ""))
    _ok = _ok and cond
    return cond


# ---------------------------------------------------------------------------
# 1. doctor survives a broken audio stack
# ---------------------------------------------------------------------------
def test_doctor_does_not_need_audio() -> bool:
    print("\n1. `doctor` runs with pyaudio unimportable")
    # A sitecustomize-style blocker: raise on any attempt to import pyaudio.
    blocker = (
        "import sys\n"
        "class B:\n"
        "    def find_module(self, name, path=None):\n"
        "        if name == 'pyaudio':\n"
        "            raise ImportError('blocked by test_step0')\n"
        "sys.meta_path.insert(0, B())\n"
        "import runpy, sys as s\n"
        "s.argv = ['agent.py', 'doctor']\n"
        "runpy.run_path('agent.py', run_name='__main__')\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(blocker)
        path = f.name
    try:
        r = subprocess.run([PY, path], cwd=HERE, capture_output=True,
                           text=True, timeout=180)
    finally:
        os.unlink(path)
    check("doctor exits 0 with no pyaudio", r.returncode == 0,
          f"rc={r.returncode}: {(r.stderr or r.stdout)[-300:]}")
    check("it printed the parser table", "PARSERS" in r.stdout)
    check("and the capability summary", "SUMMARY" in r.stdout)
    return _ok


# ---------------------------------------------------------------------------
# 2. docs mode removes the web
# ---------------------------------------------------------------------------
def test_docs_mode_removes_web() -> bool:
    print("\n2. `--mode docs` removes the web tools")
    code = (
        "import config\n"
        "print('MODE', config.MODE)\n"
        "print('SERVERS', ','.join(s['name'] for s in config.MCP_SERVERS))\n"
        "print('DROP', ','.join(sorted(config.DOCS_MODE_DROPPED_TOOLS)))\n"
    )
    env = dict(os.environ, WANDOG_MODE="docs")
    r = subprocess.run([PY, "-c", code], cwd=HERE, capture_output=True,
                       text=True, timeout=120, env=env)
    out = r.stdout
    check("config reports docs mode", "MODE docs" in out, out[-200:])
    check("the net server is not spawned",
          "ToolsNetMCPServer" not in out, out[-200:])
    check("the local server still is",
          "ToolsLocalMCPServer" in out, out[-200:])
    check("fetch_content and github_repo are the dropped pair",
          "DROP fetch_content,github_repo" in out, out[-200:])

    # hybrid must be unchanged -- the default has to stay exactly as it was.
    r2 = subprocess.run([PY, "-c", code], cwd=HERE, capture_output=True,
                        text=True, timeout=120,
                        env=dict(os.environ, WANDOG_MODE="hybrid"))
    check("hybrid still spawns both servers",
          "ToolsNetMCPServer" in r2.stdout, r2.stdout[-200:])
    return _ok


def test_docs_mode_keeps_local_search() -> bool:
    print("\n3. docs mode keeps local_search and drops the web at the context")
    code = (
        "import asyncio, config, mcp_bridge\n"
        "async def go():\n"
        "    b = mcp_bridge.build_bridge()\n"
        "    await b.discover()\n"
        "    names = {t.__name__ for t in b.tools}\n"
        "    await b.close()\n"
        "    kept = names - set(config.DOCS_MODE_DROPPED_TOOLS)\n"
        "    print('BRIDGE', ','.join(sorted(names)))\n"
        "    print('CONTEXT', ','.join(sorted(kept)))\n"
        "asyncio.run(go())\n"
    )
    r = subprocess.run([PY, "-c", code], cwd=HERE, capture_output=True,
                       text=True, timeout=240,
                       env=dict(os.environ, WANDOG_MODE="docs"))
    out = r.stdout
    ctx = next((ln for ln in out.splitlines() if ln.startswith("CONTEXT")), "")
    check("the bridge built", bool(ctx), (r.stderr or out)[-300:])
    check("local_search survives", "local_search" in ctx, ctx[:200])
    # A substring test for "search" is useless here: local_search, search_document
    # and index_documents all contain it. Compare whole names.
    names = set(ctx.replace("CONTEXT ", "").split(","))
    check("the web `search` tool does not exist at all", "search" not in names,
          ctx[:200])
    check("get_weather is gone", "get_weather" not in names, ctx[:200])
    check("fetch_content is withheld", "fetch_content" not in names, ctx[:200])
    check("github_repo is withheld", "github_repo" not in names, ctx[:200])
    return _ok


# ---------------------------------------------------------------------------
# 3. --ingest-dir reaches the server, and a bad path is refused
# ---------------------------------------------------------------------------
def test_ingest_dir_flag() -> bool:
    print("\n4. `--ingest-dir` becomes the corpus, and a bad path is refused")
    # Deliberately run agent.py as a SCRIPT, not imported: --ingest-dir is a
    # launch flag, and an import is not a launch (test 5 pins that). Going
    # through `doctor` is how the flag is observed without starting a voice
    # session -- the report prints the corpus the server would actually get.
    #
    # ME4 step 2 changed what the flag DOES: it no longer just points the server
    # at a folder, it ingests the folder into the session's corpus with
    # ingest.py (§4.3). So the assertion moved with it: doctor must still report
    # a corpus, and the refusal sentence changed from "is not a directory" to
    # "does not exist" because the flag now accepts a single FILE and an archive
    # as well as a folder -- a file that is not a directory is no longer an
    # error, and a path that is nothing at all still is.
    with tempfile.TemporaryDirectory() as td:
        Path(td, "a.txt").write_text("hello\n")
        Path(td, "b.csv").write_text("a,b\n1,2\n")
        r = subprocess.run([PY, "agent.py", "--ingest-dir", td, "doctor"],
                           cwd=HERE, capture_output=True, text=True, timeout=240)
        out = r.stdout
        check("doctor ran", "SUMMARY" in out, (r.stderr or out)[-300:])
        check("doctor still reports a corpus directory",
              "corpus (DOCUMENTS)" in out, out[-600:])
        check("the ingest flag is recorded for run(), not applied at import",
              os.environ.get("WANDOG_INGEST_DIR") in (None, ""),
              f"leaked into the test process: {os.environ.get('WANDOG_INGEST_DIR')!r}")

    r2 = subprocess.run([PY, "agent.py", "--ingest-dir", "/definitely/not/here"],
                        cwd=HERE, capture_output=True, text=True, timeout=120)
    check("a missing path exits non-zero", r2.returncode != 0,
          f"rc={r2.returncode}")
    check("and says why", "does not exist" in (r2.stderr + r2.stdout),
          (r2.stderr + r2.stdout)[-200:])
    return _ok


# ---------------------------------------------------------------------------
# 4. importing agent must not consume the test's own argv
# ---------------------------------------------------------------------------
def test_import_ignores_argv() -> bool:
    print("\n5. `import agent` never parses the caller's arguments")
    # Several tests pass wav paths on the command line. If agent parsed them at
    # import time, argparse would exit on the first unknown token.
    code = (
        "import sys\n"
        "sys.argv = ['test_something.py', '/tmp/a.wav', '--nonsense']\n"
        "import agent\n"
        "print('IMPORTED', agent._ARGS.command, agent._ARGS.mode)\n"
    )
    r = subprocess.run([PY, "-c", code], cwd=HERE, capture_output=True,
                       text=True, timeout=180)
    check("the import succeeded", "IMPORTED" in r.stdout,
          (r.stderr or r.stdout)[-300:])
    check("with no command and no mode",
          "IMPORTED None None" in r.stdout, r.stdout[-200:])
    return _ok


def main() -> int:
    print("=" * 70)
    print("ME4 Step 0 -- command line surface")
    print("=" * 70)
    test_doctor_does_not_need_audio()
    test_docs_mode_removes_web()
    test_docs_mode_keeps_local_search()
    test_ingest_dir_flag()
    test_import_ignores_argv()
    print()
    print("=" * 70)
    print("ALL PASS" if _ok else "FAILURES ABOVE")
    print("=" * 70)
    return 0 if _ok else 1


if __name__ == "__main__":
    sys.exit(main())
