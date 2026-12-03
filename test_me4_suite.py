"""WanDog -- the offline suite, collected by pytest (ME4 §8).

The repo has ~20 standalone test scripts. They work, and the day-of runner
(``run_offline_tests.sh``) depends on them. Rewriting them as pytest functions
would throw away the PASS/FAIL output that made them useful on the Pi, and
copying the assertions here would create two sources of truth that drift.

So this file is a bridge, not a rewrite. But a bridge has to know what it is
bridging, and the scripts come in two shapes:

  **Entry-point scripts** -- ``test_ingest.py``, ``test_verify.py``,
  ``test_retrieval.py`` and friends. They define ``test_*`` functions and a
  ``main()`` that calls them in the right order with the right fixtures (a
  temp corpus, a loaded toolkit), then ``raise SystemExit``. Calling their
  ``test_*`` functions from here would break on the fixture arguments and lose
  the ordering, so each is run as a SUBPROCESS through its own entry point. The
  exit code is the verdict, exactly as ``run_offline_tests.sh`` reads it.

  **Pytest-style modules** -- ``test_eventbus.py``, ``test_clock.py``,
  ``test_turn_context.py``. No ``main()``, no ``__main__`` block: bare
  ``test_*`` functions meant to be collected. A subprocess run of one of these
  exits 0 having done NOTHING, which is the worst kind of green. So these are
  called in-process, in definition order, with ``asyncio.run`` for the async
  ones.

That distinction is the whole point of the file. The old runner treated both
shapes the same way and reported 14/14 PASS while six of those files ran no
assertions at all -- ``test_tool_parity.py`` and ``test_tool_result.py`` among
them. A suite that cannot tell "passed" from "did not run" is not a suite.

Run:  .venv/bin/python -m pytest -m "not hardware"
"""

from __future__ import annotations

import ast
import asyncio
import importlib
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# The offline set, in the plan's order: readiness, then ingestion, then
# retrieval, then the answer pipeline, then the plumbing.
#   (module name, pytest marker)
SUITES = (
    ("test_step0", "offline"),
    ("test_ingest", "offline"),
    ("test_retrieval", "offline"),
    ("test_remote", "offline"),
    ("test_verify", "offline"),
    ("test_mode_filter", "offline"),
    ("test_eventbus", "offline"),
    ("test_clock", "offline"),
    ("test_turn_context", "offline"),
    ("test_guard", "offline"),
    ("test_results_cap", "offline"),
    ("test_tool_result", "offline"),
    ("test_tool_parity", "offline"),
    ("test_tool_secrets", "offline"),
    ("test_upload_fix", "offline"),
    ("test_image_pdf_pptx", "offline"),
    ("test_captions", "offline"),
    # ME4-mixed phases 0-3. Phase 0 pins the dedupe; phases 1-3 pin the
    # spreadsheet tables, the symbol table and the ranged read. Both are
    # entry-point scripts with their own main(), which is the shape this
    # runner handles.
    ("test_phase0_dedupe", "offline"),
    ("test_phase123", "offline"),
)

# Suites that need a device, a network, or a live endpoint. They stay out of the
# default run; conftest.py skips anything marked hardware when no device is up.
HARDWARE_SUITES = (
    "test_bargein",
    "test_audio_out_recovery",
    "test_dashboard_ui",
    "test_dashboard_layout",
    "test_dashboard_controls",
    "test_stream_asr",
    "test_pipeline_asr",
    "test_vad_shared_state",
    "test_muted_vad",
    "test_muted_turn",
    "test_tap_forward",
    "test_ctrl_enter_interrupt",
)
NETWORK_SUITES = (
    "test_latest_news",
    "test_latest_news_live",
    "test_llm_live",
    "test_search_live",
    "test_news_tavily",
    "test_news_v2",
    "test_tool_secrets_live",
    "test_tool_guidance",
    "test_endtoend_answer",
)


def _shape(path: Path) -> str:
    """``"script"`` (has an entry point), ``"module"`` (pytest-style), or ``"none"``."""
    try:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
    except Exception:
        return "none"
    if "__main__" in src:
        return "script"
    has_tests = any(
        isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        and n.name.startswith("test_") for n in tree.body)
    return "module" if has_tests else "none"


def _test_functions(path: Path) -> list:
    """``test_*`` function names in one module, in DEFINITION order.

    Definition order, not alphabetical: these modules were written as a
    sequence, and ``test_eventbus``'s approval handshake sets
    ``config.DASHBOARD_ENABLED = True`` for the test after it. Sorting by name
    runs the fallback test first and it fails for a reason that is not a bug.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    return [n.name for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name.startswith("test_")]


def _run_script(path: Path) -> tuple[bool, str]:
    """Run one entry-point script as a subprocess; its exit code is the verdict.

    The "ran nothing" guard matters: a script whose ``__main__`` block is
    missing or misspelled exits 0 in a fraction of a second and prints nothing.
    An empty output with a zero exit code is reported as a failure, because it
    is one -- the suite did not run.
    """
    proc = subprocess.run([sys.executable, str(path)], cwd=str(HERE),
                          capture_output=True, text=True, timeout=280)
    out = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode == 0 and not proc.stdout.strip():
        return False, (f"{path.name} exited 0 but printed nothing -- its entry "
                       f"point did not run. stderr: {proc.stderr[:300]}")
    return proc.returncode == 0, out


def _run_module(path: Path) -> tuple[bool, str]:
    """Call a pytest-style module's tests in-process, in definition order."""
    mod = importlib.import_module(path.stem)
    lines = []
    ok = True
    for name in _test_functions(path):
        fn = getattr(mod, name, None)
        if fn is None:
            continue
        try:
            sig = inspect.signature(fn)
            required = [p for p in sig.parameters.values()
                        if p.default is p.empty
                        and p.kind in (p.POSITIONAL_ONLY,
                                       p.POSITIONAL_OR_KEYWORD)]
        except (TypeError, ValueError):
            required = []
        if required:
            lines.append(f"  SKIP  {name} (needs fixtures: "
                         f"{', '.join(p.name for p in required)})")
            continue
        try:
            if inspect.iscoroutinefunction(fn):
                asyncio.run(fn())
            else:
                fn()
            lines.append(f"  PASS  {name}")
        except AssertionError as exc:
            ok = False
            lines.append(f"  FAIL  {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            ok = False
            lines.append(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    if not lines:
        return False, f"{path.name} has no runnable test_* functions"
    return ok, "\n".join(lines)


def _case(module: str, mark: str):
    """One pytest case for one suite file."""
    path = HERE / f"{module}.py"
    if not path.is_file():
        return pytest.param(None, f"{module}.py", id=f"{module}::MISSING",
                            marks=[pytest.mark.skip(reason="file not present")])

    shape = _shape(path)
    if shape == "none":
        return pytest.param(None, module, id=f"{module}::NO-TESTS",
                            marks=[pytest.mark.skip(
                                reason="no entry point and no test_* functions")])

    marks = [getattr(pytest.mark, mark)]
    return pytest.param((path, shape), module, id=module, marks=marks)


@pytest.mark.parametrize("case,module", [_case(m, k) for m, k in SUITES])
def test_suite(case, module):
    """Run one offline suite; the file's own verdict decides pass or fail."""
    if case is None:
        pytest.skip("nothing to run")
    path, shape = case
    ok, out = (_run_script(path) if shape == "script" else _run_module(path))
    assert ok, f"{module} failed:\n{out[-4000:]}"


@pytest.mark.hardware
@pytest.mark.parametrize("module", HARDWARE_SUITES)
def test_hardware_suite(module):
    """Device suites: run only when an audio device is present (conftest)."""
    path = HERE / f"{module}.py"
    if not path.is_file():
        pytest.skip("file not present")
    shape = _shape(path)
    if shape == "none":
        pytest.skip("no entry point and no test_* functions")
    ok, out = (_run_script(path) if shape == "script" else _run_module(path))
    assert ok, f"{module} failed:\n{out[-4000:]}"


@pytest.mark.network
@pytest.mark.parametrize("module", NETWORK_SUITES)
def test_network_suite(module):
    """Live-endpoint suites: excluded from the default run, kept runnable."""
    path = HERE / f"{module}.py"
    if not path.is_file():
        pytest.skip("file not present")
    shape = _shape(path)
    if shape == "none":
        pytest.skip("no entry point and no test_* functions")
    ok, out = (_run_script(path) if shape == "script" else _run_module(path))
    assert ok, f"{module} failed:\n{out[-4000:]}"
