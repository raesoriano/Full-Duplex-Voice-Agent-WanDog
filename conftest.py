"""WanDog -- pytest scaffolding for the offline suite (ME4 §8).

Why this file exists
--------------------
The repo's tests were written as standalone scripts (``.venv/bin/python
test_ingest.py``) because the Pi venv had no pytest. That is fine on the day and
useless in CI: ``pytest -m "not hardware"`` is the acceptance line in §8, and it
cannot be met by a directory of scripts with a ``main()``.

So this file does two things and nothing else:

1. **Declares the markers** so ``-m`` filtering works and an unregistered marker
   is an error rather than a silent no-op (``--strict-markers`` in pytest.ini).
2. **Skips hardware tests on a machine without the hardware**, by probing for
   the things those tests actually need -- an audio device, a mic -- instead of
   by asking the developer to remember.

The scripts themselves are NOT rewritten. ``test_me4_suite.py`` imports them and
calls their ``test_*`` functions, so the same assertions run both ways: as
``python test_verify.py`` and as ``pytest test_verify.py``. One source of truth,
two front doors.

Run:  .venv/bin/python -m pytest -m "not hardware"
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "hardware: needs a real audio device, mic or speaker; skipped without one")
    config.addinivalue_line(
        "markers",
        "network: reaches the internet or a live model endpoint")
    config.addinivalue_line(
        "markers",
        "slow: takes more than a few seconds")
    config.addinivalue_line(
        "markers",
        "offline: pure Python, no device, no network -- the CI set")


def _has_audio() -> bool:
    """Is there a sound device this process could actually open?

    ``pyaudio`` is the one the agent uses, so its absence is decisive. A
    present module with no devices is the other failure mode (a headless box
    with the library installed), so the device count is checked too.
    """
    if os.environ.get("WANDOG_FORCE_HARDWARE_TESTS"):
        return True
    try:
        import pyaudio  # noqa: F401
    except Exception:
        return False
    try:
        pa = pyaudio.PyAudio()
        try:
            return pa.get_device_count() > 0
        finally:
            pa.terminate()
    except Exception:
        return False


def pytest_collection_modifyitems(config: pytest.Config,
                                  items: list) -> None:
    """Skip hardware tests when the hardware is not there.

    A skip with a reason, never a silent pass: a hardware test that "passed"
    because it never ran is worse than one that failed.
    """
    if _has_audio():
        return
    skip = pytest.mark.skip(
        reason="no audio device (pyaudio missing or zero devices); "
               "set WANDOG_FORCE_HARDWARE_TESTS=1 to try anyway")
    for item in items:
        if "hardware" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return HERE


@pytest.fixture(scope="session")
def sample_dir() -> Path:
    """The ME4 sample folder, when it has been unpacked on this machine."""
    p = Path(os.environ.get(
        "ME4_SAMPLE_DIR",
        "/home/raesoriano/sandbox/me4_sample_data/me4_sample_data"))
    if not p.is_dir():
        pytest.skip(f"sample corpus not unpacked at {p}")
    return p
