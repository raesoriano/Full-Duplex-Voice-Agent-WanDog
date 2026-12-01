"""WanDog -- pre-flight capability check, run as ``agent.py doctor``.

ME4plan.md §9 asks for one thing before any ingestion code is written: make the
machine honest about what it can and cannot parse, *before* a zip is opened in
front of a grader. A capability gap discovered mid-demo is a failed demo; the
same gap discovered here is a one-line install.

What it reports, and why each line exists:

  parsers     every format §4.1 of the plan has to handle, and the exact
              version found. A parser that is installed but in the *wrong
              venv* is the silent failure the plan warns about (§1): WanDog's
              own parsers are useless to ``local_search`` unless OnIt's
              interpreter -- the process that actually indexes the corpus --
              can import them too. So each module is probed in BOTH venvs.
  binaries    tesseract (OCR), soffice (legacy .doc/.ppt), 7z/unrar (archive
              fallback), ffmpeg/pdftotext (audio, pdf). A Python wrapper with
              no binary behind it is the classic "installed but dead" case:
              pytesseract imports fine and fails on first use.
  vision      the ollama/ollama#18527 guard (§3). A ``vision`` badge is
              metadata about a catalogue entry, not a guarantee about a
              deployment: the model accepted the image, answered 200, and
              silently dropped it. The only reliable test is the token delta --
              a real image costs hundreds of prompt tokens, a dropped one costs
              about two. Reported as a delta, never as "supported: yes".
  audio       pyaudio + a device count, because a missing PortAudio backend is
              also invisible until the mic opens.
  wiring      where the session jail and the documents corpus point, and which
              MCP servers the current mode would spawn. ``--ingest-dir`` and
              ``--mode docs`` both work by moving these, so printing them is
              how you confirm the flag took effect.

Exit code is 0 even when capabilities are missing: this is a report, not a
gate. The one exception is a total failure to run the report at all.

Run:  .venv/bin/python agent.py doctor
      .venv/bin/python agent.py doctor --tools     (also spawn the MCP servers)
"""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Modules the ingestion work in §4.1-§4.7 needs, in the order the plan lists
# them. (import name, distribution name, what it unlocks)
PARSERS = [
    ("pypdf",           "pypdf",           "pdf text, page locators"),
    ("fitz",            "pymupdf",         "pdf tables + embedded images"),
    ("docx",            "python-docx",     ".docx body + tables"),
    ("pptx",            "python-pptx",     ".pptx slides + notes"),
    ("openpyxl",        "openpyxl",        ".xlsx sheets"),
    ("xlrd",            "xlrd",            ".xls (legacy sheets)"),
    ("pytesseract",     "pytesseract",     "OCR wrapper (needs tesseract)"),
    ("py7zr",           "py7zr",           ".7z archives"),
    ("rarfile",         "rarfile",         ".rar archives (needs unrar/7z)"),
    ("huggingface_hub", "huggingface_hub", "model download"),
]

# Executables a Python wrapper depends on, or that do a job no wheel does.
# `unrar` is deliberately absent from this list: rarfile picks any working
# backend and 7z qualifies, so "no unrar" is not a gap. The rarfile backend is
# reported separately, below, from rarfile's own choice.
BINARIES = [
    ("tesseract", "OCR engine behind pytesseract"),
    ("soffice",   "LibreOffice headless: legacy .doc/.ppt"),
    ("7z",        "archive fallback (py7zr is pure Python; this is the escape hatch)"),
    ("ffmpeg",    "audio decode for transcription"),
    ("pdftotext", "poppler fallback for broken pdfs"),
]

# How far apart two prompt_token counts must be for the image to have landed.
# A dropped image costs ~2 tokens; a real one costs hundreds (plan §3, measured
# there at +2 vs +290). 50 sits far from both.
VISION_MIN_DELTA = 50

_SEP = "=" * 74


def _rule(title: str) -> None:
    print()
    print(_SEP)
    print(title)
    print(_SEP)


def _probe_modules(python: Path | None) -> dict:
    """Import every parser in ``python`` and return {module: version|None}.

    Runs as a subprocess when ``python`` is not the interpreter already
    running: that is the only way to answer "can the *other* venv import it",
    which is the question the plan actually cares about.
    """
    names = [m for m, _, _ in PARSERS]
    code = (
        "import importlib, json\n"
        "out = {}\n"
        f"for name in {names!r}:\n"
        "    try:\n"
        "        mod = importlib.import_module(name)\n"
        "        out[name] = getattr(mod, '__version__', None) or 'ok'\n"
        "    except Exception as exc:\n"
        "        out[name] = None\n"
        "print(json.dumps(out))\n"
    )
    if python is None:
        interp = sys.executable
    else:
        interp = str(python)
    if not Path(interp).exists():
        return {n: None for n in names}
    try:
        proc = subprocess.run([interp, "-c", code], capture_output=True,
                              text=True, timeout=120)
        if proc.returncode != 0:
            return {n: None for n in names}
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return {n: None for n in names}


def _section_parsers(wan: dict, onit: dict, onit_python: Path) -> list[str]:
    """Print the parser matrix; return the list of gaps worth acting on."""
    _rule("PARSERS  (WanDog venv = this process, OnIt venv = indexes the corpus)")
    print(f"  WanDog venv : {sys.executable}")
    print(f"  OnIt venv   : {onit_python}"
          f"{'' if Path(onit_python).exists() else '   [MISSING]'}")
    print()
    print(f"  {'module':16s} {'unlocks':32s} {'WanDog':9s} {'OnIt':9s}")
    print(f"  {'-'*16} {'-'*32} {'-'*9} {'-'*9}")
    gaps = []
    for mod, dist, unlocks in PARSERS:
        w = wan.get(mod)
        o = onit.get(mod)
        wc = w if w else "MISSING"
        oc = o if o else "MISSING"
        print(f"  {mod:16s} {unlocks:32s} {wc:9s} {oc:9s}")
        if not w:
            gaps.append(f"WanDog venv cannot import {mod} ({dist}) -- {unlocks}")
        if Path(onit_python).exists() and not o:
            gaps.append(f"OnIt venv cannot import {mod} ({dist}) -- "
                        f"local_search cannot index {unlocks}")
    return gaps


def _section_binaries() -> list[str]:
    _rule("SYSTEM BINARIES")
    gaps = []
    for exe, why in BINARIES:
        path = shutil.which(exe)
        print(f"  {exe:10s} {path or 'ABSENT':34s} {why}")
        if not path:
            gaps.append(f"no `{exe}` on PATH -- {why}")

    # rarfile does not shell out to `unrar` by name; it picks whichever backend
    # it can find and records the choice. Ask it, rather than guessing from
    # PATH -- 7z is a valid backend, so "no unrar" is not the same as "broken".
    try:
        import rarfile  # noqa: PLC0415
        setup = rarfile.tool_setup().setup or {}
        backend = (setup.get("open_cmd") or ("?",))[0]
        if backend == "SEVENZIP_TOOL":
            print("  rarfile    backend: 7z -- compressed .rar can be read")
        else:
            print(f"  rarfile    backend: {backend}")
    except Exception as exc:
        print(f"  rarfile    backend: UNKNOWN -- {exc}")
        gaps.append(f"rarfile has no working backend: {exc}")
    return gaps


def _section_vision() -> tuple[str, str]:
    """Probe the configured model for real image support (§3, ollama#18527).

    Returns (verdict, detail). Sends the same prompt twice -- once text-only,
    once with a tiny PNG carrying one word -- and compares prompt_tokens. A
    few-token delta means the image was accepted and dropped, with a 200 and no
    error, which is exactly the failure the plan says must not be trusted to a
    catalogue badge.
    """
    _rule("VISION PROBE  (token delta, not the model catalogue)")
    try:
        import config  # noqa: PLC0415  (needs env already applied)
    except Exception as exc:
        print(f"  cannot import config: {exc}")
        return "unknown", "config import failed"
    try:
        from PIL import Image, ImageDraw
    except Exception as exc:
        print(f"  Pillow missing, cannot build the test image: {exc}")
        return "unknown", "Pillow missing"

    model = config.LLM_MODEL
    base = config.LLM_BASE_URL.rstrip("/")
    print(f"  model : {model}")
    print(f"  url   : {base}/chat/completions")
    try:
        key = config.resolve_llm_api_key()
    except Exception as exc:
        print(f"  key   : NOT RESOLVED -- {exc}")
        return "no-key", "no api key"

    img = Image.new("RGB", (64, 24), "white")
    ImageDraw.Draw(img).text((4, 6), "DOG", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    print(f"  image : 64x24 PNG, {len(b64)} b64 chars, the word DOG")

    def ask(with_image: bool) -> tuple[int, int | None, str]:
        content = [{"type": "text",
                    "text": "What word is in this image? Answer with one word."}]
        if with_image:
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"}})
        body = {"model": model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 8}
        req = _post_json(f"{base}/chat/completions", body, key, timeout=40)
        usage = req.get("usage") or {}
        text = ""
        try:
            text = req["choices"][0]["message"].get("content") or ""
        except Exception:
            pass
        return (usage.get("prompt_tokens") or 0), req, text

    try:
        plain, _, _ = ask(False)
        withimg, resp, text = ask(True)
    except Exception as exc:
        print(f"  probe FAILED: {type(exc).__name__}: {exc}")
        return "unknown", f"probe error: {exc}"

    delta = withimg - plain
    print(f"  prompt_tokens text-only : {plain}")
    print(f"  prompt_tokens with image: {withimg}")
    print(f"  delta                   : {delta:+d}  (a real image costs "
          f"hundreds; a dropped one costs ~2)")
    print(f"  model said              : {text.strip()[:60]!r}")
    if delta >= VISION_MIN_DELTA:
        print("  verdict                 : VISION WORKS -- the image reached "
              "the encoder")
        return "works", f"delta {delta:+d}"
    print("  verdict                 : NO VISION -- the image was dropped. "
          "Degrade to OCR only and say so.")
    return "no-vision", f"delta {delta:+d}"


def _post_json(url: str, body: dict, key: str, timeout: float = 40) -> dict:
    """Minimal JSON POST on stdlib urllib -- doctor must not add a dependency."""
    import urllib.error
    import urllib.request

    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST", headers={
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:200]
        raise RuntimeError(f"HTTP {e.code}: {detail}") from None


def _section_audio() -> list[str]:
    _rule("AUDIO")
    gaps = []
    try:
        import pyaudio  # noqa: PLC0415
    except Exception as exc:
        print(f"  pyaudio     : CANNOT IMPORT -- {exc}")
        gaps.append("pyaudio cannot import: no mic, no speaker "
                    "(portaudio19-dev / libasound2-dev)")
        return gaps
    try:
        pa = pyaudio.PyAudio()
        try:
            n = pa.get_device_count()
            ins = outs = 0
            for i in range(n):
                info = pa.get_device_info_by_index(i)
                ins += int(info.get("maxInputChannels") or 0) > 0
                outs += int(info.get("maxOutputChannels") or 0) > 0
            print(f"  pyaudio     : {pyaudio.__version__}, {n} devices "
                  f"({ins} capture, {outs} playback)")
            if not ins:
                gaps.append("no capture device -- the mic is not visible")
            if not outs:
                gaps.append("no playback device -- the speaker is not visible")
        finally:
            pa.terminate()
    except Exception as exc:
        print(f"  pyaudio     : imported, but device enumeration failed: {exc}")
        gaps.append(f"PortAudio device enumeration failed: {exc}")
    return gaps


def _section_wiring(mode: str, ingest_dir: Path | None,
                    spawn_tools: bool) -> list[str]:
    _rule("WIRING")
    gaps = []
    try:
        import config  # noqa: PLC0415
    except Exception as exc:
        print(f"  cannot import config: {exc}")
        return [f"config import failed: {exc}"]

    print(f"  mode                : {mode}")
    print(f"  jail (MCP_DATA_PATH): {config.MCP_DATA_PATH}")
    print(f"  corpus (DOCUMENTS)  : {config.MCP_DOCUMENTS_PATH or '(empty)'}")
    print(f"  servers this mode   : "
          f"{', '.join(s['name'] + '/' + str(s.get('profile')) for s in config.MCP_SERVERS)}")
    # Say the consequence, not just the config. `docs` is the default, it does
    # not spawn the net server, and `search` lives on that server -- so the
    # model has no web search at all. Nothing said so anywhere: the tool list
    # simply did not contain it, the agent answered from the corpus or from its
    # own knowledge, and "the web search is broken" was the only reasonable
    # reading. A gap that is invisible is worse than one that is reported.
    if config.MODE == config.MODE_DOCS:
        print("  web search          : OFF -- docs mode does not spawn the net "
              "server, so `search`")
        print("                        does not exist in this process. "
              "`--mode hybrid` adds it")
        print("                        (documents first, web labelled as web).")
    else:
        print(f"  web search          : ON -- `search` is served by the net "
              f"server (mode {config.MODE})")
    print(f"  LLM                 : {config.LLM_MODEL} @ {config.LLM_BASE_URL}")
    print(f"  ASR                 : {config.ASR_MODEL}"
          f"  streaming: {Path(config.ASR_STREAM_MODEL_DIR).name}")
    print(f"  Piper voice         : {config.PIPER_VOICE} in {config.PIPER_VOICE_DIR}")

    if not Path(config.MCP_DATA_PATH).is_dir():
        gaps.append(f"jail {config.MCP_DATA_PATH} does not exist "
                    "(created on first tool use)")
    if not Path(config.ASR_STREAM_MODEL_DIR).is_dir():
        gaps.append(f"streaming ASR model dir missing: {config.ASR_STREAM_MODEL_DIR}")

    if ingest_dir is not None:
        print()
        print(f"  ingest dir          : {ingest_dir}")
        if not ingest_dir.exists():
            print("                        DOES NOT EXIST")
            gaps.append(f"--ingest-dir {ingest_dir} does not exist")
        elif not ingest_dir.is_dir():
            gaps.append(f"--ingest-dir {ingest_dir} is not a directory")
        else:
            counts: dict[str, int] = {}
            total = 0
            for p in ingest_dir.rglob("*"):
                if p.is_file():
                    total += 1
                    counts[p.suffix.lower() or "(none)"] = \
                        counts.get(p.suffix.lower() or "(none)", 0) + 1
            print(f"                        {total} files")
            for ext, n in sorted(counts.items(), key=lambda kv: -kv[1]):
                print(f"                          {ext:10s} {n}")
            if total == 0:
                gaps.append(f"--ingest-dir {ingest_dir} holds no files")

    if spawn_tools:
        print()
        print("  spawning the MCP servers to count real tools...")
        try:
            import asyncio  # noqa: PLC0415

            import mcp_bridge  # noqa: PLC0415

            async def _count() -> int:
                bridge = mcp_bridge.build_bridge()
                if bridge is None:
                    return -1
                try:
                    await bridge.discover()
                    return len(bridge.tools)
                finally:
                    for s in bridge.servers:
                        await s.close()

            n = asyncio.run(_count())
            if n < 0:
                print("    bridge not built (tools disabled, or OnIt's "
                      "interpreter missing)")
                gaps.append("MCP bridge not built -- no tools at all")
            else:
                print(f"    {n} tools discovered")
                if n == 0:
                    gaps.append("MCP bridge built but discovered 0 tools")
        except Exception as exc:
            print(f"    FAILED: {type(exc).__name__}: {exc}")
            gaps.append(f"MCP bridge failed: {exc}")

    return gaps


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    spawn_tools = "--tools" in argv
    ingest_dir: Path | None = None
    if "--ingest-dir" in argv:
        i = argv.index("--ingest-dir")
        if i + 1 < len(argv):
            ingest_dir = Path(argv[i + 1]).expanduser()
    if ingest_dir is None:
        # agent.py's parser has already turned --ingest-dir into the corpus env
        # var, so reading it back is how the report describes the folder the
        # agent would actually use rather than only the one typed here.
        env_docs = os.environ.get("WANDOG_MCP_DOCS_PATH", "").strip()
        if env_docs:
            ingest_dir = Path(env_docs).expanduser()

    mode = os.environ.get("WANDOG_MODE", "hybrid")

    print(_SEP)
    print("WanDog doctor -- what this machine can actually parse")
    print(_SEP)
    print(f"  python : {sys.version.split()[0]}  ({sys.executable})")
    print(f"  cwd    : {os.getcwd()}")

    # The OnIt venv is the process that runs local_search and therefore the one
    # whose importability decides whether a parsed file is searchable at all.
    try:
        import config  # noqa: PLC0415
        onit_python = Path(config.ONIT_PYTHON)
    except Exception:
        onit_python = Path("/home/raesoriano/onit/.venv/bin/python")

    wan = _probe_modules(None)             # this venv, in process
    onit = _probe_modules(onit_python)     # the indexing venv, subprocess

    gaps: list[str] = []
    gaps += _section_parsers(wan, onit, onit_python)
    gaps += _section_binaries()
    verdict, detail = _section_vision()
    gaps += _section_audio()
    gaps += _section_wiring(mode, ingest_dir, spawn_tools)

    _rule("SUMMARY")
    if verdict == "works":
        print("  vision : WORKS")
    else:
        print(f"  vision : {verdict.upper()}  ({detail})")
    ready = [m for m, _, _ in PARSERS if wan.get(m)]
    print(f"  parsers: {len(ready)}/{len(PARSERS)} importable in this venv")
    print(f"  gaps   : {len(gaps)}")
    if gaps:
        print()
        for g in gaps:
            print(f"    - {g}")
    else:
        print("  nothing missing.")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
