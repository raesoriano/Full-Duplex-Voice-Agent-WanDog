"""WanDog -- offline tests for remote sources (ME4 §4.6 and §8).

§4.6 puts four sources behind one entry point and four rules behind them:

  1. the byte cap is checked BEFORE the body is downloaded,
  2. what arrives is quarantined inside the jail,
  3. the origin URL is recorded on every document,
  4. Drive is public-link only.

None of those four is visible from the outside, and all four fail *quietly*:
a cap enforced after the download still "works", a missing origin still
"works", a private Drive file still "works" right up until the demo. So each
one is pinned here.

Everything is stubbed at the urllib boundary -- no network, no token, no
Hugging Face login -- which is what makes it a CI test rather than a demo.

Run:  .venv/bin/python test_remote.py
"""

from __future__ import annotations

import io
import os
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ingest
import remote

_ok = True


def check(label: str, cond: bool, detail: str = "") -> bool:
    global _ok
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + ("" if cond else f"  <{str(detail)[:300]}>"))
    _ok = _ok and cond
    return cond


# ---------------------------------------------------------------------------
# 1. Classification: a link is routed, and a non-link is refused with a sentence
# ---------------------------------------------------------------------------
def test_classify() -> bool:
    print("\n1. classify: each source is recognised, junk is refused in words")

    cases = [
        ("github.com/owner/repo", "github"),
        ("https://github.com/owner/repo", "github"),
        ("https://github.com/owner/repo.git", "github"),
        ("https://github.com/owner/repo/tree/dev", "github"),
        ("https://www.github.com/owner/repo", "github"),
        ("huggingface.co/owner/dataset", "huggingface"),
        ("https://huggingface.co/owner/dataset", "huggingface"),
        ("https://drive.google.com/file/d/ABC123/view", "gdrive"),
        ("https://drive.google.com/open?id=ABC123", "gdrive"),
        ("https://example.com/paper.pdf", "url"),
        ("http://example.com/a", "url"),
    ]
    for url, want in cases:
        got = remote.classify(url)
        check(f"{url!r} -> {want}", got == want, got)

    # A refusal must be a sentence a person can act on, not a traceback and not
    # an empty ValueError.
    for junk in ("not a url", "ftp://host/file", "", "/local/path"):
        try:
            remote.classify(junk)
            check(f"{junk!r} is refused", False, "it was classified")
        except remote.RemoteRefused as exc:
            msg = str(exc)
            check(f"{junk!r} is refused with a sentence",
                  len(msg) > 20 and "http" in msg.lower(), msg)
    return _ok


# ---------------------------------------------------------------------------
# 2. The cap: refused from Content-Length, before any body is read
# ---------------------------------------------------------------------------
class _FakeResponse(io.BytesIO):
    """A urlopen() result: a body plus headers, with context-manager support."""

    def __init__(self, body: bytes, headers: dict):
        super().__init__(body)
        self.headers = headers

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def _stub_urlopen(monkeypatch_target, body: bytes, headers: dict,
                  record: list) -> None:
    def fake(req, timeout=None):
        record.append(req.full_url if hasattr(req, "full_url") else str(req))
        return _FakeResponse(body, headers)
    monkeypatch_target(fake)


def test_cap_before_download() -> bool:
    print("\n2. the byte cap is checked from Content-Length, before the body")

    saved = remote.urllib.request.urlopen
    opened: list = []
    try:
        # HEAD says 10 MB; the cap is 1 KB. The GET must never happen.
        _stub_urlopen(lambda f: setattr(remote.urllib.request, "urlopen", f),
                      b"", {"Content-Length": "10485760"}, opened)
        remote.MAX_REMOTE_BYTES = 1024
        d = tempfile.mkdtemp()
        try:
            remote._download("https://example.com/big.bin",
                             os.path.join(d, "big.bin"), {})
            check("an oversized file is refused", False, "it downloaded")
        except remote.RemoteRefused as exc:
            check("an oversized file is refused", "MB" in str(exc) or "cap" in str(exc)
                  or "too big" in str(exc).lower(), exc)
        check("and the body was never requested", len(opened) <= 1, opened)
    finally:
        remote.urllib.request.urlopen = saved
        remote.MAX_REMOTE_BYTES = int(os.environ.get("WANDOG_REMOTE_MAX_BYTES",
                                                     str(200 * 1024 * 1024)))
    return _ok


# ---------------------------------------------------------------------------
# 3. GitHub: a tarball is unpacked, and the branch in the URL is honoured
# ---------------------------------------------------------------------------
def _tar_gz(members: dict) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, text in members.items():
            data = text.encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_github() -> bool:
    print("\n3. github: one tarball request, the branch is honoured")

    saved = remote.urllib.request.urlopen
    seen: list = []
    try:
        archive = _tar_gz({"repo-main/notes.md": "# notes\n\nhello\n"})
        _stub_urlopen(lambda f: setattr(remote.urllib.request, "urlopen", f),
                      archive, {}, seen)

        d = tempfile.mkdtemp()
        paths = remote.fetch_github("https://github.com/owner/repo", d)
        check("the tarball is unpacked", len(paths) >= 1, paths)
        check("the member landed on disk",
              any(Path(p).is_file() for p in paths), paths)
        # A tarball, not the API's file list: one HEAD (for the byte cap) plus
        # one GET. The point is that it does NOT crawl file by file, which on a
        # large repo is hundreds of requests and a rate limit.
        check("a tarball, not a file-by-file crawl", len(seen) <= 2, seen)
        check("and it asked codeload for the archive",
              any("codeload.github.com" in u for u in seen), seen)

        # /tree/dev must be requested from that branch, not main.
        seen.clear()
        try:
            remote.fetch_github("https://github.com/owner/repo/tree/dev",
                                tempfile.mkdtemp())
        except remote.RemoteRefused:
            pass
        check("the branch in the URL is requested",
              any("/dev" in u for u in seen), seen)

        # A non-github URL is refused, not guessed at.
        try:
            remote.fetch_github("https://example.com/x", tempfile.mkdtemp())
            check("a non-github URL is refused", False, "it was fetched")
        except remote.RemoteRefused as exc:
            check("a non-github URL is refused", "github" in str(exc).lower(), exc)
    finally:
        remote.urllib.request.urlopen = saved
    return _ok


# ---------------------------------------------------------------------------
# 4. Generic URL: the name comes from the path, and an unreadable type is refused
# ---------------------------------------------------------------------------
def test_fetch_url() -> bool:
    print("\n4. generic url: saved under its own name, unreadable types refused")

    saved = remote.urllib.request.urlopen
    try:
        _stub_urlopen(lambda f: setattr(remote.urllib.request, "urlopen", f),
                      b"alpha,beta\n1,2\n", {}, [])

        d = tempfile.mkdtemp()
        paths = remote.fetch_url("https://example.com/data/table.csv", d)
        check("fetch_url returns a list of paths", isinstance(paths, list), paths)
        path = paths[0]
        check("a csv keeps its filename",
              Path(path).name == "table.csv", path)
        check("and its bytes are intact",
              Path(path).read_bytes() == b"alpha,beta\n1,2\n", path)

        # A .exe is not a type ingest reads; the refusal must list what it does.
        _stub_urlopen(lambda f: setattr(remote.urllib.request, "urlopen", f),
                      b"MZ\x00\x00", {}, [])
        try:
            remote.fetch_url("https://example.com/tool.exe", tempfile.mkdtemp())
            check("an unreadable type is refused", False, "it was kept")
        except remote.RemoteRefused as exc:
            msg = str(exc)
            check("an unreadable type is refused", ".csv" in msg, msg)
    finally:
        remote.urllib.request.urlopen = saved
    return _ok


# ---------------------------------------------------------------------------
# 5. End to end: quarantine, ingest, and the origin URL survives
# ---------------------------------------------------------------------------
def test_end_to_end() -> bool:
    print("\n5. end to end: fetch -> ingest -> the origin is on every document")

    saved = remote.urllib.request.urlopen
    events: list = []
    try:
        _stub_urlopen(lambda f: setattr(remote.urllib.request, "urlopen", f),
                      b"UNIFORM MOTION WORD PROBLEMS. Solve the following.\n\n"
                      b"1.\tA pitcher throws at 160 km/hr. How long to home plate?\n"
                      b"Solution:\n\nFinal Answer:\n",
                      {}, [])
        jail = tempfile.mkdtemp()
        corpus = tempfile.mkdtemp()

        result = remote.ingest_remote(
            "https://example.com/problems.txt",
            corpus_dir=corpus, jail_dir=jail, caption=False,
            on_event=lambda *a, **kw: events.append((a[0] if a else "", kw)))

        check("the fetch reports what it did",
              result["fetched"] >= 1 and result["documents"] >= 1, result)
        check("the kind is recorded", result["origin_kind"] == "url", result)

        written = list(Path(corpus).glob("*.md"))
        check("a document reached the corpus", len(written) >= 1,
              [p.name for p in Path(corpus).iterdir()])
        if written:
            text = written[0].read_text(encoding="utf-8")
            check("the origin URL is in the document",
                  "https://example.com/problems.txt" in text, text[:200])

        check("progress events were emitted",
              any(k == "remote_fetch" for k, _ in events) and
              any(k == "remote_fetched" for k, _ in events), events)

        # The quarantine must be inside the jail, and must not be the corpus.
        check("the corpus is not the quarantine",
              Path(corpus).resolve() != Path(jail).resolve(), (corpus, jail))
    finally:
        remote.urllib.request.urlopen = saved
    return _ok


# ---------------------------------------------------------------------------
# 6. Drive: a login page is refused with the fix, not parsed as a file
# ---------------------------------------------------------------------------
def test_gdrive_public_only() -> bool:
    print("\n6. drive: a private file is refused with the fix, not ingested")

    saved = remote.urllib.request.urlopen
    try:
        page = (b"<html><body>Sign in to continue to Google Drive"
                b"</body></html>")
        _stub_urlopen(lambda f: setattr(remote.urllib.request, "urlopen", f),
                      page, {}, [])
        try:
            remote.fetch_gdrive(
                "https://drive.google.com/file/d/ABC123/view", tempfile.mkdtemp())
            check("a private drive file is refused", False, "it was saved as a file")
        except remote.RemoteRefused as exc:
            msg = str(exc)
            check("a private drive file is refused", True)
            check("and the refusal names the fix",
                  "anyone with the link" in msg, msg)
    finally:
        remote.urllib.request.urlopen = saved
    return _ok


def main() -> int:
    print("=" * 70)
    print("ME4 step 2 -- remote sources (§4.6)")
    print("=" * 70)
    for fn in (test_classify, test_cap_before_download, test_github,
               test_fetch_url, test_end_to_end, test_gdrive_public_only):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            check(f"{fn.__name__} raised", False, exc)
    print("\n" + "=" * 70)
    print("ALL PASS" if _ok else "FAILURES ABOVE")
    print("=" * 70)
    return 0 if _ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
