"""WanDog -- remote sources: fetch first, then ingest. Never inline.

ME4 plan §4.6. The brief says files may arrive from the internet, and §4.6 is
explicit that this must stay OUT of the upload path: fetch to a quarantine dir
inside the jail, then run the SAME ``ingest_file`` on what arrived, and record
the origin URL so provenance survives.

    source       mechanism                          auth
    ----------   --------------------------------   -------------------
    GitHub       codeload tarball                   token from keychain
    Hugging Face snapshot_download                  optional HF token
    Google Drive share link -> direct download      public link only
    Generic URL  plain GET                          none

The rules that are not negotiable
---------------------------------
1. **A byte cap is checked BEFORE the download**, from ``Content-Length``.
   Downloading 2 GB to discover it is too big has already cost the disk.
2. **Quarantine inside the jail.** What arrives is attacker-controlled; it is
   parsed by the same code an upload is, and never executed.
3. **The origin URL is recorded** in ``Document.meta["origin"]``, so a citation
   from a fetched file can name where it came from.
4. **Public links only** for Drive. §4.6: "do not make the demo depend on an
   OAuth dance on the day."

Everything here fails with a sentence, not a traceback: a network fetch is the
most likely thing in this whole feature to fail for a reason the person can fix
(a private repo, an expired link, no network).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

import config
import ingest

logger = logging.getLogger(__name__)

# §4.7: 200 MB is the honest cap -- it is also Streamlit's own default, and the
# disk has ~14 GB free, not 1 TB.
MAX_REMOTE_BYTES = int(os.environ.get("WANDOG_REMOTE_MAX_BYTES",
                                      str(200 * 1024 * 1024)))
TIMEOUT_SECS = float(os.environ.get("WANDOG_REMOTE_TIMEOUT", "60"))

_GITHUB_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?github\.com/([^/]+)/([^/#?]+)", re.IGNORECASE)
_HF_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?huggingface\.co/([^/]+)/([^/?#]+)", re.IGNORECASE)
_GDRIVE_RE = re.compile(r"drive\.google\.com/(?:file/d/|open\?id=)([\w-]+)")
_GDRIVE_CONFIRM = re.compile(r"https://drive\.google\.com/uc\?export=download&(?:amp;)?id=([\w-]+)")


class RemoteRefused(ValueError):
    """A source that will not be fetched, with a sentence."""


def classify(url: str) -> str:
    u = (url or "").strip()
    if _GITHUB_RE.match(u):
        return "github"
    if _HF_RE.match(u):
        return "huggingface"
    if _GDRIVE_RE.search(u):
        return "gdrive"
    if u.startswith(("http://", "https://")):
        return "url"
    raise RemoteRefused(
        f"{url!r} is not a URL and not a recognised source. Give an http(s) "
        f"link, a github.com/owner/repo, or a huggingface.co/owner/name.")


def _head_size(url: str, headers: dict) -> Optional[int]:
    """Content-Length without downloading the body. None when unknown."""
    req = urllib.request.Request(url, headers=headers, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECS) as resp:
            raw = resp.headers.get("Content-Length")
            return int(raw) if raw and raw.isdigit() else None
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 405):        # HEAD refused; the GET may still work
            return None
        raise RemoteRefused(f"{url}: HTTP {exc.code}") from exc
    except Exception:
        return None


def _download(url: str, dest: str, headers: dict) -> str:
    """Stream to disk. Never ``read()`` the whole body into memory (§4.7)."""
    declared = _head_size(url, headers)
    if declared is not None and declared > MAX_REMOTE_BYTES:
        raise RemoteRefused(
            f"{url}: {declared / 1024**2:.0f} MB is over the "
            f"{MAX_REMOTE_BYTES // 1024**2} MB cap")
    req = urllib.request.Request(url, headers=headers)
    written = 0
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECS) as resp, \
                open(dest, "wb") as fh:
            # Re-check the header on the GET: the HEAD may have lied or been
            # refused, and a cap that is only checked on HEAD is not a cap.
            raw = resp.headers.get("Content-Length")
            if raw and raw.isdigit() and int(raw) > MAX_REMOTE_BYTES:
                raise RemoteRefused(
                    f"{url}: {int(raw) / 1024**2:.0f} MB is over the "
                    f"{MAX_REMOTE_BYTES // 1024**2} MB cap")
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                written += len(chunk)
                if written > MAX_REMOTE_BYTES:
                    raise RemoteRefused(
                        f"{url}: stopped after {MAX_REMOTE_BYTES // 1024**2} MB "
                        f"(no Content-Length, so the cap had to be enforced "
                        f"while streaming)")
                fh.write(chunk)
    except urllib.error.HTTPError as exc:
        raise RemoteRefused(f"{url}: HTTP {exc.code} {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RemoteRefused(f"{url}: cannot reach it ({exc.reason})") from exc
    return dest


def _github_token() -> Optional[str]:
    """A token from the same place the tools get theirs."""
    for env in ("GITHUB_TOKEN", "GH_TOKEN"):
        val = os.environ.get(env)
        if val:
            return val
    try:
        return config.resolve_tool_secret("github")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Per-source fetch
# ---------------------------------------------------------------------------
def fetch_github(url: str, dest_dir: str) -> list:
    """owner/repo -> codeload tarball -> extracted paths.

    A tarball rather than the API's file list: one request, no rate limit
    surprises, and the archive is what ``ingest`` already knows how to unpack.
    """
    m = _GITHUB_RE.match(url.strip())
    if not m:
        raise RemoteRefused(f"{url}: not a github repo URL")
    owner, repo = m.group(1), m.group(2)
    repo = repo[:-4] if repo.endswith(".git") else repo
    branch = None
    parsed = urllib.parse.urlparse(url if "://" in url else "https://" + url)
    if "/tree/" in parsed.path:
        branch = parsed.path.split("/tree/", 1)[1].split("/")[0]

    headers = {"User-Agent": "WanDog-ME4"}
    token = _github_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    candidates = []
    if branch:
        candidates.append(f"https://codeload.github.com/{owner}/{repo}/tar.gz/refs/heads/{branch}")
    candidates += [
        f"https://codeload.github.com/{owner}/{repo}/tar.gz/refs/heads/main",
        f"https://codeload.github.com/{owner}/{repo}/tar.gz/refs/heads/master",
    ]
    tarball = os.path.join(dest_dir, f"{owner}-{repo}.tar.gz")
    last = ""
    for candidate in candidates:
        try:
            _download(candidate, tarball, headers)
            break
        except RemoteRefused as exc:
            last = str(exc)
            continue
    else:
        raise RemoteRefused(
            f"github.com/{owner}/{repo}: could not download ({last}). "
            f"If it is private, set GITHUB_TOKEN.")

    out = []
    try:
        with tarfile.open(tarball, "r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                if member.size > MAX_REMOTE_BYTES:
                    continue
                safe = ingest._safe_member_path(member.name)
                if safe is None:
                    continue
                target = os.path.join(dest_dir, safe)
                os.makedirs(os.path.dirname(target) or dest_dir, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, open(target, "wb") as fh:
                    shutil.copyfileobj(src, fh)
                if Path(target).suffix.lower() in ingest.SUPPORTED_EXT:
                    out.append(target)
    except tarfile.TarError as exc:
        raise RemoteRefused(f"{owner}/{repo}: the tarball did not open ({exc})")
    finally:
        try:
            os.unlink(tarball)
        except OSError:
            pass
    if not out:
        raise RemoteRefused(
            f"{owner}/{repo}: no readable documents in the repo "
            f"(looked for {', '.join(sorted(ingest.SUPPORTED_EXT))})")
    return out


def fetch_huggingface(url: str, dest_dir: str) -> list:
    """snapshot_download, limited to the readable formats.

    ``allow_patterns`` is the point: a model repo is gigabytes of weights, and
    none of them is a document. The patterns restrict the download to the types
    ``ingest`` can read, which is also what makes the byte cap meaningful.
    """
    m = _HF_RE.match(url.strip())
    if not m:
        raise RemoteRefused(f"{url}: not a huggingface repo URL")
    repo_id = f"{m.group(1)}/{m.group(2)}"
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise RemoteRefused(
            "huggingface_hub is not installed; `pip install huggingface_hub`")
    patterns = [f"*{ext}" for ext in sorted(ingest.SUPPORTED_EXT)]
    try:
        local = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            allow_patterns=patterns,
            local_dir=dest_dir,
            token=os.environ.get("HF_TOKEN") or None,
        )
    except Exception as exc:
        raise RemoteRefused(
            f"{repo_id}: snapshot_download failed ({type(exc).__name__}: {exc}). "
            f"Only DATASET repos are fetched, and a private one needs HF_TOKEN.")
    out = []
    for root, _dirs, files in os.walk(local):
        for f in files:
            if Path(f).suffix.lower() in ingest.SUPPORTED_EXT:
                out.append(os.path.join(root, f))
    if not out:
        raise RemoteRefused(f"{repo_id}: no readable documents in the repo")
    return out


def fetch_gdrive(url: str, dest_dir: str) -> list:
    """A PUBLIC share link -> one file. No OAuth, by design (§4.6).

    The two-step confirm is Google's own behaviour for a file it thinks is too
    large to scan: the first response is an HTML page with a confirm token
    rather than the bytes. Both shapes are handled, and anything else is
    refused with the reason, because "it downloaded an HTML page" is the
    failure that would otherwise look like a corrupt PDF.
    """
    m = _GDRIVE_RE.search(url)
    if not m:
        raise RemoteRefused(f"{url}: no file id in that Drive link")
    file_id = m.group(1)
    headers = {"User-Agent": "WanDog-ME4"}
    first = f"https://drive.google.com/uc?export=download&id={file_id}"
    target = os.path.join(dest_dir, f"gdrive-{file_id}")
    _download(first, target, headers)

    with open(target, "rb") as fh:
        head = fh.read(4096)
    if b"<html" in head.lower():
        text = head.decode("utf-8", "replace")
        token = None
        for pat in (r'name="confirm" value="([^"]+)"',
                    r"confirm=([0-9A-Za-z_-]+)",
                    r'id="download-form".*?action="([^"]+)"'):
            found = re.search(pat, text, re.DOTALL)
            if found:
                token = found.group(1)
                break
        if not token:
            raise RemoteRefused(
                f"drive file {file_id}: Google returned a page instead of the "
                f"file. It is probably private, or over the virus-scan limit "
                f"without a confirm token -- share it as 'anyone with the link'.")
        confirm = (f"https://drive.google.com/uc?export=download&confirm={token}"
                   f"&id={file_id}")
        _download(confirm, target, headers)
        with open(target, "rb") as fh:
            if b"<html" in fh.read(4096).lower():
                raise RemoteRefused(
                    f"drive file {file_id}: still a page, not a file. Share it "
                    f"as 'anyone with the link' and try again.")

    ext = Path(urllib.parse.urlparse(url).path).suffix.lower()
    if ext and ext in ingest.SUPPORTED_EXT and not target.endswith(ext):
        renamed = target + ext
        os.replace(target, renamed)
        target = renamed
    return [target]


def fetch_url(url: str, dest_dir: str) -> list:
    """A generic link. The filename comes from Content-Disposition or the path."""
    headers = {"User-Agent": "WanDog-ME4"}
    name = os.path.basename(urllib.parse.urlparse(url).path) or "download"
    name = Path(name.replace("\\", "/")).name or "download"
    target = os.path.join(dest_dir, name)
    _download(url, target, headers)
    if Path(target).suffix.lower() not in ingest.SUPPORTED_EXT:
        raise RemoteRefused(
            f"{url}: saved as {name!r}, which is not a type WanDog reads. "
            f"Supported: " + ", ".join(sorted(ingest.SUPPORTED_EXT)))
    return [target]


# ---------------------------------------------------------------------------
# The entry point
# ---------------------------------------------------------------------------
def ingest_remote(url: str, *, corpus_dir: str, jail_dir: Optional[str] = None,
                  caption: bool = True, on_event=None) -> dict:
    """Fetch one URL into quarantine, then run the SAME ingest on it.

    Returns the same shape as ``ingest.ingest_dir`` plus ``origin``. Every
    document's ``meta["origin"]`` is set, so a citation can name where it came
    from -- which is the whole reason §4.6 says to record it.
    """
    kind = classify(url)
    quarantine = tempfile.mkdtemp(prefix="wandog_remote_", dir=jail_dir or None)
    try:
        if on_event:
            on_event("remote_fetch", url=url, source=kind)
        if kind == "github":
            paths = fetch_github(url, quarantine)
        elif kind == "huggingface":
            paths = fetch_huggingface(url, quarantine)
        elif kind == "gdrive":
            paths = fetch_gdrive(url, quarantine)
        else:
            paths = fetch_url(url, quarantine)

        if on_event:
            on_event("remote_fetched", url=url, files=len(paths))

        docs = ingest.ingest_paths(paths, jail_dir=quarantine, caption=caption,
                                   on_document=on_event)
        for doc in docs:
            doc.meta["origin"] = url
            doc.meta["origin_kind"] = kind
        written = ingest.write_text_corpus(docs, corpus_dir, on_event=on_event)
        return {
            "source": url,
            "origin_kind": kind,
            "fetched": len(paths),
            "documents": len(docs),
            "indexed_files": len(written),
            "blocks": sum(len(d.blocks) for d in docs),
            "chars": sum(d.total_chars() for d in docs),
            "refused": [d.summary() for d in docs
                        if d.kind == "skipped" or d.refusals],
            "written": written,
        }
    finally:
        # The quarantine is a temp dir inside the jail: what it holds is a copy
        # of the source, and the parsed text is already out.
        shutil.rmtree(quarantine, ignore_errors=True)
