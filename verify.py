"""WanDog -- validated answers: check a spoken answer against its evidence.

ME4 plan §7, which is the actual ME4 requirement. This is a port of OnIt's
``src/model/serving/verify.py`` (811 lines), adapted for a voice turn.

What was taken, and why it is a port rather than a rewrite
----------------------------------------------------------
§7 originally said "not the file, which is coupled to OnIt's transcript model".
That was wrong: the file imports ``json``, ``logging``, ``re`` and ``typing``
and nothing else. No transcript type, no OnIt module. So the machinery below is
OnIt's design, kept deliberately close:

  * ``claim_tokens`` -- the literals in an answer worth checking (numbers,
    links, addresses, quoted spans, superlatives).
  * ``covered_by_trusted_sources`` -- the FREE pass. A figure that appears
    verbatim in a retrieved passage has already been checked; the answer copied
    it correctly and that is the whole question. String comparison, no call.
  * ``evidence_digest`` -- the retrieved passages as plain text, newest first,
    with the ones bearing on the answer's own literals moved to the front.
  * ``parse_verdict`` -- the verdict JSON, tolerant of a fenced block and of a
    model that reasoned before answering.
  * ``append_note`` -- correct by NOTE, never by rewrite. A rewritten answer can
    be worse than the draft.
  * ``DEFAULT_TRUSTED_DOMAINS`` -- copied, not invented (§7: "which OnIt
    already enumerates and which should be copied, not invented").

What is different, and each difference is deliberate
----------------------------------------------------
1. **The deadline is wall-clock and tighter.** A spoken pause is worse than a
   written one, so this is 6 s where OnIt has no deadline at all on the fast
   pass. The call is bounded by the clock, not by a token cap, because a
   thinking model will happily reason for 20 s and OnIt measured exactly that
   (0.19 s with the thinking switch honoured, 15-21 s without).

2. **``MIN_ANSWER_CHARS`` is 25, not 80.** §7: a voice answer may legitimately
   be 40 characters ("About four point nine seconds"). Gating on length alone
   would skip the check on exactly the short factual answers that most need it,
   so the gate is length OR claim density.

3. **Fail open, always.** An unparseable verdict, a failed call, a deadline
   trip, or a revision that comes back gutted returns the DRAFT. A fact-checker
   that can turn a good answer into a worse one is not worth having -- OnIt's
   own docstring says this and it is kept.

4. **No stage 2 here.** OnIt's deep pass looks things up behind the answer.
   In ``docs`` mode there is nothing to look up (the corpus is the truth), and
   in the other modes the voice turn has already ended by the time it would
   report. ``verify_answer`` therefore does stage 1 only, and says so rather
   than pretending.

5. **Provenance is structural.** Because every ingested block carries a locator
   (ingest.py), the evidence handed in is a list of ``{file, location, text}``
   -- exactly what ``local_search`` returns -- so a citation can be DERIVED
   rather than written by the model.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Callable, Optional

import config
import llm

logger = logging.getLogger(__name__)

# How much evidence goes into the verdict prompt. Prompt size is latency here:
# every thousand characters that does not settle a claim is time the user
# waits.
MAX_EVIDENCE_CHARS = 6000
MAX_EVIDENCE_PER_ITEM = 1200
MAX_DRAFT_CHARS = 4000
VERDICT_MAX_TOKENS = 400

# A voice answer may be short. §7: OnIt's 80 is wrong for speech.
MIN_ANSWER_CHARS = config.VERIFY_MIN_ANSWER_CHARS

# A revision shorter than this fraction of the draft is a gutted answer, not a
# correction. OnIt uses 0.5; a spoken answer is already terse, so 0.4.
MIN_REVISION_RATIO = 0.4

# ---------------------------------------------------------------------------
# What is a claim
# ---------------------------------------------------------------------------
# A number, a link, an address, a quoted span, or an absolute. Prose that does
# none of that ("I've read the deck, ask me about any slide") has no truth to
# check, and running a model over it buys nothing but latency.
_CLAIM_PATTERNS = (
    r"\d",                                   # counts, dates, versions, money
    r"https?://|www\.",                      # links
    r"\b[\w.+-]+@[\w-]+\.[\w.]+\b",          # addresses
    r"[\"\u201c][^\"\u201d]{12,}[\"\u201d]",  # quoted material
    r"\b(?:according to|reported|published|founded|released|announced|states?"
    r"|discovered|invented|located in|based in|named after|authored)\b",
    r"\b(?:always|never|only|first|last|largest|smallest|fastest|slowest"
    r"|best|worst|most|least|no other)\b",
)
_CLAIM_RE = re.compile("|".join(_CLAIM_PATTERNS), re.IGNORECASE)

# Answers that report on the run itself rather than about the world. "I could
# not find that in your files" is true by construction.
_SELF_REPORT_PREFIXES = (
    "i stopped after", "i couldn't", "i could not", "i wasn't able",
    "i was not able", "i don't have", "i do not have", "i'm sorry",
    "i am sorry", "this model", "sorry,", "that is not in", "that's not in",
    "i can't find", "i cannot find", "no such",
)


def needs_verification(answer: str, min_chars: int = MIN_ANSWER_CHARS) -> bool:
    """Whether this answer asserts anything a fact-check could settle.

    Two gates, and the second is what §7 asks for. OnIt gates on length alone
    (``MIN_ANSWER_CHARS = 80``), which is wrong for speech: "About 4.9 seconds"
    is a 19-character answer and it is exactly the kind of thing that needs
    checking. So:

      * a short answer is still checked when it carries a checkable LITERAL
        (a number, a link, an address) -- that is the "gate on claim density
        instead of length" §7 offers;
      * length alone clears prose that asserts nothing checkable.

    Both paths still exclude a self-report: "I could not find that in your
    files" is true by construction, whatever its length.
    """
    text = (answer or "").strip()
    if not text:
        return False
    if text.lower().startswith(_SELF_REPORT_PREFIXES):
        return False
    if len(text) >= min_chars:
        return bool(_CLAIM_RE.search(text))
    # Short, but it names a figure. A figure is what a passage can be compared
    # against, so the length gate must not swallow it.
    return bool(claim_tokens(text))


# ---------------------------------------------------------------------------
# Claim tokens and the free pass
# ---------------------------------------------------------------------------
# Tool results that are a source in their own right: they read something the
# user pointed at. There is no more authoritative version of the user's own
# file to check it against. Copied from OnIt, extended with WanDog's ingest
# tools -- an ingested document IS the user's own file.
TRUSTED_TOOLS = frozenset({
    "read_file", "search_document", "get_document_context", "local_search",
    "extract_tables", "grep", "find_files", "search_directory",
    "index_documents", "result_read", "result_grep",
})

# Domains taken at their word. Copied verbatim from OnIt (§7 says copy, do not
# invent). Deliberately short and boring: reference works, primary sources, and
# the places that publish the record rather than report on it. Entries
# beginning with a dot match any host ending in them.
DEFAULT_TRUSTED_DOMAINS = (
    ".gov", ".edu", ".int", ".mil",
    "wikipedia.org", "wikidata.org", "britannica.com",
    "arxiv.org", "doi.org", "pubmed.ncbi.nlm.nih.gov", "nature.com",
    "science.org", "ieee.org", "acm.org",
    "who.int", "un.org", "worldbank.org", "imf.org", "oecd.org",
    "europa.eu", "iso.org", "ietf.org", "rfc-editor.org", "w3.org",
    "python.org", "docs.python.org", "developer.mozilla.org",
    "github.com", "gitlab.com", "pypi.org", "npmjs.com",
)

_URL_RE = re.compile(r"https?://([^\s/\"'>)\]]+)", re.IGNORECASE)

_TOKEN_PATTERNS = (
    r"\d+(?:[.,]\d+)*\s*%?",                 # numbers, decimals, percents
    r"https?://[^\s\"'>)\]]+",               # urls
    r"\b[\w.+-]+@[\w-]+\.[\w.]+\b",          # addresses
)
_TOKEN_RE = re.compile("|".join(_TOKEN_PATTERNS), re.IGNORECASE)
_MIN_TOKEN_LEN = 2


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).lower()


def claim_tokens(text: str) -> list:
    """The literal figures in an answer that a passage can be compared against.

    Numbers are the useful ones: a date, a coefficient, a page count. A claim
    like "the bisection method converges" has no literal and is not this pass's
    job -- the verdict call handles it, if it is worth a call at all.
    """
    out = []
    for m in _TOKEN_RE.finditer(text or ""):
        tok = m.group(0).strip().rstrip(".,;:")
        if len(tok) >= _MIN_TOKEN_LEN and tok not in out:
            out.append(tok)
    return out


def is_trusted_url(url: str, domains: tuple = DEFAULT_TRUSTED_DOMAINS) -> bool:
    m = _URL_RE.match(url or "")
    if not m:
        return False
    host = m.group(1).lower()
    for d in domains:
        if d.startswith("."):
            if host == d[1:] or host.endswith(d):
                return True
        elif host == d or host.endswith("." + d):
            return True
    return False


def trusted_evidence(passages: list,
                     domains: tuple = DEFAULT_TRUSTED_DOMAINS) -> str:
    """The text of the passages that count as authoritative.

    ``passages`` is the list of ``{file, location, text}`` dicts a tool returned
    (§7: "the agent has to keep the last tool result for the current turn").
    A passage counts when it came from a trusted tool -- which, in this plan, is
    every ingested document -- or when its text carries a trusted URL.
    """
    parts = []
    for p in passages or []:
        if isinstance(p, str):
            parts.append(p)
            continue
        if not isinstance(p, dict):
            continue
        tool = (p.get("tool") or p.get("name") or "").strip()
        if tool and tool not in TRUSTED_TOOLS:
            continue
        text = p.get("text") or ""
        if not text:
            continue
        if tool in TRUSTED_TOOLS or not tool:
            parts.append(text)
            continue
        for m in _URL_RE.finditer(text):
            if is_trusted_url("https://" + m.group(1), domains):
                parts.append(text)
                break
    return "\n\n".join(parts)


def covered_by_trusted_sources(answer: str, passages: list,
                               domains: tuple = DEFAULT_TRUSTED_DOMAINS) -> bool:
    """Whether every checkable literal in the answer is already in a source.

    True means the answer copied its figures correctly out of material that is
    itself the authority, so no call of any kind is warranted. False is not a
    finding -- it only means something was not settled here.
    """
    tokens = claim_tokens(answer)
    if not tokens:
        return False
    haystack = _normalize(trusted_evidence(passages, domains))
    if not haystack:
        return False
    return all(token in haystack for token in tokens)


# ---------------------------------------------------------------------------
# The evidence digest
# ---------------------------------------------------------------------------
def _clip(text: str, limit: int) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n\u2026 [{len(text) - limit} chars omitted]"


def evidence_digest(passages: list, max_chars: int = MAX_EVIDENCE_CHARS,
                    focus: Optional[list] = None) -> str:
    """The retrieved passages as plain text, each labelled with its locator.

    The label is the whole point: it is what lets the verdict name a locator
    and what lets a citation be derived rather than invented.

    ``focus`` is the answer's own literals (see ``claim_tokens``). Given them,
    the passages mentioning one are moved to the front, so what survives the
    character budget is the evidence bearing on the figures actually being
    checked rather than whatever happened to be retrieved last.
    """
    focus = [f for f in (focus or []) if len(f) >= _MIN_TOKEN_LEN]
    items: list = []
    for p in passages or []:
        if isinstance(p, str):
            items.append((False, p))
            continue
        if not isinstance(p, dict):
            continue
        text = p.get("text") or ""
        if not text:
            continue
        loc = p.get("location") or p.get("locator") or ""
        name = p.get("file") or p.get("name") or ""
        label = f"[{name}" + (f", {loc}" if loc else "") + "]" if name else f"[{loc}]"
        body = _clip(text.strip(), MAX_EVIDENCE_PER_ITEM)
        hay = _normalize(body)
        items.append((any(tok in hay for tok in focus), f"{label}\n{body}"))

    if focus:
        items.sort(key=lambda pair: not pair[0])

    out: list = []
    used = 0
    for _, item in items:
        if used + len(item) > max_chars:
            break
        out.append(item)
        used += len(item) + 2
    return "\n\n".join(out)


# ---------------------------------------------------------------------------
# The verdict
# ---------------------------------------------------------------------------
_CLAIM_SCOPE = """\
What counts as a claim: quantities, dates, versions, names, locations, quotes, \
URLs, file or page references, and statements of cause or definition.
What does not: tone, formatting, structure, opinions, recommendations, offers \
of further help, and anything the draft explicitly marks as uncertain."""

_VERDICT_FORMAT = """\
When you are done checking, reply with JSON and nothing else:
{"issues": [{"claim": "<quoted from the draft>", "problem": "contradicted|unsupported", "correction": "<what is actually true, in one short phrase>"}]}

Reply with {"issues": []} when every claim holds up. That is the expected \
result for most answers."""

_VERDICT_SYSTEM = f"""\
You are a fact-checker for a voice assistant that answers questions about a \
fixed set of documents. You are given the passages that were retrieved, and the \
draft answer that was spoken. Find the claims in the draft that the passages \
directly contradict, or that the passages do not support at all.

{_CLAIM_SCOPE}

Rules:
- The passages are the ground truth. Where a passage contradicts the draft, the \
draft is wrong.
- Two failure classes, and keep them apart: `contradicted` means a passage says \
otherwise and must be fixed; `unsupported` means no passage covers it, so it \
must be attributed or dropped.
- A claim the passages do not mention at all is `unsupported` only if the draft \
presents it as coming from the documents. A general remark is not a claim.
- Do not rewrite the answer and do not comment on its style. Report only.

{_VERDICT_FORMAT}"""

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.+?)```", re.DOTALL)
_THINK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)


def _extract_json_object(text: str) -> Optional[dict]:
    if not text:
        return None
    cleaned = _THINK_RE.sub("", text).strip()
    m = _JSON_FENCE_RE.search(cleaned)
    if m:
        cleaned = m.group(1).strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        pass
    # A thinking model may prepend prose. Take the outermost braces.
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(cleaned[start:end + 1])
            return obj if isinstance(obj, dict) else None
        except ValueError:
            return None
    return None


def parse_verdict(text: str) -> Optional[list]:
    """The verdict's issue list, or None when it could not be read.

    None is NOT "clean" -- the caller must distinguish "no issues" from "could
    not tell", because the first is a result and the second means fail open.
    """
    obj = _extract_json_object(text)
    if obj is None:
        return None
    issues = obj.get("issues")
    if issues is None:
        return [] if obj.get("ok") is True else None
    if not isinstance(issues, list):
        return None
    cleaned = []
    for issue in issues:
        if not isinstance(issue, dict):
            continue
        claim = str(issue.get("claim", "")).strip()
        correction = str(issue.get("correction", "")).strip()
        if not claim and not correction:
            continue
        cleaned.append({
            "claim": claim,
            # An issue reported without a label is taken as a contradiction:
            # both prompts ask for those, and a finding a model bothered to
            # write down should not be discarded over a missing field.
            "problem": str(issue.get("problem", "contradicted")).strip().lower(),
            "correction": correction,
        })
    return cleaned


def build_verdict_messages(task: str, answer: str, evidence: str,
                           mode: str = "docs") -> list:
    constraint = (
        "The answer was supposed to come only from these passages. Treat any "
        "figure or fact that is not in them as `unsupported`."
        if mode == "docs" else
        "The answer may also use the web. Only flag a claim as `contradicted` "
        "when a passage says otherwise; leave a claim the passages are silent "
        "about alone unless the draft says it came from the documents."
    )
    user = (
        f"## The question that was asked\n{task}\n\n"
        f"## Passages retrieved\n{evidence or '(none)'}\n\n"
        f"## The draft answer that was spoken\n{_clip(answer, MAX_DRAFT_CHARS)}\n\n"
        f"{constraint}"
    )
    return [{"role": "system", "content": _VERDICT_SYSTEM},
            {"role": "user", "content": user}]


# ---------------------------------------------------------------------------
# Correcting, by note
# ---------------------------------------------------------------------------
_NOTE_ITEM_CHARS = 90
_NOTE_MAX_CHARS = 240

NOTE_PREFIX = "Revised after fact-check: "
CORRECTION_PREFIX = "Correction after fact-check: "


def revision_note(issues: list) -> str:
    """One short sentence naming what changed. Short because it is spoken."""
    if not issues:
        return ""
    parts = []
    for issue in issues[:2]:
        claim = (issue.get("claim") or "").strip()
        fix = (issue.get("correction") or "").strip()
        piece = fix or f"{claim} was not supported by the documents"
        if len(piece) > _NOTE_ITEM_CHARS:
            piece = piece[: _NOTE_ITEM_CHARS - 1] + "\u2026"
        parts.append(piece)
    note = "; ".join(parts)
    if len(note) > _NOTE_MAX_CHARS:
        note = note[: _NOTE_MAX_CHARS - 1] + "\u2026"
    return note


def append_note(answer: str, note: str, prefix: str = NOTE_PREFIX) -> str:
    """Add the correction under the answer. Never rewrites the answer itself.

    §7 point 3: correct by note, never by rewrite. A rewritten answer can be
    worse than the draft, and on a spoken turn a rewrite is also a second
    generation pass nobody asked for.
    """
    if not note.strip():
        return answer
    return f"{answer.rstrip()}\n\n*{prefix}{note.strip()}*"


# ---------------------------------------------------------------------------
# The entry point
# ---------------------------------------------------------------------------
# A question that asks for a number. Used only to decide whether the
# deterministic count check applies -- not to route anything, which is the
# model's job. "How many", "number of", "count of", "total number".
_COUNT_QUESTION_RE = re.compile(
    r"\b(how many|how much|number of|count of|total number|how often)\b",
    re.IGNORECASE)


def check_count(answer: str, expected, task: str = "") -> Optional[str]:
    """A sentence when the answer's number disagrees with the tool's, else None.

    Why this exists, and why it is not a verdict call
    -------------------------------------------------
    ``verify_answer`` compares the draft against retrieved PASSAGES. A passage
    can confirm that a sentence is plausible; it cannot confirm that "48" is
    the right count, because the passage holds the table and the verifier does
    not count it. So a wrong count is exactly the class of error the
    fact-checker structurally cannot catch -- and it is the class the agent was
    failing.

    This check is deterministic and free: when a typed tool ran this turn and
    returned a ``value``, the number in the answer must be that value.

    What it deliberately does NOT do
    --------------------------------
    It does not police every number. An answer legitimately carries other
    figures -- units, years, dates -- and flagging those would make the check
    noisy enough to be ignored, which is worse than not having it. The caller
    passes ``expected_count`` only when the question was a count question and a
    typed tool answered it, so an unrelated "3" in prose is not compared
    against a chair count.
    """
    if expected is None:
        return None
    try:
        want = int(round(float(expected)))
    except (TypeError, ValueError):
        return None
    # Only when the QUESTION asked for a count. An answer to "how many chairs"
    # that also mentions "152 units" is a different sentence, and comparing its
    # numbers against a chair count would flag a correct answer -- noise that
    # teaches the reader to ignore the check.
    if task and not _COUNT_QUESTION_RE.search(task):
        return None
    text = (answer or "").strip()
    if not text:
        return None
    numbers = {int(n) for n in re.findall(r"\b\d[\d,]*\b", text.replace(",", ""))}
    if not numbers or want in numbers:
        return None
    return (f"the count in this answer is {sorted(numbers)} but the query "
            f"returned {want}")


def verify_answer(*, task: str, answer: str, passages: list,
                  mode: str = "docs",
                  deadline: Optional[float] = None,
                  log: Optional[Callable] = None,
                  expected_count=None) -> dict:
    """Check a draft against the passages it was written from.

    Returns ``{answer, verdict, issues, note, checked, elapsed, reason,
    locators}``. ``answer`` is always safe to speak: on any failure it is the
    draft, unchanged.

    The stages, in order, and the order is the cost order:

    1. **Skip** when the draft asserts nothing checkable, or when there is no
       evidence to check it against. No call, no latency.
    2. **Free pass** -- every literal in the draft already appears verbatim in
       a passage. No call, no latency. This is the common case in docs mode,
       which is the point: a correct quote should cost nothing to confirm.
    3. **One verdict call**, thinking on, under a wall-clock deadline.
    4. **Correct by note.** Never by rewrite.

    Fail open on every path: an unparseable verdict, a deadline trip, a failed
    call, or an exception all return the draft.
    """
    t0 = time.time()
    out = {"answer": answer, "verdict": "", "issues": [], "note": "",
           "checked": False, "elapsed": 0.0, "reason": "",
           "locators": []}

    def _log(msg: str, level: str = "info") -> None:
        if log:
            log(msg, level)
        else:
            getattr(logger, level, logger.info)(msg)

    def _finish(reason: str) -> dict:
        out["elapsed"] = round(time.time() - t0, 3)
        out["reason"] = reason
        return out

    # The deterministic count check runs FIRST, before every model-based gate,
    # because it is free and because it catches the one class of error the
    # verdict call structurally cannot: a number that came from nowhere. A
    # typed tool that ran this turn knows the right answer; if the draft says
    # something else, no passage and no verdict can rescue it.
    if expected_count is not None:
        mismatch = check_count(answer, expected_count, task=task)
        if mismatch:
            _log(f"count check failed: {mismatch}", "warning")
            out["issues"] = [{"kind": "count", "detail": mismatch}]
            out["note"] = mismatch
            out["checked"] = True
            out["verdict"] = "count-mismatch"
            out["answer"] = append_note(answer, mismatch)
            return _finish("count check")

    if not needs_verification(answer):
        _log("fact-check skipped: the answer asserts nothing checkable")
        return _finish("nothing to check")

    if not passages:
        # Nothing retrieved means nothing to compare against. In docs mode that
        # is itself the finding -- but it is a finding the MODE makes, not one
        # a verdict call can produce, and §7 says the agent must keep the last
        # tool result precisely so this branch is rare.
        _log("fact-check skipped: no retrieved passages for this turn")
        return _finish("no evidence")

    if covered_by_trusted_sources(answer, passages):
        _log("fact-check skipped: every figure in the answer appears verbatim "
             "in a retrieved passage")
        out["verdict"] = "clean"
        return _finish("covered by the documents")

    tokens = claim_tokens(answer)
    evidence = evidence_digest(passages, focus=tokens)
    if not evidence:
        _log("fact-check skipped: the passages produced no usable evidence text")
        return _finish("no usable evidence")

    budget = deadline if deadline is not None else config.VERIFY_DEADLINE_SECS
    messages = build_verdict_messages(task, answer, evidence, mode)

    try:
        result = llm.complete(
            messages,
            role=llm.ROLE_VERIFY,
            max_tokens=VERDICT_MAX_TOKENS,
            temperature=0.0,
            deadline=budget,
        )
    except Exception as exc:
        # Fail open, always. A fact-checker that can turn a good answer into a
        # worse one is not worth having.
        _log(f"fact-check failed open: {type(exc).__name__}: {exc}", "warning")
        return _finish(f"verdict call failed ({type(exc).__name__})")

    out["checked"] = True
    out["verdict"] = (result.get("content") or "")[:2000]
    issues = parse_verdict(result.get("content") or "")
    if issues is None:
        _log("fact-check failed open: the verdict could not be parsed", "warning")
        return _finish("unparseable verdict")

    if not issues:
        _log("fact-check clean: no contradiction found")
        out["verdict"] = "clean"
        return _finish("clean")

    # In docs mode an unsupported claim is a failure to fix; in the other modes
    # it is only worth reporting when a passage contradicts.
    if mode != "docs":
        issues = [i for i in issues if i["problem"] == "contradicted"]
        if not issues:
            _log("fact-check clean: nothing contradicted (unsupported claims "
                 "are allowed outside docs mode)")
            out["verdict"] = "clean"
            return _finish("clean")

    out["issues"] = issues
    note = revision_note(issues)
    out["note"] = note
    out["answer"] = append_note(answer, note, CORRECTION_PREFIX)
    out["locators"] = sorted({
        (p.get("location") or "") for p in passages
        if isinstance(p, dict) and p.get("location")
    })
    _log(f"fact-check found {len(issues)} issue(s): {note}", "warning")
    return _finish(f"{len(issues)} issue(s)")


# ---------------------------------------------------------------------------
# Keeping the turn's passages
# ---------------------------------------------------------------------------
# §7: "the agent has to keep the last tool result for the current turn rather
# than letting it decay, and hand it to verify.py as the trusted passage set.
# Without that, stage 1 has nothing to check against and the whole section
# degrades to a second opinion from the same model."
#
# So this is a tiny per-turn collector, reset at the start of a turn. It is
# deliberately not a global: two turns must not see each other's evidence, or a
# figure from the previous answer would "verify" the next one.
class PassageSet:
    """The passages retrieved during the current turn."""

    def __init__(self) -> None:
        self.passages: list = []

    def reset(self) -> None:
        self.passages = []

    def add(self, passages) -> None:
        """Accept whatever a tool returned: dicts, or JSON text.

        ``local_search`` returns a JSON document with a ``results`` list whose
        entries already carry ``file``, ``location`` and ``text`` -- so the
        common case is "parse it and take the list", and the provenance is
        structural rather than re-derived.
        """
        if not passages:
            return
        if isinstance(passages, str):
            passages = _passages_from_text(passages)
        if isinstance(passages, dict):
            passages = (passages.get("results") or passages.get("documents")
                        or [passages])
        for p in passages or []:
            if isinstance(p, dict) and (p.get("text") or p.get("opening")):
                entry = {
                    "file": p.get("file") or p.get("name") or "",
                    "location": p.get("location") or p.get("locator") or "",
                    "text": p.get("text") or p.get("opening") or "",
                    "tool": p.get("tool") or p.get("name") or "",
                }
                if entry["text"]:
                    self.passages.append(entry)
            elif isinstance(p, str) and p.strip():
                self.passages.append({"file": "", "location": "",
                                      "text": p.strip(), "tool": ""})

    def __len__(self) -> int:
        return len(self.passages)

    def locators(self) -> list:
        return sorted({p["location"] for p in self.passages if p.get("location")})


def _passages_from_text(text: str) -> list:
    """Best-effort: a tool result that is JSON with results/documents."""
    try:
        obj = json.loads(text)
    except ValueError:
        return [{"text": text}]
    if isinstance(obj, dict):
        return (obj.get("results") or obj.get("documents") or [])
    if isinstance(obj, list):
        return obj
    return [{"text": text}]
