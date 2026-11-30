"""WanDog -- offline tests for the validated-answers pass (ME4 §8, step 5).

Everything here is pure string work or a stubbed call, so it runs in CI with no
model and no network. The one assertion worth keeping forever is in section 4:
a +2 token delta on a vision probe must be classified as NO VISION. That single
check is the regression guard for ollama/ollama#18527, which shipped, was fixed,
and regressed again inside three months.

Run:  .venv/bin/python test_verify.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config
import llm
import verify

_ok = True


def check(label: str, cond: bool, detail: str = "") -> None:
    global _ok
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + ("" if cond else f"  [{str(detail)[:300]}]"))
    if not cond:
        _ok = False


PASSAGES = [
    {"file": "RF Q1.xlsx", "location": "sheet Bisection",
     "text": "x = 7.049354551180791\nf(x) = -0.00020786064743560928"},
    {"file": "03 Systems of Linear Equations.pdf", "location": "page 18",
     "text": "Iterative Methods: Jacobi, Gauss-Seidel, Successive (Over) "
             "Relaxation. Direct Methods (m=n): Inverse, Cramer's rule, LU "
             "Decomposition. Direct (m>=n): Gaussian elimination, Gauss-Jordan."},
]


# ---------------------------------------------------------------------------
# 1. The claim gate
# ---------------------------------------------------------------------------
def test_gate() -> bool:
    print("\n1. The gate: a short voice answer still gets checked")

    check("a bare number is a claim",
          verify.needs_verification("The root is 7.0494 after 21 iterations."))
    check("a short voice answer with a figure is a claim",
          verify.needs_verification("About 4.9 seconds, roughly."),
          "MIN_ANSWER_CHARS must be lower than OnIt's 80")
    check("prose with no literal is not a claim",
          not verify.needs_verification("I have read the deck, ask me about any slide."))
    check("a self-report is not a claim",
          not verify.needs_verification(
              "That is not in the files you gave me, sorry about that."))
    check("the threshold is configurable",
          isinstance(config.VERIFY_MIN_ANSWER_CHARS, int))
    check("it is below OnIt's 80 (a voice answer is shorter)",
          config.VERIFY_MIN_ANSWER_CHARS < 80, config.VERIFY_MIN_ANSWER_CHARS)
    return _ok


# ---------------------------------------------------------------------------
# 2. Claim tokens and the free pass
# ---------------------------------------------------------------------------
def test_free_pass() -> bool:
    print("\n2. The free pass: a figure already in a passage costs nothing")

    toks = verify.claim_tokens("The root is 7.049354551180791, page 12, about 71%.")
    check("numbers are tokens", "7.049354551180791" in toks, toks)
    check("a percentage is a token", "71%" in toks, toks)
    check("a page number is a token", "12" in toks, toks)

    check("covered when every literal is in a passage",
          verify.covered_by_trusted_sources(
              "The bisection sheet gives 7.049354551180791.", PASSAGES))
    check("not covered when one literal is absent",
          not verify.covered_by_trusted_sources(
              "The bisection sheet gives 3.14159.", PASSAGES))
    check("not covered when there are no passages",
          not verify.covered_by_trusted_sources("The value is 7.", []))

    # A tool that is not a source must not clear a claim: a web search is not
    # authoritative about the user's own file.
    untrusted = [{"file": "x", "location": "", "text": "7.049354551180791",
                  "tool": "search"}]
    check("a non-retrieval tool does not count as evidence",
          not verify.covered_by_trusted_sources(
              "The sheet gives 7.049354551180791.", untrusted))

    # The digest has to carry the locator, or a citation cannot be derived.
    digest = verify.evidence_digest(PASSAGES)
    check("the digest labels the file", "RF Q1.xlsx" in digest, digest[:200])
    check("the digest labels the locator", "sheet Bisection" in digest, digest[:200])
    check("the digest carries the text", "7.049354551180791" in digest, "")
    return _ok


# ---------------------------------------------------------------------------
# 3. Verdict parsing: the four shapes that actually arrive
# ---------------------------------------------------------------------------
def test_verdict_parse() -> bool:
    print("\n3. Verdict parsing, including the shapes a model really sends")

    check("clean JSON parses",
          verify.parse_verdict('{"issues": []}') == [])
    issues = verify.parse_verdict(json.dumps({"issues": [
        {"claim": "3.14159", "problem": "contradicted",
         "correction": "7.0494"}]}))
    check("an issue parses", issues and issues[0]["problem"] == "contradicted",
          issues)
    fenced = verify.parse_verdict(
        '```json\n{"issues": [{"claim": "a", "problem": "unsupported", '
        '"correction": "b"}]}\n```')
    check("a fenced block parses", fenced and len(fenced) == 1, fenced)
    thinky = verify.parse_verdict(
        '<think>Let me check the sheet.</think>{"issues": []}')
    check("a thinking preamble is stripped", thinky == [], thinky)
    prose = verify.parse_verdict(
        'I checked the passages.\n{"issues": []}\nThat is all.')
    check("surrounding prose is tolerated", prose == [], prose)
    check("garbage is None, NOT clean",
          verify.parse_verdict("I could not check that.") is None,
          "None must be distinguishable from [] so the caller can fail open")
    check("a missing issues key is None",
          verify.parse_verdict('{"ok": false}') is None)
    check("an issue with no correction is kept if it has a claim",
          len(verify.parse_verdict(
              '{"issues": [{"claim": "x", "problem": "contradicted"}]}')) == 1)
    check("an empty issue is dropped",
          verify.parse_verdict('{"issues": [{}]}') == [])
    return _ok


# ---------------------------------------------------------------------------
# 4. The vision probe: the #18527 regression guard
# ---------------------------------------------------------------------------
def test_vision_probe() -> bool:
    print("\n4. The vision probe treats a small delta as NO VISION (#18527)")

    saved_post = llm._post
    saved_key = config.resolve_llm_api_key
    config.resolve_llm_api_key = lambda: "test-key"

    def stub(delta, with_answer="Blue"):
        def _post(url, body, key, timeout):
            has_image = any(
                isinstance(m.get("content"), list) for m in body["messages"])
            return {"choices": [{"message": {"content": with_answer}}],
                    "usage": {"prompt_tokens": 100 + (delta if has_image else 0)}}
        return _post

    try:
        llm.reset_probe_cache()
        llm._post = stub(2)
        v = llm.probe_vision("stub-model", force=True)
        check("a +2 delta is classified as NO vision", v["vision"] is False, v)
        check("and the delta is reported", v["delta"] == 2, v)

        llm.reset_probe_cache()
        llm._post = stub(184)
        v = llm.probe_vision("stub-model", force=True)
        check("a +184 delta is classified as vision", v["vision"] is True, v)

        llm.reset_probe_cache()
        llm._post = stub(llm.VISION_MIN_DELTA - 1)
        v = llm.probe_vision("stub-model", force=True)
        check("just below the threshold is still no vision",
              v["vision"] is False, v)

        llm.reset_probe_cache()
        llm._post = stub(llm.VISION_MIN_DELTA)
        v = llm.probe_vision("stub-model", force=True)
        check("exactly at the threshold is vision", v["vision"] is True, v)

        # The cache: a second call must not re-probe, because a probe is two
        # round-trips and this runs on every start.
        calls = {"n": 0}
        base = stub(184)

        def counting(url, body, key, timeout):
            calls["n"] += 1
            return base(url, body, key, timeout)
        llm.reset_probe_cache()
        llm._post = counting
        llm.probe_vision("stub-model", force=True)
        llm.probe_vision("stub-model")
        check("the verdict is cached for the process", calls["n"] == 2, calls)

        # A model that answers with no usage counts at all cannot be measured,
        # and must not be reported as working.
        llm.reset_probe_cache()

        def no_usage(url, body, key, timeout):
            return {"choices": [{"message": {"content": "Blue"}}]}
        llm._post = no_usage
        v = llm.probe_vision("stub-model", force=True)
        check("no prompt_tokens means no verdict", v["vision"] is False, v)
        check("and it says why", "prompt_tokens" in v["detail"], v)

        # An HTTP error is a failure, not a success.
        llm.reset_probe_cache()

        def boom(url, body, key, timeout):
            raise ValueError("HTTP 500")
        llm._post = boom
        v = llm.probe_vision("stub-model", force=True)
        check("a failed probe is not vision", v["vision"] is False, v)
    finally:
        llm._post = saved_post
        config.resolve_llm_api_key = saved_key
        llm.reset_probe_cache()
    return _ok


# ---------------------------------------------------------------------------
# 5. The model router: fallback and the breaker
# ---------------------------------------------------------------------------
def test_router() -> bool:
    print("\n5. The router falls back, and the breaker stops the retry storm")

    saved_post = llm._post
    saved_key = config.resolve_llm_api_key
    saved_primary = config.LLM_MODEL
    saved_fallback = config.LLM_MODEL_FALLBACK
    config.resolve_llm_api_key = lambda: "test-key"

    def fake_post(status_by_model):
        """A _post that fails for the models named in status_by_model."""
        def _post(url, body, key, timeout):
            model = body["model"]
            if model in status_by_model:
                import urllib.error
                raise urllib.error.HTTPError(
                    url, status_by_model[model], "gone", {}, None)
            return {"choices": [{"message": {"content": f"answered by {model}"}}],
                    "usage": {"prompt_tokens": 10}}
        return _post

    try:
        config.LLM_MODEL = "primary-model"
        config.LLM_MODEL_FALLBACK = "fallback-model"
        llm._breaker.record_ok()

        llm._post = fake_post({})
        r = llm.complete([{"role": "user", "content": "hi"}], role=llm.ROLE_VOICE)
        check("the primary answers when it works",
              r["model"] == "primary-model" and not r["fell_back"], r)

        # A 404 on the model name: the turn must still complete, on the fallback.
        llm._breaker.record_ok()
        llm._post = fake_post({"primary-model": 404})
        r = llm.complete([{"role": "user", "content": "hi"}], role=llm.ROLE_VOICE)
        check("a 404 model still completes the turn", r["content"], r)
        check("and the fallback is named", r["fell_back"] and
              r["model"] == "fallback-model", r)

        # The breaker: after LLM_FAILURE_THRESHOLD consecutive primary failures,
        # the next call must go STRAIGHT to the fallback -- no primary attempt.
        # A voice agent that re-discovers a dead model every turn adds a full
        # timeout to every turn.
        llm._breaker.record_ok()
        llm._post = fake_post({"primary-model": 404})
        for _ in range(config.LLM_FAILURE_THRESHOLD):
            llm.complete([{"role": "user", "content": "hi"}], role=llm.ROLE_VOICE)
        check("the breaker opened", llm.breaker_state()["open"],
              llm.breaker_state())

        attempted = []

        def watch(url, body, key, timeout):
            attempted.append(body["model"])
            return {"choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 5}}
        llm._post = watch
        r = llm.complete([{"role": "user", "content": "hi"}], role=llm.ROLE_VOICE)
        check("an open breaker does not re-try the primary",
              attempted == ["fallback-model"], attempted)
        check("and the answer still comes back", r["content"] == "ok", r)

        # A 400 is OURS (a malformed request), not the model's. Falling back
        # would double the latency of a bug.
        llm._breaker.record_ok()
        llm._post = fake_post({"primary-model": 400})
        try:
            llm.complete([{"role": "user", "content": "hi"}], role=llm.ROLE_VOICE)
            check("a 400 does not fall back", False, "it fell back")
        except llm.ModelUnavailable:
            check("a 400 does not fall back", True)

        # The deadline: a thinking model will reason for 20 s, so the call is
        # bounded by wall-clock. This must raise, not return a half answer.
        llm._breaker.record_ok()

        def slow(url, body, key, timeout):
            import time as _t
            _t.sleep(0.3)
            return {"choices": [{"message": {"content": "late"}}],
                    "usage": {"prompt_tokens": 5}}
        llm._post = slow
        try:
            llm.complete([{"role": "user", "content": "hi"}], role=llm.ROLE_VERIFY,
                         deadline=0.05)
            check("a blown deadline raises", False, "it returned")
        except llm.ModelUnavailable:
            check("a blown deadline raises", True)

        # Per-role thinking: voice gets reasoning_effort none, verify gets
        # nothing (thinking on). §3.3, and the reason it is per-role.
        check("voice asks for thinking off",
              llm.thinking_fields("voice").get("reasoning_effort") == "none",
              llm.thinking_fields("voice"))
        check("verify asks for nothing (thinking on)",
              llm.thinking_fields("verify") == {},
              llm.thinking_fields("verify"))
        check("vision asks for nothing (thinking on)",
              llm.thinking_fields("vision") == {})
    finally:
        llm._post = saved_post
        config.resolve_llm_api_key = saved_key
        config.LLM_MODEL = saved_primary
        config.LLM_MODEL_FALLBACK = saved_fallback
        llm._breaker.record_ok()
    return _ok


# ---------------------------------------------------------------------------
# 6. verify_answer: fail open on every path
# ---------------------------------------------------------------------------

def test_thinking_budget() -> bool:
    """A thinking role's max_tokens must cover reasoning AND content.

    Measured defect: the vision role thinks, and reasoning is billed to the
    same max_tokens as the answer. With max_tokens=600, a dense diagram spent
    all 600 on reasoning and returned content "" -- no exception, no caption,
    which reads as "the model found nothing in this image". Four of the seven
    images in the ME4 sample corpus were silently empty because of it.
    """
    print("\n8. a thinking role gets room for reasoning on top of its answer")

    saved_post = llm._post
    saved_key = config.resolve_llm_api_key
    saved_thinking = config.LLM_THINKING_VISION
    config.resolve_llm_api_key = lambda: "test-key"
    seen: list = []

    def capture(url, body, key, timeout):
        seen.append({"model": body["model"], "max_tokens": body["max_tokens"]})
        return {"choices": [{"message": {"content": "a caption"}}],
                "usage": {"prompt_tokens": 10}}

    try:
        llm._breaker.record_ok()
        llm._post = capture

        config.LLM_THINKING_VISION = True
        seen.clear()
        llm.complete([{"role": "user", "content": "x"}], role=llm.ROLE_VISION,
                     max_tokens=600)
        check("a thinking role's budget exceeds the requested content",
              seen and seen[0]["max_tokens"] > 600, seen)

        config.LLM_THINKING_VISION = False
        seen.clear()
        llm.complete([{"role": "user", "content": "x"}], role=llm.ROLE_VISION,
                     max_tokens=600)
        check("a non-thinking role's budget is exactly what was asked",
              seen and seen[0]["max_tokens"] == 600, seen)

        # The voice role must never be inflated: it is the one on a stopwatch.
        seen.clear()
        llm.complete([{"role": "user", "content": "x"}], role=llm.ROLE_VOICE,
                     max_tokens=120)
        check("the voice role is not inflated",
              seen and seen[0]["max_tokens"] == 120, seen)
    finally:
        llm._post = saved_post
        config.resolve_llm_api_key = saved_key
        config.LLM_THINKING_VISION = saved_thinking
        llm._breaker.record_ok()
    return _ok


def test_image_formats() -> bool:
    """A format the encoder refuses is converted, not sent and rejected.

    Measured defect: every .bmp and .gif in the sample corpus came back
    `HTTP 400 invalid image input`, because the MIME map advertises image/bmp
    and image/gif and the encoder accepts neither. Declaring a type is not the
    same as the server supporting it.
    """
    print("\n9. an image the encoder refuses is re-encoded to PNG")

    import base64
    import tempfile
    from pathlib import Path as _P

    try:
        from PIL import Image
    except ImportError:
        check("Pillow is present (needed for the conversion)", False, "no PIL")
        return _ok

    d = _P(tempfile.mkdtemp())
    for ext, fmt in ((".bmp", "BMP"), (".gif", "GIF"), (".tif", "TIFF")):
        path = d / f"probe{ext}"
        Image.new("RGB", (8, 8), (200, 30, 30)).save(path, format=fmt)
        part = llm.image_part(str(path))
        url = part["image_url"]["url"]
        check(f"{ext} is sent as png", url.startswith("data:image/png;base64,"),
              url[:40])

    for ext, fmt in ((".png", "PNG"), (".jpg", "JPEG")):
        path = d / f"native{ext}"
        Image.new("RGB", (8, 8), (30, 200, 30)).save(path, format=fmt)
        part = llm.image_part(str(path))
        url = part["image_url"]["url"]
        want = "image/png" if ext == ".png" else "image/jpeg"
        check(f"{ext} is passed through untouched",
              url.startswith(f"data:{want};base64,"), url[:40])
    return _ok

def test_fail_open() -> bool:
    print("\n6. verify_answer fails OPEN on every failure path")

    saved_complete = llm.complete
    try:
        # A draft covered by the passages: no call at all.
        calls = {"n": 0}

        def counting(*a, **kw):
            calls["n"] += 1
            return {"content": '{"issues": []}'}
        llm.complete = counting
        r = verify.verify_answer(task="q", answer="The root is 7.049354551180791.",
                                 passages=PASSAGES)
        check("a covered answer costs no call", calls["n"] == 0, calls)
        check("and is returned unchanged", r["answer"] ==
              "The root is 7.049354551180791.", r)
        check("with a reason", r["reason"], r)

        # No passages: nothing to check against, so no call and no change.
        r = verify.verify_answer(task="q", answer="The root is 3.14159.",
                                 passages=[])
        check("no evidence means no call", calls["n"] == 0, calls)
        check("and the draft is unchanged", r["answer"] == "The root is 3.14159.")

        # A call that raises: fail open.
        def boom(*a, **kw):
            raise RuntimeError("endpoint down")
        llm.complete = boom
        r = verify.verify_answer(task="q", answer="The root is 3.14159.",
                                 passages=PASSAGES)
        check("a failed call returns the draft", r["answer"] == "The root is 3.14159.",
              r)
        check("and says it failed open", "failed" in r["reason"], r["reason"])

        # An unparseable verdict: fail open, NOT treated as clean.
        llm.complete = lambda *a, **kw: {"content": "I cannot tell."}
        r = verify.verify_answer(task="q", answer="The root is 3.14159.",
                                 passages=PASSAGES)
        check("an unparseable verdict returns the draft",
              r["answer"] == "The root is 3.14159.", r)
        check("and is reported as unparseable", "unparseable" in r["reason"],
              r["reason"])

        # A clean verdict: the draft is returned byte for byte.
        llm.complete = lambda *a, **kw: {"content": '{"issues": []}'}
        draft = "The root is 3.14159."
        r = verify.verify_answer(task="q", answer=draft, passages=PASSAGES)
        check("a clean verdict leaves the draft alone", r["answer"] == draft, r)
        check("and is marked checked", r["checked"] is True, r)

        # A finding: corrected by NOTE, never by rewrite.
        llm.complete = lambda *a, **kw: {"content": json.dumps({"issues": [
            {"claim": "3.14159", "problem": "contradicted",
             "correction": "7.049354551180791"}]})}
        r = verify.verify_answer(task="q", answer=draft, passages=PASSAGES,
                                 mode="docs")
        check("a contradiction is appended as a note",
              r["answer"].startswith(draft), r["answer"])
        check("with the correction prefix",
              verify.CORRECTION_PREFIX in r["answer"], r["answer"])
        check("the draft itself is not rewritten", draft in r["answer"], "")
        check("the issue is reported", len(r["issues"]) == 1, r["issues"])

        # Outside docs mode, an `unsupported` claim is not worth a correction:
        # the web is allowed to have said it.
        llm.complete = lambda *a, **kw: {"content": json.dumps({"issues": [
            {"claim": "x", "problem": "unsupported", "correction": "y"}]})}
        r = verify.verify_answer(task="q", answer=draft, passages=PASSAGES,
                                 mode="hybrid")
        check("unsupported is dropped outside docs mode", r["answer"] == draft, r)

        # A contradiction IS still worth correcting outside docs mode.
        llm.complete = lambda *a, **kw: {"content": json.dumps({"issues": [
            {"claim": "x", "problem": "contradicted", "correction": "y"}]})}
        r = verify.verify_answer(task="q", answer=draft, passages=PASSAGES,
                                 mode="hybrid")
        check("a contradiction is corrected in every mode",
              verify.CORRECTION_PREFIX in r["answer"], r)

        # The note is SHORT: it is spoken.
        long_fix = "x" * 500
        llm.complete = lambda *a, **kw: {"content": json.dumps({"issues": [
            {"claim": "a", "problem": "contradicted", "correction": long_fix}]})}
        r = verify.verify_answer(task="q", answer=draft, passages=PASSAGES)
        note = r["note"]
        check("the note is bounded for speech", len(note) <= 250, len(note))
    finally:
        llm.complete = saved_complete
    return _ok


# ---------------------------------------------------------------------------
# 7. The per-turn passage set
# ---------------------------------------------------------------------------
def test_passage_set() -> bool:
    print("\n7. The passage set is per-turn and never leaks across turns")

    ps = verify.PassageSet()
    check("starts empty", len(ps) == 0)
    ps.add(json.dumps({"results": [
        {"file": "a.pdf", "location": "page 3", "text": "the value is 42"}]}))
    check("a local_search result is collected", len(ps) == 1, ps.passages)
    check("the locator survives", ps.locators() == ["page 3"], ps.locators())
    ps.reset()
    check("reset empties it", len(ps) == 0,
          "evidence from one turn must never verify the next")

    ps.add({"documents": [{"file": "b", "location": "sheet S", "opening": "hi"}]})
    check("a documents payload is collected", len(ps) == 1, ps.passages)
    check("the opening is used as text", ps.passages[0]["text"] == "hi",
          ps.passages)

    ps.reset()
    ps.add("plain text, not JSON")
    check("plain text is accepted as one passage", len(ps) == 1, ps.passages)
    return _ok


def main() -> int:
    print("=" * 70)
    print("ME4 step 5 -- validated answers")
    print("=" * 70)
    for fn in (test_gate, test_free_pass, test_verdict_parse, test_vision_probe,
               test_router, test_thinking_budget, test_image_formats,
               test_fail_open, test_passage_set):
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
