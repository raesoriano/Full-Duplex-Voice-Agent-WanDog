"""WanDog -- the model layer: roles, fallback, and the vision probe.

ME4 plan §3. This module is deliberately small and has one job: every call that
leaves WanDog for the model endpoint goes through it, so the role split (§3.1),
the thinking knob (§3.3), the fallback and its breaker (§3.2), and the vision
probe (§3.5) are decided in ONE place instead of being scattered across
``agent.py``, ``ingest.py`` and ``verify.py``.

Why a router at all
-------------------
``main`` has a single ``LLM_MODEL`` and a single pair of settings. ME4 needs
four roles on two models with *different* thinking settings, and a per-role
setting is the whole point of §3.3: ``reasoning_effort: "none"`` makes
``deepseek`` faster (1.36 s -> 1.16 s) and ``gemma4`` slower (0.62 s -> 1.32 s),
measured 2026-11-30. One global knob cannot express that.

What is measured, not assumed
-----------------------------
The four facts this file encodes, all verified against the live endpoint on
2026-11-30 (see the numbers in ``config.py``):

1. ``chat_template_kwargs`` is a vLLM knob and Ollama ignores it. Today's
   ``agent.py`` sends exactly that, so thinking is *not* off on a non-streaming
   call -- and with a tight cap the whole budget goes to reasoning and
   ``content`` comes back empty. On a voice turn that is silence.
2. ``reasoning_effort: "none"`` is honoured and produces zero reasoning chunks.
3. Both ``name:cloud`` and bare ``name`` resolve. The catalogue lists only bare
   ids; the suffixed names are aliases and still work.
4. Vision works on both models today (+184 / +263 prompt tokens on a 96x96
   PNG), but the badge has been wrong in both directions inside one quarter
   (ollama/ollama#18527), so the probe stays and runs each start.

The probe rule, and the one assertion worth keeping forever: **a delta of a
few tokens means the image was dropped**, not that the model was cheap. A
2500x2000 image that costs +2 prompt tokens was never seen.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import struct
import time
import urllib.error
import urllib.request
import zlib
from typing import Any, Optional

import config

logger = logging.getLogger(__name__)

ROLE_VOICE = "voice"
ROLE_VISION = "vision"
ROLE_VERIFY = "verify"

# Roles and their models. `voice` speaks; the other two are side-jobs whose
# output nobody waits on with a stopwatch in hand, so they get the stronger
# model and thinking on (§3.6).
_ROLE_MODEL = {
    ROLE_VOICE: lambda: config.LLM_MODEL,
    ROLE_VISION: lambda: config.LLM_MODEL_VISION,
    ROLE_VERIFY: lambda: config.LLM_MODEL_VERIFY,
}
_ROLE_THINKING = {
    ROLE_VOICE: lambda: config.LLM_THINKING,
    ROLE_VISION: lambda: config.LLM_THINKING_VISION,
    ROLE_VERIFY: lambda: config.LLM_THINKING_VERIFY,
}


def model_for(role: str) -> str:
    return _ROLE_MODEL.get(role, _ROLE_MODEL[ROLE_VOICE])()


def thinking_for(role: str) -> bool:
    return _ROLE_THINKING.get(role, _ROLE_THINKING[ROLE_VOICE])()


def fallback_model() -> str:
    return config.LLM_MODEL_FALLBACK


# ---------------------------------------------------------------------------
# The request body: where the thinking knob actually lives
# ---------------------------------------------------------------------------
def thinking_fields(role: str, thinking: Optional[bool] = None) -> dict:
    """The body fields that turn thinking on or off for one role.

    Returns ``{}`` when the role wants thinking -- the model's default is on,
    and sending nothing is how you get it.

    When thinking must be OFF, two fields are sent and only one of them does
    anything on this endpoint:

      * ``reasoning_effort: "none"`` -- the field Ollama honours. Measured 0
        reasoning chunks, 1.16 s, correct content.
      * ``chat_template_kwargs.enable_thinking: False`` -- the vLLM spelling
        the agent sends today. Measured 60 chars of reasoning still produced,
        i.e. ignored. It is kept because a future endpoint may be vLLM and the
        field is harmless when ignored; it is NOT relied on.

    The order in the dict is the order of confidence, which is also the order
    of the comment above -- the one that works is first.
    """
    if (thinking_for(role) if thinking is None else thinking):
        return {}
    return {
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }


# ---------------------------------------------------------------------------
# One call, with the fallback and the breaker
# ---------------------------------------------------------------------------
class _Breaker:
    """Consecutive-failure breaker for the PRIMARY model (§3.2).

    Not a retry storm: after ``LLM_FAILURE_THRESHOLD`` consecutive primary
    failures, calls go straight to the fallback for ``LLM_FAILURE_COOLDOWN``
    seconds, then one call is allowed to probe the primary again. A voice agent
    that re-discovers a dead model on every turn adds a full timeout to every
    turn, which is the exact failure this prevents.
    """

    def __init__(self) -> None:
        self.failures = 0
        self.open_until = 0.0
        self.last_reason = ""

    def is_open(self) -> bool:
        return time.time() < self.open_until

    def record_ok(self) -> None:
        self.failures = 0
        self.open_until = 0.0
        self.last_reason = ""

    def record_failure(self, reason: str) -> None:
        self.failures += 1
        self.last_reason = reason
        if self.failures >= config.LLM_FAILURE_THRESHOLD:
            self.open_until = time.time() + config.LLM_FAILURE_COOLDOWN
            logger.warning(
                "model breaker OPEN for %.0fs after %d consecutive failures "
                "(last: %s)", config.LLM_FAILURE_COOLDOWN, self.failures, reason)

    def state(self) -> dict:
        return {
            "failures": self.failures,
            "open": self.is_open(),
            "seconds_left": max(0.0, round(self.open_until - time.time(), 1)),
            "last_reason": self.last_reason,
        }


_breaker = _Breaker()


def breaker_state() -> dict:
    return _breaker.state()


# Failures that are the MODEL's fault, so a fallback is the right answer. A
# 400 from a malformed request is ours and would fail on the fallback too --
# retrying it just doubles the latency of a bug.
_MODEL_LEVEL_STATUS = {404, 410, 429, 500, 502, 503, 504}


class ModelUnavailable(RuntimeError):
    """Both the primary and the fallback failed."""


def _post(url: str, body: dict, key: str, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": "Bearer " + key,
                 "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _content_of(data: dict) -> tuple[str, str]:
    """(content, reasoning) out of one chat-completion response.

    The two fields are separate on purpose: a thinking model puts its reasoning
    in ``reasoning`` (or ``thinking``) and the answer in ``content``. Reading
    only ``content`` is what made the "empty answer" bug look like a mute model.
    """
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning") or msg.get("thinking") or "")
    if isinstance(reasoning, list):
        reasoning = "".join(str(x) for x in reasoning)
    return content, str(reasoning)


def complete(
    messages: list,
    role: str = ROLE_VOICE,
    *,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    deadline: Optional[float] = None,
    allow_fallback: bool = True,
    tools: Optional[list] = None,
    thinking: Optional[bool] = None,
) -> dict:
    """One non-streaming completion, routed by role, with the fallback.

    Returns ``{content, reasoning, model, role, elapsed, prompt_tokens,
    completion_tokens, fell_back, finish_reason}``. ``content`` may be empty
    when the model spent everything on reasoning; that is reported, not hidden,
    because it is the symptom the caller has to handle.

    ``deadline`` is wall-clock and it is a *hard* bound on the whole call --
    the plan's §3.3/§7 point that a thinking model will happily reason for 20 s
    while a person waits in silence. When it trips, ``ModelUnavailable`` is
    raised rather than a half answer returned; the callers in this project all
    fail open.
    """
    key = config.resolve_llm_api_key()
    url = config.LLM_BASE_URL.rstrip("/") + "/chat/completions"
    mt = config.LLM_MAX_TOKENS if max_tokens is None else max_tokens
    temp = config.LLM_TEMPERATURE if temperature is None else temperature

    primary = model_for(role)
    body_base: dict[str, Any] = {
        "messages": messages,
        "max_tokens": mt,
        "temperature": temp,
        "stream": False,
    }
    if tools:
        body_base["tools"] = tools
    # ``thinking`` overrides the role's configured setting for THIS call. It
    # exists because a thinking model can burn the whole budget on reasoning
    # and return empty content, which every caller then reads as "nothing in
    # this image". See describe_image.
    thinking = thinking_for(role) if thinking is None else bool(thinking)
    body_base.update(thinking_fields(role, thinking))

    order = [primary]
    if allow_fallback and fallback_model() and fallback_model() != primary:
        if _breaker.is_open():
            order = [fallback_model()]
            logger.info("model %s: breaker open, going straight to fallback %s",
                        role, fallback_model())
        else:
            order.append(fallback_model())

    t0 = time.time()
    last_err = ""
    # A thinking model shares max_tokens between reasoning and content, so a
    # budget that is fine for a short answer is fatal for a dense image: the
    # model reasons until the cap and returns content "". Measured on
    # mechanical electrical.png -- 2611 chars of reasoning, finish_reason
    # "length", completion_tokens 600, content empty. The caller saw an empty
    # caption and no error, which reads as "the model found nothing in it".
    #
    # So for a THINKING role the caller's number is the CONTENT budget and the
    # reasoning is overhead on top of it. Treating an explicit max_tokens as
    # the whole budget is what made this fire for the vision role and not for
    # the voice role: describe_image passes 600 explicitly, so a rule keyed on
    # "caller passed nothing" never applied to the one role that needed it.
    budget = mt * REASONING_BUDGET_FACTOR if thinking else mt
    for i, model in enumerate(order):
        remaining = None
        if deadline is not None:
            remaining = deadline - (time.time() - t0)
            if remaining <= 0:
                last_err = f"deadline {deadline:.1f}s exhausted before {model}"
                break
        body = dict(body_base)
        if i == 0:
            body["max_tokens"] = budget
        body["model"] = model
        # The fallback gets its OWN thinking setting: `reasoning_effort: none`
        # measured slower on gemma4 (1.32 s vs 0.62 s), so inheriting the
        # primary's knob would make the fallback the slowest path.
        if i > 0:
            body.pop("reasoning_effort", None)
            body.pop("chat_template_kwargs", None)
            if not config.LLM_THINKING:
                # Still ask the fallback for thinking off, because a fallback
                # that returns empty content is worse than a slow one.
                body["reasoning_effort"] = "none"
        try:
            data = _post(url, body, key, timeout=remaining or 60.0)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read()[:200].decode("utf-8", "replace")
            except Exception:
                pass
            last_err = f"{model}: HTTP {exc.code} {detail}".strip()
            if exc.code in _MODEL_LEVEL_STATUS:
                if i == 0:
                    _breaker.record_failure(last_err)
                logger.warning("model %s failed (%s)%s", role, last_err,
                               "; trying fallback" if i == 0 and len(order) > 1 else "")
                continue
            # A 400 is ours. Do not spend the fallback's latency on it.
            raise ModelUnavailable(last_err) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = f"{model}: {type(exc).__name__}: {exc}"
            if i == 0:
                _breaker.record_failure(last_err)
            logger.warning("model %s failed (%s)%s", role, last_err,
                           "; trying fallback" if i == 0 and len(order) > 1 else "")
            continue

        content, reasoning = _content_of(data)
        usage = data.get("usage") or {}
        # The deadline is wall-clock, so it is enforced AFTER the call as well
        # as passed to the socket. A socket timeout bounds one read, not the
        # whole exchange, and a thinking model can spend the budget inside a
        # single streamed body. §3.3/§7: nobody is listening to a verify call,
        # but a voice turn must not wait 20 s for one.
        if deadline is not None and (time.time() - t0) > deadline:
            last_err = (f"{model}: answered after {time.time() - t0:.1f}s, "
                        f"past the {deadline:.1f}s deadline")
            if i == 0:
                _breaker.record_failure(last_err)
            logger.warning("model %s %s", role, last_err)
            continue
        # `tool_calls` lives on choice["message"], not on the choice itself.
        # Reading it at the wrong level made a pure tool-call reply (content
        # "", no reasoning) look like an EMPTY STREAM -- so the primary model
        # tripped the breaker and fell back on every turn that wanted a tool.
        # Measured 2026-12-04: gemma4 finished with finish_reason
        # "tool_calls", content "", and llm.complete logged "returned nothing
        # (gemma4:31b-cloud: empty stream); trying fallback".
        _msg = (data.get("choices") or [{}])[0].get("message") or {}
        _calls = _msg.get("tool_calls") or []
        if not content and not reasoning and not _calls:
            last_err = f"{model}: empty stream"
            if i == 0:
                _breaker.record_failure(last_err)
            logger.warning("model %s returned nothing (%s)%s", role, last_err,
                           "; trying fallback" if i == 0 and len(order) > 1 else "")
            continue

        if i == 0:
            _breaker.record_ok()
        else:
            logger.warning("model %s answered on the FALLBACK (%s)", role, model)
        choice = (data.get("choices") or [{}])[0]
        return {
            "content": content,
            "reasoning": reasoning,
            "model": model,
            "role": role,
            "elapsed": round(time.time() - t0, 3),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "finish_reason": choice.get("finish_reason"),
            "fell_back": i > 0,
            # Same level as the check above: the message, not the choice.
            "tool_calls": (choice.get("message") or {}).get("tool_calls") or [],
        }

    raise ModelUnavailable(last_err or "no model answered")


# ---------------------------------------------------------------------------
# Vision (§3.4, §3.5)
# ---------------------------------------------------------------------------
# Two jobs, and the plan is explicit that they are distinct: OCR reads the
# *text* in an image, a vision call describes what it *shows*. Numbers, axes
# and units are what OCR cannot reach.
PROMPT_TRANSCRIBE = (
    "Transcribe all text in this image exactly as it appears, preserving line "
    "breaks. Output only the text. If there is no text, output nothing."
)
PROMPT_DESCRIBE = (
    "Describe what this image shows, including any numbers, axes, labels and "
    "units. Be specific and concise. If it is a chart, state what is plotted "
    "against what, and the notable values."
)

_MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}


def mime_for(path: str) -> str:
    ext = os.path.splitext(str(path))[1].lower()
    return _MIME_BY_EXT.get(ext, "image/png")


# What this endpoint's encoder actually accepts, measured 2026-11-30 against
# deepseek-v4.1-flash:cloud: PNG and JPEG reach it; BMP and GIF are refused
# with `HTTP 400 invalid image input`. Declaring a MIME type is not the same as
# the encoder supporting it -- the map above says image/bmp and image/gif, and
# the server says no. So anything outside this set is re-encoded to PNG before
# it is sent, which costs a few milliseconds and turns a hard failure into a
# caption.
_VISION_NATIVE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _as_png_bytes(data: bytes) -> Optional:
    """Re-encode any decodable image as PNG. None when Pillow cannot read it."""
    try:
        import io
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.mode not in ("RGB", "RGBA", "L"):
                img = img.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
    except Exception as exc:
        logger.debug("could not re-encode an image as PNG: %s", exc)
        return None


def image_part(path: str) -> dict:
    """The OpenAI-shaped image content part (§3.4: it is a message shape, not
    a mode). This is the same shape OnIt builds in chat.py:2414.

    A format the encoder refuses is converted to PNG rather than sent and
    rejected. Measured before this: every .bmp and .gif in the sample corpus
    produced ``vision call failed (HTTP 400 invalid image input)`` and no
    caption, while the .png and .jpg beside them worked.
    """
    ext = os.path.splitext(str(path))[1].lower()
    with open(path, "rb") as fh:
        data = fh.read()
    if ext in _VISION_NATIVE_EXTS:
        b64 = base64.b64encode(data).decode("ascii")
        return {"type": "image_url",
                "image_url": {"url": f"data:{mime_for(path)};base64,{b64}"}}

    converted = _as_png_bytes(data)
    if converted is not None:
        b64 = base64.b64encode(converted).decode("ascii")
        return {"type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"}}

    # No Pillow, or an image it cannot decode: send the bytes as they are and
    # let the call fail honestly rather than pretend.
    b64 = base64.b64encode(data).decode("ascii")
    return {"type": "image_url",
            "image_url": {"url": f"data:{mime_for(path)};base64,{b64}"}}


def describe_image(path: str, prompt: str = PROMPT_DESCRIBE,
                   timeout: float = 90.0) -> str:
    """One image -> text. Raises ModelUnavailable when vision is not available.

    Called at INGEST time, never inside a spoken turn (§3.4): an image is
    expensive in prompt tokens, and a vision pass inside a live turn is seconds
    of silence. The text this returns becomes a citable block with the image's
    locator.
    """
    if not vision_available():
        raise ModelUnavailable(
            "vision probe failed: the endpoint accepted the request but dropped "
            "the image, so only OCR text is available for this file")
    messages = [{
        "role": "user",
        "content": [{"type": "text", "text": prompt}, image_part(path)],
    }]
    out = complete(messages, role=ROLE_VISION, max_tokens=600,
                   temperature=0.2, deadline=timeout)
    text = (out.get("content") or "").strip()
    if text:
        return text

    # Empty content is NOT "the picture is blank". A thinking model bills its
    # reasoning to the same max_tokens, so a dense slide can spend the entire
    # budget thinking and return nothing -- and ``complete`` reports that as a
    # SUCCESS, because its "empty stream" guard checks reasoning too. Measured
    # on the sample deck with LLM_THINKING_VISION=1: slide 11/14 content 0,
    # reasoning 17,045 chars, finish_reason "length", completion_tokens 4,800
    # (600 x REASONING_BUDGET_FACTOR). The caption pass counted those as
    # failures and left 5 of 23 pictures with a placeholder, which is the
    # "it cannot see the images in the PowerPoint" report.
    #
    # Retrying with thinking OFF answers the question the first call could not
    # afford: the same four slides return 1,446-1,763 chars in ~2.3 s each.
    # Only done when the first attempt produced no text at all, so a good
    # caption never costs a second call.
    retry = complete(messages, role=ROLE_VISION, max_tokens=600,
                     temperature=0.2, deadline=timeout, thinking=False)
    return (retry.get("content") or "").strip()


# ---- the probe -------------------------------------------------------------
def _tiny_png(text_bit: bool = True) -> bytes:
    """A 16x16 PNG, one solid colour. Hand-built so this needs no Pillow.

    Solid, not patterned: the probe asks "did the image reach the encoder", and
    prompt_eval_count answers that whether or not the pixels mean anything. A
    solid image is also the *smallest* honest test -- if a 16x16 blue square
    costs more than a few tokens, the encoder ran.
    """
    w = h = 16
    colour = (0, 0, 255) if text_bit else (255, 255, 255)
    raw = b"".join(b"\x00" + bytes(colour) * w for _ in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


# Below this delta the image did not reach the encoder. The plan's measured
# numbers are +184 and +263 for a real image and +2 for a dropped one; a
# 16x16 solid square is far cheaper than a 2500x2000 photo, so the bar is set
# low on purpose. What matters is that it is ABOVE the dropped-image floor of
# ~2 tokens, and far below a real image's cost.
VISION_MIN_DELTA = int(os.environ.get("WANDOG_VISION_MIN_DELTA", "24"))

# How much room a thinking role gets on top of the tokens it must return. A
# thinking model bills reasoning and content to the same max_tokens, so a
# 600-token budget for a dense diagram is 600 tokens of thinking and an empty
# answer. Measured on the sample corpus: mechanical electrical.png needed 5161
# chars of reasoning (~1290 tokens) before a 1305-char caption; accuracy
# precision.bmp -- a two-panel chart with a title, axis labels and a scatter --
# needed over 11347 chars (~2840 tokens) and still had not finished. 8x covers
# both with room to spare, and costs nothing when the model finishes early:
# tokens are billed as generated, not as reserved.
REASONING_BUDGET_FACTOR = int(os.environ.get("WANDOG_REASONING_BUDGET_FACTOR", "8"))

_probe_cache: dict = {}


def probe_vision(model: Optional[str] = None, force: bool = False) -> dict:
    """Does an image actually reach the encoder on this model, right now?

    The plan's §3.5 rule, implemented literally: compare ``prompt_eval_count``
    with and without an image, and treat a small delta as "dropped". Never
    trust the ``vision`` capability string -- it was wrong in both directions
    within one quarter (#18527 shipped, was fixed 2026-09-19, regressed
    2026-09-25, closed 2026-09-27).

    Cached per model for the process. Re-probed on the next start, because this
    exact regression returned after being fixed.
    """
    target = model or model_for(ROLE_VISION)
    if not force and target in _probe_cache:
        return _probe_cache[target]

    key = config.resolve_llm_api_key()
    url = config.LLM_BASE_URL.rstrip("/") + "/chat/completions"
    png_b64 = base64.b64encode(_tiny_png()).decode("ascii")
    plain = [{"role": "user", "content": "Reply with one word: what colour is this image?"}]
    with_img = [{"role": "user", "content": [
        {"type": "text", "text": "Reply with one word: what colour is this image?"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
    ]}]

    verdict = {"model": target, "vision": False, "delta": None,
               "detail": "", "checked_at": time.time()}
    try:
        a = _post(url, {"model": target, "messages": plain, "max_tokens": 8,
                        "stream": False}, key, timeout=60)
        b = _post(url, {"model": target, "messages": with_img, "max_tokens": 8,
                        "stream": False}, key, timeout=60)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read()[:200].decode("utf-8", "replace")
        except Exception:
            pass
        verdict["detail"] = f"HTTP {exc.code}: {detail}"
        # The route trap (#17398): a 400 saying "does not support image input"
        # is the route, not the model. Record that so the next reader does not
        # chase the wrong cause.
        if "image" in detail.lower():
            verdict["detail"] += (" -- if this says image input is unsupported, "
                                  "it is the ROUTE, not the model "
                                  "(ollama/ollama#17398); this call already uses "
                                  "/v1/chat/completions, the documented route.")
        _probe_cache[target] = verdict
        return verdict
    except Exception as exc:
        verdict["detail"] = f"{type(exc).__name__}: {exc}"
        _probe_cache[target] = verdict
        return verdict

    pa = (a.get("usage") or {}).get("prompt_tokens")
    pb = (b.get("usage") or {}).get("prompt_tokens")
    if pa is None or pb is None:
        verdict["detail"] = "endpoint returned no prompt_tokens; cannot measure"
        _probe_cache[target] = verdict
        return verdict

    delta = pb - pa
    verdict["delta"] = delta
    verdict["vision"] = delta >= VISION_MIN_DELTA
    answer = _content_of(b)[0]
    verdict["detail"] = (f"+{delta} prompt tokens with the image; answer "
                         f"{answer[:40]!r}; needs >= {VISION_MIN_DELTA}")
    if not verdict["vision"]:
        logger.warning("vision probe FAILED for %s: %s", target, verdict["detail"])
    _probe_cache[target] = verdict
    return verdict


def vision_available() -> bool:
    """Cached verdict, probing once per process if it has not run yet.

    Probes the vision role's model first, then the fallback -- a different
    model with its own encoder is a genuine second opinion (§3.5 point 3).
    """
    first = probe_vision()
    if first["vision"]:
        return True
    other = fallback_model()
    if other and other != first["model"]:
        return bool(probe_vision(other)["vision"])
    return False


def vision_model() -> str:
    """The model that actually passed the probe, or '' when none did."""
    first = probe_vision()
    if first["vision"]:
        return first["model"]
    other = fallback_model()
    if other and other != first["model"]:
        if probe_vision(other)["vision"]:
            return other
    return ""


def reset_probe_cache() -> None:
    """For tests: forget the cached verdicts."""
    _probe_cache.clear()
