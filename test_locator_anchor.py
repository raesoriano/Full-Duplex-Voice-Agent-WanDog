#!/usr/bin/env python3
"""A question that names a slide gets that slide.

Why this file exists
--------------------
``test_tools_visible.py`` section 4 asks "what is the contents of slide 1" and
passes. It builds a TWO-slide deck, so slide 1's picture block is one of a
handful of chunks and there is nothing to outrank it. At deck scale the same
question failed: on the ME4 deck (38 slides, 52 pictures, 105 chunks) "what is
on slide 5" put slide 5's own chunk **20th of 105**, and a five-result page
returned slides 21, 25, 16, 29 and 38 instead.

The cause is the very change that makes a caption reach its slide. Every
picture block opens with ``On this slide: <the slide's text>`` so that one
retrieved chunk can answer "what is on slide N". The side effect is that the
words ``what``, ``is`` and ``on`` now appear in *every* chunk, so BM25 gives
them ~4.0 each and the locator field -- which scores ``slide 5`` correctly --
is outvoted.

So the fix treats an explicit destination in the question as a key rather than
a topical hint: ``_promote_named_locator`` lifts the chunks that sit on the
named slide. A question that names no destination must rank exactly as before,
which is the second half of what this file checks.

Run: python3 test_locator_anchor.py
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config  # noqa: E402

_ok = True


def check(what: str, cond: bool, detail=None) -> None:
    global _ok
    mark = "PASS" if cond else "FAIL"
    print(f"  {mark}  {what}")
    if not cond:
        _ok = False
        if detail is not None:
            print(f"        got: {detail!r}")


def load_toolkit():
    """The indexer OnIt's local_search server actually runs."""
    path = os.path.join(config.ONIT_REPO,
                        "src/mcp/servers/tasks/local/search/toolkit.py")
    spec = importlib.util.spec_from_file_location("tk_anchor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def deck_corpus(root: str, slides: int = 40) -> str:
    """A corpus shaped like a real lecture deck: many slides, pictures on some.

    The shape matters more than the content. Each slide is its own ``## slide
    N`` section, and the slides that carry a figure get an extra ``## slide N
    (picture) -- description`` section that repeats the slide's text -- which
    is exactly what makes the query words common across the whole file.
    """
    words = ["bracketing", "bisection", "regula falsi", "newton raphson",
             "secant", "fixed point", "convergence", "tolerance", "iteration",
             "residual"]
    parts = ["# lecture.pptx", ""]
    for n in range(1, slides + 1):
        topic = words[n % len(words)]
        parts.append(f"## slide {n}")
        parts.append("")
        parts.append(f"{topic.title()} Method")
        parts.append(f"Turn the equation to a function of the variable we want "
                     f"to solve such that f(x)=0. The {topic} step repeats until "
                     f"the tolerance is met.")
        parts.append("")
    for n in range(1, slides + 1, 3):          # a picture on every third slide
        topic = words[n % len(words)]
        parts.append(f"## slide {n} (picture) -- description")
        parts.append("")
        parts.append(f"On this slide: {topic.title()} Method Turn the equation "
                     f"to a function of the variable we want to solve such that "
                     f"f(x)=0. The {topic} step repeats until the tolerance is met.")
        parts.append("")
        parts.append(f"A plot of the {topic} iteration, with the successive "
                     f"estimates marked on the x axis.")
        parts.append("")
    path = os.path.join(root, "lecture--abc12345.md")
    Path(path).write_text("\n".join(parts), encoding="utf-8")
    return path


def main() -> int:
    tk_path = Path(config.ONIT_REPO) / "src/mcp/servers/tasks/local/search/toolkit.py"
    if not tk_path.exists():
        print(f"SKIP  OnIt's toolkit is not at {tk_path}")
        return 0

    tk = load_toolkit()
    if not hasattr(tk, "_promote_named_locator"):
        print("SKIP  this toolkit predates the locator anchor "
              "(run apply_locator_anchor.py)")
        return 0

    jail = tempfile.mkdtemp(prefix="wandog_anchor_")
    idx = tk.LocalSearchIndex(os.path.join(jail, "idx"))
    deck_corpus(jail)
    idx.index_directory(jail)

    print("\n1. _explicit_locator reads a destination, and only a destination")
    cases = [
        ("what is on slide 5", "slide 5"),
        ("show me page 12", "page 12"),
        ("the picture on slide 36", "slide 36"),
        ("what does figure 4 show", "fig 4"),
        ("problem 19", "problem 19"),
    ]
    for q, want in cases:
        check(f"{q!r} -> {want!r}", tk._explicit_locator(q) == want,
              tk._explicit_locator(q))
    for q in ["what does the accuracy diagram show",
              "how does the bisection method work",
              "what is the tolerance"]:
        check(f"{q!r} names no destination", tk._explicit_locator(q) == "",
              tk._explicit_locator(q))

    print("\n2. a question that names a slide gets that slide first")
    for n in (1, 5, 13, 30, 38):
        hits = idx.search(f"what is on slide {n}", top_k=3)
        top = hits[0]["location"] if hits else ""
        check(f"'what is on slide {n}' -> slide {n}", top.lower().startswith(f"slide {n}"),
              [h["location"] for h in hits])

    print("\n3. and the picture block on that slide carries the caption")
    hits = idx.search("what is on slide 13", top_k=3)
    pic = [h for h in hits if "(picture" in h["location"]]
    check("the picture block is on the page", bool(pic),
          [h["location"] for h in hits])
    if pic:
        check("it carries the slide text", "On this slide:" in pic[0]["text"],
              pic[0]["text"][:120])
        check("it carries the caption", "plot" in pic[0]["text"].lower(),
              pic[0]["text"][:200])

    print("\n4. a question that names no destination is left alone")
    # No assertion on WHICH slide -- that is BM25's business. The assertion is
    # that the anchor did not fire and reorder anything, measured by running
    # the same query with the promotion switched off and comparing.
    saved = tk.LOCATOR_PROMOTE
    try:
        for q in ["how does the bisection method work", "what is the tolerance",
                  "what does the accuracy diagram show"]:
            tk.LOCATOR_PROMOTE = saved
            anchored = idx.search(q, top_k=5)
            tk.LOCATOR_PROMOTE = 0.0
            plain = idx.search(q, top_k=5)
            check(f"{q!r}: ranking is unchanged by the anchor",
                  [(h["location"], round(h["score"], 6)) for h in anchored] ==
                  [(h["location"], round(h["score"], 6)) for h in plain],
                  [h["location"] for h in anchored])
    finally:
        tk.LOCATOR_PROMOTE = saved

    shutil.rmtree(jail, ignore_errors=True)

    print()
    print("=" * 70)
    print("ALL PASS" if _ok else "FAILURES ABOVE")
    print("=" * 70)
    return 0 if _ok else 1


if __name__ == "__main__":
    sys.exit(main())
