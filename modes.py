"""WanDog -- what a session is allowed to answer from.

ME4 plan §5. A **corpus** arrives, and the question is "must the answer be
traceable to it?" -- which is not the question `file-upload`'s
strict/session/expanded ladder asked ("may I look elsewhere?").

    mode     corpus         web  behaviour
    -------  -------------  ---  --------------------------------------------
    docs     session corpus  no  answer only from the documents, cite the
                                 locator, refuse when the corpus is silent
    hybrid   session corpus yes  documents first, web to fill gaps, LABELLED
    open     none           yes  ME3 behaviour, unchanged

`docs` is the default when a corpus exists; `open` when it does not (§5).

Why this is a module and not a few lines in agent.py
---------------------------------------------------
Enforcement has to be in TWO places, and a prompt is not enforcement:

1. **The tool list the model receives.** `agent.py` has one line --
   ``context_kwargs["tools"] = bridge.tools`` -- and that single assignment is
   the whole tool surface the model sees. Filtering there is the real
   constraint. It has to re-filter from the bridge's FULL list on every switch,
   not filter the already-filtered list, or the switch is a one-way door: once
   `fetch_content` is gone it can never come back. `_full_tools` below is that
   cache.

2. **Which servers exist.** Not spawning the `net` server removes `search` and
   `get_weather` from the process entirely, which is stronger than hiding them.
   But it is only *partial*: OnIt keeps `fetch_content` and `github_repo` on
   the `local` profile deliberately (github_repo acts under a user token and
   can delete repositories; fetch_content is grouped with the tools that touch
   the session's data_path), and both can still reach the web. Hence (1) as
   well.

`local_search` lives on the local server and is never dropped. A `docs` mode
that strips the retriever leaves the model holding a corpus it cannot reach --
which is the one failure that would make the whole feature pointless.
"""

from __future__ import annotations

import logging
from typing import Iterable, Optional

import config

logger = logging.getLogger(__name__)

MODE_DOCS = "docs"
MODE_HYBRID = "hybrid"
MODE_OPEN = "open"
MODES = (MODE_DOCS, MODE_HYBRID, MODE_OPEN)
# The mode used when a caller names no mode and the environment sets none.
# `hybrid`, not `docs`: `docs` is the only mode that REMOVES tools, and a
# default that subtracts capability has to be argued for rather than
# inherited. See the long note on ``config.MODE`` for the measurement behind
# that (a docs-mode session with zero `search` calls, and a model reduced to
# shelling out to `curl` because the tool it wanted did not exist).
DEFAULT_MODE = MODE_HYBRID

# Tools that reach the network but live on the LOCAL server, so dropping the
# net server does not remove them. This is the list §5 says to filter, and it
# is the only one: `search` and `get_weather` are not here because they are not
# spawned in docs mode at all.
WEB_TOOLS_ON_LOCAL_SERVER = frozenset(config.WEB_TOOLS_ON_LOCAL_SERVER)

# The retriever. Named here, once, so nobody adds it to a removal list by
# accident. `search` is a *web* search and is a different tool entirely.
RETRIEVER_TOOLS = frozenset({"local_search", "index_documents", "search_document",
                             "read_file", "result_read", "result_grep"})


def normalise(mode: Optional[str]) -> str:
    m = (mode or "").strip().lower()
    if m in MODES:
        return m
    if m in ("strict", "session", "expanded"):
        # The old ladder, mapped onto the new set so an old invocation keeps
        # working instead of silently falling back to a default.
        return {"strict": MODE_DOCS, "session": MODE_HYBRID,
                "expanded": MODE_OPEN}[m]
    return DEFAULT_MODE


def drops_net_server(mode: Optional[str]) -> bool:
    """docs mode does not spawn the net server: `search` and `get_weather` do
    not exist in the process. hybrid and open need the web."""
    return normalise(mode) == MODE_DOCS


def dropped_tool_names(mode: Optional[str]) -> frozenset:
    """Tool names to remove from the context, on top of the server split."""
    return WEB_TOOLS_ON_LOCAL_SERVER if drops_net_server(mode) else frozenset()


def filter_tools(tools: Iterable, mode: Optional[str],
                 full: Optional[list] = None) -> list:
    """The tool list the model may see, for this mode.

    ``full`` is the unfiltered list. Passing it is how a switch back to hybrid
    restores the tools -- filtering the already-filtered list is the one-way
    door this function exists to avoid.
    """
    source = list(full if full is not None else tools)
    drop = dropped_tool_names(mode)
    if not drop:
        return source
    kept = []
    for t in source:
        name = getattr(t, "__name__", "") or getattr(t, "name", "")
        if name in drop:
            continue
        kept.append(t)
    return kept


def withheld(tools: Iterable, mode: Optional[str]) -> list:
    """Which names were removed, for the log. A silent filter makes a missing
    tool look like a model failure."""
    drop = dropped_tool_names(mode)
    out = []
    for t in tools:
        name = getattr(t, "__name__", "") or getattr(t, "name", "")
        if name in drop:
            out.append(name)
    return sorted(out)


# ---------------------------------------------------------------------------
# The prompt block -- the second half of enforcement
# ---------------------------------------------------------------------------
# A prompt is not enforcement, but it IS how the model knows what to do with
# the constraint. The enforcement is above; this is the instruction that makes
# the behaviour right once the tools are gone.
_PROMPT_DOCS = """\
## Document mode

You are answering from a fixed set of documents the user gave you, and from
nothing else. This is a hard constraint, not a preference.

- Every factual claim you make must come from a passage you retrieved with
  `local_search` (or read with `search_document` / `read_file`).
- **Cite the locator** for each claim: "page 12 of the linear-equations PDF",
  "the Bisection sheet in RF Q1", "slide 7 of the roots deck". The locator is
  what the tool result gives you (`page N`, `sheet <title>`, `slide N`,
  `table N`, `t=mm:ss`). Say it in the sentence; do not read a URL aloud.
- **If the documents do not contain the answer, say so.** "That is not in the
  files you gave me" is a correct, complete answer. Do not fill the gap from
  your own knowledge, and do not guess a number.
- **An empty corpus is a finding, not an opening.** Only a `local_search` result
  that says `"indexed_documents": 0` tells you the session has no documents at all.
  Then say so plainly and ask for the files. Never state what the corpus
  contains -- empty, missing, or full -- without a tool call that showed you:
  a refusal written from memory is indistinguishable from an answer written
  from memory, and one run said "I do not have any documents yet" in 0.8
  seconds with zero tool calls, about a session holding 6 documents and 608
  chunks. Never answer such a question from your own knowledge either, however
  well you know it: a general fact recited into a documents session reads
  exactly like a fact found in a file.
- **A value that is not there is not zero.** When a tool result reports a
  column as NULL, empty, or "not calculated in this file", say that. Do not
  report 0, and do not report the column as having no data: those are
  different claims, and only one of them is true.
- If two passages disagree, say both and name both locators. Do not silently
  pick one.
- Do not mention that you searched, or how. Answer, and cite.
"""

_PROMPT_HYBRID = """\
## Documents first, then the web

The user gave you documents. Answer from them first.

- A claim taken from a document must cite its locator ("page 12", "slide 7").
- Only when the documents are silent may you use the web, and when you do,
  **label it**: "from the web, not your files: ...". That label is what makes
  the answer auditable rather than a blur of two sources.
- Never present a web result as though it came from a document, and never let
  a web result override something the documents state plainly.
- **"Silent" means you looked and found nothing.** Search the documents before
  you conclude they are silent -- one `local_search` is the minimum, and
  `search_document` when a hit is close but does not answer. An answer with no
  tool call at all is never a documents-first answer.
- **The web is the only permitted fallback, and it must be fetched.** If you
  did not call a web tool, you have no web result, so you have nothing to
  offer and the answer is a refusal: "that is not in the files you gave me."
  Do not answer a question about the user's documents out of your own
  knowledge, and do not guess a number. Recalling a fact you already know is
  not the web, and it is not allowed here -- it cannot be audited, and it is
  the one failure the user cannot see.
"""

_PROMPT_OPEN = ""      # ME3 behaviour: unchanged, no extra block


def prompt_block(mode: Optional[str], has_corpus: bool = True) -> str:
    """The mode's system-prompt addition.

    `docs` with no corpus would be a mode that can never answer, so it falls
    back to open's behaviour rather than refusing everything. That case is a
    launch mistake (``--mode docs`` on an empty session), and the caller logs
    it; the model should not be crippled by it.
    """
    m = normalise(mode)
    if m == MODE_DOCS:
        return _PROMPT_DOCS if has_corpus else ""
    if m == MODE_HYBRID:
        return _PROMPT_HYBRID if has_corpus else ""
    return _PROMPT_OPEN


def describe(mode: Optional[str]) -> dict:
    """One dict for the dashboard and the log."""
    m = normalise(mode)
    return {
        "mode": m,
        "corpus": m != MODE_OPEN,
        "web": m != MODE_DOCS,
        "net_server": not drops_net_server(m),
        "dropped_tools": sorted(dropped_tool_names(m)),
        "behaviour": {
            MODE_DOCS: "answer only from the documents, cite the locator, "
                       "refuse when the corpus is silent",
            MODE_HYBRID: "documents first, web to fill gaps, labelled",
            MODE_OPEN: "ME3 behaviour, unchanged",
        }[m],
    }


class ModeState:
    """Holds the full tool list so a switch can restore it.

    The one-way-door bug: filter the live list, and switching back cannot bring
    back what was removed. Remembering the full list once is the whole fix.
    """

    def __init__(self, mode: Optional[str] = None) -> None:
        self.mode = normalise(mode if mode is not None else config.MODE)
        self._full_tools: Optional[list] = None

    def remember(self, tools: Iterable) -> None:
        self._full_tools = list(tools)

    def tools(self, live: Iterable) -> list:
        return filter_tools(live, self.mode, full=self._full_tools)

    def set_mode(self, mode: str) -> dict:
        """Change mode. The server split cannot change at runtime (it is a
        process boundary), so a switch to/from docs needs a restart -- said
        out loud rather than silently half-applied."""
        new = normalise(mode)
        old = self.mode
        self.mode = new
        info = describe(new)
        if drops_net_server(new) != drops_net_server(old):
            info["restart_required"] = True
            logger.warning(
                "mode %s -> %s needs a restart: the net server is spawned at "
                "startup, so `search` and `get_weather` cannot be added or "
                "removed in a running process. The tool filter is applied now; "
                "the server split takes effect on the next launch.", old, new)
        return info
