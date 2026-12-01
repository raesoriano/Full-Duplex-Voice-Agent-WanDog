"""WanDog -- offline tests for the mode filter and the session jail (ME4 §5, §2).

Two things are pinned here, and both fail silently if they regress:

  1. **docs mode removes the web.** Not "discourages": `search` and `get_weather`
     are not spawned, and `fetch_content`/`github_repo` are filtered out of the
     context. `local_search` must SURVIVE -- a docs mode that strips the
     retriever leaves the model holding a corpus it cannot reach, which is the
     one failure that would make the whole feature pointless.

  2. **The filter is not a one-way door.** Filtering the already-filtered list
     is the bug the branch already fixed once: once `fetch_content` is gone it
     can never come back. `ModeState` keeps the full list for exactly this.

Run:  .venv/bin/python test_mode_filter.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config
import modes
import session

_ok = True


def check(label: str, cond: bool, detail: str = "") -> None:
    global _ok
    print(f"  {'PASS' if cond else 'FAIL'}  {label}"
          + ("" if cond else f"  [{str(detail)[:300]}]"))
    if not cond:
        _ok = False


class FakeTool:
    """Pipecat derives a tool's name from the callable's __name__."""

    def __init__(self, name: str) -> None:
        self.__name__ = name

    def __repr__(self) -> str:
        return f"<tool {self.__name__}>"


FULL = [FakeTool(n) for n in (
    "local_search", "search_document", "read_file", "index_documents",
    "fetch_content", "github_repo", "search", "get_weather", "bash", "write_file",
)]


# ---------------------------------------------------------------------------
# 1. The three modes
# ---------------------------------------------------------------------------
def test_modes() -> bool:
    print("\n1. The three modes describe themselves correctly")

    d = modes.describe("docs")
    check("docs: corpus only, no web", d["corpus"] and not d["web"], d)
    check("docs: the net server is not spawned", not d["net_server"], d)
    check("docs: the two local web tools are dropped",
          set(d["dropped_tools"]) == {"fetch_content", "github_repo"}, d)

    h = modes.describe("hybrid")
    check("hybrid: corpus and web", h["corpus"] and h["web"], h)
    check("hybrid: nothing is dropped", h["dropped_tools"] == [], h)
    check("hybrid: the net server is spawned", h["net_server"], h)

    o = modes.describe("open")
    check("open: no corpus, web yes", not o["corpus"] and o["web"], o)
    check("open: nothing is dropped", o["dropped_tools"] == [], o)

    check("an unknown mode falls back to the default",
          modes.normalise("nonsense") == modes.DEFAULT_MODE)
    check("the old strict tier maps to docs",
          modes.normalise("strict") == "docs", "file-upload's ladder must not "
          "silently become a default")
    check("the old session tier maps to hybrid",
          modes.normalise("session") == "hybrid")
    check("the old expanded tier maps to open",
          modes.normalise("expanded") == "open")
    # The default must not be the mode that removes tools. That was the
    # regression: `docs` was the default, so every session silently lost
    # `search`, `get_weather`, `fetch_content` and `github_repo` without anyone
    # choosing it, and "the web search is broken" was the only visible
    # explanation.
    check("the default mode does not remove tools",
          modes.DEFAULT_MODE != "docs",
          f"{modes.DEFAULT_MODE} removes {sorted(modes.dropped_tool_names('docs'))}")
    check("the default mode keeps the whole tool surface",
          modes.filter_tools(FULL, modes.DEFAULT_MODE) == FULL,
          [t.__name__ for t in modes.filter_tools(FULL, modes.DEFAULT_MODE)])
    check("the default mode still has the corpus and the web",
          modes.describe(modes.DEFAULT_MODE)["corpus"]
          and modes.describe(modes.DEFAULT_MODE)["web"],
          modes.describe(modes.DEFAULT_MODE))
    check("docs is still selectable, and still the strict one",
          modes.describe("docs")["corpus"] and not modes.describe("docs")["web"],
          modes.describe("docs"))
    return _ok


# ---------------------------------------------------------------------------
# 2. The tool filter, both directions
# ---------------------------------------------------------------------------
def test_filter() -> bool:
    print("\n2. The filter removes the web in docs mode, and puts it back")

    docs_names = [t.__name__ for t in modes.filter_tools(FULL, "docs")]
    check("docs drops fetch_content", "fetch_content" not in docs_names,
          docs_names)
    check("docs drops github_repo", "github_repo" not in docs_names, docs_names)
    check("docs KEEPS local_search", "local_search" in docs_names, docs_names)
    check("docs keeps search_document", "search_document" in docs_names)
    check("docs keeps read_file", "read_file" in docs_names)
    check("docs keeps bash", "bash" in docs_names,
          "bash is not a web tool; it must survive")

    hybrid_names = [t.__name__ for t in modes.filter_tools(FULL, "hybrid")]
    check("hybrid keeps everything", hybrid_names == [t.__name__ for t in FULL],
          hybrid_names)

    # The one-way door: a ModeState remembers the full list, so switching back
    # restores what was removed.
    st = modes.ModeState("docs")
    st.remember(FULL)
    filtered = st.tools(FULL)
    check("the state filters in docs mode",
          "fetch_content" not in [t.__name__ for t in filtered], filtered)
    info = st.set_mode("hybrid")
    restored = st.tools(filtered)          # note: passing the FILTERED list
    check("switching back restores the web tools",
          "fetch_content" in [t.__name__ for t in restored],
          [t.__name__ for t in restored])
    check("and the switch says a restart is needed for the server split",
          info.get("restart_required") is True, info)

    check("withheld() names what was removed",
          set(modes.withheld(FULL, "docs")) == {"fetch_content", "github_repo"},
          modes.withheld(FULL, "docs"))

    # The prompt block: enforcement is the filter, but the model still needs to
    # know what to DO with the constraint.
    block = modes.prompt_block("docs")
    check("the docs prompt block cites the locator",
          "locator" in block.lower(), block[:200])
    check("the docs prompt block allows a refusal",
          "not in the files" in block.lower() or "say so" in block.lower(),
          block[:400])
    check("the hybrid block asks for a web label",
          "label" in modes.prompt_block("hybrid").lower(),
          modes.prompt_block("hybrid")[:200])
    check("open adds no block", modes.prompt_block("open") == "")
    check("docs with no corpus adds no block (it could never answer)",
          modes.prompt_block("docs", has_corpus=False) == "")
    return _ok


# ---------------------------------------------------------------------------
# 3. The session jail
# ---------------------------------------------------------------------------
def test_session() -> bool:
    print("\n3. A session is a folder, and the folder is the jail")

    saved_root = os.environ.get("WANDOG_SESSIONS_ROOT")
    saved_role = os.environ.get("WANDOG_SESSION_ROLE")
    saved_log = os.environ.get("WANDOG_DASHBOARD_LOG")
    with tempfile.TemporaryDirectory() as td:
        os.environ["WANDOG_SESSIONS_ROOT"] = td
        os.environ["WANDOG_SESSION_ROLE"] = "agent"
        os.environ.pop("WANDOG_DASHBOARD_LOG", None)
        try:
            d = session.create(mode="docs", model="m")
            check("create() makes a folder", d.is_dir(), d)
            check("the id matches the pattern",
                  bool(session.SESSION_ID_RE.match(d.name)), d.name)
            for sub in session.SUBDIRS:
                check(f"it has {sub}/", (d / sub).is_dir(), d)
            check("it has meta.json", (d / "meta.json").is_file(), d)
            check("it has events.jsonl", (d / "events.jsonl").is_file(), d)
            check("it has notes/session.md", (d / "notes" / "session.md").is_file())
            check("the pointer was written",
                  session.read_pointer() == d.name, session.read_pointer())

            meta = __import__("json").loads((d / "meta.json").read_text())
            check("meta records the mode", meta.get("mode") == "docs", meta)
            check("meta starts with no uploads", meta.get("uploads") == [], meta)

            # The jail: the uploads dir is INSIDE work/, which is what OnIt's
            # server is pointed at as data_path (§2.2).
            check("uploads live inside work/",
                  str(session.uploads_dir(d.name)).startswith(
                      str(session.work_dir(d.name))), session.uploads_dir(d.name))

            # A traversal attempt is refused, not sanitised.
            try:
                session.session_dir("../../etc")
                check("a non-id is refused", False, "it was accepted")
            except ValueError:
                check("a non-id is refused", True)

            # activate() points the log at the session.
            os.environ.pop("WANDOG_DASHBOARD_LOG", None)
            active = session.activate(restart=False)
            check("activate() returns the live session", active == d, active)
            check("and points the dashboard log at it",
                  os.environ.get("WANDOG_DASHBOARD_LOG") == str(d / "events.jsonl"),
                  os.environ.get("WANDOG_DASHBOARD_LOG"))

            # A restart mints a new one.
            os.environ.pop("WANDOG_DASHBOARD_LOG", None)
            fresh = session.activate(restart=True)
            check("--restart-session mints a new folder", fresh != d, fresh)
            check("and the pointer moved", session.read_pointer() == fresh.name)

            # Turns round-trip. read_turns() reads the EVENT LOG (that is where
            # the dashboard's record lives), while append_turn() writes the
            # handover notes -- two writers on purpose, and the test has to
            # exercise the right one for each.
            session.append_turn(d.name, "user", "what is the root?")
            session.append_turn(d.name, "assistant", "7.0494")
            notes = session.notes_path(d.name).read_text(encoding="utf-8")
            check("append_turn records in the notes file",
                  "what is the root?" in notes, notes[:300])

            import json as _json
            with (d / "events.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(_json.dumps({"kind": "user_text",
                                      "text": "what is the root?"}) + "\n")
                fh.write(_json.dumps({"kind": "bot_text",
                                      "text": "7.0494"}) + "\n")
            turns = session.read_turns(d.name)
            check("turns are read back from the event log", len(turns) == 2, turns)
            check("with the right roles",
                  [t["role"] for t in turns] == ["user", "assistant"], turns)
            msgs = session.replay_messages(d.name)
            check("replay produces context messages",
                  msgs[0]["role"] == "user" and "root" in msgs[0]["content"], msgs)

            # A clear means the history starts there: replay must not resurrect
            # what the user wiped.
            with (d / "events.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(_json.dumps({"kind": "cleared"}) + "\n")
                fh.write(_json.dumps({"kind": "user_text",
                                      "text": "second question"}) + "\n")
            turns = session.read_turns(d.name)
            check("a clear resets the replay history",
                  len(turns) == 1 and turns[0]["text"] == "second question", turns)

            check("list_sessions finds both", len(session.list_sessions()) >= 2,
                  session.list_sessions())
        finally:
            for k, v in (("WANDOG_SESSIONS_ROOT", saved_root),
                         ("WANDOG_SESSION_ROLE", saved_role),
                         ("WANDOG_DASHBOARD_LOG", saved_log)):
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return _ok


# ---------------------------------------------------------------------------
# 4. config follows the session
# ---------------------------------------------------------------------------
def test_config_follows_session() -> bool:
    print("\n4. MCP_DATA_PATH follows the session, not /tmp (§2.2)")
    # config is already imported with this process's environment, so the check
    # is on the RELATIONSHIP rather than on a fresh import: when a session
    # exists, data path and documents path must both live inside it.
    if config.SESSION_WORK_DIR is None:
        print("  SKIP  no session in this process (WANDOG_DASHBOARD_LOG pinned)")
        return _ok
    check("MCP_DATA_PATH is inside the session work dir",
          str(config.MCP_DATA_PATH).startswith(str(config.SESSION_WORK_DIR)),
          config.MCP_DATA_PATH)
    check("MCP_DOCUMENTS_PATH is the session's uploads dir",
          str(config.MCP_DOCUMENTS_PATH).endswith("uploads"),
          config.MCP_DOCUMENTS_PATH)
    check("the dashboard log is the session's events.jsonl",
          config.DASHBOARD_LOG.endswith("events.jsonl"), config.DASHBOARD_LOG)
    check("the control files sit beside it",
          config.DASHBOARD_UPLOAD_FILE.startswith(
              config.DASHBOARD_LOG.rsplit("/", 1)[0]), config.DASHBOARD_UPLOAD_FILE)
    return _ok


def main() -> int:
    print("=" * 70)
    print("ME4 steps 1-3 -- session, modes, the tool filter")
    print("=" * 70)
    for fn in (test_modes, test_filter, test_session, test_config_follows_session):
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
