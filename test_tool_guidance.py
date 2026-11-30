"""Do the tool instructions actually reach the model, and do they hold?

Three failures were reported against the live agent, and all three are about
the model's *beliefs* rather than about a broken tool:

1. TIME. "It fails to use the tool for telling the time." Measured on the live
   model with the real 14-tool set: the plain question is answered from the
   prompt clock without a tool call (correct), and a timezone question does
   call `bash TZ="..." date` (correct). The failure is the prompt clock going
   STALE -- a frozen clock is quoted confidently, because nothing in the prompt
   distinguishes "given" from "current":

       [clock frozen at 06:30, real time 11:33]
       "What time is it?"  ->  no call, "It is 6:30 AM."   WRONG by 5 hours

   The guard says "never state a clock time you have not been given", and a
   stale clock *was* given, so the guard does not fire. The fix is that the
   clock must be re-read, which is what this test pins.

2. GITHUB. "It claims it does not have access even though the token was
   provided." The token was fine the whole time (github_repo action=list
   returned real repos in 1.8s). The model was inferring its capability from
   the tool description, which says "Requires GITHUB_TOKEN":

       "Can you push to my GitHub?"    -> "I can't push directly yet"  FALSE
       "Do you have my GitHub token?"  -> "I do not have access"       FALSE
       "Can you see my repos?"         -> "I sure can!" (no call)      UNCHECKED

   Fixed by naming GitHub in TOOLS_SYSTEM_PROMPT and requiring a call before
   any claim, plus a confirmation before any write.

3. LONG TASKS. `bash` is foreground; a measured 60s command held the call for
   the full 60s, and MCP_TOOL_TIMEOUT is 320s. `serve` returns in 0.5s. The
   prompt said nothing about which to use, so "run ./build.sh" went to bash.
   Fixed by routing anything slow to `serve`.

Run: .venv/bin/python test_tool_guidance.py
"""
from __future__ import annotations

import re
import sys

import config

# What pipecat's OpenAI adapter puts in `tools` when the context carries
# none. It is falsy, which is exactly what the token-budget override tests.
from openai import NOT_GIVEN as OPENAI_NOT_GIVEN_SENTINEL

FAILS: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> bool:
    mark = "PASS" if ok else "FAIL"
    line = f"  {mark}  {label}"
    if detail:
        line += f"  [{detail}]"
    print(line)
    if not ok:
        FAILS.append(label)
    return ok


# ---------------------------------------------------------------------------
# 1. The GitHub instruction
# ---------------------------------------------------------------------------
def test_github_instruction() -> bool:
    print("\n1. the prompt tells the model it has GitHub access")
    p = config.TOOLS_SYSTEM_PROMPT
    ok = check("it names the github_repo tool", "github_repo" in p)
    ok &= check("it says the token is set", "GITHUB_TOKEN" in p)
    ok &= check("it forbids claiming no access without checking",
                "Never say you cannot reach GitHub" in p)
    ok &= check("it forbids claiming access without checking",
                "or that you can, without calling first" in p)
    ok &= check("it requires a read to confirm", "read is its own" in p)
    ok &= check("it requires confirmation before a write",
                "wait for a yes" in p)
    ok &= check("it separates a missing scope from no access",
                "not 'no access'" in p)
    return ok


# ---------------------------------------------------------------------------
# 2. The long-task instruction
# ---------------------------------------------------------------------------
def test_long_task_instruction() -> bool:
    print("\n2. the prompt routes slow work to the detached tool")
    p = config.TOOLS_SYSTEM_PROMPT
    ok = check("it names the serve tool", "`serve`" in p)
    ok &= check("it says bash is foreground", "foreground" in p)
    ok &= check("it lists the slow cases", "build" in p and "install" in p)
    ok &= check("it forbids claiming done before serve says so",
                "Do not claim a long task is done" in p)
    ok &= check("it says how to read progress", "action logs" in p)
    return ok


# ---------------------------------------------------------------------------
# 3. The clock is unambiguous
# ---------------------------------------------------------------------------
def test_clock_unambiguous() -> bool:
    print("\n3. the clock line cannot be read two ways")
    line = config.clock_line()
    print(f"     {line.strip()}")
    ok = check("it carries an IANA zone name",
               bool(re.search(r"\(\w+/\w+", line)))
    # PST is Philippine Standard Time here and Pacific Standard Time almost
    # everywhere else. The offset must not disagree with the abbreviation.
    ok &= check("PST is not paired with a negative offset",
                not re.search(r"\bPST\b, UTC-", line))
    ok &= check("the offset matches the host", "UTC+0800" in line)
    return ok


# ---------------------------------------------------------------------------
# 4. A stale clock is actually replaced
# ---------------------------------------------------------------------------
def test_stale_clock_is_replaced() -> bool:
    print("\n4. a clock frozen hours ago is refreshed before inference")
    from agent import ClockedLLMService

    stale_time = "06:30 AM"
    stale = ("You are WanDog. " + config.OWNER_PROMPT + " "
             "The current date and time here is Wednesday, 18 November 2026, "
             + stale_time + " (Asia/Manila, PST, UTC+0800). "
             + config.CLOCK_GUARD + " " + config.TOOLS_SYSTEM_PROMPT).strip()

    class S:
        system_instruction = stale

    obj = object.__new__(ClockedLLMService)
    obj._settings = S()
    obj._base_system_instruction = stale
    obj._refresh_clock()
    after = obj._settings.system_instruction

    ok = check("the stale time is gone", stale_time not in after)
    ok &= check("exactly one clock remains",
                len(re.findall(r"The current date and time here is", after)) == 1)
    # "did not grow" has to mean what it says. The old assertion was
    # `len(after) == len(stale)`, which only holds when today's date string is
    # exactly as long as the one hardcoded above -- so it passed on a Wednesday
    # and failed every other day ("Wednesday, 18 November 2026" is three
    # characters longer than "Monday, 30 November 2026"). The property that
    # actually matters is that the refresh REPLACES the clock rather than
    # appending a second one, which is a growth check plus the one-clock check
    # above. A few characters of slack covers a day-name length change without
    # letting a duplicated block through.
    ok &= check("the prompt did not grow by more than a date's worth",
                len(after) <= len(stale) + 12,
                f"{len(stale)} -> {len(after)}")
    ok &= check("the owner line survived", config.OWNER_PROMPT in after)
    return ok


# ---------------------------------------------------------------------------
# 5. The guard and the clock do not contradict each other
# ---------------------------------------------------------------------------
def test_guard_and_clock_agree() -> bool:
    print("\n5. the guard, the clock and the timezone hint agree")
    ok = check("the guard forbids invented times",
               "Never state a clock time you have not been given" in config.CLOCK_GUARD)
    # The guard is prepended by agent.py for bridge-on and bridge-off builds
    # alike, so it must NOT be repeated inside the tools block. It used to be,
    # and the assembled prompt carried the same sentence twice for a 69-char
    # waste on every call -- the old test asserted that duplication instead of
    # the property that matters.
    ok &= check("the tools prompt does not repeat the guard",
                config.CLOCK_GUARD not in config.TOOLS_SYSTEM_PROMPT)
    assembled = (config.SYSTEM_PROMPT + " " + config.OWNER_PROMPT + " "
                 + config.clock_line() + " " + config.CLOCK_GUARD + " "
                 + config.TOOLS_SYSTEM_PROMPT)
    ok &= check("the assembled prompt carries it exactly once",
                assembled.count(config.CLOCK_GUARD) == 1,
                f"found {assembled.count(config.CLOCK_GUARD)}")
    ok &= check("the timezone recipe uses date", "TZ=" in config.TOOLS_SYSTEM_PROMPT)
    ok &= check("the clock satisfies the guard (it is 'given')",
                "The current date and time here is" in config.clock_line())
    return ok


# ---------------------------------------------------------------------------
# 6. A bare repo name is qualified before it reaches the server
# ---------------------------------------------------------------------------
def test_github_name_is_qualified() -> bool:
    """The delete bug: a bare name 404s, and 404 reads as "already deleted".

    github_repo takes a bare name to create but owner/repo to get, fork and
    delete. The model sent a bare name for all four. The server pastes `name`
    into /repos/{name}, GitHub answers 404, and the agent reported the
    repositories as already removed while its own list showed them present.
    """
    print("\n6. a bare repository name is qualified for get/fork/delete")
    from mcp_bridge import _shape_github_args as shape

    owner = config.OWNER_GITHUB
    ok = check("delete of a bare name is qualified",
               shape({"action": "delete", "name": "jeolee"})["name"]
               == f"{owner}/jeolee")
    ok &= check("get of a bare name is qualified",
                shape({"action": "get", "name": "jeolee"})["name"]
                == f"{owner}/jeolee")
    ok &= check("fork of a bare name is qualified",
                shape({"action": "fork", "name": "jeolee"})["name"]
                == f"{owner}/jeolee")
    # create MUST stay bare: a slash would be a malformed repository name.
    ok &= check("create is left bare",
                shape({"action": "create", "name": "jeolee"})["name"] == "jeolee")
    ok &= check("an already-qualified name is untouched",
                shape({"action": "delete", "name": f"{owner}/jeolee"})["name"]
                == f"{owner}/jeolee")
    ok &= check("a foreign owner is respected",
                shape({"action": "delete", "name": "someone/their-repo"})["name"]
                == "someone/their-repo")
    ok &= check("an org call is left alone",
                shape({"action": "delete", "name": "r", "org": "anorg"})["name"]
                == "r")
    ok &= check("list is untouched", shape({"action": "list"}) == {"action": "list"})
    ok &= check("surrounding spaces are trimmed",
                shape({"action": "delete", "name": "  jeolee  "})["name"]
                == f"{owner}/jeolee")
    ok &= check("a missing name is not invented",
                "name" not in shape({"action": "delete"}))
    ok &= check("an empty name is not invented",
                shape({"action": "delete", "name": ""})["name"] == "")
    return ok


def test_github_404_guidance() -> bool:
    print("\n7. the prompt stops reading a 404 as 'already deleted'")
    p = config.TOOLS_SYSTEM_PROMPT
    ok = check("it says name is owner/repo for get/fork/delete",
               "must be " in p and "/<name>" in p)
    ok &= check("it names the owner", config.OWNER_GITHUB in p)
    ok &= check("it warns that a 404 is usually a bad name",
                "is almost always a malformed name" in p)
    ok &= check("it forbids 'already removed' on a 404 alone",
                "never say one has been removed" in p
                and "on the strength of a 404" in p)
    return ok


def test_repo_settings_guidance() -> bool:
    """The Pages answer: "I have no tool for that" was false.

    github_repo has five actions and no Pages action, so the model said it had
    no way to change a repository setting and, asked to double-check, repeated
    "I am sure" (event log 18 Nov 2026, idx 2038 / 2050). `curl` is allowlisted
    and GITHUB_TOKEN is in the bash environment, so the REST call works -- a
    POST to /repos/{owner}/{repo}/pages returned 201 with an html_url.
    """
    print("\n8. the prompt does not confuse a missing action with a missing tool")
    p = config.TOOLS_SYSTEM_PROMPT
    ok = check("it lists the five actions github_repo really has",
               "create, get, list, fork and delete" in p)
    ok &= check("it names Pages as still reachable", "GitHub Pages" in p)
    ok &= check("it says curl carries the token", "`curl` in bash" in p)
    ok &= check("it forbids 'I have no tool for that'",
                'Never answer "I have no tool for that"' in p)
    ok &= check("it gives the Pages call", "/pages" in p
                and '"source":{"branch":"main","path":"/"}' in p)
    ok &= check("it reads the 422 as a private repo, not a missing tool",
                "does not support Pages means the repository is private" in p)
    # The prompt must not advertise a binary that is not installed: `gh` is
    # absent on this host (`gh: not found`, exit 127 in the event log), so
    # naming it sends the model to a command that can only fail.
    ok &= check("it does not advertise the missing gh binary",
                "and `gh`" not in p and "`gh` in bash" not in p)
    return ok


# ---------------------------------------------------------------------------
# 9. A tool call gets a tool budget, not a speech budget
# ---------------------------------------------------------------------------
def test_tool_call_gets_tool_budget() -> bool:
    print("\n9. a tool-calling turn is allowed to finish its arguments")
    import asyncio

    from agent import ClockedLLMService
    from pipecat.services.openai.llm import OpenAILLMService

    ok = check("the tool cap exceeds the speech cap",
               config.LLM_TOOL_MAX_TOKENS > config.LLM_MAX_TOKENS,
               f"{config.LLM_MAX_TOKENS} -> {config.LLM_TOOL_MAX_TOKENS}")
    ok &= check("the speech cap is still small", config.LLM_MAX_TOKENS <= 512,
                str(config.LLM_MAX_TOKENS))

    llm = ClockedLLMService(
        api_key="test-key", base_url=config.LLM_BASE_URL,
        settings=OpenAILLMService.Settings(
            model=config.LLM_MODEL, system_instruction="x",
            max_tokens=config.LLM_MAX_TOKENS))

    def params_for(tools):
        # NOT_GIVEN is what the adapter returns when there are no tools; it is
        # falsy, which is exactly what the override tests for.
        return {"model": config.LLM_MODEL, "tools": tools,
                "max_tokens": config.LLM_MAX_TOKENS,
                "max_completion_tokens": OPENAI_NOT_GIVEN_SENTINEL}

    speech = llm.build_chat_completion_params(params_for(OPENAI_NOT_GIVEN_SENTINEL))
    ok &= check("a turn without tools keeps the speech cap",
                speech["max_tokens"] == config.LLM_MAX_TOKENS,
                str(speech["max_tokens"]))

    with_tools = llm.build_chat_completion_params(params_for([{"type": "function"}]))
    ok &= check("a turn with tools gets the tool cap",
                with_tools["max_tokens"] == config.LLM_TOOL_MAX_TOKENS,
                str(with_tools["max_tokens"]))
    ok &= check("an unset max_completion_tokens is left to the provider",
                with_tools["max_completion_tokens"] is OPENAI_NOT_GIVEN_SENTINEL)
    ok &= check("it is a ceiling, not a forced length",
                config.LLM_TOOL_MAX_TOKENS >= 8192,
                f"measured: a 19.5 KB file needs >4096")
    return ok


# ---------------------------------------------------------------------------
# 10. A pathless write is reported as truncation, not a forgotten argument
# ---------------------------------------------------------------------------
def test_pathless_write_names_truncation() -> bool:
    print("\n10. a write_file with no path says why, and does not repeat")
    import mcp_bridge

    body = "x" * 5000
    hint = mcp_bridge._missing_path_hint("write_file", {"content": body})
    ok = check("it fires when the body arrived but the path did not",
               bool(isinstance(hint, str) and hint))
    if not hint:
        return False
    ok &= check("it reports the size that actually arrived", "5000" in hint)
    ok &= check("it names truncation as the cause", "cut off" in hint)
    ok &= check("it says the path comes after the body", "after the body" in hint)
    ok &= check("it warns that an identical retry fails",
                "fail the same way" in hint)
    ok &= check("it offers the chunked route", 'mode=\"append\"' in hint)

    # It must stay out of the way everywhere else.
    ok &= check("a call that has a path is untouched",
                mcp_bridge._missing_path_hint(
                    "write_file", {"content": body, "path": "a.html"}) is None)
    ok &= check("another tool is untouched",
                mcp_bridge._missing_path_hint("bash", {"command": "ls"}) is None)
    ok &= check("a call with no body is untouched (a real omission)",
                mcp_bridge._missing_path_hint("write_file", {}) is None)
    ok &= check("edit_file is covered too",
                isinstance(mcp_bridge._missing_path_hint(
                    "edit_file", {"new_string": body}), str))
    return ok


# ---------------------------------------------------------------------------
# 11. The log can show how big a call really was
# ---------------------------------------------------------------------------
def test_tool_call_records_real_size() -> bool:
    print("\n11. the event log records the real argument size")
    import mcp_bridge

    big = {"content": "x" * 19000, "path": "a.html"}
    ok = check("args_chars is the true size, not the 600-char dashboard cap",
               mcp_bridge._args_chars(big) > 19000,
               str(mcp_bridge._args_chars(big)))
    # 600 chars of payload plus the " \u2026" truncation marker.
    ok &= check("the dashboard field is still capped",
               len(mcp_bridge._short(big)) <= 602,
               str(len(mcp_bridge._short(big))))
    ok &= check("the two disagree, which is the point",
               mcp_bridge._args_chars(big) > len(mcp_bridge._short(big)))
    ok &= check("a string argument is measured as-is",
               mcp_bridge._args_chars("abcd") == 4)
    return ok


# ---------------------------------------------------------------------------
# 12. The prompt tells the model how to avoid it
# ---------------------------------------------------------------------------
def test_write_guidance_in_prompt() -> bool:
    print("\n12. the prompt asks for a path and a chunked long write")
    p = config.TOOLS_SYSTEM_PROMPT
    ok = check("it requires a path", "always pass `path`" in p)
    ok &= check("it asks for the path before the content",
                "before the content" in p)
    ok &= check("it forbids repeating a cut-off call",
                "do not repeat the same call" in p)
    ok &= check("it names the chunked route", 'mode=\"append\"' in p)
    ok &= check("it says a long file may not fit", "may not fit" in p)
    return ok



def main() -> int:
    results = [
        test_github_instruction(),
        test_long_task_instruction(),
        test_clock_unambiguous(),
        test_stale_clock_is_replaced(),
        test_guard_and_clock_agree(),
        test_github_name_is_qualified(),
        test_github_404_guidance(),
        test_repo_settings_guidance(),
        test_tool_call_gets_tool_budget(),
        test_pathless_write_names_truncation(),
        test_tool_call_records_real_size(),
        test_write_guidance_in_prompt(),
    ]
    print("\n--- summary ---")
    print(f"  {sum(results)}/{len(results)} groups passed")
    if FAILS:
        print("\nFAILURES ABOVE")
        return 1
    print("\nALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
