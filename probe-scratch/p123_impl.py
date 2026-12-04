# =============================================================================
# THE THREE READERS THAT ARE NOT RANKED RETRIEVAL
# =============================================================================

def _corpus_dir_for(path: str = "", data_path: str = "") -> str:
    """The corpus a reader should look in, resolved the way search resolves it.

    Same order as ``_local_search_impl``: an explicit ``path``, then the
    session's jail, then DOCUMENTS_PATH. Keeping the two in one place is the
    point -- a reader that looked somewhere else would answer about a different
    corpus than the one ``local_search`` just ranked.
    """
    if path:
        base = _session_base(data_path)
        return _validate_corpus_path(path, base)
    base = _session_base(data_path)
    corpus = _default_corpus(base)
    return corpus or base


def _tables_path(corpus: str) -> str:
    return os.path.join(corpus, tables_mod.TABLES_FILENAME if tables_mod
                        else "tables.sqlite3")


RUN_SQL_DESCRIPTION = """Run one read-only SQL query over the spreadsheets in the corpus.

Spreadsheets are ingested twice: as text (for `local_search`) and as real
tables here, one table per sheet AND per column band, because a worked sheet
holds three problems side by side. Columns are named from the header the
author wrote -- `iteration`, `a`, `b`, `c`, `f_a`, `exit_crit`,
`exit_crit_lt_tol` -- and every table carries a `row_no` that matches the
sheet's row number, so a result can be cited.

Use this instead of `local_search` when the answer is arithmetic or a
comparison across rows: "which iteration first brings the exit criterion under
tol", "which sheet converges fastest", "what does row 12 hold". A passage
cannot answer those; a column can.

Args:
- query: one SELECT, WITH or EXPLAIN statement (required). One statement only.
- path: corpus directory (default: the session's corpus)
- limit: max rows returned (default 200, max 5000)
- data_path: session working directory (set by the harness)

Read `_catalog` first to learn the table and column names -- it lists every
table, its source file, sheet, band and columns. `_setup` holds the parameter
block above each table (problem statement, `tol`, `max_iter`, `f(x)`), which is
what distinguishes the three bands of one sheet.

Returns JSON: {sql, columns, rows, row_count, truncated, status}"""

FIND_SYMBOL_DESCRIPTION = """Find a Python definition by name, without grepping for it.

A ranked lookup over a symbol table built from the corpus: every function,
async function and class, nested ones under their qualified name
(`_Bridge._make_tool`), with file, line range, signature and the first line of
the docstring. Use it when the question is "where is X defined" or "what
arguments does X take" -- `grep` answers a different question, returning every
call site as well as the definition.

Args:
- query: name or fragment (required). "cap for model" finds `_cap_for_model`.
- path: directory to scan (default: the session's corpus)
- limit: max matches (default 20)
- kind: optional filter -- "function", "async function" or "class"
- data_path: session working directory (set by the harness)

Returns JSON: {query, root, files, symbols, matches: [{name, qualname, kind,
path, start_line, end_line, signature, docstring, score}], total_matches}"""

READ_DOCUMENT_DESCRIPTION = """Read one document from the corpus -- whole, by section, or by range.

The fallback that prevents a split-context answer. Retrieval names a document;
this reads it. Corpus files are markdown with `## <locator>` headings (`##
page 12`, `## slide 7`, `## sheet Bisection`), so a section is exactly the
locator a search result cited, and naming it returns that whole part.

Args:
- file: document name or path (required). A bare name matches any corpus file
  with that stem, so a search result's `file` can be passed back unchanged.
- section: a locator, e.g. "page 12", "slide 7", "sheet Bisection" (optional).
  Exact title first, then a unique substring; an ambiguous name is an error
  that lists the candidates rather than a guess.
- start / end: character offsets, used when no section is named. 0 end means
  "to the end".
- max_chars: bound on the returned text (default: the caller's budget). A read
  that is cut says where it stopped and carries `next_start`.
- path: corpus directory (default: the session's corpus)
- data_path: session working directory (set by the harness)

Returns JSON: {file, section, start, end, chars, total_chars,
sections: [{title, chars}], text, next_start?, note?, status}"""


def _run_sql_impl(query: str = "", path: str = "",
                  limit: int = 200, data_path: str = "") -> str:
    if err := _validate_required(query=query):
        return err
    if tables_mod is None:
        return json.dumps({"error": "the tables module is not installed",
                           "status": "error"})
    try:
        corpus = _corpus_dir_for(path, data_path)
    except ValueError as exc:
        return json.dumps({"error": str(exc), "status": "error"})
    db_path = _tables_path(corpus)
    if not os.path.exists(db_path):
        return json.dumps({
            "error": f"no spreadsheets in {corpus}",
            "hint": ("tables.sqlite3 is written when a workbook or CSV is "
                     "ingested; run index_documents on a corpus with one"),
            "status": "error"})
    try:
        result = tables_mod.query(db_path, query, limit=limit,
                                  max_chars=_result_budget())
    except ValueError as exc:
        return json.dumps({"error": str(exc), "query": query,
                           "status": "error"})
    except Exception as exc:  # noqa: BLE001 - a sqlite error is a sentence
        return json.dumps({"error": f"{type(exc).__name__}: {exc}",
                           "query": query, "status": "error"})
    result["status"] = "success"
    return json.dumps(result, ensure_ascii=False, default=str)


def _find_symbol_impl(query: str = "", path: str = "",
                      limit: int = 20, kind: str = "",
                      data_path: str = "") -> str:
    if err := _validate_required(query=query):
        return err
    if tables_mod is None:
        return json.dumps({"error": "the tables module is not installed",
                           "status": "error"})
    try:
        root = _corpus_dir_for(path, data_path)
    except ValueError as exc:
        return json.dumps({"error": str(exc), "status": "error"})
    if not os.path.isdir(root):
        return json.dumps({"error": f"not a directory: {root}",
                           "status": "error"})
    try:
        result = tables_mod.find_symbols(root, query, limit=limit, kind=kind)
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"error": f"{type(exc).__name__}: {exc}",
                           "status": "error"})
    if not result.get("matches"):
        result["note"] = ("no definition matched; grep searches call sites and "
                          "text, which is the other half of the question")
    result["status"] = "success"
    return json.dumps(result, ensure_ascii=False, default=str)


def _resolve_document(name: str, corpus: str) -> str:
    """The corpus file ``name`` refers to, or ValueError listing candidates.

    A search result's ``file`` is a path the model can pass straight back, so
    an existing path wins. A bare name is matched on the stem because the
    corpus names carry a content hash (``RF_Q1--95290d66.md``) that the model
    has no reason to remember.
    """
    candidate = os.path.expanduser(name)
    if os.path.isabs(candidate) and os.path.isfile(candidate):
        return candidate
    in_corpus = os.path.join(corpus, candidate)
    if os.path.isfile(in_corpus):
        return in_corpus
    if not os.path.isdir(corpus):
        raise ValueError(f"corpus directory does not exist: {corpus}")
    wanted = os.path.basename(name).casefold()
    stem = os.path.splitext(wanted)[0]
    found = []
    for entry in sorted(os.listdir(corpus)):
        path = os.path.join(corpus, entry)
        if not os.path.isfile(path):
            continue
        base = entry.casefold()
        if base == wanted or os.path.splitext(base)[0] == stem:
            found.append(path)
        elif base.startswith(stem + "--"):
            found.append(path)
    if len(found) == 1:
        return found[0]
    if not found:
        raise ValueError(f"no document named {name!r} in {corpus}")
    raise ValueError("ambiguous document {!r}; candidates: {}".format(
        name, ", ".join(os.path.basename(p) for p in found[:8])))


def _read_document_impl(file: str = "", section: str = "",
                        start: int = 0, end: int = 0, max_chars: int = 0,
                        path: str = "", data_path: str = "") -> str:
    if err := _validate_required(file=file):
        return err
    if tables_mod is None:
        return json.dumps({"error": "the tables module is not installed",
                           "status": "error"})
    try:
        corpus = _corpus_dir_for(path, data_path)
        target = _resolve_document(file, corpus)
    except ValueError as exc:
        return json.dumps({"error": str(exc), "file": file, "status": "error"})
    try:
        with open(target, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError as exc:
        return json.dumps({"error": f"{type(exc).__name__}: {exc}",
                           "file": target, "status": "error"})
    try:
        payload = tables_mod.read_range(text, section=section,
                                       start=start, end=end)
    except ValueError as exc:
        return json.dumps({"error": str(exc), "file": target,
                           "status": "error"})
    # Clamped, not honoured blindly. The bridge cuts this tool's result at the
    # same ceiling on its way to the model, so a caller that asked for more
    # would get a page this tool believed it had delivered in full and the
    # model never saw the end of -- the exact silent truncation this reader
    # exists to prevent. A request above the ceiling is answered with a note
    # rather than a lie.
    budget = _read_budget()
    asked = int(max_chars or 0)
    note = ""
    if asked > 0 and asked > budget:
        note = (f"max_chars={asked} exceeds the caller's budget of {budget}; "
                f"the read was bounded at {budget}")
    effective = min(asked, budget) if asked > 0 else budget
    payload = tables_mod.clip_read(payload, effective)
    if note:
        payload["note"] = (note + "; " + payload["note"]) if payload.get(
            "note") else note
    payload["file"] = target
    payload["status"] = "success"
    return json.dumps(payload, ensure_ascii=False, default=str)
