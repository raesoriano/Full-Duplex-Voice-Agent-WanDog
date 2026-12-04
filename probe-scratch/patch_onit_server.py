import io

p = 'src/mcp/servers/tasks/local/search/mcp_server.py'
src = io.open(p, encoding='utf-8').read()

# 1. description + impl, inserted before _run_sql_impl
anchor = 'def _run_sql_impl(query: str = "", path: str = "",'
addition = '''DOCUMENT_COVERAGE_DESCRIPTION = """Which documents mention something, across files.

This answers a question ranked retrieval cannot answer at any `top_k`. Ask
`local_search` "which documents mention Bisection" and you get several chunks
-- all from whichever file repeats the word most -- and no mention of the
other file that has it. Measured on a 169-chunk corpus: four chunks from the
deck, and the workbook (four mentions, a whole sheet named Bisection) never
appeared. That is not a ranking weakness, it is the wrong shape of answer:
`local_search` ranks passages, and a passage belongs to one file.

`document_coverage` answers from an entity index written at ingest time, so the
answer is a SET of documents with counts and locators, not a ranking.

Args:
- query: the entity to look up, e.g. "Bisection", "Fixed-Point Iteration"
  (required). Exact name first, then a substring match.
- depth: 0 for coverage only; 1 or more to also list what travels with it in
  the same documents (sibling methods, the sheet that uses it). Max 3.
- path: corpus directory (default: the session's corpus)
- data_path: session working directory (set by the harness)

Returns JSON: {query, matches: [{entity, kind, doc_count,
documents: [{source, count, where: [{locator, count}]}]}], related?: [...],
total_matches, status}"""


def _graph_path(corpus: str) -> str:
    return os.path.join(corpus, tables_mod.GRAPH_FILENAME if tables_mod
                        else "graph.sqlite3")


def _document_coverage_impl(query: str = "", depth: int = 0,
                            path: str = "", data_path: str = "") -> str:
    if err := _validate_required(query=query):
        return err
    if tables_mod is None:
        return json.dumps({"error": "the tables module is not installed",
                           "status": "error"})
    try:
        corpus = _corpus_dir_for(path, data_path)
    except ValueError as exc:
        return json.dumps({"error": str(exc), "status": "error"})
    db_path = _graph_path(corpus)
    if not os.path.exists(db_path):
        return json.dumps({
            "error": f"no entity graph in {corpus}",
            "hint": ("graph.sqlite3 is written when documents are ingested; "
                     "run index_documents on the corpus first"),
            "status": "error"})
    try:
        result = tables_mod.coverage(db_path, query)
        if depth and depth > 0:
            result["related"] = tables_mod.related(
                db_path, query, depth=depth).get("related") or []
    except ValueError as exc:
        return json.dumps({"error": str(exc), "query": query,
                           "status": "error"})
    except Exception as exc:  # noqa: BLE001 - a sqlite error is a sentence
        return json.dumps({"error": f"{type(exc).__name__}: {exc}",
                           "query": query, "status": "error"})
    if not result.get("matches"):
        result["note"] = ("no entity matched; local_search is still the right "
                          "tool for a question about a passage")
    result["status"] = "success"
    return json.dumps(result, ensure_ascii=False, default=str)


'''
assert anchor in src
src = src.replace(anchor, addition + anchor, 1)

# 2. registration, inserted before the read_document tool
reg_anchor = '''    @mcp.tool(
        title="Read Document",
        description=READ_DOCUMENT_DESCRIPTION,
    )'''
reg = '''    @mcp.tool(
        title="Document Coverage",
        description=DOCUMENT_COVERAGE_DESCRIPTION,
    )
    def document_coverage(
        query: str = "",
        depth: int = 0,
        path: str = "",
        data_path: str = "",
    ) -> str:
        return _document_coverage_impl(query=query, depth=depth, path=path,
                                       data_path=data_path)

'''
assert reg_anchor in src
src = src.replace(reg_anchor, reg + reg_anchor, 1)

io.open(p, 'w', encoding='utf-8').write(src)
print('patched mcp_server')
