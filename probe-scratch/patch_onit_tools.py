import io

p = 'src/mcp/servers/tasks/tools/mcp_server.py'
src = io.open(p, encoding='utf-8').read()

# 1. docstring inventory
src = src.replace(
    "17. read_document   - One document, whole, by section, or by offset range",
    "17. read_document   - One document, whole, by section, or by offset range\n"
    "18. document_coverage - Which DOCUMENTS mention something, across files\n"
    "                      (a set, not a ranking -- the question local_search\n"
    "                      cannot answer at any top_k)", 1)

# 2. import
src = src.replace(
    "    read_document as _read_document,\n)",
    "    read_document as _read_document,\n"
    "    document_coverage as _document_coverage,\n)", 1)

# 3. registration, after read_document's tool
anchor = '''    @mcp.tool(
        title="Search Local Documents",
        description=LOCAL_SEARCH_DESCRIPTION,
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
        if err := _validate_required(query=query):
            return err
        return _document_coverage(query=query, depth=depth, path=path,
                                  data_path=data_path)

'''
assert anchor in src
src = src.replace(anchor, reg + anchor, 1)

# 4. import the description too
src = src.replace(
    "    READ_DOCUMENT_DESCRIPTION,\n",
    "    READ_DOCUMENT_DESCRIPTION,\n    DOCUMENT_COVERAGE_DESCRIPTION,\n", 1)

io.open(p, 'w', encoding='utf-8').write(src)
print('patched tools/mcp_server.py')
