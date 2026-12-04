if not os.environ.get('ONIT_DISABLE_LOCAL_SEARCH'):
    @mcp.tool(
        title="Run SQL on Corpus Tables",
        description=RUN_SQL_DESCRIPTION,
    )
    def run_sql(
        query: str = "",
        path: str = "",
        limit: int = 200,
        data_path: str = "",
    ) -> str:
        return _run_sql_impl(query=query, path=path, limit=limit,
                             data_path=data_path)

    @mcp.tool(
        title="Find Symbol",
        description=FIND_SYMBOL_DESCRIPTION,
    )
    def find_symbol(
        query: str = "",
        path: str = "",
        limit: int = 20,
        kind: str = "",
        data_path: str = "",
    ) -> str:
        return _find_symbol_impl(query=query, path=path, limit=limit,
                                 kind=kind, data_path=data_path)

    @mcp.tool(
        title="Read Document",
        description=READ_DOCUMENT_DESCRIPTION,
    )
    def read_document(
        file: str = "",
        section: str = "",
        start: int = 0,
        end: int = 0,
        max_chars: int = 0,
        path: str = "",
        data_path: str = "",
    ) -> str:
        return _read_document_impl(file=file, section=section, start=start,
                                   end=end, max_chars=max_chars, path=path,
                                   data_path=data_path)

    @mcp.tool(
        title="Index Local Documents",