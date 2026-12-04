import io

p = 'ingest.py'
src = io.open(p, encoding='utf-8').read()

anchor = '''# ---------------------------------------------------------------------------
# The bulk entry point: a folder, a zip, or one file
# ---------------------------------------------------------------------------'''

new = '''# ---------------------------------------------------------------------------
# The cross-file copy: which documents mention what
# ---------------------------------------------------------------------------
def write_graph_corpus(docs: Iterable, dest_dir: str) -> dict:
    """Write ``graph.sqlite3`` beside the markdown: entities and their documents.

    A third artifact, for the same reason the second one exists -- the three
    answer different questions, and none of them replaces another:

        local_search   which PASSAGE is about this   (ranked, cited)
        run_sql        what the numbers ARE          (arithmetic)
        coverage       which DOCUMENTS mention this  (set, across files)

    The third is the one that cannot be derived from the first. Measured on the
    169-chunk clean corpus, ``local_search`` for "which documents mention
    Bisection" returns four chunks, all from the deck, and never names the
    workbook -- which holds four Bisection mentions and a Bisection sheet.
    Ranking passages cannot answer a question about documents, however large
    ``top_k`` is.

    The unit of replacement is the SOURCE, exactly as in ``write_table_corpus``:
    an upload must not delete another document's rows, and a document the
    corpus no longer holds must not leave its mentions behind.
    """
    docs = list(docs)
    db_path = os.path.join(dest_dir, graphlite.GRAPH_FILENAME)
    # The corpus directory is the authority on which documents are still there.
    live = _corpus_source_names(dest_dir)
    live.update(getattr(d, "name", "") or "" for d in docs)
    if not docs and not os.path.exists(db_path):
        return {"db": "", "entities": 0, "edges": 0, "mentions": 0,
                "size_bytes": 0}
    return graphlite.write_graph(docs, db_path, live_sources=live,
                                 rebuild=False)


# ---------------------------------------------------------------------------
# The bulk entry point: a folder, a zip, or one file
# ---------------------------------------------------------------------------'''

assert anchor in src
src = src.replace(anchor, new, 1)
io.open(p, 'w', encoding='utf-8').write(src)
print('inserted write_graph_corpus')
