import io

p = 'ingest.py'
src = io.open(p, encoding='utf-8').read()

src = src.replace('import config\nimport sheetgrid',
                  'import config\nimport graphlite\nimport sheetgrid', 1)

# call it right after the tables are written
old_call = '''    tables = write_table_corpus(docs, corpus_dir)
'''
new_call = '''    tables = write_table_corpus(docs, corpus_dir)
    # And the cross-file index, from the same parse. A document that produced
    # no blocks is not in the corpus, so it must not put entities in the graph
    # either -- write_graph_corpus removes a source the corpus no longer holds.
    graph = write_graph_corpus([d for d in docs if d.blocks], corpus_dir)
'''
assert old_call in src
src = src.replace(old_call, new_call, 1)

# report it
old_report = '''        "tables": {"count": len(tables.get("tables") or []),'''
new_report = '''        "graph": {"entities": graph.get("entities", 0),
                  "edges": graph.get("edges", 0),
                  "bytes": graph.get("size_bytes", 0)},
        "tables": {"count": len(tables.get("tables") or []),'''
assert old_report in src
src = src.replace(old_report, new_report, 1)

io.open(p, 'w', encoding='utf-8').write(src)
print('wired')
