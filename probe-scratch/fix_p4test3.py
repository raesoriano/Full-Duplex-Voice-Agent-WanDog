import io

p = 'test_phase4_graph.py'
src = io.open(p, encoding='utf-8').read()

old = '''    check("no mention names a corpus artifact as a source",
          not any(s.endswith((".sqlite3", ".json", ".md")) and
                  not s.endswith(".xlsx") for s in sources), sorted(sources)[:8])'''

new = '''    # The graph records the SOURCE document name. The corpus stores a hashed
    # stem, so names cannot be compared directly -- but no source may be an
    # artifact this module writes. A .md source IS legitimate: a user can
    # upload a markdown document.
    artifacts = {graphlite.GRAPH_FILENAME, "tables.sqlite3", "index.json",
                 "symbols.json", "captions.json"}
    check("no source is an artifact the ingester wrote",
          not any(s in artifacts for s in sources), sorted(sources)[:8])'''

assert old in src
src = src.replace(old, new, 1)
io.open(p, 'w', encoding='utf-8').write(src)
print('ok')
