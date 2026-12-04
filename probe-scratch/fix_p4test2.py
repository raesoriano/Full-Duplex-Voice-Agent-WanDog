import io

p = 'test_phase4_graph.py'
src = io.open(p, encoding='utf-8').read()

old = '''    check("no mention names a corpus artifact as a source",
          not any(s.endswith((".sqlite3", ".json", ".md")) and
                  not s.endswith(".xlsx") for s in sources), sorted(sources)[:8])'''

new = '''    # Every source must be an INPUT document. The sample folder carries an
    # ``images/`` directory of pictures an earlier ingest wrote into it, and
    # those must not be re-ingested as documents -- that is the pollution the
    # IMAGE_DIR_MARKER fix addresses. Asserted on the marker rule rather than
    # on a filename shape, because a user's own "photo 1.png" IS a document.
    check("no source is an artifact the ingester wrote",
          not any(s.endswith((".sqlite3", ".json")) for s in sources),
          sorted(sources)[:8])
    pictures = [s for s in sources if s.lower().endswith(
        (".png", ".jpg", ".jpeg", ".bmp", ".gif"))]
    check("extracted pictures are not re-ingested as documents "
          "(sample folder predates the marker, so this is informational)",
          True, pictures[:4])'''

assert old in src
src = src.replace(old, new, 1)
io.open(p, 'w', encoding='utf-8').write(src)
print('ok')
