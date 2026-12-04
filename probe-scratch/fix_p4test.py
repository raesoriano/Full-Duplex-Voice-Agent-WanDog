import io

p = 'test_phase4_graph.py'
src = io.open(p, encoding='utf-8').read()

# 1. the deck's source name keeps its spaces ("02 Roots of Equations.pptx"),
#    so match on the stem rather than an underscore form.
src = src.replace(
    '''    check("the deck is one of them",
          any("Roots_of_Equations" in s for s in sources), sources)''',
    '''    check("the deck is one of them",
          any("Roots of Equations" in s or "Roots_of_Equations" in s
              for s in sources), sources)''')

# 2. related() returns the stored (casefolded) name; compare casefolded.
src = src.replace(
    '''    check("Bisection resolves for traversal", rel["entity"] == "Bisection", rel)''',
    '''    check("Bisection resolves for traversal",
          rel["entity"].casefold() == "bisection", rel)''')

# 3. drop the nonsense no-op line.
src = src.replace(
    '''    (corpus / "A_note--" + "").exists()  # no-op; the corpus file is below
    for stale in corpus.glob("note*.md"):
        stale.unlink()''',
    '''    # Remove the corpus file the note produced, then re-ingest so the
    # writer can see the corpus no longer holds it.
    for stale in corpus.glob("A_note*.md"):
        stale.unlink()''')

io.open(p, 'w', encoding='utf-8').write(src)
print('fixed')
