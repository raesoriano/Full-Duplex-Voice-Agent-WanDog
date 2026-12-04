import io

p = 'config.py'
src = io.open(p, encoding='utf-8').read()

old = '''    "When a search result names a document and you need more of it than the "
    "excerpt, call `read_document` with that document's `file` and the "
    "`location` as `section` -- that reads the whole part, not the first "
    "few thousand characters, and it is the right move before saying a "
    "document does not contain something."
)'''

new = '''    "When a search result names a document and you need more of it than the "
    "excerpt, call `read_document` with that document's `file` and the "
    "`location` as `section` -- that reads the whole part, not the first "
    "few thousand characters, and it is the right move before saying a "
    "document does not contain something. "
    # The one question ranking cannot answer, and the one where a wrong
    # answer looks exactly like a right one. `local_search` returns several
    # chunks and they are all from whichever file repeats the word most, so
    # "which documents mention X" came back as four slides of the deck and
    # never named the workbook that also had it. Naming the tool in its own
    # description is not enough; the instruction has to say when.
    "For \\"which documents mention X\\", \\"which files cover X\\", or \\"where "
    "else does X appear\\", use `document_coverage`, not `local_search`. "
    "Ranking passages answers a question about one file; coverage returns "
    "every document that has the entity, with counts and locators. Set "
    "`depth=1` to also see what travels with it -- the sibling methods, the "
    "sheet that uses it."
)'''

assert old in src
src = src.replace(old, new, 1)
io.open(p, 'w', encoding='utf-8').write(src)
print('guidance added')
