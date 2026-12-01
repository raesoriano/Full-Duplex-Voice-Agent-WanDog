"""Apply the locator-anchor fix to a toolkit.py, shape-independently.

The change is additive and does not care how the base score is computed, so it
applies cleanly to HEAD (text + name label) and to the working tree (text +
name label + location field).

Usage:  python apply_locator_anchor.py <path-to-toolkit.py>
"""
import sys

CONST_ANCHOR = 'MAX_CHUNKS_PER_FILE = 2'
CONST_ADD = (
    'MAX_CHUNKS_PER_FILE = 2'
)

HELPER = '''

_LOCATOR_IN_QUERY = re.compile(
    r"\\b(?:slide|page|img|image|figure|fig|problem|section|part)\\s+"
    r"(\\d+)\\b", re.I)

# An explicit destination in a question ("slide 5", "page 12") is a key, not a
# topical hint, so it is added as a bounded bonus the way NAME_LABEL_WEIGHT is
# -- large enough to beat the common-word noise that every chunk shares, small
# enough that a passage which genuinely answers the question still competes.
LOCATOR_PROMOTE = 6.0


def _explicit_locator(query: str) -> str:
    """The destination a question names outright, as ``slide 5``, or ``""``.

    Only a real locator counts. "What does the accuracy diagram show" names no
    destination and must rank exactly as it did before; "what is on slide 5"
    does, and the number alone is not enough -- "5" appears in "picture 5 of 6"
    on other slides, so the word has to be part of the match.
    """
    m = _LOCATOR_IN_QUERY.search(query or "")
    if not m:
        return ""
    word = m.group(0).split()[0].lower()
    word = {"image": "img", "figure": "fig"}.get(word, word)
    return "%s %s" % (word, m.group(1))


def _promote_named_locator(ranking, chunks, wanted: str):
    """Lift the chunks that sit on the destination a question names outright.

    Measured on the ME4 deck (52 pictures, 38 slides, 105 chunks): the question
    "what is on slide 5" put slide 5's own chunk 20th and a five-result page
    returned slides 21, 25, 16, 29 and 38 instead. The locator field scored
    slide 5 correctly -- it was outvoted by the words "what", "is" and "on",
    which every picture block carries because each one opens with "On this
    slide: <the slide's text>". That opening is what makes a caption reach its
    slide; it is also why the words cannot be allowed to decide a question that
    names a slide.

    ``ranking`` is a list of ``(chunk_index, score)`` already in descending
    order. The returned list is re-sorted, because a promoted chunk has to move
    to its new place rather than keep its old one.
    """
    if not wanted:
        return ranking
    out = []
    for idx, score in ranking:
        loc = (chunks[idx].get("location") or "").lower()
        if loc == wanted or loc.startswith(wanted + " ("):
            score = score + LOCATOR_PROMOTE
        out.append((idx, score))
    out.sort(key=lambda item: -item[1])
    return out
'''

# Both the bm25 and the dense ranker end the same way, so the anchor carries
# the line above it -- `return ranking` follows only the BM25 one.
SORT_ANCHOR = '''        ranking.sort(key=lambda item: -item[1])
        return ranking

    def _dense_ranking'''

SORT_NEW = '''        ranking.sort(key=lambda item: -item[1])
        # A question that names a destination gets that destination first. See
        # _promote_named_locator: without this, "what is on slide 5" is decided
        # by the words every chunk shares.
        return _promote_named_locator(ranking, self.chunks,
                                      _explicit_locator(query))

    def _dense_ranking'''


def main(path: str) -> int:
    src = open(path, encoding='utf-8').read()

    if '_promote_named_locator' in src:
        print('already applied')
        return 0

    if not src.count(SORT_ANCHOR) == 1:
        print('REFUSED: the sort-and-return block appears %d times, expected 1'
              % src.count(SORT_ANCHOR))
        return 2
    src = src.replace(SORT_ANCHOR, SORT_NEW)

    if '\ndef _score_of(' in src:
        src = src.replace('\ndef _score_of(', HELPER + '\n\ndef _score_of(', 1)
    elif 'def cap_per_file(' in src:
        src = src.replace('\ndef cap_per_file(', HELPER + '\n\ndef cap_per_file(', 1)
    else:
        print('REFUSED: no insertion point for the helper')
        return 3

    if not src.lstrip().startswith('"""') and '\nimport re\n' not in src:
        print('WARN: check that `re` is imported')

    open(path, 'w', encoding='utf-8').write(src)
    print('applied to %s' % path)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
