import io

p = 'graphlite.py'
src = io.open(p, encoding='utf-8').read()

old_start = src.index('    # 2. locator names, and 3. the body\'s own phrases.')
old_end = src.index('    return out\n\n\n# ---')

new = '''    # 2. locator names, and 3. the body's own phrases.
    #
    # The whole document's text decides which words it capitalises
    # mid-sentence; each block then reuses that decision. This is what keeps
    # "Bisection" when the workbook opens a sentence with it in one sheet and
    # uses it mid-sentence in another.
    whole = chr(10).join((text or "") for _loc, text in (doc.blocks or []))
    allowed = mid_sentence_words(whole)
    for locator, text in (doc.blocks or []):
        loc = " ".join((locator or "").split())
        entity = locator_entity(loc)
        if entity:
            bump(entity["name"], entity["kind"], loc)
        for key, count in terms_in(text or "", allow=allowed).items():
            entry = out.setdefault(key, {"name": key, "kind": "term",
                                         "mentions": {}})
            if entry["kind"] == "term":
                entry["mentions"].update(
                    {loc: entry["mentions"].get(loc, 0) + count})
'''

src = src[:old_start] + new + src[old_end:]
io.open(p, 'w', encoding='utf-8').write(src)
print('ok')
