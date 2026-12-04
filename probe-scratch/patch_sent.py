import io

p = 'graphlite.py'
lines = io.open(p, encoding='utf-8').read().split('\n')

start = None
for i, line in enumerate(lines):
    if line.startswith('# A sentence\'s first word is capitalised'):
        start = i
        break
end = None
for i in range(start, len(lines)):
    if lines[i].startswith('SCHEMA = '):
        end = i
        break

block = [
    "# A sentence's first word is capitalised by grammar, not by being a name.",
    '# Measured: without this, the corpus\'s recurring terms included "What", "Some",',
    '# "Apply", "Example", "Find", "Solve" -- every one of them an artefact of',
    '# sentence position.',
    '#',
    '# A NEWLINE IS NOT A SENTENCE BOUNDARY HERE. The corpus is markdown whose',
    '# lines are often table rows: in the workbook "Bisection" opens a line because',
    '# it is the first CELL of a setup region, not because it opens a sentence.',
    '# Counting that as a sentence start made mid_sentence_words() return the empty',
    '# set for the whole workbook, and Bisection\'s document count fell from 2 to 1.',
    '# So only real punctuation ends a sentence.',
    '_SENTENCE_START = re.compile(r"(?:^|[.!?:;]\\s+)([A-Za-z\\-]{2,})")',
    '',
]
lines = lines[:start] + block + lines[end:]
io.open(p, 'w', encoding='utf-8').write('\n'.join(lines))
print('repaired')
