import io

p = 'graphlite.py'
lines = io.open(p, encoding='utf-8').read().split('\n')
lines[230] = '        out.update(' + chr(123) + 'word: max(0, total - inside)' + chr(125) + ')'
io.open(p, 'w', encoding='utf-8').write('\n'.join(lines))
print(repr(lines[230]))
