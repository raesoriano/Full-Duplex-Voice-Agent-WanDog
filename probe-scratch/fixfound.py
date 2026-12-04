import io

p = 'graphlite.py'
lines = io.open(p, encoding='utf-8').read().split('\n')
for i, line in enumerate(lines):
    if 'found = found.get' in line:
        print(i + 1, repr(line))
        indent = line[:len(line) - len(line.lstrip())]
        lines[i] = indent + 'found' + chr(91) + 'key' + chr(93) + ' = found.get(key, 0) + 1'
        print('   ->', repr(lines[i]))
io.open(p, 'w', encoding='utf-8').write('\n'.join(lines))
