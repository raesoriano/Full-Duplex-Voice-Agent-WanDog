import io

for p in ('test_phase4_graph.py', 'test_phase123.py'):
    src = io.open(p, encoding='utf-8').read()
    old = '''SAMPLE_DIR = Path(os.environ.get(
    "ME4_SAMPLE_DIR", "/home/raesoriano/sandbox/me4_sample_data/me4_sample_data"))'''
    new = '''# The sample set is not committed (6 MB of pptx), so it is either named by
# ME4_SAMPLE_DIR or found beside the repo. Both layouts occur: the zip unpacks
# to me4_sample_data/me4_sample_data/ when extracted in place, and to
# me4_sample_data/ when extracted one level up.
def _sample_dir() -> Path:
    named = os.environ.get("ME4_SAMPLE_DIR")
    if named:
        return Path(named)
    base = Path("/home/raesoriano/sandbox/me4_sample_data")
    for candidate in (base / "me4_sample_data", base):
        if (candidate / "RF Q1.xlsx").exists():
            return candidate
    return base / "me4_sample_data"


SAMPLE_DIR = _sample_dir()'''
    if old in src:
        src = src.replace(old, new, 1)
        io.open(p, 'w', encoding='utf-8').write(src)
        print('patched', p)
    else:
        print('no match in', p)
