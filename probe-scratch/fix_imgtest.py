import io

p = 'test_phase4_images.py'
src = io.open(p, encoding='utf-8').read()

# The corpus must not live inside the jail: the jail is what is ingested, and a
# corpus directory holding .md files is legitimately part of the input folder.
src = src.replace(
    '''    jail = Path(tempfile.mkdtemp(prefix="img1_"))
    corpus = jail / "corpus"
    corpus.mkdir()
    (jail / "02 Roots of Equations.pptx").write_bytes(src.read_bytes())''',
    '''    jail = Path(tempfile.mkdtemp(prefix="img1_")) / "jail"
    jail.mkdir()
    corpus = Path(tempfile.mkdtemp(prefix="img1c_"))
    (jail / "02 Roots of Equations.pptx").write_bytes(src.read_bytes())''')

src = src.replace(
    '''    jail = Path(tempfile.mkdtemp(prefix="img2_"))
    corpus = jail / "corpus"
    corpus.mkdir()
    (jail / "images").mkdir()''',
    '''    jail = Path(tempfile.mkdtemp(prefix="img2_")) / "jail"
    jail.mkdir()
    corpus = Path(tempfile.mkdtemp(prefix="img2c_"))
    (jail / "images").mkdir()''')

src = src.replace(
    '''    jail = Path(tempfile.mkdtemp(prefix="img3_"))
    corpus = jail / "corpus"
    corpus.mkdir()
    (jail / ingest.IMAGE_DIR_MARKER)''',
    '''    jail = Path(tempfile.mkdtemp(prefix="img3_")) / "jail"
    jail.mkdir()
    corpus = Path(tempfile.mkdtemp(prefix="img3c_"))
    (jail / ingest.IMAGE_DIR_MARKER)''')

io.open(p, 'w', encoding='utf-8').write(src)
print('ok')
