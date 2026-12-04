import io

p = 'ingest.py'
src = io.open(p, encoding='utf-8').read()

# The marker must NOT live inside images/, or every tool that globs that
# directory counts it as a picture. It sits beside it, naming the directory.
old_marker_doc = '''# A NAME cannot decide this: a user is entitled to a folder called ``images``
# holding 53 real photographs, and skipping it would silently lose them. So the
# writer marks its own output and the walk skips only a marked directory. The
# marker is dot-prefixed and holds a sentence, because a person who finds it
# deserves to know what wrote it.
IMAGE_DIR_MARKER = ".wandog-extracted-images"'''

new_marker_doc = '''# A NAME cannot decide this: a user is entitled to a folder called ``images``
# holding 53 real photographs, and skipping it would silently lose them. So the
# writer marks its own output and the walk skips only a marked directory.
#
# The marker lives BESIDE ``images/``, not inside it. Inside, every reader that
# globs that directory counts it as a picture -- measured: five caption tests
# failed with "assert 5 == 4", the fifth file being the marker. A directory of
# pictures should contain only pictures.
IMAGE_DIR_MARKER = ".wandog-extracted-images"

# The marker's name inside a jail: "<jail>/.wandog-extracted-images" names the
# directory "<jail>/images" as this module's output.
def _marker_path(jail_dir: str) -> str:
    return os.path.join(jail_dir, IMAGE_DIR_MARKER)'''

assert old_marker_doc in src
src = src.replace(old_marker_doc, new_marker_doc, 1)

# rewrite the two helpers
old_helpers = src[src.index('def _mark_image_dir(img_root: str) -> None:'):
                  src.index('def _safe_stem(text: str) -> str:')]
new_helpers = '''def _mark_image_dir(img_root: str) -> None:
    """Claim ``<jail>/images`` as this module's picture output, once.

    The marker is written beside the directory, and its content is the
    directory's own name, so a jail can be read without guessing which of its
    folders this module wrote. Cheap: after the first ingest this is a
    ``stat``.
    """
    marker = _marker_path(os.path.dirname(os.path.abspath(img_root)))
    if os.path.exists(marker):
        return
    try:
        with open(marker, "w", encoding="utf-8") as fh:
            fh.write(os.path.basename(img_root) + "\\n")
            fh.write(
                "Pictures extracted by WanDog's ingester (ingest.py).\\n"
                "That directory is a derived artifact, not input: it is "
                "skipped when a folder is ingested so the same pictures are "
                "not re-parsed as new documents.\\n")
    except OSError as exc:
        logger.debug("could not mark the image directory: %s", exc)


def _is_extracted_image_dir(path: str) -> bool:
    """Is ``path`` a picture directory this module wrote?

    The marker beside it decides, not the name -- see ``IMAGE_DIR_MARKER``. A
    directory without one is somebody's own folder of pictures and is ingested
    normally.
    """
    marker = _marker_path(os.path.dirname(os.path.abspath(path)))
    if not os.path.exists(marker):
        return False
    try:
        with open(marker, "r", encoding="utf-8", errors="replace") as fh:
            named = fh.readline().strip()
    except OSError:
        return False
    # The marker names one directory. A jail with a marked "images/" must not
    # cause some other folder to be skipped.
    return named == os.path.basename(os.path.abspath(path))


'''
src = src.replace(old_helpers, new_helpers, 1)
io.open(p, 'w', encoding='utf-8').write(src)
print('marker moved beside the directory')
