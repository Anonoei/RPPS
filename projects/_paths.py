"""Make every program in projects/ importable from any other, whichever folder it runs from

A script in a sub-folder starts with the one line below (the folder holding this file must already be on sys.path to import it); after that
`import radio_io`, `import p25_sync`, `import atsc_probe` ... work wherever the module lives:

    import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import _paths  # noqa: E402,F401

Every project folder is one level down, so the line is the same everywhere. Module names are unique across the folders.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def folders():
    """projects/ and every folder under it that holds Python modules"""
    out = [str(ROOT)]
    for d, subs, files in ROOT.walk():
        subs[:] = sorted(s for s in subs if not s.startswith((".", "__")))
        if d != ROOT and any(f.endswith(".py") for f in files):
            out.append(str(d))
    return out

for _d in folders():
    if _d not in sys.path:
        sys.path.append(_d)
