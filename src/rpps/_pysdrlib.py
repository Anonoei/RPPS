"""The pysdrlib RPPS needs, checked when `rpps` is imported: an old or missing one fails here, saying so, not in the
first module that wants something it lacks (`cannot import name 'units'`)"""

NEED = (0, 10, 0) # The oldest pysdrlib RPPS takes (pyproject.toml)

def check():
    """The pysdrlib module; ImportError saying what to install when it is missing or older than NEED"""
    try:
        import pysdrlib as lib
    except ImportError:
        raise ImportError(f"rpps needs pysdrlib >= {'.'.join(map(str, NEED))}, which is not installed: pip install -U pysdrlib") from None
    have = tuple(int(p) for p in str(getattr(lib, "__version__", "0")).split(".")[:3] if p.isdigit())
    if have < NEED:
        raise ImportError(f"rpps needs pysdrlib >= {'.'.join(map(str, NEED))}, this is {getattr(lib, '__version__', 'older')} "
                          f"({lib.__file__}): pip install -U pysdrlib")
    return lib
