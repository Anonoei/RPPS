"""The pysdrlib RPPS needs, checked when `rpps` is imported: an old or missing one fails here, saying so, not in the
first module that wants something it lacks (`cannot import name 'units'`)"""

NEED, API = "0.11", 2 # The oldest pysdrlib RPPS takes (pyproject.toml), and its `pysdrlib.API_LEVEL`

def check():
    """The pysdrlib module; ImportError saying what to install when it is missing or older than NEED. The API level is
    asked, not the version: a checkout between releases has the calls before it has the number"""
    try:
        import pysdrlib as lib
    except ImportError:
        raise ImportError(f"rpps needs pysdrlib >= {NEED}, which is not installed: pip install -U pysdrlib") from None
    if getattr(lib, "API_LEVEL", 0) < API:
        raise ImportError(f"rpps needs pysdrlib >= {NEED}, this is {getattr(lib, '__version__', 'older')} "
                          f"({lib.__file__}): pip install -U pysdrlib")
    return lib
