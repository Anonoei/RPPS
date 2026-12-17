"""The pysdrlib RPPS needs, checked when `rpps` is imported: an old or missing one fails here, saying so, not in the
first module that wants something it lacks (`cannot import name 'units'`)"""
from . import _strings

_s = _strings.of(__name__)

NEED, API = "0.11.1", 2 # The oldest pysdrlib RPPS takes (pyproject.toml), and its `pysdrlib.API_LEVEL`

def check():
    """The pysdrlib module; ImportError saying what to install when it is missing or older than NEED. The API level is
    asked, not the version: a checkout between releases has the calls before it has the number"""
    try:
        import pysdrlib as lib
    except ImportError:
        raise ImportError(_s.rpps_needs_pysdrlib_which_is_not(need=NEED)) from None
    if getattr(lib, "API_LEVEL", 0) < API:
        raise ImportError(_s.rpps_needs_pysdrlib_this_is_pip(need=NEED, getattr_lib_version=getattr(lib, '__version__', 'older'), lib_file=lib.__file__))
    return lib
