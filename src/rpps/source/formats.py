"""Sample file formats, as pysdrlib names them: a complex format is named by the bits of its I (or Q) alone, as in SigMF

    ci8t ci16t ci32t   complex two's complement integers (8, 16 and 32 bit I and Q)
    cui8 cui16 cui32   complex unsigned integers
    cf16 cf32 cf64     complex floats (cf32 is two float32: numpy's complex64; cf64 is complex128)
    i8t.. ui8.. f32..  real samples
`rp.source.formats.ls()` lists them.
"""
# pysdrlib is imported when a format is first asked for: `import rpps` works without it (codes, profiles, analysis)

NEED = (0, 7, 2) # The oldest pysdrlib sources and sinks take (pyproject.toml)

def pysdrlib():
    """The pysdrlib module, refused (ImportError) when it is older than NEED"""
    import pysdrlib as lib
    have = tuple(int(p) for p in lib.__version__.split(".")[:3] if p.isdigit())
    if have < NEED:
        raise ImportError(f"rpps needs pysdrlib >= {'.'.join(map(str, NEED))}, this is {lib.__version__} ({lib.__file__}): "
                          f"pip install -U pysdrlib")
    return lib

def ls():
    """The format names pysdrlib knows"""
    return pysdrlib().Formats.ls()

def of(path, fmt=None):
    """The format of a raw file: `fmt` when given, else what its extension names (".cs16", ".cu8"...), else cf32"""
    return get(fmt or pysdrlib().Formats.from_extension(path) or "cf32")

def get(fmt):
    """A pysdrlib Formats member from its name, its SigMF datatype ("ci16_le"), or a member"""
    Formats = pysdrlib().Formats
    try:
        return Formats.get(fmt)
    except KeyError:
        raise ValueError(f"Unknown format {fmt!r}, have {ls()}") from None
