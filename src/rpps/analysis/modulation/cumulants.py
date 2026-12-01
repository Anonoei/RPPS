"""Moved to rpps.sync.cumulants (a warning for one release)"""

def classify(*args, **kwargs):
    """The old name of rpps.sync.cumulants.classify"""
    import warnings
    from ...sync.cumulants import classify as _classify
    warnings.warn("rpps.analysis.modulation.cumulants.classify moved to rpps.sync.cumulants.classify; the old name goes "
                  "in the next release", DeprecationWarning, stacklevel=2)
    return _classify(*args, **kwargs)
