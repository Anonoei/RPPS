"""The receivers of the old grid code as profiles (`lte/grid_downlink`, `nr/grid_downlink`): the oracle the generic profiles are
compared with. `load` reads one with their directory on the config path for that call alone (a directory left on it would change
what other tests list)"""
import rpps as rp
from rpps import _config

from support.gridref import steps  # noqa: F401 (registers the reference's steps)
from support.gridref import ROOT


def load(name, **params):
    """`rp.profile.load` of an oracle profile"""
    _config.current._EXTRA.insert(0, ROOT)
    try:
        return rp.profile.load(name, **params)
    finally:
        _config.current._EXTRA.remove(ROOT)
