"""A known alignment on bits: the first ones left out"""
from types import SimpleNamespace

from .. import _strings
from ..base.rpps import BitStage

_s = _strings.of(__name__)

class Skip(BitStage):
    """The first `count` bits of the stream left out: where a code's words start, when that is known (a blind find, a
    capture cut mid-word). `bits + rp.sync.Skip(37)`; to find a start, rpps.sync.Align"""
    FAILED = True

    def __init__(self, count):
        if int(count) < 0:
            raise ValueError(_s.skip_bits_is_not_a_count(count=count))
        self.count = int(count)

    def __str__(self):
        return f"Skip({self.count})"

    def new_state(self, meta):
        return SimpleNamespace(left=self.count)

    def step(self, x, st, meta):
        n = min(st.left, len(x))
        st.left -= n
        if meta.failed is not None:
            meta.failed = meta.failed[n:]
        return x[n:]
