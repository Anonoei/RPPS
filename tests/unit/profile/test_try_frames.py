"""`try` reading many frames at once (`read_frames`) says what it says frame by frame"""
import numpy as np

import rpps as rp
from rpps.base import control
from rpps.profile import search
from rpps.profile.batch import alone
from support.gridref import lte


def _messages(d):
    return [(m[2], m[4], m[5], None if m[3] is None else np.asarray(m[3]).tobytes()) for m in control.of(d.meta.stream).messages]

def test_lte_control_channel(monkeypatch):
    sib = np.random.default_rng(1).integers(0, 2, 224).astype(np.uint8)
    y = np.asarray(lte.tx.channel(lte.tx.downlink(pci=77, ports=2, n_rb=25, frames=8, sib=sib), fs=7.68e6), np.complex64)
    seen, run = [], search.Try._frame
    def keep(self, data, frame, *a, **k):
        if self.name == "pdcch":
            seen.append((self, data, np.array(frame[0]), dict(self.live), self.frame))
        return run(self, data, frame, *a, **k)
    monkeypatch.setattr(search.Try, "_frame", keep)
    rx = rp.profile.load("lte/downlink", n_rb=25).rx()
    for blk in rp.source.Memory(y, Fs=7.68e6)(65536):
        rx(blk)
    monkeypatch.undo()
    tr, like = seen[-1][0], seen[-1][1]
    words = [s[2] for s in seen]
    controls = [{"frame": s[4], **s[3]} for s in seen]
    at = np.concatenate(([0], np.cumsum([len(w) for w in words])))

    one, outs = [], []
    for w, c, pos in zip(words, controls, at):
        tr.control(**c)
        d = alone(like, w)
        got = tr._frame(d, [d.data, None, None], int(pos), d.meta, 0)
        one += _messages(d)
        outs.append(got)
    d = alone(like, np.concatenate(words))
    many = tr.read_frames(d, [len(w) for w in words], controls, [int(p) for p in at[:-1]])

    assert _messages(d) == one
    assert any(ok for _, ok, _, _ in one) and any(not ok for _, ok, _, _ in one)
    for a, b in zip(outs, many):
        assert (a is None) == (b is None) and (a is None or np.array_equal(a, b))
