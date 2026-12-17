"""A message's position is its place in the input, whatever came before the receiver locked"""
import numpy as np
import pytest

import rpps as rp


def _ccsds():
    bits = np.random.default_rng(0).integers(0, 2, 8*223*2*12).astype(bool)
    p = rp.profile.load("ccsds/tm_rs", depth=2)
    o = p.tx()(rp.Data(bits, Fs=1e6, sps=1, flush=True))
    return p, np.asarray(o.data, np.complex64), o.Fs, o.meta.sps

def _lte():
    from support.gridref import lte
    sib = np.random.default_rng(1).integers(0, 2, 224).astype(np.uint8)
    y = lte.tx.channel(lte.tx.downlink(pci=77, ports=2, n_rb=25, frames=8, sib=sib), fs=7.68e6)
    return rp.profile.load("lte/downlink", n_rb=25), np.asarray(y, np.complex64), 7.68e6, 0

def _nr():
    from support.gridref import nr
    sib = np.random.default_rng(2).integers(0, 2, nr.tx.sib_size(24, 1, 2, 2)).astype(np.uint8)
    y = nr.tx.downlink(pci=17, nfft=512, frames=8, sib=sib, ssb=(0, 1), mcs=2, k_ssb=2)
    return rp.profile.load("nr/downlink"), np.asarray(y, np.complex64), 7.68e6, 0

@pytest.mark.parametrize("make", [_ccsds, _lte, _nr], ids=["ccsds", "lte", "nr"])
def test_noise_before_the_signal_moves_the_positions_by_its_length(make):
    p, x, Fs, sps = make()
    rng = np.random.default_rng(5)
    noise = lambda n: (0.02*np.sqrt(np.mean(np.abs(x)**2)/2)*(rng.standard_normal(n) + 1j*rng.standard_normal(n)))
    x = (x + noise(len(x))).astype(np.complex64)

    def positions(y):
        rx, msgs = p.rx(), []
        for blk in rp.source.Memory(y, Fs=Fs, sps=sps)(65536):
            rx(blk)
            msgs += rx.take_messages()
        return [m.sample for m in msgs if m.crc_ok is not False]

    n = 100001
    alone, late = positions(x), positions(np.concatenate((noise(n).astype(np.complex64), x)))
    assert alone and late and abs(late[-1] - n - alone[-1]) < 50
