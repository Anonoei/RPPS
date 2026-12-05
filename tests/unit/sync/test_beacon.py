"""The beacon search by a definition (config/beacon/lte) finds what the old LTE cell search finds, and cuts the same periods"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.control import of
from support.gridref import lte
from support.gridref.lte import phy

FS = {6: 1.92e6, 25: 7.68e6}


def cells(duplex, weak_db, delay):
    parts = [lte.tx.channel(lte.tx.downlink(pci=pci, ports=2, n_rb=25, frames=8, duplex=duplex, first=first),
                            cfo=cfo, fs=FS[25], delay=d, seed=seed)
             for pci, first, cfo, d, seed in ((77, 0, 2e3, 1234, 2), (201, 10, 1.7e3, delay, 3))]
    x = np.zeros(max(map(len, parts)), complex)
    for part, g in zip(parts, (1.0, 10**(weak_db/20))):
        x[:len(part)] += g*part
    rng = np.random.default_rng(0)
    x += 0.03*np.std(parts[0])*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    return x.astype(np.complex64)


@pytest.mark.parametrize("duplex,weak_db,delay", [("fdd", -6, 1234), ("tdd", -6, 3000)])
def test_the_cells_of_a_carrier_are_those_of_the_old_search(duplex, weak_db, delay):
    x = cells(duplex, weak_db, delay)
    old = lte.search(x, FS[25])
    new = rp.sync.beacons(x, FS[25], "lte")
    assert [c["ident"] for c in new] == [c["pci"] for c in old] == [77, 201]
    assert {c["variant"] for c in new} == {duplex}
    for a, b in zip(new, old):
        assert a["offset"] == pytest.approx(b["offset"], abs=1.0) and a["start"] == b["start"]
        assert a["level_db"] == pytest.approx(b["level_db"], abs=0.5)


def test_noise_holds_no_cell(rng):
    x = rng.standard_normal(80000) + 1j*rng.standard_normal(80000)
    assert rp.sync.beacons(x, 1.92e6, "lte") == []


@pytest.mark.parametrize("duplex", ["fdd", "tdd"])
def test_the_stream_is_cut_into_the_old_stages_half_frames(duplex):
    y = lte.tx.downlink(pci=301, ports=1, n_rb=6, frames=4, duplex=duplex)
    x = lte.tx.channel(y, cfo=-11.2e3, fs=FS[6], delay=5000, snr_db=10)
    old = rp.Data(x, Fs=FS[6], flush=True) + lte.LteCell()
    d = rp.Data(x, Fs=FS[6], flush=True)
    out = d + rp.sync.Beacon("lte")
    e = d.stream.est["cell"]
    assert e["ident"] == 301 and e["variant"] == duplex and e["cfo"] == pytest.approx(-11.2e3, abs=30)
    assert len(out) == len(old) == 4*10*phy.subframe_len(128)
    assert np.allclose(np.asarray(out.data), np.asarray(old.data), atol=1e-3)


def test_each_subframe_says_which_it_is():
    y = lte.tx.downlink(pci=77, ports=1, n_rb=6, frames=6)
    x = lte.tx.channel(y, fs=FS[6], delay=900, snr_db=20)
    d = rp.Data(x, Fs=FS[6], flush=True)
    d + rp.sync.Beacon("lte")
    got = [(f["sf"], f["pci"]) for _, f, *_ in of(d.stream).published if "sf" in f]
    assert got == [(i % 10, 77) for i in range(60)]
