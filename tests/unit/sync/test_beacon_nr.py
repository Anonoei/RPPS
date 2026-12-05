"""The beacon search by a definition (config/beacon/nr) finds the cell the old NR stage acquires, through a LEO pass or none"""

import json

import numpy as np
import pytest

import rpps as rp
from support.gridref import nr
from support import nr_beacon, oracle

FS, NFFT, FC = 7.68e6, 512, 2.185e9


def signal(frames=6, t0=None, snr_db=15, delay=3000, scs=15e3):
    sib = np.random.default_rng(2).integers(0, 2, nr.tx.sib_size(24, 1, 2, 2)).astype(np.uint8)
    y = nr.tx.downlink(pci=17, nfft=NFFT, frames=frames, sib=sib, ssb=(0,), mcs=2, k_ssb=2)
    if t0 is None:
        return nr.tx.awgn(np.concatenate((np.zeros(delay), y)), snr_db, ref=y)
    return nr.tx.awgn(nr.tx.leo(y, FS, FC, t0=t0, delay=delay), snr_db, ref=y)


def confirm(cells, pci):
    """The block's index and half frame as the old PBCH read gives them (the oracle: a profile builds this by generic steps)"""
    got = nr.phy.read_pbch(cells, pci)
    if got is None:
        return None
    return {"i_ssb": got["i_ssb"], "hrf": got["hrf"], "scs_common": 30e3 if nr.phy.parse_mib(got["mib"])["scs_common"] else 15e3}


@pytest.mark.parametrize("t0", [None, -150.0, -1.0], ids=["terrestrial", "far_46kHz", "closest_approach"])
def test_the_cell_and_its_loops_are_the_old_stages(t0):
    x = signal(frames=16, t0=t0)
    old = rp.Data(x, Fs=FS, flush=True)
    old_out = old + nr.NrCell()
    d = rp.Data(x, Fs=FS, flush=True)
    out = d + rp.sync.Beacon("nr", span=60e3, acquire=0.065, lose=8, gate=0.25, confirm=nr_beacon.confirm, resolution=4e3)
    a, b = old.stream.est["cell"], d.stream.est["cell"]
    assert (b["pci"], b["i_ssb"], b["n_hf"], b["scs_common"]) == (a["pci"], a["i_ssb"], a["n_hf"], a["scs_common"])
    assert b["cfo"] == pytest.approx(a["cfo"], abs=60) and b["ppm"] == pytest.approx(a["ppm"], abs=1.5)
    assert len(out) == len(old_out)


@pytest.mark.parametrize("t0", [None, -150.0, -1.0], ids=["terrestrial", "far_46kHz", "closest_approach"])
def test_the_old_grid_and_channels_read_sib1_behind_it(t0):
    """The old NR profile with the beacon for its cell search: SIB1 through a LEO pass, as with `nr_cell`"""
    obj = json.loads(json.dumps(oracle.load("nr/grid_downlink").obj, default=list))
    obj["steps"][0] = {"sync": "nr_beacon_old_pbch", "id": "cell", "span": 60000.0}
    sib = np.random.default_rng(2).integers(0, 2, nr.tx.sib_size(24, 1, 2, 2)).astype(np.uint8)
    x = signal(frames=16, t0=t0)
    outs = list(rp.source.Memory(x, Fs=FS)(100000) + rp.profile.Profile("test/nr_beacon", obj).rx())
    est = {k: outs[-1][k].stream.est[k] for k in ("pbch", "pdcch", "pdsch")}
    got = np.concatenate([np.asarray(o["pdsch"].data) for o in outs]).astype(np.uint8)
    assert est["pbch"]["failed"] == 0 and est["pdsch"]["failed"] == 0 and est["pdsch"]["decoded"] >= 6
    assert np.array_equal(got, np.tile(sib, est["pdsch"]["decoded"]))


@pytest.mark.parametrize("t0", [None, -150.0, -1.0], ids=["terrestrial", "far_46kHz", "closest_approach"])
def test_the_cell_is_the_old_stages(t0):
    x = signal(t0=t0)
    d = rp.Data(x, Fs=FS, flush=True)
    d + nr.NrCell()
    old = d.stream.est["cell"]
    found = rp.sync.beacons(x, FS, "nr", span=60e3, acquire=0.065)
    assert found and found[0]["ident"] == old["pci"] == 17
    assert found[0]["offset"] == pytest.approx(old["cfo"], abs=3e3) # (the old one's is where its loops ended, at the stream's end)
