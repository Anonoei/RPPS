"""The NR downlink profile (generic operators: a beacon with a PBCH read, maps, a channel estimate from the DM-RS, polar and
LDPC codes, headers) against the old receiver (profile nr/grid_downlink, support.gridref.nr), on the same synthetic signals"""
import numpy as np
import pytest

import rpps as rp
from support.gridref import nr
from support import oracle # (the old receivers, as profiles)

FS, NFFT = 7.68e6, 512


def signal(frames=10, snr=15.0, cfo=3.3e3, **kw):
    mcs = kw.pop("mcs", 2)
    size = nr.tx.sib_size(kw.get("count") or 24, kw.get("tdra", 0) + 1, kw.get("dmrs_pos", 2), mcs)
    sib = np.random.default_rng(2).integers(0, 2, size).astype(np.uint8)
    y = nr.tx.downlink(nfft=NFFT, frames=frames, sib=sib, mcs=mcs, **kw)
    return nr.tx.awgn(np.concatenate((np.zeros(3000), y))*np.exp(2j*np.pi*cfo*np.arange(len(y) + 3000)/FS), snr, ref=y)


def receive(rx, x, block=100000):
    list(rp.source.Memory(x, Fs=FS)(block) + rx)
    return rx.take_messages()


def old_mibs(x, pci):
    """[(SFN, k_SSB, CORESET 0, search space 0, DM-RS position, barred, block index)] of the old PBCH's good reads"""
    msgs = receive(oracle.load("nr/grid_downlink").rx(), x)
    return [(m.fields["sfn"], m.fields["k_ssb"], m.fields["coreset0"], m.fields["ss0"], m.fields["dmrs_pos"], m.fields["barred"],
             m.fields["i_ssb"]) for m in msgs if m.kind == "pbch" and m.crc_ok]


def new_mibs(x, pci, block=100000):
    msgs = receive(rp.profile.load("nr/downlink").rx(), x, block)
    return [(f["sfn_hi"]*16 + f["sfn_lo"], f["k_ssb_lsb"] + 16*f["k_ssb_msb"], f["coreset0"], f["ss0"], f["dmrs_pos"] + 2, f["barred"],
             f["v"]) for f in (m.fields for m in msgs if m.kind == "pbch" and m.crc_ok)]


@pytest.mark.parametrize("pci, kw", [(17, dict(k_ssb=2)), (101, dict(k_ssb=5, ss0=3, coreset0=4)), (1000, dict(k_ssb=0, dmrs_pos=3)),
                                     (17, dict(k_ssb=2, ssb=(1,))), (230, dict(k_ssb=2, ssb=(3,)))])
def test_pbch_by_generic_steps_gives_the_old_mib_sfn_and_block_index(pci, kw):
    x = signal(pci=pci, **kw)
    want = old_mibs(x, pci)
    assert len(want) >= 4
    assert new_mibs(x, pci) == want


@pytest.mark.parametrize("block", [30000, 77777])
def test_a_block_cut_gives_the_same_mibs(block):
    x = signal(pci=17, k_ssb=2)
    whole = new_mibs(x, 17)
    assert len(whole) >= 4 and new_mibs(x, 17, block) == whole


def old_dcis(x):
    """[(slot, SFN, aggregation, CCE, RNTI)] and the first DCI's fields of each slot, of the old PDCCH's reads"""
    msgs = receive(oracle.load("nr/grid_downlink").rx(), x)
    out = [m.fields for m in msgs if m.kind == "pdcch" and m.crc_ok]
    return [(f["slot"], f["sfn"], f["aggregation"], f["cce"], f["rnti"]) for f in out], \
        [tuple(f[k] for k in ("fdra", "tdra", "vrb", "mcs", "rv", "sii")) for f in out if "fdra" in f]


def new_dcis(x, pci=17, block=100000):
    msgs = receive(rp.profile.load("nr/downlink").rx(), x, block)
    got = [m.fields for m in msgs if m.kind == "pdcch" and m.crc_ok]
    return [(f["slot"], (f["sfn0"] + f["f"] - f["f0"]) % 1024, f["L"], f["cce"], f["rnti"]) for f in got], \
        [tuple(f[k] for k in ("fdra", "tdra", "vrb", "mcs", "rv", "sii")) for f in got]


@pytest.mark.parametrize("pci, kw", [(17, dict(k_ssb=2)), (101, dict(k_ssb=5, ss0=3, coreset0=4))])
def test_pdcch_by_generic_steps_gives_the_old_dcis(pci, kw):
    x = signal(pci=pci, **kw)
    want, fields = old_dcis(x)
    assert len(want) >= 3
    got, gfields = new_dcis(x, pci)
    assert got == want
    assert gfields[:len(fields)] == fields


def old_sibs(x):
    msgs = receive(oracle.load("nr/grid_downlink").rx(), x)
    return [(m.fields["slot"], m.fields["tbs"], m.fields["first"], m.fields["count"], m.fields["vrb"], m.fields["mcs"], m.fields["qm"],
             m.fields["rv"], m.payload, m.bits) for m in msgs if m.kind == "pdsch" and m.crc_ok]


def new_sibs(x, pci=17, block=100000):
    msgs = receive(rp.profile.load("nr/downlink").rx(), x, block)
    return [(m.fields["slot"], m.fields["tbs"], m.fields["vfirst"], m.fields["n_prb"], m.fields["vrb"], m.fields["mcs"], m.fields["qm"],
             m.fields["rv"], m.payload, m.bits) for m in msgs if m.kind == "pdsch" and m.crc_ok]


@pytest.mark.parametrize("pci, kw", [(17, dict(k_ssb=2)), (101, dict(k_ssb=5, ss0=3, coreset0=4)), (17, dict(k_ssb=2, ssb=(1,))),
                                     (17, dict(k_ssb=2, vrb=1, first=2, count=12)), (230, dict(k_ssb=2, ssb=(3,), mcs=12))])
def test_pdsch_by_generic_steps_gives_the_old_transport_blocks(pci, kw):
    x = signal(pci=pci, **kw)
    want = old_sibs(x)
    assert len(want) >= 3
    assert new_sibs(x, pci) == want


def test_pdsch_is_read_only_in_the_slots_a_dci_allocated():
    x = signal(pci=17, k_ssb=2)
    msgs = receive(rp.profile.load("nr/downlink").rx(), x)
    tried = [m for m in msgs if m.kind == "pdsch"]
    assert len(tried) == len([m for m in msgs if m.kind == "pdcch" and m.crc_ok]) and all(m.crc_ok for m in tried)
