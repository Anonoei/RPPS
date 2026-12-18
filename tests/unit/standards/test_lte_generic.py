"""The LTE downlink profile (generic operators: a beacon, resource maps, a port estimator, space-time combining, scramblers,
codes, headers) against the old receiver (profile lte/grid_downlink, support.gridref.lte), on the same synthetic signals"""
import numpy as np
import pytest

import rpps as rp
from support import oracle  # (the old receivers, as profiles)
from support.gridref import lte

FS = {6: 1.92e6, 15: 3.84e6, 25: 7.68e6, 50: 15.36e6}
NFFT = {6: 128, 15: 256, 25: 512, 50: 1024}
SUBFRAME = {6: 1920, 15: 3840, 25: 7680, 50: 15360}


def signal(n_rb, ports, frames=8, pci=77, snr=15.0, **more):
    sib = np.random.default_rng(1).integers(0, 2, 224).astype(np.uint8)
    return lte.tx.channel(lte.tx.downlink(pci=pci, ports=ports, n_rb=n_rb, frames=frames, sib=sib, **more), cfo=3.1e3, fs=FS[n_rb],
                          delay=1234, snr_db=snr, seed=1)


def receive(rx, x, n_rb, block=65536):
    list(rp.source.Memory(x, Fs=FS[n_rb])(block) + rx)
    return rx.take_messages()


def old_cfi(x, n_rb):
    """The CFI of each subframe, by subframe number, the old PCFICH read"""
    msgs = receive(oracle.load("lte/grid_downlink", n_rb=n_rb).rx(), x, n_rb)
    return {m.fields["subframe"]: m.fields["cfi"] for m in msgs if m.kind == "pcfich"}


@pytest.mark.parametrize("n_rb, ports", [(6, 1), (6, 2), (6, 4), (50, 2)])
def test_pcfich_by_generic_steps_gives_the_old_cfi_of_every_subframe(n_rb, ports):
    x = signal(n_rb, ports)
    want = old_cfi(x, n_rb)
    assert len(want) >= 60
    got = receive(rp.profile.load("lte/downlink", n_rb=n_rb).rx(), x, n_rb)
    cfi = {m.sample//SUBFRAME[n_rb]: m.fields["cfi"] for m in got if m.kind == "cfi"}
    assert {k: cfi.get(k) for k in want} == want


@pytest.mark.parametrize("n_rb, ports", [(6, 1), (6, 2), (6, 4), (50, 2)])
def test_pbch_by_generic_steps_gives_the_old_mib_ports_and_quarter(n_rb, ports):
    """Every radio frame's MIB, the cell's port count and the quarter of the code word the frame held, as the old PBCH read them"""
    x = signal(n_rb, ports, frames=24)
    old = [m for m in receive(oracle.load("lte/grid_downlink", n_rb=n_rb).rx(), x, n_rb) if m.kind == "pbch" and m.crc_ok]
    assert len(old) >= 12
    new = [m for m in receive(rp.profile.load("lte/downlink", n_rb=n_rb).rx(), x, n_rb) if m.kind == "pbch" and m.crc_ok]
    want = [(m.payload, m.fields["ports"], m.fields["sfn"]) for m in old]
    got = [(m.payload, m.fields["ports"], 4*m.fields["payload"]["sfn_msb"] + m.fields["quarter"]) for m in new]
    assert got[:len(want)] == want
    # (the old cell search leaves the samples' own places behind; the beacon's are where they were received: a constant ahead)
    assert len({n.sample - o.sample for o, n in zip(old, new)}) == 1


DCI_FIELDS = {"1A": ("flag", "distributed", "riv", "mcs", "harq", "ndi", "rv", "tpc"), "1C": ("gap", "riv", "mcs")}


def dcis(msgs, n_rb, new):
    """{subframe: [(format, RNTI, the fields of the format)]} of the PDCCH's DCIs"""
    S = FS[n_rb]/1000
    out = {}
    for m in msgs:
        if not m.kind.startswith("pdcch") or (new and not m.crc_ok):
            continue
        sub, fmt = (int(m.sample//S), m.fields["dci"]) if new else (m.fields["subframe"], m.fields["format"])
        out.setdefault(sub, []).append((fmt, m.fields["rnti"], {k: m.fields[k] for k in DCI_FIELDS[fmt]}))
    return out


@pytest.mark.parametrize("n_rb, ports, fmt", [(6, 1, "1A"), (6, 2, "1A"), (6, 4, "1A"), (6, 2, "1C"), (50, 2, "1A"), (50, 2, "1C")])
def test_pdcch_by_generic_steps_gives_the_old_dcis(n_rb, ports, fmt):
    """Every DCI of the common search space, its format, RNTI and fields, in the subframe the old PDCCH found it in"""
    x = signal(n_rb, ports, frames=12, fmt=fmt)
    want = dcis(receive(oracle.load("lte/grid_downlink", n_rb=n_rb).rx(), x, n_rb), n_rb, False)
    assert len(want) >= 2
    got = dcis(receive(rp.profile.load("lte/downlink", n_rb=n_rb).rx(), x, n_rb), n_rb, True)
    assert {k: got.get(k) for k in want} == want


@pytest.mark.parametrize("n_rb, uldl, block", [(6, 1, 65536), (6, 3, 65536), (50, 1, 65536), (50, 1, 262144), (50, 1, 30000)])
def test_tdd_pdcch_by_generic_steps_gives_the_old_dcis(n_rb, uldl, block):
    """TDD: the PHICH's size follows the uplink-downlink configuration, which the receiver tries; the DCI is format 1A's TDD size"""
    x = signal(n_rb, 2, frames=12, duplex="tdd", uldl=uldl)
    want = dcis(receive(oracle.load("lte/grid_downlink", n_rb=n_rb).rx(), x, n_rb), n_rb, False)
    assert len(want) >= 2
    got = dcis(receive(rp.profile.load("lte/downlink", n_rb=n_rb).rx(), x, n_rb, block), n_rb, True)
    assert {k: got.get(k) for k in want} == want


def transport_blocks(msgs, n_rb, new):
    """{subframe: transport block bits} of the PDSCH's good ones"""
    S = FS[n_rb]/1000
    return {(int(m.sample//S) if new else m.fields["subframe"]): bytes(m.payload) for m in msgs if m.kind == "pdsch" and m.crc_ok}


@pytest.mark.parametrize("n_rb, ports, fmt, more", [(6, 2, "1A", {}), (6, 1, "1A", {}), (6, 4, "1A", {}), (6, 2, "1C", {}),
                                                    (50, 2, "1A", {}), (50, 2, "1C", {}), (25, 2, "1A", {"distributed": True}),
                                                    (50, 2, "1A", {"distributed": True, "gap": 1})])
def test_pdsch_by_generic_steps_gives_the_old_transport_blocks(n_rb, ports, fmt, more):
    """SIB1: the allocation a DCI gives (a control), the cells, the descrambling, the rate matching and turbo decode, the CRC"""
    x = signal(n_rb, ports, frames=12, fmt=fmt, **more)
    want = transport_blocks(receive(oracle.load("lte/grid_downlink", n_rb=n_rb).rx(), x, n_rb), n_rb, False)
    assert len(want) >= 3
    got = transport_blocks(receive(rp.profile.load("lte/downlink", n_rb=n_rb).rx(), x, n_rb), n_rb,
                           True)
    assert got == want


@pytest.mark.parametrize("n_rb", [6, 50])
def test_tdd_pdsch_by_generic_steps_gives_the_old_transport_blocks(n_rb):
    x = signal(n_rb, 2, frames=12, duplex="tdd", uldl=1)
    want = transport_blocks(receive(oracle.load("lte/grid_downlink", n_rb=n_rb).rx(), x, n_rb), n_rb, False)
    assert len(want) >= 3
    p = rp.profile.load("lte/downlink", n_rb=n_rb)
    assert transport_blocks(receive(p.rx(), x, n_rb), n_rb, True) == want


@pytest.mark.parametrize("block", [4999, 30000])
def test_a_block_cut_inside_a_subframe_gives_the_same_transport_blocks(block):
    x = signal(6, 2, frames=12)
    p = rp.profile.load("lte/downlink", n_rb=6)
    whole = transport_blocks(receive(p.rx(), x, 6), 6, True)
    assert len(whole) >= 3 and transport_blocks(receive(p.rx(), x, 6, block), 6, True) == whole


@pytest.mark.parametrize("block", [4999, 30000])
def test_a_block_cut_inside_a_subframe_gives_the_same_dcis(block):
    x = signal(6, 2, frames=8)
    p = rp.profile.load("lte/downlink", n_rb=6)
    whole = dcis(receive(p.rx(), x, 6), 6, True)
    assert len(whole) >= 2 and dcis(receive(p.rx(), x, 6, block), 6, True) == whole


@pytest.mark.parametrize("block", [4999, 30000])
def test_a_block_cut_inside_a_subframe_gives_the_same_messages(block):
    x = signal(6, 2)
    p = rp.profile.load("lte/downlink", n_rb=6)
    whole = [(m.sample, m.fields["cfi"]) for m in receive(p.rx(), x, 6) if m.kind == "cfi"]
    cut = [(m.sample, m.fields["cfi"]) for m in receive(p.rx(), x, 6, block) if m.kind == "cfi"]
    assert len(whole) >= 60 and cut == whole


# ---- A UE's data: a DCI 1A to a C-RNTI, its PDSCH in QPSK, 16QAM or 64QAM over one or several code blocks (36.213 7.1.7)

C_RNTI = 0x1234

def itbs(mcs):
    """Table 7.1.7.1-1: the TBS index of an MCS (QPSK to 9, 16QAM from 10 sharing 9, 64QAM from 17 sharing 15)"""
    return mcs - (0 if mcs < 10 else 1 if mcs < 17 else 2)

def user_signal(n_rb, mcs, count, snr=25.0, **more):
    """(samples, the transport block): the table's TBS of the MCS over `count` RBs, sent to C_RNTI"""
    tbs = lte.phy.tbs_table()[itbs(mcs)][count - 1] # (36.213's table, not the profile's row())
    tb = np.random.default_rng(3).integers(0, 2, tbs).astype(np.uint8)
    x = lte.tx.downlink(pci=77, ports=2, n_rb=n_rb, frames=6, sib=tb, mcs=mcs, first=1, count=count, rnti=C_RNTI, **more)
    return lte.tx.channel(x, cfo=3.1e3, fs=FS[n_rb], delay=1234, snr_db=snr, seed=1), tb


@pytest.mark.parametrize("n_rb, mcs, count", [(6, 0, 2), (6, 9, 4), (6, 12, 3), (6, 20, 4), (25, 16, 20), (50, 22, 40)])
def test_a_c_rnti_gets_its_transport_block_in_any_modulation_and_in_several_code_blocks(n_rb, mcs, count):
    """The MCS says the modulation (QPSK, 16QAM, 64QAM) and, with the allocation, the block's size; over 6144 bits it is
    segmented (25 RB and MCS 16: 2 blocks, 50 RB and MCS 22: 3)"""
    x, tb = user_signal(n_rb, mcs, count)
    msgs = receive(rp.profile.load("lte/downlink", n_rb=n_rb, rnti=C_RNTI).rx(), x, n_rb)
    assert {d.fields["rnti"] for d in msgs if d.kind == "pdcch" and d.crc_ok} == {C_RNTI}
    got = [np.asarray(m.payload) for m in msgs if m.kind == "pdsch" and m.crc_ok]
    assert len(got) >= 3 and all(np.array_equal(g, tb) or bytes(g) == np.packbits(tb).tobytes() for g in got)


def test_a_c_rnti_is_not_followed_unless_it_is_given():
    x, _ = user_signal(6, 12, 3)
    msgs = receive(rp.profile.load("lte/downlink", n_rb=6).rx(), x, 6)
    assert not [m for m in msgs if m.kind == "pdsch" and m.crc_ok]
    other = receive(rp.profile.load("lte/downlink", n_rb=6, rnti=C_RNTI + 1).rx(), x, 6)
    assert not [m for m in other if m.kind == "pdsch" and m.crc_ok]


@pytest.mark.parametrize("n_rb, mcs, count", [(6, 12, 3), pytest.param(25, 16, 20, marks=pytest.mark.kernels)])
def test_blind_finds_a_c_rnti_nobody_gave_by_what_its_pdsch_says(n_rb, mcs, count):
    """The DCI's CRC mask is read as the RNTI; false DCIs fail their PDSCH's CRC, so the good ones are the UE's"""
    x, tb = user_signal(n_rb, mcs, count)
    msgs = receive(rp.profile.load("lte/downlink", n_rb=n_rb, blind=True).rx(), x, n_rb)
    assert C_RNTI in {d.fields["rnti"] for d in msgs if d.kind == "pdcch" and d.crc_ok}
    good = [m for m in msgs if m.kind == "pdsch" and m.crc_ok]
    assert len(good) >= 3 and all(np.array_equal(np.asarray(g.payload), tb) or bytes(g.payload) == np.packbits(tb).tobytes() for g in good)
    assert {g.fields.get("rnti", C_RNTI) for g in good} == {C_RNTI}
