"""LTE downlink to SIB1 (profile lte/downlink, generic steps): a synthetic downlink from the reference transmitter
(support.gridref.lte.tx), received; and the reference's own numbers"""
import numpy as np
import pytest

import rpps as rp
from support.gridref import lte
from support.gridref.lte import phy

FS = {6: 1.92e6, 15: 3.84e6, 25: 7.68e6, 50: 15.36e6}

def downlink(n_rb, ports, frames=6, pci=77, cfo=3.1e3, delay=1234, snr_db=15.0, seed=1, sib_len=224, **more):
    sib = np.random.default_rng(seed).integers(0, 2, sib_len).astype(np.uint8)
    y = lte.tx.downlink(pci=pci, ports=ports, n_rb=n_rb, frames=frames, sib=sib, **more)
    return lte.tx.channel(y, cfo=cfo, fs=FS[n_rb], delay=delay, snr_db=snr_db, seed=seed), sib

def messages(x, n_rb, block=20000, **params):
    """({channel: its messages}, the transport blocks' bits) of the profile over x"""
    rx, msgs, bits = rp.profile.load("lte/downlink", n_rb=n_rb, **params).rx(), [], []
    for d in rp.source.Memory(x, Fs=FS[n_rb])(block):
        bits.append(np.asarray(rx(d)["pdsch"].data).astype(np.uint8))
        msgs += rx.take_messages()
    return {k: [m for m in msgs if m.kind.split("_")[0] == k] for k in ("pbch", "cfi", "pdcch", "pdsch")}, np.concatenate(bits)

def good(msgs):
    return [m for m in msgs if m.crc_ok]

def sfn_msb(m):
    return m.fields["payload"]["sfn_msb"]

# ---- the resource-element maps

def test_maps_have_the_standard_sizes():
    for pci in (0, 1, 77, 503):
        k, l = phy.pbch_res(pci, 50)
        assert len(k) == 240 and set(l) == {7, 8, 9, 10} # 72 subcarriers x 4 symbols, 48 reference REs left out
        assert len(phy.pcfich_res(pci, 50, 4)[0]) == 16
    # 50 RB, CFI 1, Ng 1 (7 PHICH groups): 100 REGs in symbol 0, 4 PCFICH, 21 PHICH: 75 REGs, 8 CCEs
    assert len(phy.control_regs(25, 50, 1, phy.phich_groups(1.0, 50), 4)) == 75
    assert phy.dci_1a_size(50) == 27 and phy.dci_1a_size(6) == 21 # (26 and 20 are ambiguous sizes: one more)

@pytest.mark.parametrize("n_rb", [6, 15, 50])
def test_riv_round_trip(n_rb):
    for first in range(n_rb):
        for count in range(1, n_rb - first + 1):
            assert phy.riv_decode(lte.tx.riv(first, count, n_rb), n_rb) == (first, count)

def test_pdsch_avoids_reference_and_sync_signals():
    blocks = (np.arange(20, 30),)*2
    k, l = phy.pdsch_res(blocks, 1, 25, 0, 50, 4)
    crs = phy.crs_mask(25, 50, 4)
    assert not crs[l, k].any() and l.min() == 1
    centre = (k >= 264) & (k < 336)
    assert not (centre & np.isin(l, (5, 6, 7, 8, 9, 10))).any() # Subframe 0: PSS, SSS and PBCH
    k5, l5 = phy.pdsch_res(blocks, 1, 25, 5, 50, 4)
    assert len(k5) > len(k) # Subframe 5: no PBCH

def test_diversity_undone(rng):
    """Each port through a gain of its own: undo_diversity gives the symbols back, scaled by the channel's power"""
    for ports in (1, 2, 4):
        x = (rng.choice([-1, 1], 64) + 1j*rng.choice([-1, 1], 64))/np.sqrt(2)
        y = lte.tx.diversity(x, ports)
        h = np.exp(2j*np.pi*rng.random(4))*(0.5 + rng.random(4))
        G = np.zeros((14, 64), complex)
        G[3] = np.sum(h[:ports, None]*y, axis=0)
        H = np.broadcast_to(h[:, None, None], (4, 14, 64))
        z = phy.undo_diversity(G, H, np.arange(64), np.full(64, 3), ports)
        assert np.allclose(z/np.abs(z), x/np.abs(x))


# ---- the profile

@pytest.mark.parametrize("n_rb,ports", [(6, 1), (15, 2), (25, 4)])
def test_profile_receives_mib_cfi_dci_and_sib1(n_rb, ports):
    x, sib = downlink(n_rb, ports)
    m, got = messages(x, n_rb)
    mib = good(m["pbch"])
    assert len(mib) == 6 and all(b.fields["ports"] == ports for b in mib)
    assert [sfn_msb(b) for b in mib] == [0, 0, 0, 0, 1, 1] # The SFN's 8 MSBs: frames 0-5
    assert mib[0].fields["payload"]["dl_bandwidth"] == {6: 0, 15: 1, 25: 2}[n_rb]
    assert {d.fields["rnti"] for d in good(m["pdcch"])} == {phy.SI_RNTI}
    assert len(good(m["pdsch"])) == 3 and not [d for d in m["pdsch"] if not d.crc_ok] # Frames 0, 2, 4: the subframes a DCI allocated
    assert np.array_equal(got, np.tile(sib, 3))
    assert len([c for c in m["cfi"]]) >= 50 # a CFI for each subframe after the first MIB

def test_the_block_cut_does_not_matter():
    x, _ = downlink(15, 2)
    a, bits_a = messages(x, 15, block=20000)
    b, bits_b = messages(x, 15, block=7777)
    assert np.array_equal(bits_a, bits_b)
    for name in a:
        assert [(m.sample, m.crc_ok) for m in a[name]] == [(m.sample, m.crc_ok) for m in b[name]]

def test_reacquired_after_a_fade():
    """The signal gone for 150 ms (30 half-frames: lost after 20): acquired again, the subframes still in their places"""
    rng = np.random.default_rng(4)
    sib = rng.integers(0, 2, 224).astype(np.uint8)
    y = lte.tx.downlink(pci=77, ports=2, n_rb=6, frames=30, sib=sib)
    x = lte.tx.channel(y, fs=FS[6], delay=300, snr_db=20, seed=4)
    n = phy.subframe_len(128)
    a, b = 300 + 70*n, 300 + 220*n
    s = np.std(x[:300])/np.sqrt(2) # (the delay's samples: the noise alone)
    x[a:b] = s*(rng.standard_normal(b - a) + 1j*rng.standard_normal(b - a))
    m, _ = messages(x, 6, block=50000)
    mib = good(m["pbch"])
    assert sfn_msb(mib[-1]) == 29 >> 2
    assert len(mib) >= 30 - 16 - 2 # All but the frames faded (and the two after, while it reacquires)

@pytest.mark.parametrize("gone", [0.0612, 0.1234])
def test_reacquired_after_a_gap(gone):
    """Samples a radio dropped: what follows is out of step, and the tracker's search of noise there still passes its
    gate. It must be taken as lost and acquired again"""
    x, _ = downlink(6, 2, frames=80)
    a, cut = int(0.2*FS[6]), int(gone*FS[6])
    x = np.concatenate((x[:a], x[a + cut:]))
    m, _ = messages(x, 6)
    after = a + int(0.2*FS[6]) # (lost for 100 ms, then acquired)
    assert [d for d in good(m["pdsch"]) if d.sample > after]
    assert not [b for b in m["pbch"] if not b.crc_ok and b.sample > after]

def after_a_gap(name, x, fs, gone, block=20000, **params):
    """The messages of the profile over x with `gone` s of it lost after 0.2 s, the positions moved on past what was lost
    as a radio's source moves them"""
    a, cut = int(0.2*fs)//block*block, int(gone*fs)
    rest = np.concatenate((x[:a], x[a + cut:]))
    rx, msgs, stream = rp.profile.load(name, **params).rx(), [], rp.Data(rest[:0], Fs=fs).stream
    for i in range(0, len(rest), block):
        stream.pos = i + (cut if i >= a else 0)
        rx(rp.Data(rest[i:i + block], Fs=fs, stream=stream))
        msgs += rx.take_messages()
    return msgs, a + cut

@pytest.mark.parametrize("gone", [0.0037, 0.1234])
def test_goes_on_after_samples_a_radio_dropped(gone):
    x, _ = downlink(6, 2, frames=80)
    msgs, resumed = after_a_gap("lte/downlink", x, FS[6], gone, n_rb=6)
    for kind in ("pbch", "cfi", "pdsch"):
        got = [m for m in msgs if m.kind == kind and m.crc_ok is not False]
        assert [m for m in got if m.sample < resumed - gone*FS[6]], kind
        assert len([m for m in got if m.sample >= resumed]) >= 10, kind

@pytest.mark.parametrize("cut", [0, 17, 829, 832, 9590])
def test_a_capture_starting_anywhere(cut):
    """Cut into the first subframe 0 (or its PSS): the reception starts at the next whole one"""
    x = lte.tx.channel(lte.tx.downlink(pci=77, ports=2, n_rb=6, frames=8), fs=FS[6], snr_db=20)[cut:]
    m, _ = messages(x, 6, block=30000)
    mib = good(m["pbch"])
    assert len(mib) == (8 if cut == 0 else 7) and not [b for b in m["pbch"] if not b.crc_ok]
    assert sfn_msb(mib[-1]) == 7 >> 2

# ---- TDD, formats 1A and 1C, distributed blocks, extended PHICH

def test_distributed_blocks_are_a_permutation_per_slot():
    """36.211 6.2.3.2: every bandwidth and gap maps the virtual blocks to as many physical ones, in each slot"""
    for n_rb in range(6, 111):
        for second in (False, True) if n_rb >= 50 else (False,):
            m = phy.dvrb_map(n_rb, second)
            assert m.shape == (2, phy.gaps(n_rb, second)[1])
            for slot in m:
                assert len(set(slot)) == len(slot) and slot.min() >= 0 and slot.max() < n_rb

def test_dci_sizes_and_tables():
    assert [phy.dci_1a_size(n, "tdd") for n in (6, 25, 50, 100)] == [23, 27, 29, 31]
    assert [phy.dci_1c_size(n) for n in (6, 25, 50, 100)] == [8, 12, 13, 15] # 36.212: N_VRB,gap1 in steps
    t = phy.tbs_table("lte/tbs_1c")
    assert len(t) == 32 and t[0] == [40] and t[31] == [1736]
    assert phy.gaps(50) == (27, 46, 46) and phy.gaps(50, True) == (9, 36, 18) # Table 6.2.3.2-1

CASES = [ # (N_RB, ports, duplex, DCI, distributed, extended PHICH)
    (6, 1, "fdd", "1C", False, False), (15, 2, "tdd", "1A", False, False), (25, 1, "fdd", "1A", True, False),
    (25, 4, "tdd", "1C", False, False), (25, 2, "fdd", "1A", False, True), (25, 4, "tdd", "1A", True, True),
    (50, 2, "tdd", "1A", True, False), (50, 4, "fdd", "1C", False, True),
]


@pytest.mark.parametrize("n_rb,ports,duplex,fmt,distributed,extended", CASES)
def test_profile_receives_every_layout(n_rb, ports, duplex, fmt, distributed, extended):
    gap = {"gap": 1} if n_rb >= 50 and (distributed or fmt == "1C") else {}
    x, sib = downlink(n_rb, ports, frames=6, cfo=2.1e3, snr_db=18, seed=1, duplex=duplex, fmt=fmt, distributed=distributed,
                      extended=extended, **gap)
    m, got = messages(x, n_rb)
    mib = good(m["pbch"])
    assert mib and all(b.fields["ports"] == ports and b.fields["payload"]["phich_duration"] == int(extended) for b in mib)
    assert m["pdsch"] and all(b.crc_ok for b in m["pdsch"])
    assert {(d.fields["dci"], d.fields.get("distributed", 1)) for d in good(m["pdcch"])} == {(fmt, int(distributed or fmt == "1C"))}
    assert len(got) >= 2*len(sib) and np.array_equal(got, np.tile(sib, len(got)//len(sib)))

# ---- cells sharing a carrier

def two_cells(duplex, weak_db, delay):
    sibs = [np.random.default_rng(i).integers(0, 2, 224).astype(np.uint8) for i in (1, 2)]
    parts = [lte.tx.channel(lte.tx.downlink(pci=pci, ports=2, n_rb=25, frames=8, sib=s, duplex=duplex, first=first),
                            cfo=cfo, fs=FS[25], delay=d, seed=seed)
             for pci, s, first, cfo, d, seed in ((77, sibs[0], 0, 2e3, 1234, 2), (201, sibs[1], 10, 1.7e3, delay, 3))]
    x = np.zeros(max(map(len, parts)), complex)
    for part, g in zip(parts, (1.0, 10**(weak_db/20))):
        x[:len(part)] += g*part
    rng = np.random.default_rng(0)
    x += 0.03*np.std(parts[0])*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    return x.astype(np.complex64), sibs

@pytest.mark.parametrize("duplex,weak_db,delay", [("fdd", -6, 1234), ("tdd", -6, 3000)])
def test_two_cells_on_a_carrier(duplex, weak_db, delay):
    x, sibs = two_cells(duplex, weak_db, delay)
    for pci, sib in zip((77, 201), sibs):
        m, got = messages(x, 25, 40000, pci=pci)
        assert good(m["pbch"]) and len(got) >= 2*len(sib) and np.array_equal(got, np.tile(sib, len(got)//len(sib)))

def test_branch_channels_record_their_time():
    y = lte.tx.channel(lte.tx.downlink(pci=77, ports=2, n_rb=6, frames=4), fs=1.92e6)
    out = rp.Data(np.asarray(y, np.complex64), Fs=1.92e6, flush=True) + rp.profile.load("lte/downlink", n_rb=6).rx()
    for name in ("pbch", "pcfich", "pdcch", "pdsch"):
        assert any(t > 0 for t in out[name].stream.busy.values()), name

def test_branches_that_read_nothing_keep_no_pile_of_changes(): # (the TDD control branches behind an FDD cell)
    x, _ = downlink(6, 2, frames=24)
    rx = rp.profile.load("lte/downlink", n_rb=6).rx()
    held = []
    for blk in rp.source.Memory(x, Fs=FS[6])(19200):
        rx(blk)
        held.append(max(len(c.changes) for c in rx.chains.values()))
    assert max(held[len(held)//2:]) <= max(held[:len(held)//2]) + 10 < 600

# ---- the transmitter

def sent(n_rb, frames, **params):
    fft = {6: 128, 15: 256}[n_rb]
    tx = rp.profile.load("lte/downlink", n_rb=n_rb, **params).tx()
    outs = [tx(frames=10*frames, rate=14e3*fft), tx.flush()]
    return np.concatenate([np.asarray(o.data) for o in outs if o is not None])

@pytest.mark.parametrize("n_rb,pci,cfi", [(6, 77, 2), (15, 301, 1)])
def test_the_transmitter_sends_the_references_samples(n_rb, pci, cfi):
    """One port: reference and synchronization signals, the PBCH with its SFN counting on, a PCFICH every subframe"""
    x = sent(n_rb, 8, pci=pci, cfi=cfi, sfn0=6)
    ref = lte.tx.downlink(pci=pci, ports=1, n_rb=n_rb, frames=8, cfi=cfi, sfn0=6)[0]
    assert len(x) == len(ref) and np.abs(x - ref).max() < 1e-5

@pytest.mark.parametrize("n_rb,pci,cfi", [(6, 77, 3), (15, 301, 2)])
def test_the_transmitter_sends_the_references_system_information(n_rb, pci, cfi):
    """SIB1's place: a DCI 1A to the SI-RNTI and its PDSCH in subframe 5 of every even frame, the same twice"""
    sib = np.random.default_rng(1).integers(0, 2, 144).astype(bool) # (MCS 5 on 2 blocks' size: 144 bits)
    fft = {6: 128, 15: 256}[n_rb]
    tx = rp.profile.load("lte/downlink", n_rb=n_rb, pci=pci, cfi=cfi, sfn0=6, sib1_mcs=5).tx()
    outs = [tx({"sib1": sib}, frames=40, rate=14e3*fft), tx.flush()]
    x = np.concatenate([np.asarray(o.data) for o in outs if o is not None])
    ref = lte.tx.downlink(pci=pci, ports=1, n_rb=n_rb, frames=4, cfi=cfi, sfn0=6, sib=sib.astype(np.uint8), mcs=5)[0]
    assert len(x) == len(ref) and np.abs(x - ref).max() < 1e-5


@pytest.mark.parametrize("ports,n_rb,mcs", [(2, 6, 3), (2, 25, 5), (4, 6, 3), (4, 15, 9)])
def test_the_transmitter_sends_the_references_samples_on_every_port(ports, n_rb, mcs):
    """Transmit diversity over 2 and 4 antenna ports: each port's reference signals and its share of every channel"""
    from support.gridref import lte as ref_lte
    fs = {6: 128, 15: 256, 25: 512}[n_rb]*15000
    sib = np.random.default_rng(1).integers(0, 2, ref_lte.phy.tbs_table()[mcs][1]).astype(bool)
    tx = rp.profile.load("lte/downlink", pci=17, sfn0=6, n_rb=n_rb, tx_ports=ports, cfi=3, sib1_mcs=mcs).tx()
    outs = [tx({"sib1": sib}, frames=40, rate=fs), tx.flush()]
    x = np.concatenate([np.asarray(o.data) for o in outs if o is not None])
    ref = ref_lte.tx.downlink(pci=17, ports=ports, n_rb=n_rb, frames=4, sfn0=6, cfi=3, sib=sib.astype(np.uint8), mcs=mcs).T
    assert x.shape == ref.shape and np.abs(x - ref).max() < 2e-5
