"""rp.analysis.identify.signals: framed signals: preambles, unique words, bursts"""
import numpy as np
import pytest

import rpps as rp
from rpps.analysis.identify import capture as SP


def test_the_carrier_offset_left_comes_from_the_preamble_steps():
    rng = np.random.default_rng(4)
    pre = rp.symbol.load_header("dvbs2_pl").preamble
    data = np.exp(1j*np.pi/4*(2*rng.integers(0, 4, 3000) + 1))
    z = np.concatenate([data[:1000], pre, data[1000:2000], pre, data[2000:]])
    for w in (0.0, 0.3, -1.1, 2.9):
        y = z*np.exp(1j*w*np.arange(len(z)) + 0.7j) + 0.2*(rng.standard_normal(len(z)) + 1j*rng.standard_normal(len(z)))
        assert abs(SP.preamble_offset(y, pre) - w) < 0.02

def test_no_carrier_offset_is_given_under_the_preambles_own_noise():
    """Seven preambles at about 7 dB Es/N0 and no offset left: what they measure is noise (a few thousandths of a
    radian a symbol, over a 32k-symbol frame radians of drift), so none is given; a real one still is"""
    rng = np.random.default_rng(5)
    pre = rp.symbol.load_header("dvbs2_pl").preamble
    parts = []
    for _ in range(7):
        parts += [np.exp(1j*np.pi/4*(2*rng.integers(0, 4, 2000) + 1)), pre]
    z = np.concatenate(parts)
    noise = lambda: 0.32*(rng.standard_normal(len(z)) + 1j*rng.standard_normal(len(z)))
    assert SP.preamble_offset(z*np.exp(0.7j) + noise(), pre) == 0.0
    assert abs(SP.preamble_offset(z*np.exp(0.4j*np.arange(len(z))) + noise(), pre) - 0.4) < 0.05

def test_framed_takes_the_carrier_offset_from_the_preamble():
    """The chain's offset (an M-th power's) can be off by a good part of the rate on APSK: the headers still decode"""
    from types import SimpleNamespace
    frames = [{"modcod": 4, "pilots": 1, "sis": 1, "isi": 0}]*6
    p = rp.profile.load("dvbs2/normal")
    dfl = rp.profile.table("dvbs2/modcod").row({**frames[0], "short": 0})["kbch"] - 80
    data = np.random.default_rng(1).integers(0, 2, dfl*len(frames)).astype(bool)
    o = p.tx()(rp.Data(data, Fs=1e6, sps=1, flush=True), fields=frames)
    y = rp.Data(o.data, Fs=o.Fs, sps=o.sps, delay=o.delay, flush=True) + rp.wave.Matched(rp.signal.filters.load("pulse/rrc/0p35"))
    z = np.tile(np.asarray(y.data)[::o.sps], 3)
    z = z*np.exp(2j*np.pi*0.06*np.arange(len(z))) # 60 kHz at 1 MBd that the chain didn't see
    got = {name: headers for name, _, headers, _, _, _, _ in SP.framed(z, SimpleNamespace(cfo=0.0, baud=1e6), skip=0)}
    assert got and max(got.values()) >= 3

def test_framed_reads_the_headers_of_a_profile_ending_in_branches():
    """A profile that ends in branches gives {branch: output}; its headers are in the trunk's stream and the branches'"""
    from types import SimpleNamespace
    frames = [{"modcod": 4, "pilots": 1, "sis": 1, "isi": 0}]*6
    p = rp.profile.load("dvbs2/normal")
    dfl = rp.profile.table("dvbs2/modcod").row({**frames[0], "short": 0})["kbch"] - 80
    data = np.random.default_rng(1).integers(0, 2, dfl*len(frames)).astype(bool)
    o = p.tx()(rp.Data(data, Fs=1e6, sps=1, flush=True), fields=frames)
    y = rp.Data(o.data, Fs=o.Fs, sps=o.sps, delay=o.delay, flush=True) + rp.wave.Matched(rp.signal.filters.load("pulse/rrc/0p35"))
    z = np.asarray(y.data)[::o.sps]
    got = {name: headers for name, _, headers, _, _, _, _ in SP.framed(np.tile(z, 3), SimpleNamespace(cfo=0.0, baud=1e6), skip=0)}
    assert "dvbs2/mis" in got and got["dvbs2/mis"] >= 3

@pytest.mark.kernels
def test_three_bursts_demodulated_are_not_a_solved_signal():
    """Bursts too few to look for a code in leave the payload unsolved: the profile is not called solved on its
    demodulation alone"""
    rng = np.random.default_rng(3)
    q = rp.symbol.load("qpsk")
    pre = np.asarray(q.points)[rng.integers(0, 4, 32)]
    Fs, sps = 1.6e6, 16
    shape = rp.wave.Shape(sps, rp.signal.filters.load("pulse/rrc/0p35"))
    xs = []
    for _ in range(3):
        w = np.asarray((rp.Data(np.concatenate([pre, q.modulate(rng.integers(0, 2, 1600).astype(bool))]).astype(np.complex64),
                                Fs=Fs/sps, sps=1) + shape).data)
        xs += [np.zeros(int(rng.integers(30000, 40000)), np.complex64), w*np.exp(1j*rng.uniform(0, 2*np.pi))]
    x = np.concatenate(xs + [np.zeros(30000, np.complex64)])
    x = x*np.exp(2j*np.pi*150e3/Fs*np.arange(len(x)))
    y = (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    p = min(rp.analysis.identify.signals(rp.source.Memory(y, Fs=Fs)), key=lambda p: abs(p.signal.mid - 150e3))
    assert "demodulate" in [s.kind for s in p.steps]
    assert not p.solved and "too few to look for a code in" in str(p.to_dict())

def test_tdma_bursts_are_demodulated_one_by_one_and_their_code_found():
    """QPSK bursts (a shared 32-symbol preamble, then BCH(63,51) words), each with its own carrier phase and offset:
    the continuous chain can't follow them; each is acquired on its preamble and the code found in the payloads"""
    from rpps.code.types.bchgf import bchgf
    from rpps.logger import Logger
    rng = np.random.default_rng(1)
    q = rp.symbol.load("qpsk")
    pre = np.asarray(q.points)[rng.integers(0, 4, 32)]
    code = bchgf(Logger().Child("t", 0), 63, 51, 6, 0x43, 2)
    Fs, sps = 1.6e6, 16
    shape = rp.wave.Shape(sps, rp.signal.filters.load("pulse/rrc/0p35"))
    xs = []
    for _ in range(30):
        bits = np.asarray(code.encode(rng.integers(0, 2, 51*16).astype(bool)), np.uint8)
        w = np.asarray((rp.Data(np.concatenate([pre, q.modulate(bits)]).astype(np.complex64), Fs=Fs/sps, sps=1) + shape).data)
        xs += [np.zeros(int(rng.integers(1200, 2400)), np.complex64),
               w*np.exp(1j*(2*np.pi*rng.uniform(-200, 200)/Fs*np.arange(len(w)) + rng.uniform(0, 2*np.pi)))]
    x = np.concatenate(xs + [np.zeros(2000, np.complex64)])
    x = x*np.exp(2j*np.pi*150e3/Fs*np.arange(len(x)))
    y = (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    p = min(rp.analysis.identify.signals(rp.source.Memory(y, Fs=Fs)), key=lambda p: abs(p.signal.mid - 150e3))
    kinds = [s.kind for s in p.steps]
    assert "demodulate" in kinds and "30 bursts" in str(p) and "BCH(63,51)" in str(p)

@pytest.mark.slow
@pytest.mark.kernels
@pytest.mark.parametrize("fixed_start", [False, True])
def test_a_product_code_laid_out_in_each_frame_is_found_from_few_frames(fixed_start):
    """Continuous QPSK frames (a 16-symbol unique word, then a (64,57) x (16,11) product codeword no definition names):
    far fewer frames than a frame-long codeword's rank test needs, but the rows laid end to end from each payload start
    show the row code, and their columns (a few a frame) the column code. fixed_start: every codeword's first symbol the
    same, which the frame finder takes for part of the unique word: the payload's start is looked for back into it"""
    rng = np.random.default_rng(3)
    q = rp.symbol.load("qpsk")
    rows, cols = rp.code.load("block/hamming/ext_64_57"), rp.code.load("block/hamming/dmr_16_11")
    def word():
        r = np.array([np.asarray(rows.encoder.encode(m), np.uint8) for m in rng.integers(0, 2, (11, 57)).astype(bool)])
        return np.array([np.asarray(cols.encoder.encode(c.astype(bool)), np.uint8) for c in r.T]).T.ravel()
    uw = np.asarray(q.points)[rng.integers(0, 4, 16)]
    def framed():
        w = word()
        while fixed_start and w[:2].any(): # (a quarter of the words start 00)
            w = word()
        return np.concatenate([uw, q.modulate(w)])
    frames = [framed() for _ in range(90)]
    sps, Fs = 8, 8e5
    x = np.asarray((rp.Data(np.concatenate(frames).astype(np.complex64), Fs=Fs/sps, sps=1)
                    + rp.wave.Shape(sps, rp.signal.filters.load("pulse/rrc/0p35"))).data)
    x = x*np.exp(2j*np.pi*(100e3/Fs*np.arange(len(x)) + 0.3))
    y = (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    p = min(rp.analysis.identify.signals(rp.source.Memory(y, Fs=Fs)), key=lambda p: abs(p.signal.mid - 100e3))
    fec = next(s for s in p.steps if s.kind == "fec")
    assert p.solved and "product (64,57) x (16,11)" in fec.what, p
    assert ("into the unique word" in fec.note) == fixed_start and (f"{16 + fixed_start}-symbol unique word" in str(p))

@pytest.mark.parametrize("walk", [0.002, 0.005])
def test_relock_on_the_unique_word_recovers_the_payload(walk):
    """Framed BPSK (32-symbol word, 400-symbol frames) at 12 dB, its carrier 2e-4 cycles a sample off and wandering
    (phase noise): re-locked frame by frame on the words, the payload passes the gate and every decision is the one sent"""
    from types import SimpleNamespace

    from rpps.analysis.framing import frames
    from rpps.analysis.identify.capture._chain import _Chain
    from rpps.analysis.identify.capture._frames import relock_frames
    from rpps.analysis.modulation.quality import gate
    from support.signals import shaped
    rng = np.random.default_rng(1)
    P, U, F = 400, 32, 60
    uw = 1 - 2.0*rng.integers(0, 2, U)
    sent = 1 - 2.0*rng.integers(0, 2, (F, P - U))
    x, _ = shaped(rng, [1, -1], F*P, 4, esn0_db=12, tau=0.3,
                  sym=np.concatenate([np.concatenate((uw, sent[k])) for k in range(F)]))
    n = np.arange(len(x))
    x = (x*np.exp(1j*(2*np.pi*2e-4*n + np.cumsum(rng.normal(0, walk, len(x)))))).astype(np.complex64)
    fr = frames.Frame(period=P, uw_start=0, uw_length=U, coherence=1.0, floor=0.0, uw=None, frames=F)
    ch = _Chain.__new__(_Chain)
    ch.near, ch.ch = [x], SimpleNamespace(Fs=4e6)
    f = relock_frames(ch, fr, np.tile(np.concatenate((uw, np.zeros(P - U))), (F, 1)).astype(complex),
                   SimpleNamespace(baud=1e6, beta=0.35, M=2, mod="bpsk"))
    pay = f[:, U:]
    assert len(f) >= F - 4 and gate(pay[:40].ravel(), np.array([1, -1])).ok
    dec = np.sign(pay.real)
    agree = max(np.mean(dec[:F - o - 1] == s*sent[o:o + len(dec)][:F - o - 1]) for o in range(4) for s in (1, -1))
    assert agree == 1.0

def test_cut_keeps_each_constellation_on_its_points():
    """BPSK cut on QPSK's grid sat 45 degrees off its points (the gate's "turned +44.6 deg"); on its own grid it doesn't"""
    from rpps.analysis.framing import frames
    assert {m: frames.grid_of(m) for m in ("bpsk", "qpsk", "8psk", "16qam")} == {"bpsk": 2, "qpsk": 4, "8psk": 8, "16qam": 4}
    rng = np.random.default_rng(2)
    P, U = 200, 16
    uw = 1 - 2.0*rng.integers(0, 2, U)
    y = np.concatenate([np.concatenate((uw, 1 - 2.0*rng.integers(0, 2, P - U))) for _ in range(30)])*np.exp(0.4j)
    fr = frames.Frame(period=P, uw_start=0, uw_length=U, coherence=1.0, floor=0.0, uw=None, frames=30)
    pay = frames.cut(y, fr, grid="bpsk")[:, U:]
    assert np.max(np.abs(pay.imag)) < 1e-6

def test_framed_builds_no_profile_whose_preamble_is_not_there(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(rp.profile, "load", lambda *a, **kw: pytest.fail(f"built {a}"))
    z = np.ones(2**15, np.complex128) # (a carrier alone: no preamble turns in it)
    assert SP.framed(z, SimpleNamespace(cfo=0.0, baud=1e6), skip=0) == []
