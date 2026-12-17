"""Known-symbol layouts (rpps.symbol.layout): the runs and their values, pilot insertion and removal, and the DVB-S2
pilots, the same as the periodic formulas give them"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError
from rpps.symbol import Layout, Run, load_layout


def cplx(n, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=n) + 1j*rng.normal(size=n)).astype(np.complex64)

# ---- DVB-S2: pilots of 36 after every 16 slots of 90 that data follows

PILOT = (1 + 1j)/np.sqrt(2)

def dvbs2_starts(slots, pilots):
    blocks = (slots - 1)//16 if pilots else 0
    return slots*90 + blocks*36, [16*90*(b + 1) + 36*b for b in range(blocks)]

@pytest.mark.parametrize("slots", [1, 16, 17, 32, 33, 144, 240, 360])
@pytest.mark.parametrize("pilots", [1, 0])
def test_dvbs2_pilots_as_the_periodic_formulas(slots, pilots):
    total, starts = dvbs2_starts(slots, pilots)
    x = cplx(total + 50, slots)
    keep = np.ones(total, bool)
    for s in starts:
        keep[s:s + 36] = False
    op = rp.symbol.Pilots("dvbs2/pilots", data=slots*90, pilots=bool(pilots))
    assert op.frame().total == total
    got = rp.Data(x, sps=1, flush=True) / op
    assert np.array_equal(got.data, x[:total][keep]) # past the frame: dropped
    sent = cplx(slots*90 + 7, 1)
    y = (rp.Data(sent, sps=1, flush=True) * rp.symbol.Pilots("dvbs2/pilots", data=slots*90, pilots=bool(pilots))).data
    want = np.full(total + 7, np.complex64(PILOT))
    want[np.flatnonzero(keep)] = sent[:slots*90]
    want[total:] = sent[slots*90:]
    assert np.array_equal(y, want)

@pytest.mark.parametrize("slots", [16, 90, 360])
@pytest.mark.parametrize("left", [0.0, 6e-4])
def test_dvbs2_pilot_phase_as_the_periodic_fit(slots, left):
    total, starts = dvbs2_starts(slots, True)
    lead = -77.5
    x = (cplx(total + 31, 2)*0.2 + PILOT*np.exp(1j*(0.2 + (0.001 + 2*np.pi*left)*np.arange(total + 31)))).astype(np.complex64)
    y = x[:total].astype(np.complex128)
    w = 2*np.pi*left
    if w and starts:
        y = y*np.exp(-1j*w*(np.arange(total) - lead))
    pos = [lead] + [s + 18.0 for s in starts]
    ph = [0.0] + [float(np.angle(np.mean(y[s:s + 36]*np.conj(PILOT)))) for s in starts]
    ph = np.unwrap(ph)
    line = np.polyfit(pos, ph, 1) if len(ph) > 1 else np.array([0.0, ph[0]])
    want = np.concatenate(((y*np.exp(-1j*np.polyval(line, np.arange(total)))).astype(np.complex64), x[total:]))
    op = rp.sync.PilotPhase("dvbs2/pilots", data=slots*90, lead=lead, left=left)
    got = rp.Data(x, sps=1, flush=True) + op
    assert np.array_equal(got.data, want)

# ---- the layout itself

def test_runs_once_counted_and_repeated():
    L = Layout([Run(0, [1, -1]), Run(5, 1j, n=1), Run(8, -1, n=2, every=4, count=2)], data=9)
    f = L.frame()
    assert f.total == 9 + 2 + 1 + 4 and np.flatnonzero(f.known).tolist() == [0, 1, 5, 8, 9, 12, 13]
    assert f.values[[0, 1, 5]].tolist() == [1, -1, 1j] and f.values[~f.known].tolist() == [0]*9
    open_ = Layout([Run(4, 1, n=2, every=6)])
    assert open_.frame(0, 4).total == 4 and open_.frame(0, 5).total == 7 and open_.frame(0, 9).total == 13
    assert [s for s, _ in open_.frame(0, 13).blocks] == [4, 10, 16]
    with pytest.raises(ValueError, match="how many data"):
        open_.frame()
    with pytest.raises(ValueError, match="overlap"):
        Layout([Run(0, [1, 1, 1]), Run(2, [1])], data=4)
    with pytest.raises(ValueError, match="ends at"):
        Layout([Run(10, [1])], data=4)

def test_definitions_inline_and_their_values():
    L = load_layout({"data": 10, "value": [0, 1], "runs": [
        {"at": 0, "n": 2}, {"at": 4, "phases": [0, 2, 4], "order": 8, "rotate": 90},
        {"at": 9, "values": [1, [0, -1]], "step": 90}]})
    f = L.frame()
    assert np.allclose(f.values[:2], [1j, 1j]) and np.allclose(f.values[4:7], [1j, -1, -1j])
    assert np.allclose(f.values[9:11], [1, 1])
    word = load_layout({"data": 4, "runs": [{"at": 0, "sequence": "ccsds_asm", "n": 40}]}).frame()
    bits = rp.sequence.load("ccsds_asm").bits
    assert np.allclose(word.values[:40].real, 1 - 2.0*np.concatenate((bits, bits[:8]))) # repeated when shorter
    qpsk = rp.symbol.load("psk/qpsk")
    gold = load_layout({"data": 1, "runs": [{"at": 0, "sequence": "lte_gold", "args": {"c_init": 3}, "offset": 2, "n": 5,
                                              "constellation": "psk/qpsk"}]}).frame()
    assert np.allclose(gold.values[:5], qpsk.modulate(rp.sequence.load("lte_gold", c_init=3).bits(14)[4:]))
    for bad in ({"runs": [{"at": 0, "n": 2}]}, {"runs": [{"at": 0, "value": 1}]}, {"runs": [{"at": 0, "phases": [1]}]},
                {"runs": [{"at": 0, "values": [1], "nn": 2}]}, {"value": 1}, {"runs": [{"at": 0, "values": [1], "value": 1}]}):
        with pytest.raises(ConfigError):
            load_layout(bad)

def cut(op, x, sizes, how):
    ctx, outs, i = {}, [], 0
    for k, n in enumerate(sizes):
        d = rp.Data(x[i:i + n], sps=1, flush=k == len(sizes) - 1)
        d.ctx.update({a: b for a, b in ctx.items() if a != "flush"})
        o = d / op if how == "/" else d * op
        ctx = o.ctx
        outs.append(o.data)
        i += n
    return np.concatenate(outs)

TURNS = {"frames": [[Run(0, [1, 1j, -1]), Run(8, [-1j])], [Run(5, [1, 1])]], "data": 12}

@pytest.mark.parametrize("sizes", [[100], [0, 1, 2, 3, 5, 7, 11, 13, 17, 41], [1]*100])
def test_frames_in_turn_any_block_cut(sizes):
    L = Layout(**TURNS)
    data = cplx(70, 3)
    sent = cut(rp.symbol.Pilots(L, repeat=True), data, [n*70//100 for n in sizes[:-1]] + [70 - sum(n*70//100 for n in sizes[:-1])], "*")
    one = (rp.Data(data, sps=1, flush=True) * rp.symbol.Pilots(L, repeat=True)).data
    assert np.array_equal(sent, one)
    a, b = L.frame(0), L.frame(1)
    assert np.allclose(sent[:a.total][a.known], [1, 1j, -1, -1j]) and np.allclose(sent[a.total:][:b.total][b.known], [1, 1])
    x = sent[:100] if len(sent) >= 100 else np.concatenate((sent, cplx(100 - len(sent))))
    back = cut(rp.symbol.Pilots(L, repeat=True), x, sizes, "/")
    assert np.array_equal(back[:len(data)], data[:len(back)]) and len(back) >= 64

# ---- a shipped layout against the standard's generator

def test_mil_188_110_serial_tone_layout():
    """MIL-STD-188-110B figure 6: 12 bits from 0xBAD, the output fed back into the last stage and into three adders, 8
    shifts a symbol, reset every 160 symbols; probes are tribit 0 but the last two of each 30-frame block (D1 6, D2 4)"""
    reg, scr = 0xBAD, []
    for k in range(160):
        for _ in range(8):
            c = [(reg >> (11 - i)) & 1 for i in range(12)] # c0 the leftmost stage
            n = c[1:] + [c[0]]
            for i in (5, 7, 10):
                n[i] = c[i + 1] ^ c[0]
            reg = int("".join(map(str, n)), 2)
        scr.append(4*((reg >> 2) & 1) + 2*((reg >> 1) & 1) + (reg & 1))
    L = load_layout("mil188110/serial_2400_short")
    turn = np.exp(2j*np.pi*np.array(scr)/8)
    assert L.cycle == 30 and L.data == 32 and np.allclose(L.scramble, turn)
    d1, d2 = [0, 0, 4, 4, 4, 4, 0, 0]*2, [0, 0, 0, 0, 4, 4, 4, 4]*2 # channel symbols 110 and 100, table XVII
    for k in range(60):
        f = L.frame(k)
        known = d1 if k % 30 == 28 else d2 if k % 30 == 29 else [0]*16
        assert f.total == 48 and not f.known[:32].any() and f.known[32:].all()
        want = turn[(48*k + 32 + np.arange(16)) % 160]*np.exp(2j*np.pi*np.array(known)/8)
        assert np.allclose(f.values[32:], want), k
