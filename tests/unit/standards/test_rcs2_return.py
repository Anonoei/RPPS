"""DVB-RCS2 return link bursts (ETSI EN 301 545-2 clauses 7.3 and annex A): profile/dvbrcs2/return against a transmitter
written here from the text (its own energy dispersal, CRC, duo-binary turbo encoder by figure 7-11, bit to symbol tables,
constellations, burst construction and pulse), with waveform rows typed from table A-1. Spread spectrum bursts: table A-2's rows typed here too. CPM bursts are
not covered; no capture has been decoded"""
import json

import numpy as np
import pytest

import rpps as rp

# Table A-1: bytes, modulation, P, (Q0..Q3), Y pattern, W pattern, preamble, postamble, pilot period, block, pilot sum,
# payload symbols, burst symbols, unique word
W = {
    3: (38, "qpsk", 17, (9, 5, 14, 1), "1", "1", 27, 27, 18, 1, 26, 456, 536, "F030F330CFFF00F030F330CFFF00"),
    5: (85, "qpsk", 23, (6, 13, 10, 0), "10", "0", 13, 13, 0, 1, 0, 510, 536, "F30303FCC0C0F"),
    8: (115, "8psk", 29, (6, 5, 0, 0), "10", "0", 10, 9, 9, 1, 57, 460, 536, "DB0C06006000C36"),
    9: (130, "8psk", 31, (0, 1, 2, 0), "101000", "0", 8, 8, 9, 1, 57, 463, 536, "186D80030DB00"),
    11: (175, "16qam", 37, (0, 2, 0, 2), "101000", "0", 9, 9, 10, 1, 51, 467, 536, "4EEEE4E44E4EEEE4E44"),
    12: (194, "16qam", 39, (7, 0, 0, 0), "10001000100010000000", "0", 10, 9, 10, 1, 51, 466, 536, "444E4EE4EEE4EEEE4E44"),
    41: (59, "pi2bpsk", 23, (10, 2, 11, 1), "1", "1", 57, 56, 18, 1, 83, 1416, 1612,
         "37108FD095972F1BA7E72743" "40AB0"),
}
BITS = {"pi2bpsk": 1, "qpsk": 2, "8psk": 3, "16qam": 4}
SPS, FS = 4, 2e6

# Table 7-13: the circulation state by N mod 15 and the state the encoder ends in from 0
CIRC = [[int(v) for v in row.split()] for row in """
0 14 3 13 7 9 4 10 15 1 12 2 8 6 11 5
0 11 13 6 10 1 7 12 5 14 8 3 15 4 2 9
0 8 9 1 2 10 11 3 4 12 13 5 6 14 15 7
0 3 4 7 8 11 12 15 1 2 5 6 9 10 13 14
0 12 5 9 11 7 14 2 6 10 3 15 13 1 8 4
0 4 12 8 9 13 5 1 2 6 14 10 11 15 7 3
0 6 10 12 5 3 15 9 11 13 1 7 14 8 4 2
0 7 8 15 1 6 9 14 3 4 11 12 2 5 10 13
0 5 14 11 13 8 3 6 10 15 4 1 7 2 9 12
0 13 7 10 15 2 8 5 14 3 9 4 1 12 6 11
0 2 6 4 12 14 10 8 9 11 15 13 5 7 3 1
0 9 11 2 6 15 13 4 12 5 7 14 10 3 1 8
0 10 15 5 14 4 1 11 13 7 2 8 3 9 12 6
0 15 1 14 3 12 2 13 7 8 6 9 4 11 5 10""".strip().splitlines()]

def prbs(n):
    """1 + x^14 + x^15 from the register of table 7-11"""
    reg, out = [int(c) for c in "100101010000000"], []
    for _ in range(n):
        f = reg[13] ^ reg[14]
        out.append(f)
        reg = [f] + reg[:-1]
    return np.array(out)

def crc32(bits):
    r = 0xFFFFFFFF
    for b in bits:
        fb = ((r >> 31) ^ int(b)) & 1
        r = (r << 1) & 0xFFFFFFFF
        if fb:
            r ^= 0x04C11DB7
    return np.array([(r >> (31 - i)) & 1 for i in range(32)])

def turbo(u, p, q, ypat, wpat):
    """(systematic bits, parity Z1,0 Z2,0 Z1,1 ... : Y of both encoders couple by couple, then W)"""
    N = len(u)//2
    natural = [(u[2*i], u[2*i + 1]) for i in range(N)]
    second = []
    for j in range(N):
        a, b = natural[(p*j + [0, 4*q[1], 4*q[0]*p + 4*q[2], 4*q[0]*p + 4*q[3]][j % 4] + 3) % N]
        second.append((b, a) if j % 2 == 0 else (a, b))
    def run(couples, s):
        out = []
        for a, b in couples: # figure 7-11: feedback D^3 + D^4, B into stages 1, 2 and 4
            s1, s2, s3, s4 = s
            d = a ^ b ^ s3 ^ s4
            out.append((d ^ s1 ^ s2 ^ s4, d ^ s2 ^ s3 ^ s4))
            s = (d, s1 ^ b, s2, s3 ^ b)
        return s, out
    par = []
    for couples in (natural, second):
        end, _ = run(couples, (0, 0, 0, 0))
        c = CIRC[N % 15 - 1][int("".join(map(str, end)), 2)]
        par.append(run(couples, tuple((c >> (3 - i)) & 1 for i in range(4)))[1])
    z = []
    for i, pat in enumerate((ypat, wpat)):
        z += [par[e][t][i] for t in range(N) if pat[t % len(pat)] == "1" for e in (0, 1)]
    return list(u), z

def symbols_of(sys, z, mod, count):
    """The payload symbols' bits, one row (u0, u1 ...) a symbol: tables 7-16 to 7-20"""
    m = BITS[mod]
    if mod in ("pi2bpsk", "qpsk"):
        bits = sys + z
        bits += [0]*(count*m - len(bits))
        return np.array(bits).reshape(count, m)
    rest = list(sys)
    rows = []
    for s in range(count):
        row = [z[s]] if s < len(z) else []
        take = m - len(row)
        row += rest[:take]
        del rest[:take]
        rows.append(row + [0]*(m - len(row))) # "the I-PAM is fed by 0" / null values
    assert not rest and len(z) - count <= 1 # (16QAM: a solitary trailing parity bit's symbol is left out)
    return np.array(rows)

def point(row, mod):
    if mod == "pi2bpsk":
        return (1 - 2*row[0])*np.exp(1j*np.pi/4)
    if mod == "qpsk": # figure 7-20
        return ((1 - 2*row[0]) + 1j*(1 - 2*row[1]))/np.sqrt(2)
    if mod == "8psk": # figure 7-21: degrees by u0 u1 u2
        deg = {"000": 22.5, "001": 67.5, "101": 112.5, "100": 157.5, "110": 202.5, "111": 247.5, "011": 292.5, "010": 337.5}
        return np.exp(1j*np.deg2rad(deg["".join(map(str, row))]))
    pam = {(0, 0): -1, (0, 1): 1, (1, 0): -3, (1, 1): 3} # table 7-21, by (u0, u1)
    q1, q0, i1, i0 = row
    return (pam[(i0, i1)] + 1j*pam[(q0, q1)])/np.sqrt(10)

def burst(w, payload):
    """The symbols of one burst of waveform w carrying `payload` bits"""
    nbytes, mod, p, q, y, wp, pre, post, period, block, psum, nsym, total, uw = W[w]
    data = payload ^ prbs(len(payload))
    sys, z = turbo([int(b) for b in np.concatenate((data, crc32(data)))], p, q, y, wp)
    pay = symbols_of(sys, z, mod, nsym)
    m = BITS[mod]
    known = np.array([int(b) for b in bin(int(uw, 16))[2:].zfill(4*len(uw))])
    nuw = pre + post + (block if period else 0)
    known = known[:nuw*m].reshape(nuw, m)
    # The known symbols' bits: (u0, u1 ...) as the payload's, but 16QAM's given as (uI1, uI0, uQ1, uQ0)
    if mod == "16qam":
        known = known[:, [2, 3, 0, 1]]
    head, pilot, tail = known[:pre], known[pre:pre + (block if period else 0)], known[nuw - post:]
    out, rest, npil = [*head], list(pay), psum//block if period else 0
    for k in range(npil): # the first pilot block ends a period after the preamble, then one each period
        take = pre + period - block + k*period - len(out)
        out += rest[:take]
        del rest[:take]
        out += list(pilot)
    out += rest + list(tail)
    assert len(out) == total
    s = np.array([point(r, mod) for r in out])
    if mod == "pi2bpsk":
        s = s*np.exp(1j*np.pi/2*(np.arange(len(s)) + 3))
    return s

def pulse(rolloff=0.2, span=12):
    t = np.arange(-span*SPS, span*SPS + 1)/SPS + 1e-9
    h = (np.sin(np.pi*t*(1 - rolloff)) + 4*rolloff*t*np.cos(np.pi*t*(1 + rolloff)))/(np.pi*t*(1 - (4*rolloff*t)**2))
    return h/np.sqrt(np.sum(h**2))

def shaped(s):
    x = np.zeros(len(s)*SPS, complex)
    x[::SPS] = s
    return np.convolve(x, pulse())*np.sqrt(SPS)

def capture(rng, ids, esn0=16.0, cfo=200.0, rolloff=0.2):
    """Bursts of the waveforms `ids` with silence between, each with a phase of its own: (samples, payloads)"""
    parts, payloads = [np.zeros(3000)], []
    for w in ids:
        payload = rng.integers(0, 2, W[w][0]*8 - 32)
        payloads.append(np.packbits(payload).tobytes())
        parts += [shaped(burst(w, payload))*np.exp(2j*np.pi*rng.random()), np.zeros(3000 + int(rng.integers(0, 7)))]
    x = np.concatenate(parts)
    x = x*np.exp(2j*np.pi*cfo*np.arange(len(x))/FS)
    sigma = np.sqrt(10**(-esn0/10)/2) # (symbols of unit power through a unit-energy pulse, matched: Es/N0)
    return (x + sigma*(rng.normal(size=len(x)) + 1j*rng.normal(size=len(x)))*1.0).astype(np.complex64), payloads

def receive(profile, x, block=1 << 14):
    rx, msgs = profile.rx(), []
    for blk in rp.source.Memory(x, Fs=FS)(block):
        blk + rx
        msgs += rx.take_messages()
    return msgs + rx.take_messages()

ESN0 = {3: 8.0, 5: 12.0, 8: 15.0, 9: 16.0, 11: 19.0, 12: 21.0, 41: 6.0}

@pytest.mark.parametrize("w", sorted(W))
def test_reference_waveform(rng, w):
    x, payloads = capture(rng, [w]*4, ESN0[w])
    msgs = receive(rp.profile.load("dvbrcs2/return", waveform=w), x)
    assert [(m.crc_ok, m.payload) for m in msgs if m.kind == "frame"] == [(True, p) for p in payloads]

def _row(w):
    """A row of the shipped table in this file's form"""
    t = rp.profile.table("dvbrcs2/waveforms")
    r = t.row({"waveform": w})
    m = BITS[r["modulation"]]
    nuw = r["pre"] + r["post"] + (r["block"] if r["period"] else 0)
    uw = format(r["uw"] << (-nuw*m % 4), f"0{(nuw*m + 3)//4}X")
    y, wp = format(r["y"], f"0{r['yp']}b"), format(r["w"], f"0{r['wp']}b")
    N = r["bytes"]*4
    par = 2*sum((y[t % len(y)] == "1") + (wp[t % len(wp)] == "1") for t in range(N))
    sys = 2*N
    if m == 4 and 3*(par - 1) >= sys:
        par -= 1
    nsym = par if m > 2 and (m - 1)*par >= sys else -(-(sys + par)//m)
    total = r["pre"] + r["post"] + nsym + (r["pilots"]//r["block"]*r["block"] if r["period"] else 0)
    return (r["bytes"], r["modulation"], r["p"], (r["q0"], r["q1"], r["q2"], r["q3"]), y, wp, r["pre"], r["post"], r["period"],
            r["block"], r["pilots"], nsym, total, uw)

# Table A-1's payload and burst lengths in symbols, of every waveform
LENGTHS = {1: (456, 664), 2: (168, 262), 3: (456, 536), 4: (472, 536), 5: (510, 536), 6: (512, 536), 7: (519, 536),
           8: (460, 536), 9: (463, 536), 10: (462, 536), 11: (467, 536), 12: (466, 536), 13: (1476, 1616),
           14: (1504, 1616), 15: (1584, 1616), 16: (1590, 1616), 17: (1599, 1616), 18: (1420, 1616), 19: (1423, 1616),
           20: (1422, 1616), 21: (1438, 1616), 22: (1438, 1616), 32: (800, 832), 33: (534, 566), 34: (1360, 1392),
           35: (907, 939), 36: (778, 810), 37: (2628, 2660), 38: (2190, 2222), 39: (2044, 2076), 40: (1416, 1868),
           41: (1416, 1612), 42: (2952, 3236), 43: (3008, 3236), 44: (245, 266), 45: (220, 266), 46: (221, 266),
           47: (222, 266), 48: (224, 266), 49: (224, 266)}

@pytest.mark.parametrize("w", sorted(LENGTHS))
def test_every_waveforms_definitions(rng, w):
    """Each reference waveform: the lengths the table gives, and a clean burst received with the shipped row's numbers"""
    row = _row(w)
    assert row[11:13] == LENGTHS[w]
    if w in W:
        assert row[:13] == W[w][:13] and W[w][13].startswith(row[13][:len(W[w][13]) - 1])
    W2 = dict(W)
    W[w] = row
    try:
        x, payloads = capture(rng, [w]*2, 30.0)
    finally:
        W.clear()
        W.update(W2)
    p = rp.profile.load("dvbrcs2/return", waveform=w)
    msgs = receive(p, x)
    assert [(m.crc_ok, m.payload) for m in msgs if m.kind == "frame"] == [(True, q) for q in payloads]

def test_output_does_not_depend_on_the_blocks(rng):
    x, payloads = capture(rng, [3]*3, 10.0)
    cuts = [0, 0, 1, 2, 500, 501, 501] + sorted(rng.integers(502, len(x), 40).tolist()) + [len(x)]
    rx, msgs, stream = rp.profile.load("dvbrcs2/return").rx(), [], None
    for i, (a, b) in enumerate(zip([0] + cuts, cuts)):
        d = rp.Data(x[a:b], Fs=FS, stream=stream, flush=(i == len(cuts) - 1))
        stream = d.stream
        d + rx
        msgs += rx.take_messages()
    assert [(m.crc_ok, m.payload) for m in msgs] == [(True, p) for p in payloads]

def _plan():
    """One carrier at 500 kBd, a frame of three slots of 600 symbols: a reference waveform, another, and a burst format
    spelled out (waveform 5's numbers, as a BCT's linear modulation data block gives them to the plan builder)"""
    r = rp.profile.table("dvbrcs2/waveforms").row({"waveform": 5})
    spelled = {k: v for k, v in r.items() if k != "waveform"}
    return rp._config.load_obj("plan", "test/rcs2", {"base": "plan", "clock": 27e6,
        "tx_types": {"1": {"fields": {"waveform": 3, "content": 4}}, "130": {"fields": {**spelled, "content": 4}},
                     "12": {"fields": {"waveform": 12, "content": 3}}},
        "frame_types": {"1": {"duration": 3*32400, "btu": {"duration": 32400, "bw": 700e3, "symbol_rate": 500e3},
                              "time_units": 3, "grid": [0], "sections": [[1, 0], [130, 0], [12, 0]]}},
        "sequences": {"0": {"start": 0, "duration": 3*32400, "center": 0, "count": 0,
                            "frames": [{"type": 1, "start": 0, "offset": 0}]}}})

def test_a_plan_says_each_bursts_waveform(rng):
    """Controls "params": every burst's chain is the profile loaded with its tx type's fields"""
    order, frames = (3, 5, 12), 4
    x = 0.01*(rng.normal(size=int(frames*3*2400 + 4000)) + 1j*rng.normal(size=int(frames*3*2400 + 4000)))
    payloads = []
    for k in range(frames*3):
        w = order[k % 3]
        payload = rng.integers(0, 2, W[w][0]*8 - 32)
        payloads.append(np.packbits(payload).tobytes())
        s = shaped(burst(w, payload))*np.exp(2j*np.pi*rng.random())
        at = k*2400 + 100 - 12*SPS # (the slot starts every 600 symbols; the pulse's tail before the first symbol)
        a = max(at, 0)
        x[a:at + len(s)] += s[a - at:]
    rx = rp.profile.load("dvbrcs2/return").rx()
    rx.burst.control(plan=_plan(), origin=-100/FS*27e6)
    msgs = []
    for blk in rp.source.Memory(x.astype(np.complex64), Fs=FS)(1 << 13):
        blk + rx
        msgs += rx.take_messages()
    msgs += rx.take_messages()
    assert [(m.crc_ok, m.payload) for m in msgs if m.kind == "frame"] == [(True, p) for p in payloads]
    assert [m.fields["burst"]["tx_type"] for m in msgs] == [1, 130, 12]*frames and rx.refused == 0

# ---- spread spectrum: table A-2 and 7.3.7.1.5

# Table A-2: spreading factor, bytes, P, (Q0..Q3), Y, W, preamble, pilot period, block, pilot sum (chips), payload symbols,
# burst chips, unique word
SS = {1: (2, 100, 23, (10, 8, 2, 1), "1", "0", 6, 56, 6, 378, 1600, 3584, "9A6"),
      4: (2, 170, 33, (9, 15, 3, 1), "10", "0", 4, 56, 4, 312, 2040, 4396, "99"),
      8: (4, 100, 23, (10, 8, 2, 1), "10", "0", 12, 112, 12, 564, 1200, 5376, "9AF9AF"),
      13: (8, 100, 23, (10, 8, 2, 1), "1", "0", 24, 224, 24, 1512, 1600, 14336, "9AFF499AFF49"),
      19: (16, 38, 59, (1, 1, 2, 1), "1", "0", 8, 14, 8, 12968, 608, 22704, "9A9A")}
# Table 7-22
COVER = ("++++-+----+++--+-+++++++-+++---+++-++-+---++++++--++-++-++--+---"
         "++-+++++-+-+--+--+-+--++-+--++++-----+--+----+-+---+-+++-++++--+"
         "--+++----++---++--+++-+--+-++-+++-+-++-+-+-++---+---+--++----+--"
         "----+-++--++--+-+-+++--+++++---+-+-+-+-----++-+-++++-++--------+")

def spread_burst(w, payload):
    """The chips of one spread-spectrum burst of waveform w: each payload symbol repeated, pilot blocks among the chips,
    the whole burst times the scrambling sequence from its start, then pi/2-BPSK"""
    sf, nbytes, p, q, y, wp, pre, period, block, psum, nsym, total, uw = SS[w]
    data = payload ^ prbs(len(payload))
    sys, z = turbo([int(b) for b in np.concatenate((data, crc32(data)))], p, q, y, wp)
    assert len(sys) + len(z) == nsym
    pay = [b for b in sys + z for _ in range(sf)]
    known = [int(b) for b in bin(int(uw, 16))[2:].zfill(4*len(uw))]
    assert len(known) == pre + block
    out, pilot, at = known[:pre], known[pre:], 0
    for k in range(psum//block):
        take = pre + period - block + k*period - len(out)
        out += pay[at:at + take]
        at += take
        out += pilot
    out += pay[at:]
    assert len(out) == total
    chips = (1 - 2.0*np.array(out))*np.array([1 if COVER[i % 256] == "+" else -1 for i in range(total)])
    return chips*np.exp(1j*(np.pi/2*(np.arange(total) + 1) + np.pi/4))

def spread_capture(rng, w, n, esn0, cfo):
    """n spread bursts at Es/N0 `esn0` dB a symbol (all its chips together)"""
    parts, payloads = [np.zeros(4000)], []
    for _ in range(n):
        payload = rng.integers(0, 2, SS[w][1]*8 - 32)
        payloads.append(np.packbits(payload).tobytes())
        parts += [shaped(spread_burst(w, payload))*np.exp(2j*np.pi*rng.random()), np.zeros(4000 + int(rng.integers(0, 7)))]
    x = np.concatenate(parts)
    x = x*np.exp(2j*np.pi*cfo*np.arange(len(x))/FS)
    sigma = np.sqrt(10**(-(esn0 - 10*np.log10(SS[w][0]))/10)/2)
    return (x + sigma*(rng.normal(size=len(x)) + 1j*rng.normal(size=len(x)))).astype(np.complex64), payloads

# Es/N0 [dB] a symbol, found by the energy detector: it wants the chips near the noise (some +1 to +3 dB a chip), so the
# long factors run well above what their codes need
SPREAD_ESN0 = {1: 5.0, 4: 7.0, 8: 10.0, 13: 13.0, 19: 16.0}

@pytest.mark.parametrize("w", sorted(SS))
def test_spread_waveform(rng, w):
    x, payloads = spread_capture(rng, w, 3, SPREAD_ESN0[w], 900.0)
    msgs = receive(rp.profile.load("dvbrcs2/return_spread", waveform=w), x)
    assert [(m.crc_ok, m.payload) for m in msgs if m.kind == "frame"] == [(True, p) for p in payloads]

def test_spread_table_is_table_a2s_rows():
    t = rp.profile.table("dvbrcs2/ss_waveforms")
    assert [r["waveform"] for r in t.rows.values()] == list(range(1, 20))
    for w, (sf, nbytes, p, q, y, wp, pre, period, block, psum, nsym, total, uw) in SS.items():
        r = t.row({"waveform": w})
        assert (r["sf"], r["bytes"], r["p"], (r["q0"], r["q1"], r["q2"], r["q3"])) == (sf, nbytes, p, q)
        assert (format(r["y"], f"0{r['yp']}b"), format(r["w"], f"0{r['wp']}b")) == (y, wp)
        assert (r["pre"], r["period"], r["block"], r["pilots"], r["payload"], r["uw"]) == (pre, period, block, psum, nsym, int(uw, 16))
    chips = rp.sequence.load("dvbrcs2_ss").chips[0]
    assert "".join("+" if c > 0 else "-" for c in chips) == COVER

def test_spread_output_does_not_depend_on_the_blocks(rng):
    x, payloads = spread_capture(rng, 8, 3, 8.0, -700.0)
    cuts = [0, 0, 1, 2, 500, 501, 501] + sorted(rng.integers(502, len(x), 40).tolist()) + [len(x)]
    rx, msgs, stream = rp.profile.load("dvbrcs2/return_spread", waveform=8).rx(), [], None
    for i, (a, b) in enumerate(zip([0] + cuts, cuts)):
        d = rp.Data(x[a:b], Fs=FS, stream=stream, flush=(i == len(cuts) - 1))
        stream = d.stream
        d + rx
        msgs += rx.take_messages()
    assert [(m.crc_ok, m.payload) for m in msgs] == [(True, p) for p in payloads]

@pytest.mark.parametrize("w, esn0", [(1, 2.5), (13, 3.0), (19, 4.0)])
def test_spread_bursts_far_under_the_noise_on_a_plan(rng, w, esn0):
    """Gate "plan": the burst time plan says where bursts are, and the frame sync finds each by all its known chips
    (chip Es/N0 -0.5, -6 and -8 dB)"""
    slot = ((SS[w][11] + 400)//100*100)
    ticks = slot*54 # 27 MHz ticks a chip at 500 kBd
    plan = rp._config.load_obj("plan", "test/rcs2ss", {"base": "plan", "clock": 27e6,
        "tx_types": {"1": {"fields": {"waveform": w, "content": 4}}},
        "frame_types": {"1": {"duration": 3*ticks, "btu": {"duration": ticks, "bw": 700e3, "symbol_rate": 500e3},
                              "time_units": 3, "grid": [0], "sections": [[1, 0]]*3}},
        "sequences": {"0": {"start": 0, "duration": 3*ticks, "center": 0, "count": 0,
                            "frames": [{"type": 1, "start": 0, "offset": 0}]}}})
    x, payloads = np.zeros(6*slot*SPS + 8000, complex), []
    for k in range(6):
        payload = rng.integers(0, 2, SS[w][1]*8 - 32)
        payloads.append(np.packbits(payload).tobytes())
        s = shaped(spread_burst(w, payload))*np.exp(2j*np.pi*rng.random())
        at = k*slot*SPS + 400 - 12*SPS
        x[at:at + len(s)] += s
    x = x*np.exp(2j*np.pi*900*np.arange(len(x))/FS)
    sigma = np.sqrt(10**(-(esn0 - 10*np.log10(SS[w][0]))/10)/2)
    x = (x + sigma*(rng.normal(size=len(x)) + 1j*rng.normal(size=len(x)))).astype(np.complex64)
    rx = rp.profile.load("dvbrcs2/return_spread", waveform=w, gate="plan").rx()
    rx.burst.control(plan=plan, origin=-400/FS*27e6)
    rp.Data(x, Fs=FS, flush=True) + rx
    assert [(m.crc_ok, m.payload) for m in rx.take_messages()] == [(True, p) for p in payloads]


def _sent(p, bits):
    """The profile's transmitted burst of `bits`, given at the rate that makes it FS (none resampled)"""
    tx = p.tx()
    one = tx.make_post()(rp.Data(bits.astype(bool), Fs=1.0, sps=1, flush=True))
    rate = FS/one.Fs
    parts = [o for o in (tx(rp.Data(bits.astype(bool), Fs=rate, sps=1)), tx.flush()) if o is not None and len(o)]
    return np.concatenate([np.asarray(o.data) for o in parts])

def _alike(y, ref):
    """y holds ref, at one level and one phase (the standard leaves the first symbol's n of the pi/2 rotation open)"""
    if len(y) < len(ref):
        return False
    n = 1 << int(np.ceil(np.log2(len(y) + len(ref))))
    at = int(np.argmax(np.abs(np.fft.ifft(np.fft.fft(y, n)*np.conj(np.fft.fft(ref, n)))[:len(y) - len(ref) + 1])))
    seg = y[at:at + len(ref)]
    g = np.vdot(ref, seg)/np.vdot(ref, ref)
    return np.max(np.abs(seg/g - ref)) < 0.01*np.max(np.abs(ref))

@pytest.mark.parametrize("w", sorted(W))
def test_the_profile_transmits_the_texts_burst(rng, w):
    payload = rng.integers(0, 2, W[w][0]*8 - 32)
    assert _alike(_sent(rp.profile.load("dvbrcs2/return", waveform=w), payload), shaped(burst(w, payload)))

@pytest.mark.parametrize("w", sorted(SS))
def test_the_profile_transmits_the_texts_spread_burst(rng, w):
    payload = rng.integers(0, 2, SS[w][1]*8 - 32)
    p = rp.profile.load("dvbrcs2/return_spread", waveform=w)
    assert _alike(_sent(p, payload), shaped(spread_burst(w, payload)))


PLAN = {"period": 0.013, "slot": 0.00065, # (waveform 3 is 1.1 ms at 500 kBd, waveform 13 3.3 ms)
        "types": {"1": {"slots": 2, "offset": 1e-4, "fields": {"waveform": 3, "content": 4}},
                  "2": {"slots": 6, "offset": 1e-4, "fields": {"waveform": 13, "content": 4}}},
        "grids": [{"f": [-700e3, 700e3], "symbol_rate": 500e3, "bw": 700e3, "layout": ["1*10", "2*3"]}]}

@pytest.mark.parametrize("block", [1 << 15, 12345])
def test_reference_waveforms_on_a_burst_time_plan(rng, tmp_path, config_layer, block):
    """Two carriers, two waveforms: the plan places each burst on transmit and loads the profile for it, and on receive
    the origin is found from the bursts and each is decoded as what its slot holds"""
    d = tmp_path/"plan"/"test"
    d.mkdir(parents=True)
    (d/"rcs2.json").write_text(json.dumps(PLAN))
    config_layer(str(tmp_path))
    plan = rp.plan.load("test/rcs2")
    fs, ticks = 4e6, int(0.013*27e6)
    tx = rp.profile.load("dvbrcs2/return", Fs=fs, plan="test/rcs2").tx()
    parts, sent = [np.zeros(5000)], []
    for w in sorted(plan.windows(0, 4*ticks), key=lambda w: w.burst):
        size = rp.profile.load("dvbrcs2/return", waveform=plan.tx_types[w.tx_type].fields["waveform"]).params["bytes"]
        bits = rng.integers(0, 2, size*8 - 32).astype(bool)
        sent.append(np.packbits(bits).tobytes())
        out = tx(rp.Data(bits, sps=1), fields={"superframe": w.superframe, "frame": w.frame, "slot": w.slot})
        if out is not None:
            parts.append(np.asarray(out.data))
    parts += [np.asarray(tx.flush().data), np.zeros(8000)]
    x = np.concatenate(parts)
    x = (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    rx, got = rp.profile.load("dvbrcs2/return", Fs=fs, plan="test/rcs2").rx(), []
    for blk in rp.source.Memory(x, Fs=fs)(block):
        blk + rx
        got += [(m.payload, m.fields["burst"].get("tx_type")) for m in rx.take_messages() if m.crc_ok]
    assert sorted(p for p, _ in got) == sorted(sent)
    assert all(t == (1 if len(p) < 60 else 2) for p, t in got)
