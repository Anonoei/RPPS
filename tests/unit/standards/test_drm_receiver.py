"""DRM received (`drm/am`, `drm/plus`; ETSI ES 201 980 V4.2.1): the resource maps against the text's cell counts, and a
transmitter of mode B written here from clauses 6 to 8 (its own references, cell order, cell interleaver, energy
dispersal and CRCs; the multilevel channel code is the definitions', checked against annex J's bit counts in
test_drm.py) found, decoded and followed"""
import numpy as np
import pytest

import rpps as rp

# ---- the maps: tables 25, 41 to 45, 49 and 59

NSDC = {("a", o): n for o, n in enumerate([167, 190, 359, 405, 754, 846])}
NSDC.update({("b", o): n for o, n in enumerate([130, 150, 282, 322, 588, 662])})
NSDC.update({("c", 3): 288, ("c", 5): 607, ("d", 3): 152, ("d", 5): 332, ("e", 0): 936})
NMUX = {("a", o): n for o, n in enumerate([1259, 1422, 2632, 2959, 5464, 6118])}
NMUX.update({("b", o): n for o, n in enumerate([966, 1110, 2051, 2337, 4249, 4774])})
NMUX.update({("c", 3): 1844, ("c", 5): 3867, ("d", 3): 1226, ("d", 5): 2606, ("e", 0): 7460})
# Table 59: the carriers of power gain 4
EDGES = {("a", 0): [2, 6, 98, 102], ("a", 1): [2, 6, 110, 114], ("a", 2): [-102, -98, 98, 102],
         ("a", 3): [-114, -110, 110, 114], ("a", 4): [-98, -94, 310, 314], ("a", 5): [-110, -106, 346, 350],
         ("b", 0): [1, 3, 89, 91], ("b", 1): [1, 3, 101, 103], ("b", 2): [-91, -89, 89, 91],
         ("b", 3): [-103, -101, 101, 103], ("b", 4): [-87, -85, 277, 279], ("b", 5): [-99, -97, 309, 311],
         ("c", 3): [-69, -67, 67, 69], ("c", 5): [-67, -65, 211, 213], ("d", 3): [-44, -43, 43, 44],
         ("d", 5): [-43, -42, 134, 135], ("e", 0): [-106, -102, 102, 106]}

@pytest.mark.parametrize("mode, occupancy", NMUX)
def test_maps_hold_the_texts_cells(mode, occupancy):
    spf, frame_cells = (4, 244) if mode == "e" else (3, 65)
    load = lambda part: rp.symbol.load_map(f"drm/{mode}", occupancy=occupancy, part=part)
    assert load("fac").data_cells() == frame_cells
    assert load("sdc").data_cells() == NSDC[mode, occupancy]
    assert load("msc").data_cells() == spf*NMUX[mode, occupancy] # table 41 to 45: the useful cells
    p = load("pilots")
    assert p.pattern_period() == p.frame
    boosted = set()
    for s in range(p.frame):
        c = p.symbol(s)
        boosted |= set(p.active[np.flatnonzero(np.isclose(np.abs(c.values), 2.0))].tolist())
    assert sorted(boosted) == EDGES[mode, occupancy]

# ---- a mode B transmitter

N, CP, NS = 1024, 256, 15
KMIN, KMAX = [1, 1, -91, -103, -87, -99], [91, 103, 91, 103, 279, 311]
W = [[512, 0, 512, 0, 512], [0, 512, 0, 512, 0], [512, 0, 512, 0, 512]]
Z = [[0, 57, 164, 64, 12], [168, 255, 161, 106, 118], [25, 232, 132, 233, 38]]
FREQUENCY = {16: 331, 48: 651, 64: 555} # tables 51, 52
TIME = {14: 304, 16: 331, 18: 108, 20: 620, 24: 192, 26: 704, 32: 44, 36: 432, 42: 588, 44: 844, 48: 651, 49: 651, 50: 651,
        54: 460, 56: 460, 62: 944, 64: 555, 66: 940, 68: 428} # table 54
FAC = {2: [13, 25, 43, 55, 67], 3: [15, 27, 45, 57, 69], 4: [17, 29, 47, 59, 71], 5: [19, 31, 49, 61, 73],
       6: [9, 21, 33, 51, 63, 75], 7: [11, 23, 35, 53, 65, 77], 8: [13, 25, 37, 55, 67, 79], 9: [15, 27, 39, 57, 69, 81],
       10: [17, 29, 41, 59, 71, 83], 11: [19, 31, 43, 61, 73], 12: [21, 33, 45, 63, 75], 13: [23, 35, 47, 65, 77]} # table 63
RATES = {64: [["1/4", "1/2", "3/4"], ["1/3", "2/3", "4/5"], ["1/2", "3/4", "7/8"], ["2/3", "4/5", "8/9"]],
         16: [["1/3", "2/3"], ["1/2", "3/4"]]}
LCM = {64: [4, 15, 8, 45], 16: [3, 4]} # tables 30, 32

def references(s, occupancy):
    """The references of symbol s of a transmission frame: {carrier: cell}"""
    lo, hi = KMIN[occupancy], KMAX[occupancy]
    n, m = s % 3, s//3
    out = {}
    for k in range(lo, hi + 1):
        if k and (k - 1 - 2*n) % 6 == 0:
            p = (k - 1 - 2*n)//6
            theta = (4*Z[n][m] + p*W[n][m] + p*p*(1 + s)*12) % 1024
            gain = 2.0 if k in (lo, lo + 2, hi - 2, hi) else np.sqrt(2)
            out[k] = gain*np.exp(2j*np.pi*theta/1024)
    for k, theta in {**FREQUENCY, **(TIME if s == 0 else {})}.items():
        out[k] = np.sqrt(2)*np.exp(2j*np.pi*theta/1024)
    return out

def of(v, n):
    return [(v >> i) & 1 for i in range(n - 1, -1, -1)]

def crc(bits, poly, width):
    """Annex D: a register of ones, the data most significant bit first, inverted"""
    r = (1 << width) - 1
    for b in bits:
        top = (r >> (width - 1)) & 1
        r = (r << 1) & ((1 << width) - 1)
        if top ^ int(b):
            r ^= poly
    return of(r ^ ((1 << width) - 1), width)

def dispersal(bits):
    """7.2.2: x^9 + x^5 + 1 from all ones"""
    reg, out = [1]*9, []
    for b in bits:
        z = reg[8] ^ reg[4]
        out.append(int(b) ^ z)
        reg = [z] + reg[:-1]
    return np.array(out, bool)

def permutation(n, t):
    """7.3.3 / 7.6: the congruential permutation"""
    s = 1 << int(np.ceil(np.log2(n)))
    q = s//4 - 1
    out, v = [0], 0
    for _ in range(1, n):
        v = (t*v + q) % s
        while v >= n:
            v = (t*v + q) % s
        out.append(v)
    return np.array(out)

def cells(bits, ref, **args):
    m = rp.symbol.load_multilevel(ref, **args)
    assert m.data_bits == len(bits)
    return np.asarray((rp.Data(dispersal(bits)) * m).data)

def transmit(supers, rng, occupancy=3, msc_qam=64, sdc_qam=16, long=True, levels=(0, 1), streams=((120, 400),)):
    """(samples at 48 kHz, the multiplex frames sent as bytes, the SDC data field, a frame's bits)"""
    n_mux, n_sdc = NMUX["b", occupancy], NSDC["b", occupancy]
    X = sum(a for a, _ in streams)
    pa, pb = levels
    lcm = LCM[msc_qam][pa]
    total = sum(eval(r.replace("/", "./")) for r in RATES[msc_qam][pa])
    n_a = int(np.ceil(8*X/(2*lcm*total)))*lcm if X else 0
    msc = dict(ref=f"drm/{msc_qam}qam", n_a=n_a, n_b=n_mux - n_a, rates_a=RATES[msc_qam][pa], rates_b=RATES[msc_qam][pb])
    L = rp.symbol.load_multilevel(**msc).data_bits
    frames = [rng.integers(0, 2, L).astype(bool) for _ in range(3*supers)]
    z = [cells(f, **msc) for f in frames]
    D, P = (5 if long else 1), permutation(n_mux, 5)
    zero = np.zeros(n_mux, complex)
    interleaved = [np.array([(z[n - i % D] if n >= i % D else zero)[P[i]] for i in range(n_mux)]) for n in range(len(z))]
    # the SDC: the multiplex description, a label, padding
    mux = of(3*len(streams), 7) + [0] + of(0, 4) + of(pa, 2) + of(pb, 2)
    for a, b in streams:
        mux += of(a, 12) + of(b, 12)
    label = of(4, 7) + [0] + of(1, 4) + of(0, 4) + [int(x) for x in np.unpackbits(np.frombuffer(b"RPPS", np.uint8))]
    sdc_args = dict(ref=f"drm/{sdc_qam}qam", n_b=n_sdc, rates_b=["1/3", "2/3"] if sdc_qam == 16 else ["1/2"])
    L_sdc = rp.symbol.load_multilevel(**sdc_args).data_bits
    field = (mux + label)
    field = field + [0]*(8*((L_sdc - 20)//8) - len(field))
    afs = of(1, 4)
    block = afs + field + crc([0, 0, 0, 0] + afs + field, 0x1021, 16)
    block += [0]*(L_sdc - len(block))
    sdc = cells(np.array(block, bool), **sdc_args)
    symbols = []
    for sf in range(supers):
        stream = np.concatenate(interleaved[3*sf:3*sf + 3])
        useful, used, at_sdc = len(stream), 0, 0
        a = 1/np.sqrt(42 if msc_qam == 64 else 10)
        for frame in range(3):
            channel = ([0] + of(frame, 2) + [0] + of(occupancy, 3) + [0 if long else 1] + of(0 if msc_qam == 64 else 3, 2)
                       + [0 if sdc_qam == 16 else 1] + of(4, 4) + of(0, 3) + [0, 0])
            service = of(0xE1C238, 24) + of(0, 2) + [0] + of(5, 4) + [0] + of(10, 5) + [0] + [0]*6
            bits = channel + service + crc(channel + service, 0x1D, 8)
            fac = cells(np.array(bits, bool), "drm/4qam", n_b=65, rates_b=["3/5"], code="block/uep/drm_fac")
            at_fac = 0
            for s in range(NS):
                known = references(s, occupancy)
                grid = np.zeros(N, complex)
                for k in range(KMIN[occupancy], KMAX[occupancy] + 1):
                    if k == 0:
                        continue
                    if k in known:
                        v = known[k]
                    elif frame == 0 and s < 2:
                        v, at_sdc = sdc[at_sdc], at_sdc + 1
                    elif k in FAC.get(s, ()):
                        v, at_fac = fac[at_fac], at_fac + 1
                    elif used < useful:
                        v, used = stream[used], used + 1
                    else: # table 46's dummy cells
                        v, used = a*(1 + 1j if used == useful else 1 - 1j), used + 1
                    grid[k % N] = v
                x = np.fft.ifft(grid)*N/np.sqrt(KMAX[occupancy] - KMIN[occupancy])
                symbols.append(np.concatenate((x[-CP:], x)))
            assert at_fac == 65
        assert at_sdc == n_sdc and used >= useful
    packed = [bytes(np.packbits(f)) for f in frames]
    return np.concatenate(symbols).astype(np.complex64), packed, bytes(np.packbits(np.array(field, np.uint8))), L

def channel(x, rng, snr, offset, echoes=((0, 1), (11, 0.4j), (37, -0.2))):
    """Echoes, a carrier offset [Hz at 48 kHz] and noise, snr [dB] against the signal"""
    y = sum(g*np.concatenate((np.zeros(d), x[:len(x) - d])) for d, g in echoes)
    y = y*np.exp(2j*np.pi*offset/48000*np.arange(len(y)))
    sigma = np.sqrt(np.mean(np.abs(y)**2)/2*10**(-snr/10))
    return (y + sigma*(rng.normal(size=len(y)) + 1j*rng.normal(size=len(y)))).astype(np.complex64)

def receive(y, sizes=None, name="drm/am", Fs=48e3, **params):
    rx, stream, at, got = rp.profile.load(name, **params).rx(), None, 0, []
    for n in sizes or [len(y)]:
        d = rp.Data(y[at:at + n], Fs=Fs, sps=1, stream=stream, flush=at + n >= len(y))
        stream, at = d.stream, at + n
        rx(d)
        got += rx.take_messages()
    return rx, got

def keys(messages):
    return [(m.kind, m.sample, m.crc_ok, m.payload) for m in messages]

def check(got, frames, field, L, long):
    fac = [m for m in got if m.kind == "fac"]
    assert fac and all(m.crc_ok for m in fac)
    sdc = [m for m in got if m.kind == "sdc"]
    assert sdc and all(m.crc_ok and m.payload == field for m in sdc)
    entities = [m.fields["type"] for m in got if m.kind == "entity"]
    assert entities[:2] == [0, 1] and len(entities) == 2*len(sdc)
    msc = [m for m in got if m.kind == "msc"]
    assert all(m.bits == L for m in msc)
    fill = 4 if long else 0 # the frames a long interleaver is still filling
    sent = [m.payload for m in msc[fill:]]
    first = frames.index(sent[0])
    assert sent == frames[first:first + len(sent)]
    return first, len(sent)

@pytest.mark.kernels
@pytest.mark.parametrize("kw, snr, offset", [
    (dict(), 24, 87.3),
    (dict(occupancy=0, msc_qam=16, sdc_qam=4, long=False, levels=(0, 0), streams=((0, 100),)), 17, -61.0),
    (dict(occupancy=5, msc_qam=16, long=False, levels=(1, 0), streams=((60, 200), (30, 90))), 22, 12.0)])
def test_mode_b_found_and_decoded(kw, snr, offset):
    rng = np.random.default_rng(5)
    x, frames, field, L = transmit(8, rng, **kw)
    y = channel(x, rng, snr, offset)
    rx, got = receive(y)
    qam = {64: "64qam", 16: "16qam", 4: "4qam"}
    pa, pb = kw.get("levels", (0, 1))
    assert rx.found == dict(mode="b", occupancy=kw.get("occupancy", 3), msc_qam=qam[kw.get("msc_qam", 64)],
                            sdc_qam=qam[kw.get("sdc_qam", 16)], depth=5 if kw.get("long", True) else 1,
                            protection_a=pa, protection_b=pb, bytes_a=sum(a for a, _ in kw.get("streams", ((120, 400),))))
    fac = [m.fields for m in got if m.kind == "fac"]
    assert [f["service_id"] for f in fac] == [0xE1C238]*len(fac) and {f["identity"] for f in fac} == {0, 1, 2}
    first, count = check(got, frames, field, L, kw.get("long", True))
    assert first <= 3 and count >= len(frames) - 12
    if not kw:
        sizes, total = [], 0
        while total < len(y):
            sizes.append(int(rng.integers(0, 30000)))
            total += sizes[-1]
        _, again = receive(y, sizes + [0])
        assert keys(again) == keys(got)

@pytest.mark.kernels
def test_the_fac_and_sdc_drive_what_follows():
    """Given a wrong SDC mode, protection levels and part length, the FAC sets the SDC's and the SDC the MSC's"""
    rng = np.random.default_rng(6)
    x, frames, field, L = transmit(7, rng, long=False)
    wrong = dict(mode="b", occupancy=3, msc_qam="64qam", sdc_qam="4qam", depth=1, protection_a=2, protection_b=3, bytes_a=0)
    rx, got = receive(channel(x, rng, 25, 20.0), **wrong)
    assert not isinstance(rx, rp.profile.DetectRunner)
    sdc = [m for m in got if m.kind == "sdc" and m.crc_ok]
    msc = [m.payload for m in got if m.kind == "msc" and m.bits == L]
    assert sdc and len(msc) >= 9 and all(p in frames for p in msc)

# ---- every mode, transmitted from the maps (self-consistent: the maps are what is under test above)

def transmit_mapped(mode, occupancy, supers, rng):
    """A mode from its maps: (samples, the multiplex frames sent, a frame's bits, the sampling rate)"""
    e = mode == "e"
    spf, depth = (4, 6) if e else (3, 5)
    maps = {part: rp.symbol.load_map(f"drm/{mode}", occupancy=occupancy, part=part) for part in ("pilots", "fac", "sdc", "msc")}
    pilots = maps["pilots"]
    n_mux, nsdc = NMUX[mode, occupancy], maps["sdc"].frame
    msc = dict(ref="drm/16qam", n_b=n_mux, rates_b=["1/4", "4/7"] if e else ["1/2", "3/4"]) # protection level 1
    L = rp.symbol.load_multilevel(**msc).data_bits
    frames = [rng.integers(0, 2, L).astype(bool) for _ in range(spf*supers)]
    z = [cells(f, **msc) for f in frames]
    P, zero = permutation(n_mux, 5), np.zeros(n_mux, complex)
    mixed = [np.array([(z[n - i % depth] if n >= i % depth else zero)[P[i]] for i in range(n_mux)]) for n in range(len(z))]
    sdc_args = dict(ref="drm/4qam", n_b=NSDC[mode, occupancy], rates_b=["1/2"])
    L_sdc = rp.symbol.load_multilevel(**sdc_args).data_bits
    mux = of(3, 7) + [0] + of(0, 4) + of(0, 2) + of(1, 2) + of(0, 12) + of(500, 12)
    field = mux + [0]*(8*((L_sdc - 20)//8) - len(mux))
    block = of(0, 4) + field + crc([0]*8 + field, 0x1021, 16)
    sdc = cells(np.array(block + [0]*(L_sdc - len(block)), bool), **sdc_args)
    out = []
    for sf in range(supers):
        sources = {"sdc": list(sdc), "msc": list(np.concatenate(mixed[spf*sf:spf*sf + spf]))}
        for frame in range(spf):
            identity = 0 if frame == 0 else (2 if frame == spf - 1 else 1)
            channel_bits = ([0] + of(identity, 2) + [int(e)] + of(occupancy, 3) + [0] + of(0 if e else 3, 2) + [0 if e else 1]
                            + of(4, 4) + of(0, 3) + [frame % 2 if e else 0, 0])
            service = of(7, 24) + of(0, 20)
            body = channel_bits + service*(2 if e else 1)
            bits = body + crc(body + [0]*(4 if e else 0), 0x1D, 8)
            fac = list(cells(np.array(bits, bool), "drm/4qam", n_b=244 if e else 65, rates_b=["1/4" if e else "3/5"],
                             code="block/uep/drm_fac"))
            for s in range(pilots.frame):
                c = pilots.symbol(s)
                grid = np.zeros(pilots.n_fft, complex)
                grid[pilots.bins[c.pilots]] = c.values[c.pilots]
                def put(part, l, values):
                    m = maps[part]
                    at = m.symbol(l).data
                    take = min(len(at), len(values))
                    grid[m.bins[at[:take]]] = values[:take]
                    del values[:take]
                    return at[take:], m
                if frame == 0 and s < nsdc:
                    put("sdc", s, sources["sdc"])
                else:
                    rest, m = put("msc", frame*pilots.frame + s - nsdc, sources["msc"])
                    grid[m.bins[rest]] = (1 + 1j)/np.sqrt(10)
                put("fac", s, fac)
                x = np.fft.ifft(grid)*pilots.n_fft/np.sqrt(len(pilots.active))
                out.append(np.concatenate((x[-pilots.cp:], x)))
            assert not fac
        assert not sources["sdc"] and not sources["msc"]
    packed = [bytes(np.packbits(f)) for f in frames]
    return np.concatenate(out).astype(np.complex64), packed, L, 192e3 if e else 48e3

@pytest.mark.kernels
@pytest.mark.parametrize("mode, occupancy, supers", [("a", 3, 6), ("c", 3, 6), ("d", 5, 6), ("e", 0, 7)])
def test_every_mode_is_found(mode, occupancy, supers):
    rng = np.random.default_rng(9)
    x, frames, L, Fs = transmit_mapped(mode, occupancy, supers, rng)
    y = channel(x, rng, 24, 35.0, ((0, 1), (5, 0.3j)))
    rx, got = receive(y, name="drm/plus" if mode == "e" else "drm/am", Fs=Fs)
    assert rx.found["mode" if mode != "e" else "occupancy"] == (mode if mode != "e" else 0)
    assert rx.found["occupancy"] == occupancy and rx.found["msc_qam"] == "16qam" and rx.found["bytes_a"] == 0
    assert all(m.crc_ok for m in got if m.kind in ("fac", "sdc"))
    msc = [m.payload for m in got if m.kind == "msc" and m.bits == L]
    fill = 5 if mode == "e" else 4
    first = frames.index(msc[fill])
    assert msc[fill:] == frames[first:first + len(msc) - fill] and len(msc) - fill >= len(frames) - fill - 8
