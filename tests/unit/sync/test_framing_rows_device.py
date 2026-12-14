"""The stages after a decoder over rows of bits on a GPU, against the host operators, however the stream is cut: align,
Forney deinterleaver, Reed-Solomon, descrambler; then DVB-S from samples to its packets' bytes"""
import numpy as np
import pytest

import rpps as rp
from support.gpu import GPU, needs_gpu

CUTS = ((200_000,), (3000,), (1, 9000, 411))

def _run(stage, rows, cuts):
    """rows (a list of bit arrays) through a device stage in pieces of `cuts` bits, each row at its own pace"""
    at, got, i = [0]*len(rows), [[] for _ in rows], 0
    while True:
        size = cuts[i % len(cuts)]
        take = [rows[r][at[r]:at[r] + max(size - 37*r % size, 1)] for r in range(len(rows))]
        at, i = [a + len(t) for a, t in zip(at, take)], i + 1
        last = all(a >= len(r) for a, r in zip(at, rows))
        piece = np.zeros((len(rows), size), np.float32).view(np.uint32)
        for r, t in enumerate(take):
            piece[r, :len(t)] = t
        n = GPU.rows_of(np.zeros((len(rows), size), np.float32), [len(t) for t in take])
        n.data.dtype = np.dtype(np.uint32)
        GPU.write(n.data.buffer, piece)
        for r, y in enumerate(stage.push(n, flush=last).numpy()):
            got[r].append((y & 1).astype(bool))
        if last:
            return [np.concatenate(g) for g in got]

def _same(got, want):
    for r, (g, w) in enumerate(zip(got, want)):
        assert len(g) == len(w), (r, len(g), len(w))
        np.testing.assert_array_equal(g, w, err_msg=str(r))

def _packets(rng, n, lead=0, invert=False, broken=()):
    """Bits of `n` units of 204 bytes starting with the DVB sync bytes, `lead` random bits first; `broken`: units whose
    sync byte is wrong"""
    x = rng.integers(0, 256, (n, 204)).astype(np.uint8)
    x[:, 0] = np.where(np.arange(n) % 8 == 0, 0xB8, 0x47)
    x[list(broken), 0] = 0
    bits = np.concatenate((rng.integers(0, 2, lead), np.unpackbits(x.reshape(-1)))).astype(bool)
    return ~bits if invert else bits

@needs_gpu
@pytest.mark.parametrize("to_pattern", (False, True))
@pytest.mark.parametrize("cuts", CUTS)
def test_align_as_the_host(to_pattern, cuts):
    rng = np.random.default_rng(1)
    pattern = [0xB8] + [0x47]*7
    rows = [_packets(rng, 80, 5), _packets(rng, 80, 1000, invert=True),
            _packets(rng, 90, 77, broken=(30, 50, 51, 60, 61, 62, 63, 64)), # a miss, two, then the lock lost and found
            _packets(rng, 80, 3, broken=range(70, 80)), rng.integers(0, 2, 60_000).astype(bool)]
    host = rp.sync.Align(period=204, pattern=pattern, start="pattern" if to_pattern else "any")
    want = [np.asarray(rp.Data(r, flush=True) + host) for r in rows]
    stage = GPU.align_rows(len(rows), host._allowed, 204, 8, host.acquire, to_pattern=to_pattern, incap=max(cuts))
    _same(_run(stage, rows, cuts), want)

@needs_gpu
@pytest.mark.parametrize("cuts", CUTS)
def test_forney_as_the_host(cuts):
    rng, code = np.random.default_rng(2), rp.code.load("interleave/forney/12_17")
    rows = [rng.integers(0, 2, 204*8*n).astype(bool) for n in (40, 23, 3)]
    d = code.decoder
    want = [np.asarray(d._decode(r, state={})[0]) for r in rows]
    _same(_run(GPU.forney_rows(len(rows), d._undo, d.symbol, incap=max(cuts)), rows, cuts), want)

@needs_gpu
@pytest.mark.parametrize("cuts", CUTS)
def test_rs_as_the_host(cuts):
    rng, code = np.random.default_rng(3), rp.code.load("block/rs/204_188")
    d = code.decoder
    rows, want = [], []
    for words, wrong in ((30, 0), (20, 6), (12, 9)): # clean, corrected, beyond correcting
        sent = np.asarray(rp.Data(rng.integers(0, 2, words*188*8).astype(bool), flush=True)*code).reshape(words, 204*8)
        got = np.packbits(sent, axis=1)
        for w in range(words):
            got[w, rng.choice(204, wrong, replace=False)] ^= rng.integers(1, 256, wrong).astype(np.uint8)
        rows.append(np.unpackbits(got.reshape(-1)).astype(bool))
        want.append(np.asarray(rp.Data(rows[-1], flush=True)/code).astype(bool))
    stage = GPU.rs_rows(len(rows), d.gf.exp, d.gf.log, d.den, d.num, d.fcr, d.prim, incap=max(cuts))
    _same(_run(stage, rows, cuts), want)
    s = stage.states()
    assert s[:, 1].tolist() == [30, 20, 12] and s[0, 2] == 0 and s[1, 2] == 120 and s[2, 3] == 12

def _descrambler(op):
    """(zero, change) of an additive descrambler with frames: what a period of zeros and of ones become"""
    n = 8*op.frame["bytes"]
    zero = np.asarray(rp.Data(np.zeros(n, bool), flush=True)/op).astype(bool)
    one = np.asarray(rp.Data(np.ones(n, bool), flush=True)/op).astype(bool)
    return zero, zero ^ one

@needs_gpu
@pytest.mark.parametrize("cuts", CUTS)
def test_descrambler_as_the_host(cuts):
    rng = np.random.default_rng(4)
    op = [o for _, o in rp.profile.load("dvbs/qpsk").rx()][-1]
    rows = [rng.integers(0, 2, 188*8*n).astype(bool) for n in (40, 17, 1)]
    want = [np.asarray(rp.Data(r, flush=True)/op).astype(bool) for r in rows]
    _same(_run(GPU.scramble_rows(len(rows), *_descrambler(op), incap=max(cuts)), rows, cuts), want)

# ---- DVB-S, samples to bytes

def _dvbs(x, p, block):
    """Each row's bytes: the profile's receive steps as the device's stages, `block` samples a push"""
    ops = [o for _, o in p.rx()]
    matched, _, _, constellation, sync, code, align, forney, rs, frames, scramble = ops
    rows, n = x.shape
    dec = code.decoder
    masks = (dec.patterns.astype(np.int64) @ (1 << np.arange(dec.den)))[dec._pat]
    points, labels = np.asarray(constellation.points), constellation.labels().astype(bool)
    taps = np.asarray(matched.new_state(rp.Data(x[0, :1], Fs=4e6, sps=4).meta).taps)
    fir = GPU.fir_stream(rows, taps)
    timing = GPU.timing_rows(rows, 4, 8192, block=block)
    carrier = GPU.carrier_rows(rows, 4, np.pi, window=1024, incap=timing.cap)
    puncture = GPU.puncture_rows(rows, dec.prev, masks, dec.prev_in, dec.puncture, None, sync.rotations, period=sync.period,
                                 incap=carrier.cap*2, outcap=carrier.cap*2 + 64)
    viterbi = GPU.viterbi_rows(rows, dec.prev, masks, dec.prev_in, dec.puncture, None, incap=puncture.cap)
    packets = GPU.align_rows(rows, align._allowed, 204, 8, align.acquire, incap=viterbi.cap)
    d = forney.decoder
    deinterleave = GPU.forney_rows(rows, d._undo, d.symbol, incap=packets.cap)
    d = rs.decoder
    words = GPU.rs_rows(rows, d.gf.exp, d.gf.log, d.den, d.num, d.fcr, d.prim, incap=deinterleave.cap)
    framed = GPU.align_rows(rows, frames._allowed, 188, 8, frames.acquire, to_pattern=True, incap=words.cap)
    descramble = GPU.scramble_rows(rows, *_descrambler(scramble), incap=framed.cap)
    chain = (viterbi, packets, deinterleave, words, framed, descramble)
    got = [[] for _ in x]

    def take(soft, flush):
        bits = puncture.push(soft, flush)
        flush = flush and not puncture.backlog() # (the stream ends once nothing waits)
        for stage in chain:
            bits = stage.push(bits, flush)
        for r, y in enumerate(bits.numpy()):
            got[r].append((y & 1).astype(bool))
        return flush
    for a in range(0, n, block):
        take(GPU.demap_rows(carrier.push(timing.push(fir.push(x[:, a:a + block]))), points, labels), False)
    done = take(GPU.demap_rows(carrier.push(timing.push(None), True), points, labels), True)
    while not done:
        done = take(None, True)
    return [np.packbits(np.concatenate(g)) for g in got]

@needs_gpu
@pytest.mark.parametrize("block", (32768, 131072))
def test_dvbs_to_packets(block):
    # (its stages one by one: OerderMeyr's; MatTrack's is in test_matrack)
    rng, p = np.random.default_rng(6), rp.profile.load("dvbs/qpsk_3_4", sync={"timing": {"method": "oerder_meyr"}})
    sent, signals = [], []
    for esn0, offset in ((14, 1e-4), (10, -2e-4), (12, 0.0)):
        units = rng.integers(0, 256, (200, 188)).astype(np.uint8)
        units[:, 0] = 0x47
        y = np.asarray(p.tx()(rp.Data(units.tobytes(), Fs=1e6, sps=1, flush=True))).astype(np.complex128).reshape(-1)
        y *= np.exp(1j*(2*np.pi*offset*np.arange(len(y)) + 0.7))/np.sqrt(np.mean(np.abs(y)**2))
        noise = np.sqrt(4*10**(-esn0/10)/2)
        signals.append((y + noise*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))).astype(np.complex64))
        sent.append({u.tobytes() for u in units})
    n = min(len(s) for s in signals)
    got = _dvbs(np.stack([s[:n] for s in signals]), p, block)
    for r, out in enumerate(got):
        packets = [out[i:i + 188].tobytes() for i in range(0, len(out) - 187, 188)]
        right = sum(k in sent[r] for k in packets)
        assert len(packets) >= 150, (r, len(packets))
        assert right >= len(packets) - 16, (r, right, len(packets)) # (the deinterleaver's start-up: 11 packets of it)
