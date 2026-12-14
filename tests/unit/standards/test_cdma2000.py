"""cdma2000 Sync Channel (profile/cdma2000/sync) against a base station built here from 3GPP2 C.S0002-E 3.1.3 and C.S0004-E 2.1.1.5: the
pilot and the Sync Channel (32-bit frames, K=9 rate 1/2 code never reset, each code symbol twice, 128-symbol bit-reversal interleaver, Walsh 32
four times a symbol, the pilot PN sequence), the baseband filter at four samples a chip, a carrier offset and noise"""
import functools

import numpy as np
import pytest

import rpps as rp

FS, SPS = 4.9152e6, 4
H = rp.signal.filters.load("fir/taps/cdma2000_baseband")

def pn(recursion, n=2**15 - 1):
    """i(n) = sum of i(n - k) for the k of `recursion`, from the fourteen zeros and a 1; the zero that makes the run fifteen, and chip 0 the 1 after it"""
    x = [0]*14 + [1]
    while len(x) < n + 14:
        x.append(sum(x[len(x) - k] for k in recursion) % 2)
    chips = np.array(x[14:14 + n] + [0])
    return 1 - 2*chips

@functools.lru_cache(maxsize=None)
def pilot_pn():
    return pn((15, 10, 8, 7, 6, 2)) + 1j*pn((15, 12, 11, 10, 9, 5, 4, 3))

def bits_of(v, n):
    return [(v >> (n - 1 - i)) & 1 for i in range(n)]

def crc30(bits):
    reg = 2**30 - 1
    for b in bits:
        top = ((reg >> 29) & 1) ^ b
        reg = (reg << 1) & (2**30 - 1)
        if top:
            reg ^= 0x2030B9C7
    return bits_of(reg ^ (2**30 - 1), 30)

def capsule(rng, rest=5):
    f = [(1, 8), (12, 8), (int(rng.integers(0, 64)), 8), (int(rng.integers(0, 2**15)), 15), (int(rng.integers(0, 2**16)), 16),
         (int(rng.integers(0, 512)), 9), (int(rng.integers(0, 2**42)), 42), (int(rng.integers(0, 2**36)), 36), (18, 8), (34, 6), (0, 1),
         (0, 2), (283, 11), (283, 11)]
    msg = [b for v, n in f for b in bits_of(v, n)] + [int(b) for b in rng.integers(0, 2, rest)]
    body = bits_of((8 + len(msg) + 30)//8, 8) + msg
    return body + crc30(body), f

def frames(n, rng):
    """32-bit frames: a start-of-message bit, then 31 bits of a capsule, padded to a superframe's end (three frames:
    a capsule begins only in a superframe's first, C.S0004-E 2.1.1.4)"""
    out, sent = [], []
    while len(out) < n:
        cap, f = capsule(rng)
        sent.append(f)
        cap += [0]*(-len(cap) % 93)
        out += [[int(i == 0)] + cap[i:i + 31] for i in range(0, len(cap), 31)]
    return out[:n], sent

def conv(bits):
    reg, out = 0, []
    for b in bits:
        reg = (reg >> 1) | (b << 8)
        out += [bin(reg & g).count("1") & 1 for g in (0o753, 0o561)]
    return np.array(out)

def station(n_frames, rng, snr=20, cfo=0.0):
    fr, sent = frames(n_frames, rng)
    coded = conv([b for f in fr for b in f]).reshape(n_frames, 64)
    walsh = np.tile([1]*32 + [-1]*32, 4)
    order = [int(format(j, "07b")[::-1], 2) for j in range(128)]
    sync = np.concatenate([np.repeat(1 - 2.0*np.repeat(c, 2)[order], 256)*np.tile(walsh, 128) for c in coded])
    chips = (np.tile(pilot_pn(), n_frames) + 0.6*sync*np.tile(pilot_pn(), n_frames))
    x = np.zeros(len(chips)*SPS, complex)
    x[::SPS] = chips
    y = np.convolve(x, H.taps(FS, SPS))[:len(x)]
    y = y/np.sqrt(np.mean(np.abs(y)**2))*np.exp(2j*np.pi*cfo/FS*np.arange(len(y)))
    sd = 10**(-snr/20)/np.sqrt(2)
    return sent, (y + sd*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))).astype(np.complex64)

def receive(y, cuts=None):
    run = rp.profile.load("cdma2000/sync").rx()
    stream, at, got = None, 0, []
    for n in cuts if cuts is not None else [len(y)]:
        d = rp.Data(y[at:at + n], Fs=FS, sps=SPS, flush=at + n >= len(y), stream=stream)
        stream, at = d.stream, at + n
        run(d)
        got += run.take_messages()
        if at >= len(y):
            break
    return [m for m in got if m.crc_ok]

def check(got, sent):
    names = ("msg_type", "p_rev", "min_p_rev", "sid", "nid", "pilot_pn", "lc_state", "sys_time", "lp_sec", "ltm_off", "daylt", "prat", "cdma_freq", "ext_cdma_freq")
    want = [dict(zip(names, (v for v, _ in f))) for f in sent]
    for m in got:
        p = {k: m.fields["payload"][k] for k in names}
        assert p in want, p

def test_the_pilot_pn_sequence_is_the_standards():
    assert np.array_equal(rp.sequence.load("cdma2000_pn").symbols, pilot_pn())
    c = pilot_pn()
    assert np.all(np.real(c)[-15:] == 1) and np.real(c[0]) == -1 # the run of fifteen zeros, then the 1 that starts the period
    assert np.sum(np.real(c) < 0) == 2**14 # (the m-sequence has 2^14 ones)

def test_the_sync_message_is_read():
    sent, y = station(40, np.random.default_rng(4))
    got = receive(y)
    assert len(got) >= 3
    check(got, sent)

@pytest.mark.parametrize("fields", [{"cfo": 4000.0}, {"cfo": -5000.0}, {"snr": 0}])
def test_offsets_and_noise(fields):
    sent, y = station(40, np.random.default_rng(5), **fields)
    got = receive(y)
    assert len(got) >= 3
    check(got, sent)

def test_a_start_in_the_middle_of_a_frame():
    sent, y = station(44, np.random.default_rng(6))
    got = receive(y[int(3.5*32768*SPS) + 5:])
    assert len(got) >= 2
    check(got, sent)

def test_any_block_cut():
    sent, y = station(40, np.random.default_rng(7))
    got = receive(y, cuts=[100003]*(len(y)//100003 + 1))
    assert len(got) >= 3
    check(got, sent)

def test_the_transmit_side_sends_the_pilot_through_the_baseband_filter():
    """The frame step's pilot (the PN, Walsh 0) beside what it is given, from the stream's start, in any block cut; the
    shape step puts the chips through the baseband filter at four samples a chip, as the station built here does"""
    steps = {s.id: s.tx[0][1] for s in rp.profile.load("cdma2000/sync").steps if s.id in ("frame", "baseband")}
    n, stream, out = 40000, None, []
    for a, b in [(0, 1000), (1000, 1000), (1000, 33000), (33000, n)]:
        d = rp.Data(np.zeros(b - a, np.complex64), Fs=1.2288e6, sps=1, stream=stream, flush=b == n)
        stream = d.stream
        out.append(np.asarray((d + steps["frame"]).data))
    chips = np.concatenate(out)
    assert np.allclose(chips, 10**(9/20)*np.resize(pilot_pn(), n), atol=1e-5)
    y = np.asarray((rp.Data(chips, Fs=1.2288e6, sps=1, flush=True) + steps["baseband"]).data)
    x = np.zeros(n*SPS, complex)
    x[::SPS] = chips
    want = np.convolve(x, H.taps(FS, SPS))[:len(x)]
    k = int(np.argmax(np.abs(np.correlate(y[:4000], want[:2000], "valid")))) # (the shape's own delay)
    assert np.allclose(y[k:k + len(want) - 200]/np.vdot(want[:4000], y[k:k + 4000])*np.vdot(want[:4000], want[:4000]),
                       want[:len(want) - 200], atol=1e-3)

def test_the_transmitter_sends_capsules_on_superframes_with_their_start_bits():
    """Each message a call: MSG_LENGTH worked out, the CRC-30 added, padded to a superframe, the first frame's
    start-of-message bit 1 (C.S0004-E 3.1.2.4.1.2); read back by those bits, every message"""
    rng = np.random.default_rng(8)
    caps = [capsule(rng) for _ in range(3)]
    tx, stream, parts = rp.profile.load("cdma2000/sync").tx(), None, []
    for k, (cap, _) in enumerate(caps):
        d = rp.Data(np.array(cap[8:-30], bool), Fs=1200.0, sps=1, flush=k == len(caps) - 1, stream=stream)
        stream = d.stream
        parts.append(np.asarray(tx(d).data))
    y = np.concatenate(parts)
    y = np.concatenate((np.zeros(SPS*32768, np.complex64), y/np.sqrt(np.mean(np.abs(y)**2)))) # (a lead to find it in)
    got = receive(y)
    assert len(got) == 3
    check(got, [f for _, f in caps])
    assert [m.fields["msg_length"] for m in got] == [len(c)//8 for c, _ in caps]
