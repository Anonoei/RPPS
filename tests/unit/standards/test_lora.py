"""The LoRa-like chirp profile (implicit header, low data rate optimization, coding rate 4/8) against an encoder written
here from gr-lora_sdr (modulate, whitening, hamming_enc, interleaver, gray_demap)"""
import numpy as np
import pytest

import rpps as rp

BW = 125e3

def whitening(n):
    state, out = 0xFF, []
    for _ in range(n):
        out.append(state)
        state = ((state << 1) | (bin(state & 0xB8).count("1") & 1)) & 0xFF
    return out

def symbols(payload, sf):
    nibbles = [v for b, w in zip(payload, whitening(len(payload))) for v in ((b ^ w) & 15, (b ^ w) >> 4)]
    words = []
    for n in nibbles:
        d = [(n >> i) & 1 for i in range(4)]
        words.append(d + [d[0] ^ d[1] ^ d[2], d[1] ^ d[2] ^ d[3], d[0] ^ d[1] ^ d[3], d[0] ^ d[2] ^ d[3]])
    k = sf - 2
    words += [[0]*8]*(-len(words) % k)
    out = []
    for b in range(0, len(words), k):
        for i in range(8):
            bits = [words[b + (i - j - 1) % k][i] for j in range(k)]
            v = int("".join(map(str, bits + [sum(bits) % 2, 0])), 2)
            gray, shift = v, 1
            while v >> shift:
                gray ^= v >> shift
                shift += 1
            out.append((gray + 1) % (1 << sf))
    return out

def symbol(value, sf):
    N = 1 << sf
    n = np.arange(N)
    fold = np.where(n < N - value, 0.5, 1.5)
    return np.exp(2j*np.pi*(n*n/(2*N) + (value/N - fold)*n))

def frame(payload, sf, sync=0x12):
    up = symbol(0, sf)
    head = [up]*8 + [symbol((sync >> 4) << 3, sf), symbol((sync & 15) << 3, sf), up.conj(), up.conj(), up[:len(up)//4].conj()]
    return np.concatenate(head + [symbol(s, sf) for s in symbols(payload, sf)])

def capture(seed, sf, snr, length=16):
    """A frame at a random time (a fraction of a sample too) and carrier offset (+-8 kHz) in noise `snr` dB below it"""
    rng = np.random.default_rng(seed)
    payload = bytes(rng.integers(0, 256, length).tolist())
    w = np.concatenate((frame(payload, sf), np.zeros(64)))
    N = 1 << sf
    start = rng.uniform(100, 6*N)
    whole = int(start)
    w = np.fft.ifft(np.fft.fft(w)*np.exp(-2j*np.pi*np.fft.fftfreq(len(w))*(start - whole)))
    cfo = rng.uniform(-8000, 8000)
    n = whole + len(w) + 4*N
    x = 10**(-snr/20)*(rng.standard_normal(n) + 1j*rng.standard_normal(n))/np.sqrt(2)
    x[whole:whole + len(w)] += w*np.exp(1j*(2*np.pi*cfo*np.arange(len(w))/BW + rng.uniform(0, 6)))
    return x.astype(np.complex64), payload, start, cfo

def receive(x, sf, cuts=None, **params):
    rx, st, messages, i = rp.profile.load("lora/implicit", sf=sf, **params).rx(), None, [], 0
    sizes = [len(x)] if cuts is None else [cuts]*(len(x)//cuts) + [len(x) % cuts]
    for k, n in enumerate(sizes):
        d = rp.Data(x[i:i + n], Fs=BW, stream=st, flush=k == len(sizes) - 1)
        st, i = d.stream, i + n
        rx(d)
        messages += rx.take_messages()
    return messages

def test_whitening_matches_the_table():
    first = [0xFF, 0xFE, 0xFC, 0xF8, 0xF0, 0xE1, 0xC2, 0x85, 0x0B, 0x17, 0x2F, 0x5E, 0xBC, 0x78, 0xF1, 0xE3] # tables.h
    assert whitening(16) == first
    bits = rp.sequence.load("lora_whiten").bits(255*8)
    assert np.array_equal(np.packbits(bits, bitorder="little"), whitening(255))

@pytest.mark.parametrize("sf, snr", [(7, -8.0), (9, -13.0)])
def test_frames_in_noise(sf, snr):
    """SNR in the bandwidth: SF7 -8 dB (20 of 20 seeds measured at -9, 17 of 20 at -11), SF9 -13 dB"""
    good = 0
    for seed in range(4 if sf > 7 else 8):
        x, payload, start, cfo = capture(seed, sf, snr)
        msgs = receive(x, sf)
        hit = [m for m in msgs if m.payload == payload]
        good += bool(hit)
        for m in hit:
            d = m.fields["detection"]
            bin_ = BW/(1 << sf)
            assert abs(d["start"] - start) < 2 and abs((d["freq"] - cfo)/bin_ - (d["start"] - start)) < 0.3
    assert good >= (4 if sf > 7 else 7)

def test_blocks_and_lengths():
    for length in (5, 33):
        x, payload, _, _ = capture(length, 7, 0.0, length)
        a = receive(x, 7, length=length)
        b = receive(x, 7, cuts=511, length=length)
        assert [m.payload for m in a] == [payload] and [(m.sample, m.payload) for m in b] == [(m.sample, m.payload) for m in a]

def test_transmit():
    """The transmit side's symbols are the reference's (each to a phase), and the receiver takes them back"""
    rng = np.random.default_rng(0)
    payload = bytes(rng.integers(0, 256, 16).tolist())
    bits = np.unpackbits(np.frombuffer(payload, np.uint8)).astype(bool)
    tx = rp.profile.load("lora/implicit").tx()
    out = tx(rp.Data(bits, Fs=BW, sps=1, flush=True), at=0.002, flush=True)
    ref, y, start = frame(payload, 7), np.asarray(out.data), int(round(0.002*BW))
    assert out.Fs == BW
    whole = len(ref) - 12*128 - 32 # The data symbols, after 12.25 of preamble
    got = y[start + 1568:start + 1568 + whole//128*128].reshape(-1, 128)
    want = ref[1568:1568 + got.size].reshape(-1, 128)
    assert np.abs(np.sum(got*want.conj(), axis=1)).min() > 127.9
    x = np.concatenate((y, np.zeros(600))) + 0.1*(rng.standard_normal(len(y) + 600) + 1j*rng.standard_normal(len(y) + 600))
    assert [m.payload for m in receive(x.astype(np.complex64), 7)] == [payload]
