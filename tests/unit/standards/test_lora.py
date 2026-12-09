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

# ---- the explicit header: an encoder written here from gr-lora_sdr (header, add_crc, hamming_enc, interleaver)

def crc_nibbles(payload):
    crc = 0
    for byte in payload[:-2]:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021 if crc & 0x8000 else crc << 1) & 0xFFFF
    crc ^= payload[-1] ^ (payload[-2] << 8)
    return [crc & 15, crc >> 4 & 15, crc >> 8 & 15, crc >> 12]

def header_nibbles(length, cr, has_crc):
    h = [length >> 4, length & 15, (cr << 1) | has_crc]
    b = lambda i, m: int((h[i] & m) != 0)
    c4 = b(0, 8) ^ b(0, 4) ^ b(0, 2) ^ b(0, 1)
    c3 = b(0, 8) ^ b(1, 8) ^ b(1, 4) ^ b(1, 2) ^ b(2, 1)
    c2 = b(0, 4) ^ b(1, 8) ^ b(1, 1) ^ b(2, 8) ^ b(2, 2)
    c1 = b(0, 2) ^ b(1, 4) ^ b(1, 1) ^ b(2, 4) ^ b(2, 2) ^ b(2, 1)
    c0 = b(0, 1) ^ b(1, 2) ^ b(2, 8) ^ b(2, 4) ^ b(2, 2) ^ b(2, 1)
    return h + [c4, c3 << 3 | c2 << 2 | c1 << 1 | c0]

def codeword(nibble, cr):
    d = [(nibble >> i) & 1 for i in range(4)]
    if cr == 1:
        return d + [d[0] ^ d[1] ^ d[2] ^ d[3]]
    return (d + [d[0] ^ d[1] ^ d[2], d[1] ^ d[2] ^ d[3], d[0] ^ d[1] ^ d[3], d[0] ^ d[2] ^ d[3]])[:4 + cr]

def explicit_symbols(payload, sf, cr, has_crc, ldro):
    white = [b ^ w for b, w in zip(payload, whitening(len(payload)))]
    nibbles = header_nibbles(len(payload), cr, has_crc) + [v for b in white for v in (b & 15, b >> 4)]
    if has_crc:
        nibbles += crc_nibbles(list(payload))
    out, at, first = [], 0, True
    while at < len(nibbles):
        reduced = first or ldro
        s, k = sf - 2*reduced, 4 if first else cr
        words = [codeword(n, k) for n in nibbles[at:at + s]]
        words += [[0]*(4 + k)]*(s - len(words))
        at += s
        for i in range(4 + k):
            bits = [words[(i - j - 1) % s][i] for j in range(s)]
            if reduced:
                bits += [sum(bits) % 2, 0]
            v = int("".join(map(str, bits)), 2)
            gray, shift = v, 1
            while v >> shift:
                gray ^= v >> shift
                shift += 1
            out.append((gray + 1) % (1 << sf))
        first = False
    return out

def explicit_capture(seed, sf, length, cr, has_crc, ldro, snr=20.0):
    rng = np.random.default_rng(seed)
    payload = bytes(rng.integers(0, 256, length).tolist())
    up = symbol(0, sf)
    head = [up]*8 + [symbol(8, sf), symbol(16, sf), up.conj(), up.conj(), up[:len(up)//4].conj()]
    w = np.concatenate(head + [symbol(s, sf) for s in explicit_symbols(payload, sf, cr, has_crc, ldro)] + [np.zeros(64)])
    n = 300 + len(w) + 80*(1 << sf) # (the search reads `max_length` bytes of frame: noise to fill it)
    x = 10**(-snr/20)*(rng.standard_normal(n) + 1j*rng.standard_normal(n))/np.sqrt(2)
    x[300:300 + len(w)] += w
    return x.astype(np.complex64), payload

def receive_explicit(x, sf, cuts=None, **params):
    rx, st, messages, i = rp.profile.load("lora/explicit", sf=sf, **params).rx(), None, [], 0
    sizes = [len(x)] if cuts is None else [cuts]*(len(x)//cuts) + [len(x) % cuts]
    for k, n in enumerate(sizes):
        d = rp.Data(x[i:i + n], Fs=BW, stream=st, flush=k == len(sizes) - 1)
        st, i = d.stream, i + n
        rx(d)
        messages += rx.take_messages()
    return messages

@pytest.mark.parametrize("sf, cr, has_crc, ldro, length", [(7, 4, 1, 0, 16), (7, 1, 0, 0, 9), (8, 2, 1, 0, 12), (9, 3, 1, 0, 20),
                                                        (7, 4, 1, 1, 10), (10, 4, 0, 1, 7),
                                                        pytest.param(12, 1, 1, 0, 6, marks=pytest.mark.slow)])
def test_explicit_frames(sf, cr, has_crc, ldro, length):
    x, payload = explicit_capture(sf*100 + cr, sf, length, cr, has_crc, ldro)
    got = receive_explicit(x, sf, ldro=ldro, max_length=24)
    assert [m.payload for m in got if m.payload is not None and len(m.payload)] == [payload], got

def test_explicit_in_blocks_and_noise():
    """Cut anywhere, the frames come out the same; in noise 10 dB below the signal (SF7) the header and payload hold"""
    x, payload = explicit_capture(5, 7, 14, 2, 1, 0)
    a = receive_explicit(x, 7, max_length=24)
    b = receive_explicit(x, 7, cuts=777, max_length=24)
    assert [m.payload for m in a] == [payload] == [m.payload for m in b]
    good = 0
    for seed in range(4):
        y, payload = explicit_capture(seed, 7, 14, 4, 1, 0, snr=-4.0)
        good += [m.payload for m in receive_explicit(y, 7, max_length=24) if m.crc_ok] == [payload]
    assert good >= 3

def test_a_corrupt_payload_fails_its_crc():
    """Two symbols of one block wrong: two bit errors in each codeword, past what 4/8 corrects"""
    x, payload = explicit_capture(9, 7, 12, 4, 1, 0)
    syms = explicit_symbols(payload, 7, 4, 1, 0)
    w = x.copy()
    for k in (9, 10):
        at = 300 + 1568 + 128*k
        w[at:at + 128] += symbol((syms[k] + 37) % 128, 7) - symbol(syms[k], 7)
    got = receive_explicit(w, 7, max_length=24)
    assert got and not any(m.crc_ok and m.payload == payload for m in got)

@pytest.mark.parametrize("noise", [1e-1, 1e-2, 1e-4])
def test_a_clean_frame_is_found_where_it_starts(noise):
    """At a high SNR a frame fills its search window with correlation energy, raising that window's level: a partial
    match in the quieter window before it (4 symbols early) must not win over it"""
    rng = np.random.default_rng(3)
    payload = bytes(rng.integers(0, 256, 16).tolist())
    bits = np.unpackbits(np.frombuffer(payload, np.uint8)).astype(bool)
    y = np.asarray(rp.profile.load("lora/implicit").tx()(rp.Data(bits, Fs=BW, sps=1, flush=True), flush=True).data)
    x = np.concatenate((np.zeros(2048), y, np.zeros(2048)))
    x = x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    got = receive(x.astype(np.complex64), 7)
    assert [(m.payload, m.sample) for m in got] == [(payload, 2048 + 1567)]
