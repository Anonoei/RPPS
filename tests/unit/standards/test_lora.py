"""The LoRa chirp profiles (implicit header: low data rate optimization, coding rate 4/8; explicit header) against an
encoder written from gr-lora_sdr (tests/support/lora.py)"""
import numpy as np
import pytest

import rpps as rp
from support.lora import explicit_frame, explicit_symbols, frame, symbol, whitening

BW = 125e3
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

# ---- the explicit header

def explicit_capture(seed, sf, length, cr, has_crc, ldro, snr=20.0):
    rng = np.random.default_rng(seed)
    payload = bytes(rng.integers(0, 256, length).tolist())
    w = np.concatenate((explicit_frame(payload, sf, cr, has_crc, ldro), np.zeros(64)))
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

def test_explicit_in_pieces_of_any_size(monkeypatch):
    """The header's coding rate arrives after the payload was decoded at another: the frame comes out whether the re-run
    runs its pieces (settings.runner.WHOLE 0) or the burst whole, header and payload together"""
    x, payload = explicit_capture(8, 7, 12, 1, 1, 0)
    for whole, segment in ((0, 1024), (0, 1 << 16), (1 << 16, 1024)):
        monkeypatch.setattr(rp.profile.settings.runner, "WHOLE", whole)
        monkeypatch.setattr(rp.profile.settings.runner, "MIN_SEGMENT", segment)
        got = receive_explicit(x, 7, max_length=24)
        assert [m.payload for m in got] == [payload], (whole, segment, got)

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

@pytest.mark.parametrize("sf", [5, 6])
def test_spreading_factors_below_seven(sf):
    """gr-lora_sdr's chain as it stands at SF5 and SF6 (an SX126x frames these differently): received, and sent the same"""
    good = 0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        payload = bytes(rng.integers(0, 256, 12).tolist())
        w = frame(payload, sf)
        x = 0.05*(rng.standard_normal(len(w) + 1200) + 1j*rng.standard_normal(len(w) + 1200))
        x[400:400 + len(w)] += w
        msgs = receive(x.astype(np.complex64), sf, length=12, freq=500)
        good += [m.payload for m in msgs] == [payload]
    assert good == 6
    bits = np.unpackbits(np.frombuffer(payload, np.uint8)).astype(bool)
    y = np.asarray(rp.profile.load("lora/implicit", sf=sf, length=12).tx()(rp.Data(bits, Fs=BW, sps=1, flush=True), at=0.002, flush=True).data)
    N = 1 << sf
    lead, start = 12*N + N//4, int(round(0.002*BW))
    whole = (len(w) - lead)//N*N
    got = y[start + lead:start + lead + whole].reshape(-1, N)
    want = w[lead:lead + whole].reshape(-1, N)
    assert np.abs(np.sum(got*want.conj(), axis=1)).min() > 0.999*N
