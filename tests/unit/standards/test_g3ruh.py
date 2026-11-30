"""AX.25 at 9600 bit/s with the G3RUH modem, from its definitions: the profile's transmit side back through its receiver,
and a modulator written here (HDLC, then NRZI, then the scrambler 1 + x^12 + x^17, Nyquist shaping, direct FM)"""
import numpy as np
import pytest

import rpps as rp

FS = 48000.0

def fcs(data):
    c = 0xFFFF
    for b in data:
        c ^= b
        for _ in range(8):
            c = (c >> 1) ^ 0x8408 if c & 1 else c >> 1
    return c ^ 0xFFFF

FLAG = [0, 1, 1, 1, 1, 1, 1, 0]

def line_bits(frames, lead=40, between=8):
    """The bits as keyed, in Dire Wolf's order (hdlc_send.c, gen_tone.c): stuffed HDLC, NRZI, then each bit XOR the bits
    sent 12 and 17 before"""
    bits = FLAG*lead
    for frame in frames:
        ones = 0
        for b in ((byte >> i) & 1 for byte in frame + fcs(frame).to_bytes(2, "little") for i in range(8)):
            bits.append(b)
            ones = ones + 1 if b else 0
            if ones == 5:
                bits.append(0)
                ones = 0
        bits += FLAG*between
    level, sent = 0, []
    for b in bits:
        level ^= 1 - b
        sent.append(level ^ (sent[-12] if len(sent) >= 12 else 0) ^ (sent[-17] if len(sent) >= 17 else 0))
    return np.array(sent)

def modulate(frames, deviation=3000.0):
    n = 40 # samples per bit while shaping (8 times the output's 5)
    sym = 2.0*line_bits(frames) - 1
    x = np.zeros(len(sym)*n)
    x[n//2::n] = sym
    t = np.arange(-8*n, 8*n + 1)/n
    den = 1 - t**2 # raised cosine, roll-off 0.5
    h = np.where(np.abs(den) < 1e-9, np.pi/4*np.sinc(1.0), np.sinc(t)*np.cos(np.pi*0.5*t)/np.where(den == 0, 1, den))
    f = np.convolve(x, h, "same")
    return np.exp(2j*np.pi*deviation*np.cumsum(f)/(8*FS))[::8]

def channel(x, rng, esn0=None, cfo=0.0):
    x = np.concatenate((np.zeros(int(rng.integers(300, 900))), x, np.zeros(900)))
    x = np.fft.ifft(np.fft.fft(x)*np.exp(-2j*np.pi*np.fft.fftfreq(len(x))*rng.uniform(0, 1)))
    x = x*np.exp(1j*(2*np.pi*cfo/FS*np.arange(len(x)) + rng.uniform(0, 2*np.pi)))
    sigma = 1e-3 if esn0 is None else np.sqrt(5/10**(esn0/10)/2)
    return (x + sigma*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, cuts=None):
    rx, st, msgs, i = rp.profile.load("ax25/g3ruh9600").rx(), None, [], 0
    cuts = cuts or [len(x)]
    for k, n in enumerate(cuts):
        d = rp.Data(x[i:i + n], Fs=FS, sps=5, stream=st, flush=k == len(cuts) - 1)
        st, i = d.stream, i + n
        rx(d)
        msgs += rx.take_messages()
    return [bytes(m.payload) for m in msgs if m.crc_ok], msgs

def ui_frame(info, source="N0CALL", dest="APRS"):
    """An AX.25 UI frame without its FCS: addresses (callsigns shifted left a bit), control 0x03, PID 0xF0"""
    def address(call, last):
        return bytes(ord(c) << 1 for c in call.ljust(6)) + bytes([0x60 | last])
    return address(dest, 0) + address(source, 1) + b"\x03\xf0" + info

def random_frames(rng, n):
    return [ui_frame(bytes(rng.integers(0, 256, int(rng.integers(10, 90))).astype(np.uint8))) for _ in range(n)]

def test_linked():
    assert any(s["profile"] == "ax25/g3ruh9600" for s in rp.analysis.catalogue.systems() if s.get("profile"))

def test_scrambler_definition_is_the_modem_s():
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, 500)
    sent = []
    for b in bits:
        sent.append(b ^ (sent[-12] if len(sent) >= 12 else 1) ^ (sent[-17] if len(sent) >= 17 else 1)) # the seed: ones
    d = rp.Data(np.array(sent, bool)) / rp.code.scram.load("feedthrough/g3ruh")
    assert np.array_equal(np.asarray(d.data)[17:], bits[17:].astype(bool))

def test_frames_and_addresses():
    frame = ui_frame(b"!4903.50N/07201.75W-Test")
    got, msgs = receive(channel(modulate([frame]), np.random.default_rng(2), esn0=25))
    assert got == [frame]
    f = msgs[0].fields["payload"]
    assert [a["call"] for a in f["addresses"]] == ["APRS", "N0CALL"] and f["pid"] == 240

@pytest.mark.parametrize("cfo", [-2000.0, 0.0, 1000.0, 2000.0])
def test_noise_carrier_offset_and_timing(cfo):
    """Over 60 seeds of 6 frames every frame passed at 15 dB Es/N0 with offsets to 2 kHz (13 dB: 99.7 %, 11 dB: 84 %)"""
    for seed in range(3):
        rng = np.random.default_rng(10 + seed)
        frames = random_frames(rng, 6)
        got, _ = receive(channel(modulate(frames), rng, esn0=15, cfo=cfo))
        assert got == frames

def test_any_block_cut():
    rng = np.random.default_rng(3)
    frames = random_frames(rng, 6)
    x = channel(modulate(frames), rng, esn0=18, cfo=700)
    cuts = [1, 0, 999, 2, 1700]
    while sum(cuts) < len(x):
        cuts.append(int(min(rng.integers(1, 2500), len(x) - sum(cuts))))
    assert receive(x, cuts=cuts)[0] == receive(x)[0] == frames

def test_own_transmit_round_trip():
    """A call sends a frame between two flags, short of what the descrambler and timing need: a transmitter sends a few
    short filler frames first (a receiver drops them: under AX.25's 17 bytes)"""
    rng = np.random.default_rng(4)
    frames = random_frames(rng, 5)
    tx, st, parts = rp.profile.load("ax25/g3ruh9600").tx(), None, []
    sent = [bytes(4)]*6 + frames
    for i, f in enumerate(sent):
        o = tx(rp.Data(f, Fs=9600.0, sps=1, stream=st, flush=i == len(sent) - 1))
        st = o.stream
        parts.append(o.data)
    assert o.Fs == FS
    x = channel(np.concatenate(parts), rng, esn0=20, cfo=-500)
    assert receive(x)[0] == frames
