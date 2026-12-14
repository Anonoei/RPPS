"""VHF ACARS from its definitions: made-up blocks, sent by a modulator written here (1200 / 2400 Hz audio,
a bit differing from the one before the lower tone, on an AM carrier) and by the profile's own complex baseband"""
import numpy as np
import pytest

import rpps as rp

FS = 24000.0

def kermit(data):
    c = 0
    for b in data:
        c ^= b
        for _ in range(8):
            c = (c >> 1) ^ 0x8408 if c & 1 else c >> 1
    return c

def odd(c):
    """A 7-bit character with its odd parity bit"""
    return c | (0x80 if bin(c).count("1") % 2 == 0 else 0)

def block(text, head="2.N123AB\x15H13", suffix=3):
    """Mode, address (7), ack, label (2), block id, STX and text, suffix, BCS; text None: no text"""
    chars = head + ("" if text is None else "\x02" + text) + chr(suffix)
    body = bytes(odd(ord(c)) for c in chars)
    return body + kermit(body).to_bytes(2, "little")

def audio(sent):
    """The audio of a transmission: pre-key (all ones), '+*' SYN SYN SOH, the block and BCS, DEL, each byte least
    significant bit first; a bit equal to the one before is 2400 Hz, a different one 1200 Hz, the phase continuous"""
    data = bytes([0xFF]*16) + bytes(odd(c) for c in b"+*\x16\x16\x01") + sent + b"\x7f"
    bits = [(c >> i) & 1 for c in data for i in range(8)]
    tones = np.where(np.diff(np.r_[1, bits]) == 0, 2400.0, 1200.0)
    return np.sin(2*np.pi*np.cumsum(np.repeat(tones, 100))/(10*FS))[::10] # (10 samples a bit out, 100 while integrating)

def am(blocks, rng, ebn0=None, cfo=0.0, depth=0.8):
    """The AM channel at complex baseband: the carrier keyed for each block, a fraction of a sample late, turned, cfo Hz off,
    in noise (Eb: the audio subcarrier's energy a bit)"""
    parts = []
    for b in blocks:
        parts += [np.zeros(int(rng.uniform(0.02, 0.1)*FS)), np.r_[np.ones(240), 1 + depth*audio(b), np.ones(60)]]
    x = np.concatenate(parts + [np.zeros(int(0.1*FS))])
    x = np.fft.ifft(np.fft.fft(x)*np.exp(-2j*np.pi*np.fft.fftfreq(len(x))*rng.uniform(0, 10)))
    x = x*np.exp(1j*(2*np.pi*cfo/FS*np.arange(len(x)) + rng.uniform(0, 2*np.pi)))
    sigma = 1e-3 if ebn0 is None else np.sqrt(depth**2/2*10/10**(ebn0/10)/2)
    return (x + sigma*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, cuts=None, **params):
    rx, st, msgs, i = rp.profile.load("acars/vhf", **params).rx(), None, [], 0
    cuts = cuts or [len(x)]
    for k, n in enumerate(cuts):
        d = rp.Data(x[i:i + n], Fs=FS, sps=10, stream=st, flush=k == len(cuts) - 1)
        st, i = d.stream, i + n
        rx(d)
        msgs += rx.take_messages()
    return msgs

def good(msgs):
    return [bytes(m.frame) for m in msgs if m.crc_ok]

def random_blocks(rng, n, longest=60):
    return [block("".join(chr(int(c)) for c in rng.integers(32, 127, int(rng.integers(5, longest))))) for _ in range(n)]

def test_linked():
    assert any(s["profile"] == "acars/vhf" for s in rp.analysis.catalogue.systems() if s.get("profile"))

def test_a_block_s_fields():
    sent = block("S00XX0000", head="E.N123AB\x155V4")
    msgs = receive(am([sent], np.random.default_rng(1), ebn0=25, cfo=900))
    assert good(msgs) == [sent]
    f = msgs[0].fields
    word = lambda *names: "".join(chr(f[n]) for n in names)
    assert word("mode") == "E" and word(*(f"address{i}" for i in range(7))) == ".N123AB"
    assert word("label0", "label1", "block_id") == "5V4" and f["ack.name"] == "NAK"
    assert bytes(c & 0x7F for c in msgs[0].payload) == b"\x02S00XX0000\x03" # (as sent: each character's parity bit)

def test_empty_text_etb_and_the_longest_block():
    blocks = [block(None), block("part one of two", suffix=0x17), block("Z"*220)]
    msgs = receive(am(blocks, np.random.default_rng(2), ebn0=30))
    assert good(msgs) == blocks
    assert bytes(msgs[0].payload) == bytes([odd(3)]) and msgs[1].payload[-1] == odd(0x17)

def test_a_damaged_block_fails_its_check():
    bad = bytearray(block("HELLO"))
    bad[14] ^= 0x01
    msgs = receive(am([bytes(bad)], np.random.default_rng(3), ebn0=30))
    assert [m.crc_ok for m in msgs] == [False]

@pytest.mark.parametrize("cfo", [-1500.0, 0.0, 1500.0])
def test_noise_carrier_offset_and_timing(cfo):
    """Over 30 seeds of 5 blocks, 93 to 95 % passed at 18 dB Eb/N0 (99 % at 30 dB, 88 % at 10 dB), the envelope taking the
    carrier offset; the worst three seeds together passed 9 of 15"""
    sent = got = 0
    for seed in range(3):
        rng = np.random.default_rng(10 + seed)
        blocks = random_blocks(rng, 5)
        out = good(receive(am(blocks, rng, ebn0=18, cfo=cfo)))
        assert set(out) <= set(blocks)
        sent, got = sent + len(blocks), got + len(set(out) & set(blocks))
    assert got >= 0.6*sent

def test_any_block_cut():
    rng = np.random.default_rng(4)
    blocks = random_blocks(rng, 5, 30)
    x = am(blocks, rng, ebn0=22)
    whole = good(receive(x))
    assert len(whole) >= 4
    cuts = [1, 0, 999, 2, 1700]
    while sum(cuts) < len(x):
        cuts.append(int(min(rng.integers(1, 5000), len(x) - sum(cuts))))
    assert good(receive(x, cuts=cuts)) == whole

def test_own_transmit_round_trip():
    """demod none: the profile's transmit side makes the block start, the characters with their parity, ETX where the
    text has no suffix, the BCS and DEL as complex MSK"""
    rng = np.random.default_rng(5)
    p = rp.profile.load("acars/vhf", demod="none")
    tx, st, parts, sent = p.tx(), None, [], random_blocks(rng, 4, 40) + [block(None), block("PART", suffix=0x17)]
    names = ["mode"] + [f"address{k}" for k in range(7)] + ["ack", "label0", "label1", "block_id"]
    for i, b in enumerate(sent):
        chars = {name: b[k] & 0x7F for k, name in enumerate(names)} # (the parity bits are the header's own)
        text = bytes(c & 0x7F for c in b[12:-2])
        text = text[:-1] if i % 2 and text[-1] == 3 else text # (ETX added where the text has no suffix)
        o = tx(rp.Data(text, Fs=2400.0, sps=1, stream=st, flush=i == len(sent) - 1), fields=chars)
        st = o.stream
        parts.append(o.data)
    x = np.concatenate([np.zeros(500)] + parts + [np.zeros(2000)])
    x = x*np.exp(1j*(2*np.pi*2.0/FS*np.arange(len(x)) + 1.0))
    x = x + 0.05*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    msgs = receive(x.astype(np.complex64), demod="none")
    assert good(msgs) == sent

def test_text_that_ends_early_or_runs_long_is_refused():
    tx = rp.profile.load("acars/vhf", demod="none").tx()
    with pytest.raises(ValueError, match="before"):
        tx(rp.Data(b"\x02AB\x03CD", Fs=2400.0, sps=1, flush=True))
    with pytest.raises(ValueError, match="more than"):
        tx(rp.Data(b"\x02" + b"Z"*221, Fs=2400.0, sps=1, flush=True))

def test_a_text_character_s_parity_is_counted():
    """A bit of the text flipped: its character's parity fails (counted) and the BCS fails the block"""
    h = rp.link.load("header/acars")
    text = np.unpackbits(np.frombuffer(b"\x02HELLO", np.uint8)).astype(bool)
    sent = np.asarray((rp.Data(text, flush=True)*h).data)
    for flip, want in ((False, (0, 0)), (True, (1, 1))):
        y = sent.copy()
        y[len(h.preamble) + h.header_bits + 8*2 + 3] ^= flip
        d = rp.Data(y, flush=True)
        d / rp.link.load("header/acars")
        est = d.meta.stream.est["acars"]
        assert (est["parity_failed"], est["fcs_failed"]) == want

@pytest.mark.parametrize("Fs, offset", [(FS, 0.0), (96e3, 20e3), (2.4e6, -300e3)])
def test_through_a_decoder_at_any_rate(Fs, offset):
    """As `rpps rx` and `rpps monitor` receive it: the AM channel somewhere in a capture"""
    x = am([block("HELLO")]*2, np.random.default_rng(1))
    if Fs != FS:
        x = rp.signal.sample.fractional.fractional_resample(x, Fs/FS)
    x = (x*np.exp(2j*np.pi*offset/Fs*np.arange(len(x)))).astype(np.complex64)
    dec = rp.profile.Decoder("acars/vhf", Fs, offset=offset)
    got = dec.feed(x) + dec.close()
    assert [m.crc_ok for m in got] == [True, True]
