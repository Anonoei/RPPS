"""AIS (ITU-R M.1371) from its definitions: the profile's transmit side back through its receiver, and a modulator written
here from the recommendation (training sequence, flags, FCS, bit stuffing, NRZI, GMSK BT 0.4) with a published message"""
import numpy as np
import pytest

import rpps as rp

FS = 48000.0

# The widely quoted example sentence "!AIVDM,1,1,,B,177KQJ5000G?tO`K>RA1wUbN0TKH,0*5C", its six-bit characters unpacked: a
# position report whose fields decoders agree on
SENTENCE = "177KQJ5000G?tO`K>RA1wUbN0TKH"

def dearmor(text):
    values = [ord(c) - 48 - (8 if ord(c) > 88 else 0) for c in text]
    return int("".join(f"{v:06b}" for v in values), 2).to_bytes(len(text)*6//8, "big")

def fcs(data):
    c = 0xFFFF
    for b in data:
        c ^= b
        for _ in range(8):
            c = (c >> 1) ^ 0x8408 if c & 1 else c >> 1
    return c ^ 0xFFFF

def transmission(msg, level=1, first=0):
    """A slot's burst at 48 kS/s (M.1371 annex 2): 24 alternating training bits, flag, the message and FCS (bytes least
    significant bit first, stuffed), flag; NRZI (a 0 changes the level); GMSK, BT 0.4, index 0.5"""
    body = bytes(msg) + fcs(msg).to_bytes(2, "little")
    stuffed, ones = [], 0
    for b in ((byte >> i) & 1 for byte in body for i in range(8)):
        stuffed.append(b)
        ones = ones + 1 if b else 0
        if ones == 5:
            stuffed.append(0)
            ones = 0
    flag = [0, 1, 1, 1, 1, 1, 1, 0]
    line = []
    for b in [(first + i) & 1 for i in range(24)] + flag + stuffed + flag + [0, 0]:
        level ^= 1 - b
        line.append(level)
    n = 40 # samples per bit while shaping (8 times the output's 5)
    x = np.repeat(2.0*np.array(line) - 1, n)
    sigma = np.sqrt(np.log(2))/(2*np.pi*0.4)*n
    g = np.exp(-0.5*(np.arange(-3*n, 3*n + 1)/sigma)**2)
    f = np.convolve(np.pad(x, 3*n, mode="edge"), g/g.sum(), "valid")
    return np.exp(1j*np.cumsum(f)*np.pi*0.5/n)[::8]

def channel(bursts, rng, esn0=None, cfo=0.0):
    """The bursts with silence between, a fraction of a sample late, turned, offset by cfo Hz, in noise (Es/N0 a bit)"""
    parts = []
    for b in bursts:
        parts += [np.zeros(int(rng.uniform(0.005, 0.03)*FS)), b]
    x = np.concatenate(parts + [np.zeros(int(0.1*FS))])
    x = np.fft.ifft(np.fft.fft(x)*np.exp(-2j*np.pi*np.fft.fftfreq(len(x))*rng.uniform(0, 1)))
    x = x*np.exp(1j*(2*np.pi*cfo/FS*np.arange(len(x)) + rng.uniform(0, 2*np.pi)))
    sigma = 1e-3 if esn0 is None else np.sqrt(5/10**(esn0/10)/2)
    return (x + sigma*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, cuts=None, **params):
    rx, st, msgs, i = rp.profile.load("ais/vhf", **params).rx(), None, [], 0
    cuts = cuts or [len(x)]
    for k, n in enumerate(cuts):
        d = rp.Data(x[i:i + n], Fs=FS, sps=5, stream=st, flush=k == len(cuts) - 1)
        st, i = d.stream, i + n
        rx(d)
        msgs += rx.take_messages()
    return msgs

def good(msgs):
    return [bytes(m.payload) for m in msgs if m.crc_ok]

def random_messages(rng, n, size=21):
    return [bytes(rng.integers(0, 256, size).astype(np.uint8)) for _ in range(n)]

def test_listed_and_linked():
    assert "ais" in rp.profile.ls()
    assert any(s["profile"] == "ais/vhf" for s in rp.analysis.catalogue.systems() if s.get("profile"))

def test_published_message_decodes_to_its_fields():
    msg = dearmor(SENTENCE)
    msgs = receive(channel([transmission(msg)], np.random.default_rng(1), esn0=20, cfo=400))
    assert good(msgs) == [msg]
    f = msgs[0].fields["payload"]
    assert (f["type"], f["repeat"], f["mmsi"], f["status"], f["status.name"]) == (1, 0, 477553000, 5, "moored")
    assert (f["sog"], f["heading"], f["second"], f["turn"]) == (0.0, 181, 15, 0)
    assert f["lon"] == pytest.approx(-122.345833, abs=2e-6) and f["lat"] == pytest.approx(47.582833, abs=2e-6)
    assert f["cog"] == pytest.approx(51.0)

def pack(fields):
    """(value, bits) pairs, most significant bit first, as bytes (a negative value two's complement)"""
    bits = "".join(format(v & ((1 << n) - 1), f"0{n}b") for v, n in fields)
    assert len(bits) % 8 == 0, len(bits)
    return int(bits, 2).to_bytes(len(bits)//8, "big")

def chars(text, n):
    return [((ord(c) - 64) if ord(c) >= 64 else ord(c), 6) for c in text.ljust(n, "@")]

def spell(field):
    return "".join(c["c.name"] for c in field).rstrip("@")

def test_other_message_types_fields():
    head = lambda t: [(t, 6), (0, 2), (244123456, 30)]
    static = pack(head(5) + [(2, 2), (9123456, 30)] + chars("PA1234", 7) + chars("NORTHERN LIGHT", 20) + [(70, 8)]
                  + [(100, 9), (20, 9), (8, 6), (9, 6), (1, 4), (6, 4), (15, 5), (12, 5), (30, 6), (73, 8)]
                  + chars("ROTTERDAM", 20) + [(0, 1), (0, 1)])
    class_b = pack(head(18) + [(0, 8), (123, 10), (1, 1), (round(4.5*600000), 28), (round(-33.25*600000), 27), (900, 12),
                               (511, 9), (33, 6), (0, 2), (1, 1), (0, 1), (1, 1), (1, 1), (1, 1), (0, 1), (0, 1), (1, 1),
                               (393222, 19)])
    part_a = pack(head(24) + [(0, 2)] + chars("SEA BREEZE", 20))
    part_b = pack(head(24) + [(1, 2), (37, 8)] + chars("ABC1234", 7) + chars("PD9999", 7)
                  + [(7, 9), (3, 9), (2, 6), (1, 6), (1, 4), (0, 2)])
    msgs = [static, class_b, part_a, part_b]
    assert [len(m) for m in msgs] == [53, 21, 20, 21]
    got = receive(channel([transmission(m) for m in msgs], np.random.default_rng(2), esn0=25))
    assert good(got) == msgs
    s, b, a, pb = (m.fields["payload"] for m in got)
    assert (s["imo"], spell(s["callsign"]), spell(s["shipname"]), s["shiptype"]) == (9123456, "PA1234", "NORTHERN LIGHT", 70)
    assert s["dimension"] == {"to_bow": 100, "to_stern": 20, "to_port": 8, "to_starboard": 9}
    assert spell(s["destination"]) == "ROTTERDAM" and s["draught"] == pytest.approx(7.3) and s["eta_hour"] == 12
    assert b["b_sog"] == pytest.approx(12.3) and b["b_lon"] == pytest.approx(4.5) and b["b_lat"] == pytest.approx(-33.25)
    assert b["b_cog"] == pytest.approx(90.0) and b["cs"] == 1
    assert (a["part"], spell(a["name_a"])) == (0, "SEA BREEZE")
    assert (pb["part"], pb["type_b"], spell(pb["callsign_b"]), pb["dimension_b"]["to_bow"]) == (1, 37, "PD9999", 7)

@pytest.mark.parametrize("cfo", [-1200.0, -1000.0, 0.0, 500.0, 1000.0, 1200.0])
def test_noise_carrier_offset_and_timing(cfo):
    """(1200 Hz is where the training sequence's repetition wraps.) Over 60 seeds of 10 bursts at offsets to 1 kHz, 18 dB Es/N0 passed 99 % (15 dB 95 %, 13 dB 72 %); the worst three
    seeds together passed 29 of 30 at 18 dB"""
    sent = got = 0
    for seed in range(3):
        rng = np.random.default_rng(10 + seed)
        msgs = random_messages(rng, 10)
        bursts = [transmission(m, level=int(rng.integers(2)), first=int(rng.integers(2))) for m in msgs]
        out = good(receive(channel(bursts, rng, esn0=18, cfo=cfo)))
        assert set(out) <= set(msgs)
        sent, got = sent + len(msgs), got + len(set(out) & set(msgs))
    assert got >= 0.9*sent

def test_any_block_cut():
    rng = np.random.default_rng(4)
    msgs = random_messages(rng, 6)
    x = channel([transmission(m) for m in msgs], rng, esn0=22, cfo=-300)
    whole = good(receive(x))
    assert whole == msgs
    cuts = [1, 0, 999, 2, 1700]
    while sum(cuts) < len(x):
        cuts.append(int(min(rng.integers(1, 2500), len(x) - sum(cuts))))
    assert good(receive(x, cuts=cuts)) == whole

def test_own_transmit_round_trip():
    """The profile's transmit side sends no training sequence: received with training False (no offset estimate)"""
    rng = np.random.default_rng(5)
    msgs = random_messages(rng, 10)
    tx = rp.profile.load("ais/vhf", training=False).tx()
    out = [tx(rp.Data(m, Fs=9600.0, sps=1), flush=i == len(msgs) - 1) for i, m in enumerate(msgs)]
    x = np.concatenate([np.zeros(3000)] + [o.data for o in out] + [np.zeros(3000)])
    x = x + np.sqrt(5/10**(25/10)/2)*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    assert out[0].Fs == FS
    assert good(receive(x.astype(np.complex64), training=False)) == msgs
