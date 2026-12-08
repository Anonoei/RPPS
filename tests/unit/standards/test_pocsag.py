"""POCSAG (ITU-R M.584-2) from its definitions: pocsag/paging against a transmitter written here from the recommendation
(preamble, batches, BCH (31,21) and parity, address and message codewords, direct 2-FSK)"""
import numpy as np
import pytest

import rpps as rp

SYNC, IDLE = 0x7CD215D8, 0x7A89C197
DIGITS = "0123456789 U -)(" # Table 3: 1010 is spare (given a space here; 1110 and 1111 the brackets)

def codeword(info):
    """21 information bits: ten check bits (g = x^10+x^9+x^8+x^6+x^5+x^3+1), then even parity over all"""
    r = info << 10
    for i in range(30, 9, -1):
        if r >> i & 1:
            r ^= 0b11101101001 << (i - 10)
    w = (info << 10 | r) << 1
    return w | bin(w).count("1") & 1

def numeric(text):
    bits = [(DIGITS.index(c) >> i) & 1 for c in text.ljust(-(-len(text)//5)*5) for i in range(4)]
    return [bits[i:i + 20] for i in range(0, len(bits), 20)]

def alpha(text):
    bits = [(ord(c) >> i) & 1 for c in text for i in range(7)]
    bits += [0]*(-len(bits) % 20)
    return [bits[i:i + 20] for i in range(0, len(bits), 20)]

def text_of(m, n):
    bits = np.unpackbits(np.frombuffer(m.payload, np.uint8))[:m.bits]
    v = [int(sum(int(b) << i for i, b in enumerate(bits[k:k + n]))) for k in range(0, len(bits) - n + 1, n)]
    return "".join(DIGITS[x] for x in v) if n == 4 else "".join(map(chr, v)).rstrip("\0")

def batches(pages):
    """[(address, function, message codewords' 20-bit groups)] as the codewords of whole batches: each address codeword
    in its address's frame, idle codewords elsewhere, and one at the end"""
    words = []
    for address, function, groups in pages:
        while len(words) % 16 not in (2*(address & 7), 2*(address & 7) + 1) or (words and words[-1] != IDLE):
            words.append(IDLE) # (at least one address or idle codeword between messages)
        words.append(codeword((address >> 3) << 2 | function))
        words += [codeword(1 << 20 | int("".join(map(str, g)), 2)) for g in groups]
        words.append(IDLE)
    words += [IDLE]*(-len(words) % 16)
    return words

def stream(words):
    out = []
    for i in range(0, len(words), 16):
        out += [SYNC] + words[i:i + 16]
    bits = [(w >> i) & 1 for w in out for i in range(31, -1, -1)]
    return np.array([1, 0]*288 + bits)

def modulate(bits, rate=1200, sps=32, cfo=0.0, esn0=None, seed=0, tail=64):
    rng = np.random.default_rng(seed)
    f = np.repeat(np.where(bits, -4500.0, 4500.0), sps) + cfo # A 0 on the higher frequency
    x = np.exp(2j*np.pi*np.cumsum(f)/(rate*sps))
    x = np.concatenate((x, np.zeros(tail*sps)))
    sigma = 1e-3 if esn0 is None else np.sqrt(sps/10**(esn0/10)/2)
    return (x + sigma*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, cuts=None, rate=1200, **params):
    rx, st, msgs, i = rp.profile.load("pocsag/paging", bit_rate=rate, **params).rx(), None, [], 0
    cuts = cuts or [len(x)]
    for k, n in enumerate(cuts):
        d = rp.Data(x[i:i + n], Fs=32.0*rate, sps=32, stream=st, flush=k == len(cuts) - 1)
        st, i = d.stream, i + n
        rx(d)
        msgs += rx.take_messages()
    return msgs, st

LONG = "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG, TWICE OVER: A MESSAGE THAT CROSSES BATCHES AND THEIR SYNC WORDS."
PAGES = [(1234567, 3, alpha("HELLO WORLD")), (8, 0, numeric("0123456789 -")), (2097151, 1, []), (42, 3, alpha(LONG)),
         (100001, 0, numeric("55"))]

def check(msgs):
    assert [(m.fields["address"], m.fields["function"]) for m in msgs] == [(a, f) for a, f, _ in PAGES]
    assert all(m.crc_ok is True and m.check == "bch/pocsag" and m.kind == "page" for m in msgs)
    assert [m.fields["fragments"] for m in msgs] == [1 + len(g) for _, _, g in PAGES]
    assert text_of(msgs[0], 7) == "HELLO WORLD" and text_of(msgs[1], 4).rstrip() == "0123456789 -"
    assert msgs[2].bits == 0 and text_of(msgs[3], 7) == LONG and text_of(msgs[4], 4).rstrip() == "55"

def test_listed_and_linked():
    assert "pocsag" in rp.profile.ls()
    assert any(s.get("profile") == "pocsag/paging" for s in rp.analysis.catalogue.systems())

def test_sync_and_idle_are_codewords():
    """The recommendation's two fixed words satisfy the code as built here, and the shipped code encodes the same"""
    assert codeword(SYNC >> 11) == SYNC and codeword(IDLE >> 11) == IDLE
    info = np.random.default_rng(1).integers(0, 1 << 21, 50)
    bits = ((info[:, None] >> np.arange(20, -1, -1)) & 1).astype(bool).reshape(-1)
    got = np.asarray((rp.Data(bits, Fs=1, sps=1)*rp.code.load("block/bch/pocsag")).data).reshape(50, 32)
    assert [int("".join("1" if b else "0" for b in w), 2) for w in got] == [codeword(int(i)) for i in info]

@pytest.mark.parametrize("rate", [512, 1200, 2400])
def test_pages(rate):
    words = batches(PAGES)
    assert len(words) > 32
    msgs, st = receive(modulate(stream(words), rate, cfo=300.0, esn0=16), rate=rate)
    check(msgs)
    assert st.est["page"]["messages"] == len(PAGES) and st.est["page"]["lost"] == 0
    samples = [m.sample/32 for m in msgs] # Where each address codeword starts, in bits (the filters' delay aside)
    at = [576 + 32 + 32*(i + i//16) for i, w in enumerate(words) if w != IDLE and not w >> 31]
    assert np.allclose(samples, at, atol=3)

def test_however_the_stream_is_cut():
    x = modulate(stream(batches(PAGES)), esn0=16)
    whole, _ = receive(x)
    check(whole)
    rng = np.random.default_rng(2)
    cuts = []
    while sum(cuts) < len(x):
        cuts.append(min(int(rng.choice([0, 1, 37, 4096, 20000])), len(x) - sum(cuts)))
    cut, _ = receive(x, cuts)
    key = lambda m: (m.sample, m.fields, m.payload, m.crc_ok)
    assert list(map(key, cut)) == list(map(key, whole))

def test_two_bit_errors_are_corrected_and_three_mark_the_page():
    words = batches(PAGES)
    at = [i for i, w in enumerate(words) if w >> 31] # The message codewords
    bits = stream(words)
    pos = lambda i: 576 + 32*(i + i//16 + 1)
    for i in at[:4]:
        bits[[pos(i) + 3, pos(i) + 17]] ^= 1
    msgs, _ = receive(modulate(bits))
    check(msgs)
    bits[[pos(at[0]) + 8]] ^= 1 # A third error in the first page's first message codeword
    msgs, st = receive(modulate(bits))
    assert [m.crc_ok for m in msgs] == [False, True, True, True, True]
    assert msgs[0].fields["address"] == 1234567 and msgs[0].fields["fragments"] == 1 + len(PAGES[0][2])
    assert st.est["page"]["failed_fragments"] == 1

def test_noise_gives_no_pages():
    rng = np.random.default_rng(3)
    x = (rng.standard_normal(400_000) + 1j*rng.standard_normal(400_000)).astype(np.complex64)
    assert not [m for m in receive(x)[0] if m.crc_ok]

def test_noise_before_and_after_and_a_clock_off():
    """A transmission in the middle of noise, its bit clock 80 ppm off: no bit slips (a shifted codeword still passes the
    cyclic code, so a slip would show as other addresses)"""
    from rpps.signal.sample.fractional import FractionalPolyphase
    for seed in range(4):
        rng = np.random.default_rng(seed)
        x = modulate(stream(batches(PAGES)), cfo=rng.uniform(-800, 800), esn0=15, seed=seed)
        sigma = np.sqrt(32/10**1.5/2)
        lead, tail = [(sigma*(rng.standard_normal(n) + 1j*rng.standard_normal(n))).astype(np.complex64)
                      for n in rng.integers(20_000, 90_000, 2)]
        y = rp.Data(np.concatenate((lead, x, tail)), Fs=38400, sps=32, flush=True) + FractionalPolyphase(1 + 80e-6)
        msgs, _ = receive(np.asarray(y.data))
        good = [m for m in msgs if m.crc_ok]
        check(good)

# ---- the transmitter

def sent(pages, rate=1200):
    """The profile's transmission of the pages, one a call ({"address", "function"} its fields)"""
    tx, st, out = rp.profile.load("pocsag/paging", bit_rate=rate).tx(), None, []
    for address, function, groups in pages + [(None, None, [])]:
        bits = np.array([b for g in groups for b in g], bool) if address is not None else np.zeros(0, bool)
        d = rp.Data(bits, Fs=rate, sps=1, stream=st, flush=address is None)
        st = d.stream
        y = tx(d, fields={"address": address, "function": function} if address is not None else None)
        out.append(np.asarray(y.data))
    return np.concatenate(out)

@pytest.mark.parametrize("rate", [512, 2400])
def test_the_transmitter_sends_the_recommendations_batches(rate):
    """Preamble, batches of sync and codewords, each address codeword in its frame (a tone-only page too), an idle after
    each page and to the batch's end: what this file's transmitter sends, sample by sample"""
    x, ref = sent(PAGES, rate), modulate(stream(batches(PAGES)), rate, tail=0)
    a, b = (np.angle(v[1:]*np.conj(v[:-1])) for v in (x, ref))
    assert 0 <= len(a) - len(b) <= 32 and np.abs(a[:len(b)] - b).max() < 0.02
    msgs, _ = receive(np.concatenate((x, np.zeros(64*32, np.complex64))), rate=rate)
    check(msgs)
