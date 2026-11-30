"""RTTY, SITOR-B / NAVTEX, PSK31 and Morse from their definitions, against transmitters written here from the documents
each profile cites (ITU-R M.476-5, M.1677-1; G3PLX's PSK31 article)"""
import numpy as np
import pytest

import rpps as rp

# ITU-R M.476-5 Table 1: ITA2 (Z the mark, first element first) and the seven-unit code (B the higher frequency)
TABLE = """A - ZZAAA BBBYYYB
B ? ZAAZZ YBYYBBB
C : AZZZA BYBBBYY
D _ ZAAZA BBYYBYB
E 3 ZAAAA YBBYBYB
H _ AAZAZ BYYBYBB
I 8 AZZAA BYBBYYB
K ( ZZZZA YBBBBYY
L ) AZAAZ BYBYYBB
M . AAZZZ BYYBBBY
N , AAZZA BYYBBYB
O 9 AAAZZ BYYYBBB
P 0 AZZAZ BYBBYBY
Q 1 ZZZAZ YBBBYBY
R 4 AZAZA BYBYBYB
S ' ZAZAA BBYBYYB
T 5 AAAAZ YYBYBBB
U 7 ZZZAA YBBBYYB
W 2 ZZAAZ BBBYYBY
Y 6 ZAZAZ BBYBYBY
Z + ZAAAZ BBYYYBB"""
CONTROL = {"\r": ("AAAZA", "YYYBBBB"), "\n": ("AZAAA", "YYBBYBB"), " ": ("AAZAA", "YYBBBYB")}
LTRS, FIGS = ("ZZZZZ", "YBYBBYB"), ("ZZAZZ", "YBBYBBY")
ALPHA, REPETITION = "BBBBYYY", "YBBYYBB" # Phasing signals 1 and 2

def characters(text, col):
    """Code strings of a text, shift codes put where the shift changes; col 0: ITA2, 1: seven-unit"""
    rows = [r.split(" ") for r in TABLE.split("\n")]
    out, shift = [], None
    for c in text:
        if c in CONTROL:
            out.append(CONTROL[c][col])
            continue
        r, s = next((r, s) for r in rows for s in (0, 1) if r[s] == c)
        if s != shift:
            out.append((LTRS, FIGS)[s][col])
            shift = s
        out.append(r[2 + col])
    return out

TEXT = "CQ CQ DE TEST 599 (73) THE QUICK BROWN, PAIN: 20.5?\r\nRYRYRY ABC\r\n"

def noise(n, sigma, seed):
    rng = np.random.default_rng(seed)
    return sigma*(rng.standard_normal(n) + 1j*rng.standard_normal(n))

def receive(name, x, Fs, sps, cuts=None, seed=None, **params):
    """The messages and stream of a profile's receiver; cuts: seed of random block lengths"""
    rx, st, msgs, i = rp.profile.load(name, **params).rx(), None, [], 0
    sizes = [len(x)]
    if cuts is not None:
        rng, sizes = np.random.default_rng(cuts), []
        while sum(sizes) < len(x):
            sizes.append(min(int(rng.choice([0, 1, 37, 500, 4096])), len(x) - sum(sizes)))
    for k, n in enumerate(sizes):
        d = rp.Data(x[i:i + n].astype(np.complex64), Fs=Fs, **({"sps": sps} if sps else {}), stream=st, flush=k == len(sizes) - 1)
        st, i = d.stream, i + n
        rx(d)
        msgs += rx.take_messages()
    return msgs, st

def text(msgs):
    return "".join(m.fields["text"] for m in msgs)

def send(name, message, rate, **params):
    o = rp.profile.load(name, **params).tx()(rp.Data(message.encode(), Fs=rate, sps=1, flush=True))
    return np.asarray(o.data).astype(np.complex128), o.Fs, o.sps

def same(a, b):
    key = lambda m: (m.sample, m.fields, m.payload)
    assert list(map(key, a)) == list(map(key, b))

# ---- RTTY

def rtty(message, baud=45.45, sps=32, shift=170.0, stop=1.5, clock=1.0, cfo=0.0, idle=0.0, seed=0):
    """Mark the higher frequency; start (space), five data, stop (mark); `idle`: up to so many bits of random mark"""
    rng = np.random.default_rng(seed)
    levels = [(1, 8.0)]
    for code in characters(message, 0):
        levels += [(0, 1.0)] + [(1 if e == "Z" else 0, 1.0) for e in code] + [(1, stop + idle*rng.random())]
    levels.append((1, 8.0))
    edges = np.rint(np.cumsum([n for _, n in levels])*sps*clock).astype(int)
    f = np.repeat([shift/2 if v else -shift/2 for v, _ in levels], np.diff(np.concatenate(([0], edges))))
    return np.exp(2j*np.pi*np.cumsum(f + cfo)/(baud*sps))

@pytest.mark.parametrize("stop", [1.0, 1.5, 2.0])
def test_rtty(stop):
    x = rtty(TEXT, stop=stop, clock=1.008, cfo=12.0, idle=3.0, seed=int(stop*2))
    msgs, st = receive("rtty/ita2", x + noise(len(x), 0.2, 1), 45.45*32, 32, stop=stop)
    assert text(msgs) == TEXT
    assert st.est["startstop"]["framing"] == 0 and [m.fields["errors"] for m in msgs] == [0, 0]
    assert abs(msgs[1].sample/32 - msgs[0].sample/32) > 7*40

def test_rtty_noise_margin():
    """Es/N0 over the channel filter's input of 17 dB a bit (sigma^2 = sps/2/10^1.7 each part): every character, over seeds"""
    sigma = np.sqrt(32/10**1.7/2)
    for seed in range(12):
        x = rtty(TEXT, cfo=np.random.default_rng(seed).uniform(-10, 10), seed=seed)
        msgs, _ = receive("rtty/ita2", x + noise(len(x), sigma, seed), 45.45*32, 32)
        assert text(msgs) == TEXT, seed

def test_rtty_transmit_reversed_and_blocks():
    x, Fs, sps = send("rtty/ita2", TEXT, 45.45, mark=-1)
    x = x + noise(len(x), 0.2, 3)
    whole, _ = receive("rtty/ita2", x, Fs, sps, mark=-1)
    assert text(whole) == TEXT
    same(receive("rtty/ita2", x, Fs, sps, cuts=4, mark=-1)[0], whole)

# ---- SITOR-B

def sitor(message, sps=16, cfo=0.0, phasing=10):
    """DX at even character places, the same again five places on; phasing signal 2 in the DX, 1 in the RX places"""
    chars = characters(message, 1)
    slots = {}
    for m, c in enumerate([None]*phasing + chars):
        if c is not None:
            slots[2*m] = slots[2*m + 5] = c
    stream = [slots.get(i, REPETITION if i % 2 == 0 else ALPHA) for i in range(2*(phasing + len(chars)) + 4)]
    bits = np.array([c == "B" for s in stream for c in s])
    f = np.repeat(np.where(bits, 85.0, -85.0), sps) + cfo
    return np.exp(2j*np.pi*np.cumsum(f)/(100*sps)), bits

NAVTEX = "ZCZC EA01\r\n" + TEXT*2 + "NNNN"

def test_sitor():
    x, _ = sitor(NAVTEX + "\r\n" + TEXT, cfo=6.0)
    msgs, st = receive("sitor/b", x + noise(len(x), 0.3, 2), 1600, 16)
    assert msgs[0].fields["text"] == NAVTEX and msgs[0].fields["errors"] == 0
    assert text(msgs) == NAVTEX + "\r\n" + TEXT
    assert st.est["align"]["locked"] and st.est["align"]["polarity"] == 1

def test_sitor_inverted_and_blocks():
    x, _ = sitor(NAVTEX)
    x = np.conj(x) + noise(len(x), 0.3, 5) # (an inverted sideband: mark low)
    whole, st = receive("sitor/b", x, 1600, 16)
    assert text(whole) == NAVTEX and st.est["align"]["polarity"] == -1
    same(receive("sitor/b", x, 1600, 16, cuts=6)[0], whole)

def test_sitor_one_copy_lost_each_time():
    """A mutilated DX character (one element turned over: no longer 4 B of 7) is put right by its RX copy, 280 ms later;
    one lost in both copies shows as the error character"""
    x, _ = sitor(NAVTEX)
    turn = lambda slot, element: np.s_[(slot*7 + element)*16:(slot*7 + element + 1)*16]
    for slot in range(60, 200, 12): # DX places, apart enough to leave their RX copies
        x[turn(slot, slot % 7)] = np.conj(x[turn(slot, slot % 7)])
    msgs, _ = receive("sitor/b", x + noise(len(x), 0.1, 8), 1600, 16)
    assert text(msgs) == NAVTEX and msgs[0].fields["errors"] == 0
    x, _ = sitor(NAVTEX)
    for slot in (100, 105):
        x[turn(slot, 2)] = np.conj(x[turn(slot, 2)])
    msgs, _ = receive("sitor/b", x + noise(len(x), 0.1, 8), 1600, 16)
    assert msgs[0].fields["errors"] == 1 and len(msgs[0].fields["text"]) in (len(NAVTEX), len(NAVTEX) + 1)

def test_sitor_noise_margin():
    """Es/N0 14.5 dB a bit at the input: no wrong or missing character over seeds (a discriminator: 39 of 40 at 13 dB)"""
    sigma = np.sqrt(16/10**1.45/2)
    for seed in range(8):
        x, _ = sitor(NAVTEX, cfo=np.random.default_rng(seed).uniform(-8, 8))
        msgs, _ = receive("sitor/b", x + noise(len(x), sigma, seed), 1600, 16)
        assert text(msgs) == NAVTEX, seed

def test_sitor_transmit():
    x, Fs, sps = send("sitor/b", NAVTEX, 100)
    msgs, _ = receive("sitor/b", x + noise(len(x), 0.2, 9), Fs, sps)
    assert text(msgs) == NAVTEX

# ---- PSK31

VARICODE = {" ": "1", "\r": "11111", "\n": "11101", "e": "11", "t": "101", "o": "111", "a": "1011", "i": "1101",
            "n": "1111", "r": "10101", "s": "10111", "C": "10101101", "Q": "111011101", "5": "101011011", "9": "110110111",
            "?": "1010101111", "D": "10110101", "E": "1110111"}
PSK = "CQ CQ DE test 599 sensation?\r\nnine stations at noon\r\n"

def psk31(message, sps=32, cfo=0.0, phase=0.0):
    bits = [0]*64 + [b for c in message for b in [int(v) for v in VARICODE[c]] + [0, 0]] + [0]*32
    a = np.cumprod([1.0 if b else -1.0 for b in bits]) # A 0 reverses the phase
    t = np.arange(2*sps)/sps - 1
    pulse = 0.5*(1 + np.cos(np.pi*t))
    up = np.zeros(len(a)*sps)
    up[::sps] = a
    x = np.convolve(up, pulse)
    return x*np.exp(1j*(phase + 2*np.pi*cfo*np.arange(len(x))/(31.25*sps)))

def test_psk31():
    x = psk31(PSK, cfo=1.5, phase=2.0)
    msgs, _ = receive("psk31/bpsk", x + noise(len(x), 0.3, 1), 1000, 32)
    assert text(msgs).lstrip() == PSK and sum(m.fields["errors"] for m in msgs) == 0

def test_psk31_noise_margin():
    """Es/N0 13 dB a symbol: every character, over seeds"""
    sigma = np.sqrt(np.sum((0.5*(1 + np.cos(np.pi*(np.arange(64)/32 - 1))))**2)/10**1.3/2)
    for seed in range(10):
        x = psk31(PSK, cfo=np.random.default_rng(seed).uniform(-2, 2), phase=seed)
        msgs, _ = receive("psk31/bpsk", x + noise(len(x), sigma, seed), 1000, 32)
        got = text(msgs)
        assert got.endswith(PSK) and len(got) - len(PSK) <= 3, seed # (a stray character while the timing is found)

def test_psk31_transmit_and_blocks():
    x, Fs, sps = send("psk31/bpsk", PSK, 31.25)
    x = x + noise(len(x), 0.2, 2)
    whole, _ = receive("psk31/bpsk", x, Fs, sps)
    assert text(whole).lstrip() == PSK
    same(receive("psk31/bpsk", x, Fs, sps, cuts=3)[0], whole)

# ---- Morse

MORSE = dict(zip("ABCDEKMNOQRSTU59=?", ".- -... -.-. -.. . -.- -- -. --- --.- .-. ... - ..- ..... ----. -...- ..--..".split()))
CW = "CQ CQ DE KOQ KOQ = RST 599 599 = QSO ? DE KOQ K"

def morse(message, dot, Fs=1000.0, jitter=0.0, cfo=0.0, seed=0):
    """Dots of `dot` seconds, dashes 3, gaps 1, 3 and 7, each length off by up to `jitter` (hand sending)"""
    rng = np.random.default_rng(seed)
    runs = [(0, 10.0)]
    for w, word in enumerate(message.split(" ")):
        if w:
            runs.append((0, 7.0))
        for c, ch in enumerate(word):
            if c:
                runs.append((0, 3.0))
            for e, el in enumerate(MORSE[ch]):
                if e:
                    runs.append((0, 1.0))
                runs.append((1, 1.0 if el == "." else 3.0))
    runs.append((0, 10.0))
    env = np.concatenate([np.full(int(round(n*dot*Fs*(1 + jitter*rng.uniform(-1, 1)))), float(v)) for v, n in runs])
    env = np.convolve(env, np.hanning(9)/np.hanning(9).sum(), "same")
    return env*np.exp(2j*np.pi*cfo*np.arange(len(env))/Fs)

@pytest.mark.parametrize("dot", [0.04, 0.06, 0.12])
def test_morse_speeds(dot):
    """12 to 30 words a minute (50 dots a word), hand jitter, a carrier off"""
    x = morse(CW, dot, jitter=0.15, cfo=40.0, seed=int(dot*100))
    msgs, st = receive("morse/ook", x + noise(len(x), 0.05, 1), 1000, None)
    assert text(msgs) == CW
    assert abs(st.est["runs"]["unit"]/dot - 1) < 0.15

def test_morse_noise_margin():
    """A keyed carrier 17 dB over the noise in the 200 Hz channel, over seeds"""
    sigma = np.sqrt(1000/200/10**1.7/2)
    for seed in range(12):
        x = morse(CW, 0.06, jitter=0.08, seed=seed)
        msgs, _ = receive("morse/ook", x + noise(len(x), sigma, seed), 1000, None)
        assert text(msgs) == CW, seed

def test_morse_noise_alone_says_nothing():
    msgs, _ = receive("morse/ook", noise(60_000, 1.0, 3), 1000, None)
    assert text(msgs) == ""

def test_morse_transmit_and_blocks():
    x, Fs, sps = send("morse/ook", CW, 1/0.06)
    x = x + noise(len(x), 0.03, 2)
    whole, _ = receive("morse/ook", x, Fs, None)
    assert text(whole) == CW
    same(receive("morse/ook", x, Fs, None, cuts=5)[0], whole)
