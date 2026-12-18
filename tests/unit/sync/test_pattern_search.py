"""rp.sync.PatternSearch: known patterns found over delay, frequency and drift at a controlled false-alarm rate"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError


def noise(rng, n, sigma=1.0):
    return sigma*(rng.standard_normal(n) + 1j*rng.standard_normal(n))/np.sqrt(2)

def preamble(n=200, seed=5):
    return np.exp(2j*np.pi*np.random.default_rng(seed).random(n))

def costas(sym=64, gap=10):
    w = np.concatenate([np.exp(2j*np.pi*t*np.arange(sym)/sym) for t in (3, 1, 4, 0, 6, 5, 2)])
    return rp.sequence.Pattern([(k*sym*gap, w) for k in range(3)], name="costas")

def chirps(n=128):
    up = rp.sequence.chirp(n)
    return rp.sequence.Pattern([(k*n, up) for k in range(6)] + [(6*n, np.conj(up)), (7*n, np.conj(up))], name="chirps",
                               guard={"ratio": 1.0})

def place(x, w, start, f, phase=0.3, drift=0.0):
    """w added into x from `start` (a fraction too), moved to f cycles a sample, drifting"""
    whole = int(np.floor(start))
    pad = np.concatenate((w, np.zeros(64)))
    moved = np.fft.ifft(np.fft.fft(pad)*np.exp(-2j*np.pi*np.fft.fftfreq(len(pad))*(start - whole)))
    t = np.arange(len(pad))
    x[whole:whole + len(pad)] += moved*np.exp(1j*(phase + 2*np.pi*(f*t + 0.5*drift*t*t)))

@pytest.mark.parametrize("snr", [0, -6])
def test_preamble_place_frequency_and_amplitude(snr):
    p = preamble()
    for seed in range(8):
        rng = np.random.default_rng(seed)
        start, f = rng.uniform(100, 4000), rng.uniform(-0.04, 0.04)
        x = noise(rng, 5000, 10**(-snr/20))
        place(x, p, start, f)
        h = max(rp.sync.search(x, rp.sequence.Pattern([(0, p)]), freq=0.05), key=lambda v: v.metric)
        assert abs(h.start - start) < (0.15 if snr == 0 else 0.5) and abs(h.freq - f) < (5e-4 if snr == 0 else 1.6e-3)
        assert h.metric > h.threshold and abs(h.snr - snr) < 2 and abs(h.gain - 1) < 0.25

def test_the_block_of_a_detection_is_the_signal_aligned():
    """The data spans of a pattern, moved to 0 Hz, at amplitude 1, the first segment's phase taken off"""
    rng = np.random.default_rng(1)
    p, data = preamble(), np.exp(2j*np.pi*rng.integers(0, 4, 300)/4)
    pattern = rp.sequence.Pattern([(0, p)], length=500, data=[(200, 300, 0.0)])
    x = noise(rng, 3000, 0.05)
    place(x, pattern.frame(data), 700.4, 0.011, phase=2.0)
    found = rp.Data(x.astype(np.complex64), flush=True, Fs=1000.0) + rp.sync.PatternSearch(pattern, freq=20.0)
    b = max(found, key=lambda v: v.ctx["detection"]["metric"]) # (data this strong over the noise matches in places too)
    info = b.ctx["detection"]
    assert b.meta.pos == 900 and b.flush and len(b) == 300
    assert abs(info["start"] - 700.4) < 0.05 and abs(info["freq"] - 11.0) < 0.1 and info["time"] == info["start"]/1000
    assert np.mean(np.abs(b.data - data)**2) < 0.05

@pytest.mark.parametrize("pattern, freq, length", [(rp.sequence.Pattern([(0, preamble())]), 0.05, 20000),
                                                    (costas(), 0.2, 40000)], ids=["preamble", "costas"])
def test_false_alarms_stay_under_pfa(pattern, freq, length):
    stage = rp.sync.PatternSearch(pattern, freq=freq, pfa=0.1)
    found = windows = 0
    for seed in range(20):
        d = rp.Data(noise(np.random.default_rng(seed), length).astype(np.complex64), flush=True)
        found += len(d + stage)
        windows += d.stream.est["search"]["windows"]
    assert found <= 0.12*windows + 3 # Measured 0.06 and 0.04 a window at pfa 0.1

def test_a_steady_tone_is_not_a_pattern():
    x = noise(np.random.default_rng(2), 40000) + 3*np.exp(2j*np.pi*0.05*np.arange(40000))
    many = rp.sequence.Pattern([(128*k, np.ones(64)) for k in range(40)])
    for pattern in (many, costas(), rp.sequence.Pattern([(0, preamble())])):
        assert not rp.sync.search(x, pattern, freq=0.2)

def test_up_and_down_chirps_tell_time_from_frequency():
    """Noise per sample 5 dB above the signal, fractions of a sample, offsets of many bins (a bin: 1/128)"""
    pattern = chirps()
    for seed in range(10):
        rng = np.random.default_rng(seed)
        start, f = rng.uniform(100, 600), rng.uniform(-0.05, 0.05)
        x = noise(rng, 2600, 10**(5/20))
        place(x, pattern.frame(np.concatenate([w for w in [rp.sequence.chirp(128)]*6 + [np.conj(rp.sequence.chirp(128))]*2])),
              start, f)
        h = rp.sync.search(x, pattern, freq=0.06)[0]
        assert abs(h.start - start) < 1.5 and abs(h.freq - f) < 1.5/128
        assert abs((h.freq - f)*128 - (h.start - start)) < 0.25 # What error is left lies where an up chirp can't tell

def test_drift():
    pattern = costas(gap=30)
    frame = pattern.waveform()
    for seed in range(4):
        rng = np.random.default_rng(seed)
        r = rng.uniform(-4e-7, 4e-7)
        x = noise(rng, 20000, 10**(5/20))
        place(x, frame, 900.0, 0.02, drift=r)
        h, = rp.sync.search(x, pattern, freq=0.05, drift=5e-7)
        assert abs(h.drift - r) < 1.2e-7 and abs(h.start - 900) < 3 and abs(h.freq - 0.02) < 5e-4

@pytest.mark.parametrize("drift", [0.0, 5e-7])
def test_a_grid_searched_a_block_at_a_time_gives_the_same(drift, monkeypatch):
    """Too big to hold (settings.pattern_search.GRID), the frequencies are searched a block at a time: the same detections"""
    rng = np.random.default_rng(1)
    pattern = costas(gap=30)
    frame = pattern.waveform()
    x = noise(rng, 30000, 10**(5/20))
    place(x, frame, 900.0, 0.02, drift=drift*0.6)
    place(x, frame, 9000.5, -0.03)
    found = []
    for grid in (1 << 40, 1): # (whole, then a frequency at a time)
        monkeypatch.setattr(rp.sync.settings.pattern_search, "GRID", grid)
        found.append([(h.start, h.freq, h.drift, h.metric) for h in rp.sync.search(x, pattern, freq=0.05, drift=drift)])
    assert len(found[0]) >= 2 and found[0] == found[1]

def test_several_signals_and_references():
    rng = np.random.default_rng(4)
    a, b = preamble(seed=1), preamble(seed=2)
    x = noise(rng, 6000, 0.5)
    for w, s, f in ((a, 500.0, 0.03), (a, 520.0, -0.08), (b, 3000.0, 0.0)):
        place(x, w, s, f)
    hits = rp.sync.search(x, {"a": rp.sequence.Pattern([(0, a)]), "b": (rp.sequence.Pattern([(0, b)]), {"n": 2})}, freq=0.1)
    strong = [h for h in hits if h.metric > 100] # (so strong, each also matches the other pattern faintly)
    assert [(h.name, round(h.start), round(h.freq, 2), h.fields) for h in strong] == [
        ("a", 500, 0.03, {}), ("a", 520, -0.08, {}), ("b", 3000, 0.0, {"n": 2})]

@pytest.mark.parametrize("cut", [1, 2, 3])
def test_the_block_cut_changes_nothing(cut):
    rng = np.random.default_rng(cut)
    pattern = costas()
    frame = pattern.waveform()
    x = noise(rng, 30000, 2.0)
    for s, f in ((33.3, 0.02), (9000.0, -0.1), (30000 - len(frame) - 65, 0.07)):
        place(x, frame, s, f)
    x = x.astype(np.complex64)
    stage = lambda: rp.sync.PatternSearch(pattern, freq=0.2)
    whole = rp.Data(x, flush=True) + stage()
    assert len(whole) >= 3
    sizes, rng = [], np.random.default_rng(cut)
    while sum(sizes) < len(x):
        sizes.append(min(int(rng.choice([0, 1, 777, 5000, 11000])), len(x) - sum(sizes)))
    s, st, i, got = stage(), None, 0, []
    for k, n in enumerate(sizes):
        d = rp.Data(x[i:i + n], stream=st, flush=k == len(sizes) - 1)
        st, i = d.stream, i + n
        got += d + s
    key = lambda b: (b.meta.pos, b.ctx["detection"])
    assert list(map(key, got)) == list(map(key, whole))
    assert all(np.array_equal(p.data, q.data) for p, q in zip(got, whole))

def test_pattern_definitions():
    p = rp.sequence.load("pattern/ft8", sps=32)
    assert p.span == 79*32 and p.rate == 200.0 and p.data_length == 58*32 and len(p.waves) == 1 and len(p.segments) == 3
    wspr = rp.sequence.load("pattern/wspr")
    assert len(wspr.segments) == 324 and len(wspr.waves) == 4 and wspr.data_length == wspr.length
    obj = {"base": "sequence", "type": "pattern", "unit": 8, "segments": [
        {"at": {"from": 1, "count": 2, "step": 2}, "tones": [1], "weight": 2}, {"at": 0, "waveform": [1, -1]},
        {"at": 5, "sequence": "barker11", "sps": 2, "secondary": [1, -1]}, {"at": 12, "chirp": -1, "samples": 4}]}
    q = rp.sequence.init("t", obj)
    assert [at for at, _, _ in q.segments] == [8, 24, 0, 40, 96] and q.span == 100 and len(q.waves[2]) == 44
    for bad in ({"at": 0}, {"at": 0, "tones": [1], "chirp": 1}, {"at": 0, "tones": [1], "odd": 2}):
        with pytest.raises(ConfigError):
            rp.sequence.init("b", {**obj, "segments": [bad]})
    with pytest.raises(ValueError, match="data"):
        p.frame(np.zeros(3))

def test_refusals():
    p = rp.sequence.load("pattern/ft8")
    with pytest.raises(ValueError, match="resample"):
        rp.Data(np.zeros(10, np.complex64), Fs=1000.0) + rp.sync.PatternSearch(p)
    for kw in ({"pfa": 0}, {"limit": 0}, {"drift": -1}, {"rep": "bits"}, {"freq": (1, -1)}):
        with pytest.raises(ValueError):
            rp.sync.PatternSearch(p, **kw)
    with pytest.raises(TypeError):
        rp.sync.PatternSearch("gps_ca")
    with pytest.raises(ValueError, match="period"):
        rp.sync.PatternSearch({"a": p, "b": rp.sequence.load("pattern/gps_l1ca")}).searcher(1.0)
    with pytest.raises(ConfigError, match="not a pattern"):
        rp.profile.load("ft8/standard").__class__("x", {"steps": [{"sync": "find_pattern", "sequence": "barker11"}]})


def test_a_subcarrier_makes_each_chip_a_pair_of_halves():
    """"subcarrier": cycles a chip, a square wave in sine phase: BOC(1,1) is +1 then -1 over a chip"""
    p = rp.sequence.init("t", {"base": "sequence", "type": "pattern", "unit": 8, "segments": [{"sequence": "barker11", "sps": 4, "subcarrier": 1}]})
    chips = rp.sequence.load("barker11").chips[0]
    want = np.repeat(chips, 4)*np.tile([1, 1, -1, -1], 11)
    assert np.array_equal(p.waves[0].real, want)
    with pytest.raises(ConfigError, match="samples a chip"):
        rp.sequence.init("t", {"base": "sequence", "type": "pattern", "segments": [{"sequence": "barker11", "sps": 1, "subcarrier": 1}]})
