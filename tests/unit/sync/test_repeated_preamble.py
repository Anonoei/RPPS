"""Frames behind a preamble of frequency-shifted repetitions (rpps.sync.RepeatedPreambleSync, a resource map's "gap")"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError

DEF = {"type": "repeated", "n_fft": 128, "length": 256, "main": 68,
       "copies": [{"at": 0, "of": 0, "length": 68, "shift": 1}, {"at": 196, "of": 68, "length": 60, "shift": 1}],
       "carriers": list(range(-32, 0)) + list(range(1, 33)),
       "fields": [{"name": "kind", "at": [0, 32], "words": ["a53c96f0", "0f0f3333", "5a5ac3c3", "9669a55a"]}]}

@pytest.fixture(autouse=True)
def definitions(tmp_path, monkeypatch):
    import json
    f = tmp_path / "sequence/preamble/test_p.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps(DEF))
    monkeypatch.setattr(rp._config.current, "_EXTRA", [tmp_path] + list(rp._config.current._EXTRA))

def frame_map(kind=2):
    return rp.symbol.ResourceMap(64, 8, {"from": -26, "to": 26}, null=[0], frame=6, name="test",
                                 gap={"preamble": "preamble/test_p", "values": {"kind": kind}},
                                 cells=[{"role": "pilot", "carriers": [-21, -7, 7, 21], "value": 1}])

def signal(rng, frames=5, kind=2, lead=333, cfo=2.7, snr=20.0, drop=()):
    """`frames` frames behind `lead` samples of noise, the carrier `cfo` preamble carriers off; (samples, the values)"""
    m = frame_map(kind)
    data = np.exp(1j*np.pi/2*rng.integers(0, 4, frames*6*48))
    wave = (rp.Data(data.astype(np.complex64), sps=1) * rp.symbol.Carriers(m) + rp.wave.OFDMTx(**m.timing())).data
    assert len(wave) == frames*m.frame_samples == frames*(256 + 6*72)
    wave = wave.copy()
    for k in drop:
        wave[k*m.frame_samples:k*m.frame_samples + 256] = 0
    x = np.r_[np.zeros(lead), wave, np.zeros(40)]
    x = x*np.exp(2j*np.pi*cfo/128*np.arange(len(x)))
    s = 10**(-snr/20)*np.sqrt(np.mean(np.abs(wave)**2)/2)
    return (x + s*(rng.normal(size=len(x)) + 1j*rng.normal(size=len(x)))).astype(np.complex64), data

def run(x, sizes, **kw):
    m = frame_map()
    sync, ofdm = rp.sync.RepeatedPreambleSync(m, shifts=4, **kw), rp.wave.OFDMRx(**m.timing(), back=2)
    eq, carriers = rp.sync.PilotEqualizer(m), rp.symbol.Carriers(m)
    stream, at, out, messages = None, 0, [], []
    for n in sizes:
        d = rp.Data(x[at:at + n], Fs=1e6, stream=stream, flush=at + n >= len(x))
        stream, at = d.stream, at + n
        y = d + sync + ofdm + eq
        out.append(np.asarray((y / carriers).data))
        if stream.control is not None:
            messages = [msg for msg in stream.control.messages]
    return np.concatenate(out), stream.est["preamble"], messages

def test_frames_are_found_however_the_stream_is_cut(rng):
    x, data = signal(rng)
    whole, est, _ = run(x, [len(x)])
    assert est["found"] and est["kind"] == 2 and est["cfo"] == pytest.approx(2.7/128, abs=2e-4)
    assert len(whole) == len(data) and np.mean(np.abs(whole - data) < 0.5) > 0.999
    for seed in range(3):
        r = np.random.default_rng(seed)
        sizes = [0]
        while sum(sizes) < len(x):
            sizes.append(int(r.integers(0, 400)))
        got, again, _ = run(x, sizes)
        np.testing.assert_allclose(got, whole, atol=1e-5)

def test_a_frame_whose_preamble_is_gone_is_taken_where_expected(rng):
    x, data = signal(rng, drop=(2,))
    got, est, _ = run(x, [len(x)])
    assert len(got) == len(data) and np.mean(np.abs(got - data) < 0.5) > 0.999

def test_after_misses_the_search_begins_again(rng):
    x, data = signal(rng, frames=7, drop=(2, 3))
    got, est, _ = run(x, [len(x)], misses=2)
    per = 6*48
    assert len(got) == 6*per and np.mean(np.abs(got[-3*per:] - data[-3*per:]) < 0.5) > 0.999 # frame 3 is passed over

def test_only_the_fields_selected(rng):
    x, _ = signal(rng, kind=1)
    got, est, _ = run(x, [len(x)], select={"kind": 2})
    assert not len(got) and not est["found"]
    got, est, _ = run(x, [len(x)], select={"kind": 1})
    assert len(got) and est["kind"] == 1

def test_noise_gives_nothing(rng):
    x = (rng.normal(size=20000) + 1j*rng.normal(size=20000)).astype(np.complex64)
    got, est, _ = run(x, [5000]*4)
    assert not len(got) and not est["found"]

def test_the_preambles_signalling_round_trips():
    p = rp.sequence.load("preamble/test_p")
    for k in range(4):
        w = p.waveform({"kind": k})
        fields, match = p.decode(np.fft.fft(w[68:196]))
        assert fields == {"kind": k} and match == pytest.approx(1, abs=1e-6)
    with pytest.raises(ValueError, match="0..3"):
        p.waveform({"kind": 4})

def test_a_gap_needs_frames():
    with pytest.raises(ConfigError, match="frame"):
        rp.symbol.ResourceMap(64, 8, {"from": -26, "to": 26}, gap=10)
    with pytest.raises(ConfigError, match="preamble"):
        rp.symbol.ResourceMap(64, 8, {"from": -26, "to": 26}, frame=2, gap={"values": {}})

def test_a_plain_gap_is_passed_over_by_cut(rng):
    t = {"n_fft": 64, "n_cp": 8, "frame": 3, "gap": 50}
    values = np.exp(2j*np.pi*rng.random(64*9)).astype(np.complex64)
    wave = (rp.Data(values, sps=1, Fs=1e6) + rp.wave.OFDMTx(**t)).data
    assert len(wave) == 3*(50 + 3*72) and not np.any(wave[:50]) and not np.any(wave[266:316])
    for sizes in ([len(wave)], [0, 1, 49, 30, 100, 0, 200, 13, len(wave)]):
        stage, stream, at, out = rp.wave.OFDMRx(**t, back=3), None, 0, []
        for n in sizes:
            d = rp.Data(wave[at:at + n], stream=stream, Fs=1e6)
            stream, at = d.stream, at + n
            out.append((d + stage).data)
        np.testing.assert_allclose(np.concatenate(out), values, atol=1e-5)
