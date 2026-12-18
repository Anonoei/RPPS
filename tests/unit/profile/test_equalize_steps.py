"""A profile's equalize methods with known symbols (rpps.profile.steps): lms training, ls on a layout, dfe and mlse"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.types import Rep
from rpps.errors import ConfigError

LAYOUT = {"data": 32, "runs": [{"at": 32, "phases": [1, 3, 5, 7, 1, 1, 7, 3, 5, 1, 3, 3, 7, 5, 1, 7], "order": 8}]}
CONST = "psk/qpsk"
STEPS = {
    "ls": [{"sync": "equalize", "method": "ls", "constellation": CONST, "layout": LAYOUT, "repeat": True, "taps": 9,
            "feedback": 2, "min_symbols": 240},
           {"symbol": "pilots", "layout": LAYOUT, "repeat": True}, {"symbol": "constellation", "name": CONST}],
    "dfe": [{"sync": "equalize", "method": "dfe", "constellation": CONST, "layout": LAYOUT, "repeat": True, "channel": 3},
            {"symbol": "pilots", "layout": LAYOUT, "repeat": True}, {"symbol": "constellation", "name": CONST}],
    "mlse": [{"sync": "equalize", "method": "mlse", "constellation": CONST, "layout": LAYOUT, "repeat": True, "channel": 3}],
}

def loop(p, nbits, gains=(1, 0, 0.5j), cut=1000):
    bits = np.random.default_rng(1).integers(0, 2, nbits).astype(bool)
    x = p.tx()(rp.Data(bits, Fs=2400.0, sps=1, flush=True))
    y = np.convolve(x.data, gains)[:len(x)].astype(np.complex64)
    rx, stream, out = p.rx(), None, []
    for a in range(0, len(y), cut):
        d = rp.Data(y[a:a + cut], Fs=2400.0, sps=1, stream=stream, flush=a + cut >= len(y))
        stream = d.stream
        out.append(np.asarray(rx(d).data) < 0)
    return bits, x, np.concatenate(out)

@pytest.mark.parametrize("name", STEPS)
def test_profile_round_trip(name):
    p = rp.profile.Profile("test/" + name, {"steps": STEPS[name] + [{"code": "uncoded"}]})
    bits, x, got = loop(p, 64*60)
    assert len(x) == 48*60 and np.array_equal(got, bits)

def test_mlse_step_gives_channel_bits_and_scrambles():
    step = {**STEPS["mlse"][0], "detector": "dfe", "scramble": {"phases": [0, 3, 5, 6, 1], "order": 8}}
    p = rp.profile.Profile("test/scr", {"steps": [step, {"code": "uncoded"}]})
    assert p.steps[0].gives == Rep.CHANNEL
    bits, x, got = loop(p, 64*20)
    assert np.array_equal(got, bits)
    turned = np.asarray(x.data)[:48].reshape(-1)[:5]
    plain = rp.symbol.load(CONST).modulate(bits[:10])
    assert np.allclose(turned, plain*np.exp(2j*np.pi*np.array([0, 3, 5, 6, 1])/8), atol=1e-6)

def test_lms_takes_training():
    known = np.exp(1j*np.pi/4*(2*np.random.default_rng(2).integers(0, 4, 200) + 1))
    for training in ([[float(v.real), float(v.imag)] for v in known], {"layout": {"data": 4, "runs": [
            {"at": 0, "values": [[float(v.real), float(v.imag)] for v in known]}]}}):
        p = rp.profile.Profile("test/lms", {"steps": [
            {"sync": "equalize", "method": "lms", "constellation": CONST, "taps": 7, "training": training}]})
        eq = p.steps[0].rx[0][1]
        assert np.allclose(eq.training, known, atol=1e-6)
    p = rp.profile.Profile("test/none", {"steps": [{"sync": "equalize", "method": "lms"}]})
    assert p.steps[0].rx[0][1].training is None

def test_step_errors():
    for bad in ({"method": "dfe", "constellation": CONST}, {"method": "mlse", "layout": LAYOUT},
                {"method": "dfe", "constellation": CONST, "layout": LAYOUT, "channel": 12},
                {"method": "ls", "constellation": CONST, "blind": True, "feedback": 2},
                {"method": "lms", "training": {"layout": LAYOUT}}):
        with pytest.raises(ConfigError):
            rp.profile.Profile("test/bad", {"steps": [{"sync": "equalize", **bad}]})

@pytest.mark.parametrize("method", ["mlse", "dfe"])
def test_frame_sync_drives_the_frames(method):
    """Bursts that start with a preamble (in the layout), apart by noise: the frame sync's starts restart the equalizer's
    frames, and the pilot remover's"""
    z = rp.sequence.zadoff_chu(25, 63)
    layout = {"data": 160, "runs": [
        {"at": 0, "values": [[float(v.real), float(v.imag)] for v in z]},
        {"at": 143, "phases": [0, 3, 5, 6, 1, 2, 7, 4, 4, 1, 6, 0, 2, 5, 3, 7], "order": 8},
        {"at": 239, "phases": [1, 6, 0, 2, 5, 3, 7, 0, 3, 5, 6, 1, 2, 7, 4, 4], "order": 8}]}
    steps = [{"sync": "find_word", "zc": {"roots": [25], "length": 63}, "id": "frame", "max_length": 255},
             {"sync": "equalize", "id": "eq", "method": method, "constellation": CONST, "layout": layout, "channel": 3}]
    drive = {"eq": {"frame": "frame"}}
    if method == "dfe":
        steps += [{"symbol": "pilots", "id": "pil", "layout": layout}, {"symbol": "constellation", "name": CONST}]
        drive["pil"] = {"frame": "frame"}
    p = rp.profile.Profile("test/burst", {"steps": steps + [{"code": "uncoded"}], "controls": {"frame": {"drive": drive}}})
    bits = np.random.default_rng(1).integers(0, 2, 320*6).astype(bool)
    x = np.asarray(p.tx()(rp.Data(bits, Fs=2400.0, sps=1, flush=True)).data)
    assert len(x) == 255*6
    gap = np.zeros(37, np.complex64)
    y = np.concatenate([gap] + [np.concatenate((np.convolve(f, [1, 0.4j, 0.2]), gap)) for f in x.reshape(-1, 255)])
    rng = np.random.default_rng(3)
    y = (y + 0.03*(rng.normal(size=len(y)) + 1j*rng.normal(size=len(y)))).astype(np.complex64)
    for cut in (len(y), 100):
        rx, stream, out = p.rx(), None, []
        for a in range(0, len(y), cut):
            d = rp.Data(y[a:a + cut], Fs=2400.0, sps=1, stream=stream, flush=a + cut >= len(y))
            stream = d.stream
            out.append(np.asarray(rx(d).data) < 0)
        assert np.array_equal(np.concatenate(out), bits)
