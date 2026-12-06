"""Parameters found at acquisition (rpps.profile.detect): a framed stream whose scrambler is one of two, told by which
one's headers check out"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.types import Rep
from rpps.errors import ConfigError

FRAME, WINDOW = 96, 960

PROFILE = """{"comment": "test",
 "params": {"scr": {"default": "drm_energy", "choices": {"drm_energy": {}, "dvbs2_bb": {}}},
            "kind": {"default": 0, "choices": [0, 1, 2, 3]}},
 "detect": {"params": ["scr"], "window": 960, "accept": {"message": "sig", "count": 3}, %s
            "learn": {"message": "sig", "params": {"kind": {"calc": "kind"}}}},
 "steps": [{"code": "uncoded", "id": "u"},
           {"code": "scramble", "id": "s", "name": {"expr": "'additive/' + scr"}, "length": 96},
           {"link": "header", "id": "sig", "name": "test_det/sig"}]}"""

@pytest.fixture(autouse=True)
def definitions(tmp_path, monkeypatch):
    def put(path, text):
        f = tmp_path / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    put("header/link/test_det/sig.json", '{"type": "link", "comment": "test", "framed": true, "length": 96,'
        ' "fields": [{"name": "kind", "bits": 8}, {"name": "n", "bits": 8}], "crc": "crc16_genibus"}')
    put("profile/test_det/once.json", PROFILE % "")
    put("profile/test_det/again.json", PROFILE % '"lost": {"windows": 2},')
    monkeypatch.setattr(rp._config.current, "_EXTRA", [tmp_path] + list(rp._config.current._EXTRA))

def stream(parts, rng):
    """Bits of frames [(scrambler, count, kind)]"""
    head = rp.link.load("header/test_det/sig")
    out, n = [], 0
    for scr, count, kind in parts:
        for _ in range(count):
            f = rng.integers(0, 2, FRAME).astype(bool)
            f[:32] = head.build({"kind": kind, "n": n % 256})
            s = rp.code.scram.load(f"additive/{scr}")
            out.append(np.asarray((rp.Data(f) * s).data, bool))
            n += 1
    return np.concatenate(out)

def run(p, bits, cuts=None, **kw):
    rx, st, at, got = p.rx(start=Rep.CHANNEL, **kw), None, 0, []
    for n in cuts if cuts is not None else [len(bits)]:
        d = rp.Data(bits[at:at + n], stream=st, flush=at + n >= len(bits))
        d, st, at = d.derive(d.data, d.CAT, d.DT, rep=Rep.CHANNEL), d.stream, at + n
        rx(d)
        got += rx.take_messages()
    return rx, got

def cuts_of(n, rng, most):
    sizes = []
    while sum(sizes) < n:
        sizes.append(int(rng.integers(0, most)))
    return sizes

def keys(messages):
    return [(m.sample, m.crc_ok, m.fields["n"]) for m in messages if m.crc_ok]

def test_the_candidate_that_checks_out_is_taken_from_its_windows_start(rng):
    noise = rng.integers(0, 2, 2*WINDOW).astype(bool)
    bits = np.concatenate((noise, stream([("dvbs2_bb", 40, 2)], rng)))
    p = rp.profile.load("test_det/once")
    rx, got = run(p, bits)
    assert isinstance(rx, rp.profile.DetectRunner) and rx.found == {"scr": "dvbs2_bb", "kind": 2}
    assert [m.sample for m in got if m.crc_ok] == [2*WINDOW + k*FRAME for k in range(40)] # nothing of the window lost
    for most in (50, 3000):
        again, cut = run(p, bits, cuts_of(len(bits), rng, most) + [0])
        assert again.found == rx.found and keys(cut) == keys(got)

def test_a_given_param_pins_it(rng):
    bits = stream([("dvbs2_bb", 20, 1)], rng)
    rx, got = run(rp.profile.load("test_det/once", scr="drm_energy"), bits) # still learns, from the one candidate
    assert rx.found is None and not got
    rx, got = run(rp.profile.load("test_det/once", scr="dvbs2_bb"), bits)
    assert rx.found == {"scr": "dvbs2_bb", "kind": 1} and len(got) == 20
    plain = rp.profile.load("test_det/once", scr="dvbs2_bb", kind=3).rx()
    assert not isinstance(plain, rp.profile.DetectRunner)

def test_detects_again_only_with_lost(rng):
    bits = stream([("drm_energy", 30, 1), ("dvbs2_bb", 70, 3)], rng)
    once, got = run(rp.profile.load("test_det/once"), bits)
    assert once.found == {"scr": "drm_energy", "kind": 1} and sum(m.crc_ok for m in got) == 30
    p = rp.profile.load("test_det/again")
    rx, got = run(p, bits)
    assert rx.found == {"scr": "dvbs2_bb", "kind": 3}
    good = [m.sample for m in got if m.crc_ok]
    # the change at 2880 (a window's start): two windows without a good frame, then the search from the next
    assert good == [k*FRAME for k in range(30)] + [k*FRAME for k in range(50, 100)]
    again, cut = run(p, bits, cuts_of(len(bits), rng, 700) + [0])
    assert keys(cut) == keys(got)

def test_a_stream_that_ends_inside_the_first_window(rng):
    bits = stream([("dvbs2_bb", 4, 0)], rng)
    rx, got = run(rp.profile.load("test_det/once"), bits, [100, 0, len(bits)])
    assert rx.found["scr"] == "dvbs2_bb" and len(got) == 4

def test_kinds_and_what_is_refused():
    p = rp.profile.load("test_det/once")
    with pytest.raises(ConfigError, match="no message kinds"):
        p.rx(kinds={"nothing"})
    with pytest.raises(ConfigError, match="parallel"):
        p.rx(start=Rep.CHANNEL, parallel=object())
    base = {"steps": [{"code": "uncoded", "id": "u"}], "params": {"a": {"default": 1}}}
    with pytest.raises(ConfigError, match="choices"):
        rp.profile.profile.Profile("t", {**base, "detect": {"params": ["a"], "window": 1, "accept": {"message": "u"}}})
    with pytest.raises(ConfigError, match="try"):
        rp.profile.profile.Profile("t", {**base, "detect": {"params": [], "try": {"b": [1]}, "window": 1,
                                                            "accept": {"message": "u"}}})

def test_a_reset_receiver_searches_again(rng):
    rx = rp.profile.load("test_det/once").rx(start=Rep.CHANNEL)
    for scr, kind in (("drm_energy", 1), ("dvbs2_bb", 3), ("drm_energy", 1)):
        data = _channel(stream([(scr, 20, kind)], rng))
        data.flush = True # (derive keeps the items, not the end of the stream)
        rx(data)
        assert rx.found == {"scr": scr, "kind": kind} and len(rx.take_messages()) == 20
        assert rx.reset() is rx and rx.found is None

def _channel(bits):
    d = rp.Data(bits, flush=True)
    return d.derive(d.data, d.CAT, d.DT, rep=Rep.CHANNEL)

def test_rewind_reads_the_windows_a_change_was_in(rng, tmp_path):
    (tmp_path/"profile/test_det/back.json").write_text(PROFILE % '"lost": {"windows": 2, "rewind": true},')
    bits = stream([("drm_energy", 30, 1), ("dvbs2_bb", 60, 1)], rng) # (the change at a window's edge: 3 windows in)
    got = {}
    for name in ("again", "back"):
        rx, msgs = run(rp.profile.load(f"test_det/{name}"), bits)
        assert rx.found["scr"] == "dvbs2_bb"
        got[name] = [m.sample for m in msgs if m.crc_ok]
        for most in (50, 3000):
            _, cut = run(rp.profile.load(f"test_det/{name}"), bits, cuts_of(len(bits), rng, most) + [0])
            assert [m.sample for m in cut if m.crc_ok] == got[name]
    assert got["back"] == [k*FRAME for k in range(90)]                 # every frame
    assert got["again"] == [k*FRAME for k in range(90) if not 30 <= k < 50] # (two windows of ten frames lost)

def test_controls_with_when_and_a_candidates_own_rate():
    obj = {"params": {"a": {"default": 1, "choices": [1, 2]}}, "controls": {"x": {"when": "a == 2", "drive": {}}, "y": {"drive": {}}}}
    assert set(rp._config.resolve(obj)["controls"]) == {"y"}
    assert rp._config.resolve(obj, {"a": 2})["controls"] == {"x": {"drive": {}}, "y": {"drive": {}}}
