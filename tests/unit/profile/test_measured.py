"""Params picked by what was measured (a param's "from": "mod" or "rolloff"): rp.profile.matched, the variants a blind
search tries, and rp.profile.Decoder"""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import rpps as rp
from rpps import _config
from rpps.analysis.identify import capture as SP
from rpps.analysis.identify import match_profile
from rpps.analysis.identify import symbols as identify

MEASURED = {
    "comment": "test: PSK of a measured modulation and roll-off",
    "params": {
        "modulation": {"default": "qpsk", "from": "mod",
                       "choices": {"qpsk": {"name": "qpsk"}, "8psk": {"name": "8psk"}}},
        "rolloff": {"default": "0p35", "from": "rolloff",
                    "choices": {"0p35": {"rolloff": 0.35, "pulse": "rrc/0p35"},
                                "0p20": {"rolloff": 0.20, "pulse": "rrc/0p20"}}}},
    "steps": [
        {"wave": "shape", "pulse": {"param": "rolloff.pulse"}, "sps": 4},
        {"sync": "timing"},
        {"symbol": "constellation", "name": {"param": "modulation.name"}},
        {"code": "fec", "name": "k7_171_133/3_4"}]}

def put(tmp_path, name, obj):
    f = tmp_path/"profile"/"test"/f"{name}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(obj))

@pytest.fixture
def layer(tmp_path, config_layer):
    put(tmp_path, "measured", MEASURED)
    config_layer(tmp_path)
    return tmp_path

# ---- matching

def test_each_param_is_picked_by_its_own_measurement(layer):
    got = rp.profile.matched("test/measured", {"mod": "8psk", "rolloff": 0.23})
    assert got == {"modulation": "8psk", "rolloff": "0p20"}
    assert rp.profile.matched("test/measured", {"rolloff": 0.31}) == {"rolloff": "0p35"}
    assert rp.profile.matched("test/measured", {"mod": "QPSK"}) == {"modulation": "qpsk"}

def test_what_matches_nothing_or_was_not_measured_picks_nothing(layer):
    assert rp.profile.matched("test/measured", {"mod": "16qam", "rolloff": None}) == {}
    assert rp.profile.matched("test/measured", {}) == {}

def test_a_measured_param_is_tried_once(layer):
    V = rp.profile.variants
    assert len(V("test/measured")) == 4
    one = V("test/measured", measured={"mod": "8psk"})
    assert len(one) == 2 and {v["modulation"] for v in one} == {"8psk"}
    assert V("test/measured", measured={"mod": "8psk", "rolloff": 0.19}) == [{"modulation": "8psk", "rolloff": "0p20"}]
    got = rp.profile.candidates(names=["test/measured"], measured={"mod": "qpsk"})
    assert [v["modulation"] for _, v in got] == ["qpsk", "qpsk"]

def test_a_measurement_picks_even_a_param_a_search_leaves_alone(layer):
    obj = json.loads(json.dumps(MEASURED))
    obj["params"]["rolloff"]["identify"] = False
    put(layer, "quiet", obj)
    assert all("rolloff" not in v for v in rp.profile.variants("test/quiet"))
    assert all(v["rolloff"] == "0p20" for v in rp.profile.variants("test/quiet", measured={"rolloff": 0.2}))

def test_list_choices_are_their_own_values(layer):
    obj = {"params": {"beta": {"default": 0.35, "from": "rolloff", "choices": [0.35, 0.2]}},
           "steps": [{"symbol": "constellation", "name": "psk/qpsk"}]}
    put(layer, "listed", obj)
    assert rp.profile.matched("test/listed", {"rolloff": 0.23}) == {"beta": 0.2}

@pytest.mark.parametrize("spec", [
    {"default": "a", "from": "baud", "choices": ["a"]},
    {"default": "a", "from": "mod"},
    {"default": "wide", "from": "rolloff", "choices": ["wide"]}])
def test_a_from_that_can_never_pick_is_refused_at_load(layer, spec):
    put(layer, "bad", {"params": {"p": spec}, "steps": [{"symbol": "constellation", "name": "psk/qpsk"}]})
    with pytest.raises(rp.errors.ConfigError, match="from"):
        rp.profile.load("test/bad")
    with pytest.raises(rp.errors.ConfigError, match="from"):
        rp.profile.info("test/bad")

# ---- the fields choices are read from, and the other measurements

def chooser(layer, name, what, choices, default=None):
    """A profile of one param picked by `what`"""
    default = default or (next(iter(choices)) if isinstance(choices, dict) else choices[0])
    put(layer, name, {"params": {"p": {"default": default, "from": what, "choices": choices}},
                      "steps": [{"symbol": "constellation", "name": "psk/qpsk"}]})
    return f"test/{name}"

def test_a_choice_says_its_constellation_or_pulse_as_profiles_write_them(layer):
    n = chooser(layer, "constellations", "mod", {"a": {"constellation": "psk/qpsk"}, "b": {"constellation": "psk/8psk"}})
    assert rp.profile.matched(n, {"mod": "8psk"}) == {"p": "b"}
    n = chooser(layer, "pulses", "rolloff", {"wide": {"pulse": "rrc/0p35"}, "narrow": {"pulse": "rrc/0p20"}})
    assert rp.profile.matched(n, {"rolloff": 0.21}) == {"p": "narrow"}
    n = chooser(layer, "both", "mod", {"a": {"mod": "8psk", "constellation": "psk/qpsk"}, "b": {"constellation": "psk/bpsk"}})
    assert rp.profile.matched(n, {"mod": "8psk"}) == {"p": "a"} # (the field of the measurement's own name first)

@pytest.mark.parametrize("what,near,far", [("baud", 9500, 7000), ("bw", 12600, 15000), ("cf", 437.1e6, 600e6)])
def test_a_number_picks_the_nearest_choice_within_five_percent(layer, what, near, far):
    values = {"baud": (4800, 9600), "bw": (6250, 12500), "cf": (162.0e6, 435.0e6)}[what]
    n = chooser(layer, f"{what}_fields", what, {"low": {what: values[0]}, "high": {what: values[1]}})
    assert rp.profile.matched(n, {what: near}) == {"p": "high"}
    assert rp.profile.matched(n, {what: far}) == {}
    n = chooser(layer, f"{what}_list", what, list(values))
    assert rp.profile.matched(n, {what: near}) == {"p": values[1]}

def test_a_search_picks_by_the_rate_and_width_it_filters_by(layer):
    n = chooser(layer, "rated", "baud", [4800, 9600])
    assert [v for _, v in rp.profile.candidates(names=[n], baud=9600)] == [{"p": 9600}]
    n = chooser(layer, "wide", "bw", [6250, 12500])
    assert [v for _, v in rp.profile.candidates(names=[n], bw=6300)] == [{"p": 6250}]

def test_the_roll_offs_a_search_asks_for(layer):
    assert rp.profile.rolloffs(["test/measured"]) == [0.2, 0.35]
    assert rp.profile.rolloffs([chooser(layer, "unasked", "mod", ["qpsk"])]) == []
    assert rp.profile.rolloffs(["dvbs2/normal"]) == []
    assert {0.2, 0.35} <= set(rp.profile.rolloffs()) # (every profile searched: the test one among them)

@pytest.mark.parametrize("what,choices", [("baud", ["fast"]), ("bw", {"a": {}}), ("cf", {"a": {"cf": "high"}}),
                                          ("rolloff", {"a": {"pulse": "rc/gauss"}})])
def test_a_choice_with_nothing_to_compare_is_refused(layer, what, choices):
    n = chooser(layer, "nothing", what, choices)
    with pytest.raises(rp.errors.ConfigError, match="from"):
        rp.profile.load(n)

# ---- the blind search

def eight(layer):
    """The profile with a code no shipped 8PSK profile has, so that it is the one named"""
    obj = json.loads(json.dumps(MEASURED))
    obj["steps"][3]["name"] = "k7_171_133/7_8"
    put(layer, "eight", obj)
    return rp.profile.load("test/eight", modulation="8psk")

def test_match_profile_takes_the_measured_roll_off(layer):
    steps = eight(layer).obj["steps"]
    name, got, params = match_profile(steps, measured={"rolloff": 0.21})
    assert name == "test/eight" and params == {"modulation": "8psk", "rolloff": "0p20"}
    assert got[0]["pulse"] == "rrc/0p20"
    assert match_profile(steps)[2]["rolloff"] == "0p35" # (not measured: the default first, as before)

def test_match_profile_reads_a_constellation_in_a_folder_as_a_find_names_it(layer):
    """"psk/8psk" in a profile is the "8psk" a find says: the same definition"""
    obj = json.loads(json.dumps(MEASURED))
    obj["params"]["modulation"]["choices"] = {"qpsk": {"name": "psk/qpsk"}, "8psk": {"name": "psk/8psk"}}
    obj["steps"][-1] = {"code": "fec", "name": "k7_171_133/5_6"}
    put(layer, "folders", obj)
    steps = rp.profile.load("test/folders", modulation="8psk").obj["steps"]
    found = [dict(st, name="8psk") if st.get("symbol") == "constellation" else st for st in steps]
    name, _, params = match_profile(found, measured={"mod": "8psk", "rolloff": 0.21})
    assert name == "test/folders" and params == {"modulation": "8psk", "rolloff": "0p20"}

def test_identify_names_the_profile_at_the_measured_roll_off(layer, rng):
    p = eight(layer)
    d = rp.Data(rng.integers(0, 2, 30000).astype(bool))
    for how, op in p.tx():
        if how == "*":
            d = d*op
    s = np.asarray(d.data)
    s = (s + 0.05*(rng.normal(size=len(s)) + 1j*rng.normal(size=len(s)))).astype(np.complex64)
    got = identify(s, "8psk", differential=False, measured={"rolloff": 0.21})
    assert got.profile_name == "test/eight" and got.profile_params["rolloff"] == "0p20"

def test_framed_builds_the_measured_choice(layer, rng, monkeypatch):
    """A frame-sync profile of the user's: only the choice measured is tried, and named with it"""
    put(layer, "pl", {"extends": "dvbs2/normal", "params": {
        "edge": {"default": "0p35", "from": "rolloff", "choices": ["0p35", "0p20"]}}})
    frames = [{"modcod": 4, "pilots": 1, "sis": 1, "isi": 0}]*6
    p = rp.profile.load("dvbs2/normal")
    dfl = rp.profile.table("dvbs2/modcod").row({**frames[0], "short": 0})["kbch"] - 80
    o = p.tx()(rp.Data(rng.integers(0, 2, dfl*len(frames)).astype(bool), Fs=1e6, sps=1, flush=True), fields=frames)
    y = rp.Data(o.data, Fs=o.Fs, sps=o.sps, delay=o.delay, flush=True) + rp.wave.Matched(rp.signal.filters.load("pulse/rrc/0p35"))
    z = np.tile(np.asarray(y.data)[::o.sps], 3)
    real, tried = rp.profile.load, []
    def load(name, *a, **k):
        if name == "test/pl":
            tried.append(k.get("edge"))
        return real(name, *a, **k)
    monkeypatch.setattr(rp.profile, "load", load)
    det = SimpleNamespace(cfo=0.0, baud=1e6, mod="qpsk", rolloff=0.19)
    got = {t[0]: t[4] for t in SP.framed(z, det, skip=0)}
    assert tried == ["0p20"] and got["test/pl"]["edge"] == "0p20"

# ---- reception: rp.profile.Decoder

OFFSET = 1.2e6

def link(layer, name="rx", baud=None, default="0p35"):
    """A CCSDS TM Reed-Solomon chain whose constellation and roll-off are measured; baud: a fixed symbol rate"""
    obj = _config.read(_config.find("profile", "ccsds/tm_rs"))
    obj = {k: v for k, v in obj.items() if k != "base"}
    obj["params"] = {**obj["params"], "depth": {"default": 1},
                     "modulation": {"default": "bpsk", "from": "mod", "choices": {"bpsk": {"name": "bpsk"}, "qpsk": {"name": "qpsk"}}},
                     "rolloff": {"default": default, "from": "rolloff",
                                 "choices": {"0p35": {"pulse": "rrc/0p35"}, "0p20": {"pulse": "rrc/0p20"}}}}
    obj["steps"][0]["pulse"] = {"param": "rolloff.pulse"}
    obj["steps"][3]["name"] = {"param": "modulation.name"}
    if baud is not None:
        obj["requires"] = {"baud": str(baud), "Fs": "baud*sps", "bw": "1.35*baud", "min_samples": "2*sps*(32 + 8*255)"}
    put(layer, name, obj)
    return f"test/{name}"

def capture(name, rng, esn0=20.0, frames=40, **params):
    """(samples, their rate, symbol rate): `name`'s own transmission at 8 samples a symbol, OFFSET off center. A frame is
    2072 bits: 40 hold the 65536 BPSK symbols a roll-off is measured on"""
    p = rp.profile.load(name, sps=8, **params)
    bits = rng.integers(0, 2, 8*223*frames).astype(bool)
    o = p.tx()(rp.Data(bits, Fs=1e6, sps=1, flush=True))
    x, Fs = np.asarray(o.data, np.complex128), float(o.Fs)
    x = x*np.exp(2j*np.pi*OFFSET/Fs*np.arange(len(x)))
    var = np.mean(np.abs(x)**2)*8/10**(esn0/10)
    x = x + np.sqrt(var/2)*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    return x.astype(np.complex64), Fs, Fs/8

def fed(dec, x, block=None):
    out = []
    if block is None:
        out = dec.feed(x)
    else:
        for i in range(0, len(x), block):
            out += dec.feed(x[i:i + block]) + dec.feed(x[:0])
    return out + dec.close()

@pytest.mark.parametrize("fixed", [True, False])
@pytest.mark.parametrize("rolloff", ["0p35", "0p20"])
def test_decoder_picks_the_roll_off_and_reads_the_frames(layer, rng, fixed, rolloff):
    link(layer)
    x, Fs, baud = capture("test/rx", rng, rolloff=rolloff)
    name = link(layer, "fixed", baud=baud, default="0p20" if rolloff == "0p35" else "0p35") if fixed else "test/rx"
    dec = rp.profile.Decoder(name, Fs=Fs, offset=OFFSET, bw=1.5*baud)
    got = fed(dec, x)
    assert dec.params == {"modulation": "bpsk", "rolloff": rolloff}
    assert sum(m.crc_ok for m in got) >= 6

def test_decoder_picks_the_modulation(layer, rng):
    name = link(layer)
    x, Fs, baud = capture(name, rng, frames=80, modulation="qpsk")
    dec = rp.profile.Decoder(name, Fs=Fs, offset=OFFSET, bw=1.5*baud)
    dec.feed(x)
    assert dec.params["modulation"] == "qpsk"

def test_decoder_keeps_what_the_caller_gives(layer, rng):
    name = link(layer)
    x, Fs, baud = capture(name, rng, rolloff="0p20")
    dec = rp.profile.Decoder(name, Fs=Fs, offset=OFFSET, bw=1.5*baud, rolloff="0p35", modulation="qpsk")
    fed(dec, x)
    assert dec.params == {"modulation": "qpsk", "rolloff": "0p35"}

def test_decoder_uses_the_default_for_an_unlisted_modulation(layer, rng):
    name = link(layer)
    obj = {k: v for k, v in _config.read(_config.find("profile", name)).items() if k != "base"}
    obj["params"]["modulation"]["choices"] = {"bpsk": {"name": "bpsk"}, "16qam": {"name": "16qam"}}
    put(layer, "short", obj)
    x, Fs, baud = capture(name, rng, frames=80, modulation="qpsk")
    dec = rp.profile.Decoder("test/short", Fs=Fs, offset=OFFSET, bw=1.5*baud)
    dec.feed(x)
    assert "modulation" not in dec.params and dec.status["state"] != "measuring"

@pytest.mark.parametrize("fixed", [True, False])
def test_decoder_on_noise_goes_on_measuring(layer, rng, fixed):
    name = link(layer, baud=1e6 if fixed else None)
    x = (rng.standard_normal(200000) + 1j*rng.standard_normal(200000)).astype(np.complex64)
    dec = rp.profile.Decoder(name, Fs=8e6, bw=1.5e6)
    for i in range(0, len(x), 20000):
        assert dec.feed(x[i:i + 20000]) == []
    assert dec.status["state"] == "measuring" and dec.params == {}
    assert dec.close() == [] and dec.params == {} # (at the end a rate that is known is read with the defaults: nothing here)

def test_decoder_picks_alike_however_the_stream_is_cut_and_keeps_it(layer, rng):
    name = link(layer)
    x, Fs, baud = capture(name, rng, rolloff="0p20")
    a, b = (rp.profile.Decoder(name, Fs=Fs, offset=OFFSET, bw=1.5*baud) for _ in range(2))
    ga, gb = fed(a, x), fed(b, x, 1000)
    assert a.params == b.params == {"modulation": "bpsk", "rolloff": "0p20"}
    assert [m.payload for m in ga] == [m.payload for m in gb] and ga
    b.reset()
    assert b.params == a.params and b.status["state"] != "measuring"

@pytest.mark.parametrize("rolloff", ["0p35", "0p20"])
def test_decoder_roll_off_over_seeds(layer, rolloff):
    """Through the Decoder's own channel filter, at 8 dB: the spectrum's edges still say which"""
    name = link(layer, baud=None)
    wrong = 0
    for seed in range(10):
        x, Fs, baud = capture(name, np.random.default_rng(seed), esn0=8.0, rolloff=rolloff)
        dec = rp.profile.Decoder(name, Fs=Fs, offset=OFFSET, bw=1.35*baud)
        dec.feed(x)
        wrong += dec.params.get("rolloff") != rolloff
    assert wrong == 0

def test_a_roll_off_takes_no_longer_a_look_than_a_modulation(layer, rng):
    name = link(layer)
    x, Fs, baud = capture(name, rng, rolloff="0p20")
    dec = rp.profile.Decoder(name, Fs=Fs, offset=OFFSET, bw=1.5*baud)
    dec.feed(x[:8*20000]) # (the lock's window: under 20000 symbols)
    assert dec.status["state"] != "measuring" and dec.params["rolloff"] == "0p20"

@pytest.mark.parametrize("rolloff", ["0p35", "0p20"])
def test_decoder_picks_the_roll_off_through_an_echo(layer, rng, rolloff):
    name = link(layer, default="0p20" if rolloff == "0p35" else "0p35")
    x, Fs, baud = capture(name, rng, rolloff=rolloff)
    d = int(round(0.7*8))
    x[d:] += (0.14*np.exp(1j)*x[:-d]).astype(np.complex64)
    dec = rp.profile.Decoder(name, Fs=Fs, offset=OFFSET, bw=1.5*baud)
    dec.feed(x)
    assert dec.params["rolloff"] == rolloff

@pytest.mark.parametrize("fixed", [True, False])
@pytest.mark.parametrize("flush", [True, False])
def test_a_stream_that_ends_short_is_measured_on_what_there_is(layer, rng, fixed, flush):
    link(layer)
    x, Fs, baud = capture("test/rx", rng, frames=10, rolloff="0p20")
    x = x[:8*4000] # (short of the window a lock waits for)
    name = link(layer, "fixed", baud=baud) if fixed else "test/rx"
    dec = rp.profile.Decoder(name, Fs=Fs, offset=OFFSET, bw=1.5*baud)
    got = dec.feed(x, flush=flush)
    if not flush:
        assert got == [] and dec.status["state"] == "measuring"
        got = dec.close()
    assert dec.params == {"modulation": "bpsk", "rolloff": "0p20"}
    assert sum(m.crc_ok for m in got) >= 1

def test_a_stream_too_short_to_measure_is_read_with_the_defaults(layer, rng):
    name = link(layer, baud=1e6)
    x = (rng.standard_normal(500) + 1j*rng.standard_normal(500)).astype(np.complex64)
    dec = rp.profile.Decoder(name, Fs=8e6, bw=1.5e6)
    assert dec.feed(x, flush=True) == [] and dec.close() == []
    assert rp.profile.Decoder(name, Fs=8e6, bw=1.5e6).close() == [] # (nothing fed)

def test_after_a_short_end_the_next_stream_is_measured_again(layer, rng):
    name = link(layer, baud=1e6)
    noise = (rng.standard_normal(20000) + 1j*rng.standard_normal(20000)).astype(np.complex64)
    dec = rp.profile.Decoder(name, Fs=8e6, bw=1.5e6)
    dec.feed(noise, flush=True)
    dec.reset()
    assert dec.status["state"] == "measuring"

# ---- what the Decoder is told, and a rate that picks

def rated(layer, what="baud"):
    """A chain with its rate set by a param: 1 or 2 MBd (what: the measurement that picks it)"""
    name = link(layer, baud=1e6)
    obj = {k: v for k, v in _config.read(_config.find("profile", name)).items() if k != "base"}
    values = {"baud": (1e6, 2e6), "bw": (1.5e6, 3e6), "cf": (162e6, 435e6)}[what]
    obj["params"] = {**{k: v for k, v in obj["params"].items() if k not in ("modulation", "rolloff")},
                     "rate": {"default": "high", "from": what, "choices": {
                         "low": {what: values[0], "symbols": 1e6}, "high": {what: values[1], "symbols": 2e6}}}}
    obj["steps"][0]["pulse"] = "rrc/0p35"
    obj["steps"][3]["name"] = "bpsk"
    obj["requires"] = {"baud": "rate.symbols", "Fs": "baud*sps", "bw": "1.35*baud", "min_samples": "2*sps*(32 + 8*255)"}
    put(layer, what, obj)
    return f"test/{what}"

@pytest.mark.parametrize("what,told", [("bw", dict(bw=1.5e6)), ("cf", dict(cf=161e6, offset=1e6)), ("baud", dict(baud=1e6))])
def test_decoder_picks_at_once_what_it_is_told(layer, what, told):
    dec = rp.profile.Decoder(rated(layer, what), Fs=8e6, **told)
    assert dec.params == {"rate": "low"} and dec.status["state"] == "searching" and dec.status["baud"] == 1e6

@pytest.mark.parametrize("what", ["bw", "cf"])
def test_decoder_keeps_the_default_for_what_it_is_not_told(layer, what):
    dec = rp.profile.Decoder(rated(layer, what), Fs=24e6)
    assert dec.params == {} and dec.status["state"] == "searching" and dec.status["baud"] == 2e6

def test_decoder_measures_a_rate_that_picks(layer, rng):
    name = rated(layer)
    x, Fs, baud = capture(name, rng, rate="low")
    assert baud == 1e6
    dec = rp.profile.Decoder(name, Fs=Fs, offset=OFFSET)
    assert dec.status["state"] == "measuring"
    got = fed(dec, x)
    assert dec.params == {"rate": "low"} and sum(m.crc_ok for m in got) >= 6

# ---- the blind search's other measurements

def test_acquire_fits_the_pulse_only_when_asked(layer, rng):
    x, Fs, baud = capture(link(layer), rng, rolloff="0p20")
    z = x*np.exp(-2j*np.pi*OFFSET/Fs*np.arange(len(x)))
    for pulses, want in (((0.2, 0.35), 0.2), ((), None)):
        d = rp.Data(z.astype(np.complex64), Fs=Fs, flush=True)
        out = d + rp.sync.Acquire(pulses=pulses)
        assert out.stream.det.pulse == want

def test_a_search_works_out_the_roll_offs_asked_for_once(layer, monkeypatch):
    catalogue = sys.modules["rpps.profile.catalogue"] # (the name in rp.profile is the function)
    real, read = catalogue._definition, []
    monkeypatch.setattr(catalogue, "_definition", lambda name: read.append(name) or real(name))
    with rp.code.sharing():
        first = rp.profile.rolloffs()
        n = len(read)
        assert rp.profile.rolloffs() == first and len(read) == n > 0
    rp.profile.rolloffs()
    assert len(read) == 2*n # (outside a search: as the files say now)

def test_a_chain_asks_for_what_the_profiles_pick_by(layer):
    from rpps.analysis.identify.capture._chain import _Chain
    sig = SimpleNamespace(mid=1e6, width=1.5e6, holds=0)
    c = _Chain(sig, 8e6, False, ch=SimpleNamespace(Fs=4e6), cf=161e6)
    assert 0.2 in c.acq.pulses and c.fec.measured == {"bw": 1.5e6, "cf": 162e6}
    assert _Chain(sig, 8e6, False, ch=SimpleNamespace(Fs=4e6)).fec.measured == {"bw": 1.5e6}

def test_framed_picks_by_the_pulse_fit_and_what_the_chain_knows(layer, monkeypatch):
    seen = []
    monkeypatch.setattr(rp.profile, "candidates", lambda *a, **k: seen.append(k["measured"]) or [])
    det = SimpleNamespace(cfo=0.0, baud=1e6, mod="qpsk", rolloff=0.3, pulse=0.2)
    SP.framed(np.ones(30000, np.complex64), det, skip=0, measured={"cf": 162e6})
    assert seen == [{"mod": "qpsk", "rolloff": 0.2, "cf": 162e6}]

def test_a_fixed_rate_search_picks_by_the_carrier(layer, monkeypatch):
    seen = []
    monkeypatch.setattr(rp.profile, "candidates", lambda *a, **k: seen.append(k) or [])
    from rpps.analysis.identify.capture._framed import shipped
    shipped(np.zeros(1000, np.complex64), 8e6, 1e6, 1.5e6, cf=161e6)
    assert seen[0]["bw"] == 1.5e6 and seen[0]["measured"] == {"cf": 162e6}

def test_decoder_reads_a_turned_over_spectrum_and_builds_from_what_identify_gives(layer, rng):
    name = link(layer, default="0p35")
    x, Fs, baud = capture(name, rng, rolloff="0p35")
    demod = {"profile": name, "params": {"modulation": "bpsk", "rolloff": "0p35"}, "offset": -OFFSET, "baud": baud,
             "bw": 1.5*baud, "inverted_spectrum": True}
    got = fed(rp.profile.Decoder.from_demod(demod, Fs), np.conj(x), block=10007) # (turned over: it sits at -OFFSET)
    assert sum(m.crc_ok for m in got) >= 6 and got[0].freq is None
    with pytest.raises(ValueError, match="unknown keys"):
        rp.profile.Decoder.from_demod({**demod, "sps": 8}, Fs)

def test_decoder_filters_an_fm_channel_before_its_discriminator(rng):
    """AX.25's audio from an FM channel in samples several times its width: noise outside it would take frames"""
    p = rp.profile.load("ax25/afsk1200", sps=10)
    waves, s, tx = [], None, p.tx()
    for i in range(10):
        d = rp.Data(bytes(rng.integers(0, 256, 40).astype(np.uint8)), Fs=1200.0, sps=1, stream=s, flush=i == 9)
        s = d.stream
        o = tx(d)
        waves += [np.asarray(o.data), np.zeros(len(o.data)//4, np.complex64)]
    x = np.concatenate(waves) # (tones about 0: on the air they are about 1700 Hz)
    Fs = float(o.Fs)
    audio = np.real(x*np.exp(2j*np.pi*1700/Fs*np.arange(len(x))))
    fm = np.exp(2j*np.pi*3000/Fs*np.cumsum(audio))
    y = rp.signal.sample.resample_poly(fm, 4, 1) # 48 kS/s: nearly four times the 12.5 kHz channel
    var = np.mean(np.abs(y)**2)*(48000/12500)/10 # 10 dB SNR in the channel
    y = y + np.sqrt(var/2)*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))
    got = fed(rp.profile.Decoder("ax25/afsk1200", Fs=48000.0), y.astype(np.complex64))
    assert sum(m.crc_ok for m in got) >= 8
