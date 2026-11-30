"""Constellations: the class and its definitions, the generated ones, their maps, LLRs and error rates"""
import numpy as np
import pytest

import rpps as rp
from rpps.symbol import Mapping, mapping as mapping_mod
from rpps.symbol import shapes
from support.signals import awgn

def test_bits_per_symbol_follows_the_points():
    for M, bps in ((2, 1), (4, 2), (8, 3), (16, 4), (64, 6)):
        c = rp.symbol.Constellation(np.exp(1j*2*np.pi*np.arange(M)/M))
        assert c.bits_per_symbol == bps and c.order == M
    with pytest.raises(rp.errors.ConfigError):
        rp.symbol.Constellation([1, -1, 1j])

def test_instances_do_not_share_state():
    a, b = rp.symbol.Constellation([1, -1]), rp.symbol.Constellation([1, -1])
    assert a.mapping is not b.mapping and a.points is not b.points
    a.mapping.arr[0] = 1
    a.mapping.arr[1] = 0
    assert b.mapping.arr.tolist() == [0, 1]
    assert rp.symbol.ASK.__name__ == "ASK" and rp.symbol.generate("4ASK").points is not rp.symbol.generate("4ASK").points

def test_default_labels_are_the_points_in_order():
    c = rp.symbol.Constellation(np.exp(1j*np.arange(4)))
    assert c.mapping.arr.tolist() == [0, 1, 2, 3]
    bits = np.array([0, 1, 1, 0], bool) # value 1, then 2
    assert np.allclose(c.modulate(bits), c.points[[1, 2]])

def test_first_bit_is_the_most_significant_on_every_host():
    c = rp.symbol.Constellation(np.exp(1j*2*np.pi*np.arange(8)/8))
    assert c.labels()[5].tolist() == [1, 0, 1] and c.labels()[1].tolist() == [0, 0, 1]
    assert np.allclose(c.modulate(np.array([1, 0, 0], bool)), c.points[4])

def test_mapping_of_nothing_is_empty():
    assert len(Mapping(None)) == 0 and len(Mapping([])) == 0

def test_expand_maps_leaves_the_callers_maps_alone():
    pts = np.exp(1j*(np.pi/4 + np.pi/2*np.arange(4)))
    given = [Mapping([0, 1, 3, 2], "Grey")]
    out = mapping_mod.expand_maps(pts, given)
    assert given[0].comment == "Grey Normal" and len(given) == 1 and len(out) == 8
    assert out[0].comment == "R000 Grey Normal" and out[0] is not given[0]

def test_bad_maps_are_refused():
    c = rp.symbol.load("QPSK")
    with pytest.raises(ValueError):
        c.set_mapping([0, 1, 1, 2])
    with pytest.raises(ValueError):
        c.set_mapping([0, 1, 2])

def test_points_are_normalised_unless_told_not_to():
    obj = {"base": "constellation", "points": [{"re": 3, "im": 0}, {"re": -3, "im": 0}]}
    assert np.mean(np.abs(rp.symbol.init("x", obj).points)**2) == pytest.approx(1.0)
    raw = rp.symbol.init("x", {**obj, "normalize": False})
    assert np.allclose(raw.points, [3, -3])

def test_a_config_can_put_points_anywhere_with_any_map():
    """A 4-point constellation of arbitrary shape, points as polar, rectangular and pairs, with a made-up labelling"""
    obj = {"base": "constellation", "comment": "irregular",
           "points": [{"mag": 1, "pha": 0}, {"re": 0.0, "im": 2.0}, [-1.5, 0.0], {"mag": 0.5, "pha": 270}],
           "maps": [{"map": [3, 1, 0, 2], "comment": "odd"}]}
    c = rp.symbol.init("irregular", obj)
    assert c.order == 4 and c.mapping.arr.tolist() == [3, 1, 0, 2]
    pts = c.points*np.sqrt(np.mean(np.abs([1, 2, 1.5, 0.5])**2))
    assert np.allclose(pts, [1, 2j, -1.5, -0.5j])
    msg = np.random.default_rng(0).integers(0, 2, 400).astype(bool)
    llr = c.llr(c.modulate(msg), noise_var=0.01)
    assert np.array_equal(llr < 0, msg)
    # point 0 carries value 3 (bits 11)
    assert np.allclose(c.modulate(np.array([1, 1], bool)), c.points[0])

def test_a_config_without_points_is_an_error():
    with pytest.raises(rp.errors.ConfigError):
        rp.symbol.init("none", {"base": "constellation"})

def test_a_config_file_in_a_user_directory(tmp_path, config_layer):
    from rpps._config import format_json
    d = tmp_path / "constellation"
    d.mkdir(parents=True)
    (d / "diamond.json").write_text(format_json({"points": [[1, 0], [0, 1], [-1, 0], [0, -1]],
                                                  "maps": [{"map": [0, 1, 3, 2], "comment": "Grey"}]}))
    config_layer(tmp_path)
    c = rp.symbol.load("diamond")
    assert c.order == 4 and "diamond" in rp.symbol.ls()["constellation"]

def test_shapes_are_generated_and_definitions_loaded():
    assert rp.symbol.generate("16QAM").order == 16 and rp.symbol.generate("OOK").order == 2 and rp.symbol.generate("8PSK").bits_per_symbol == 3
    assert rp.symbol.load("8PSK").bits_per_symbol == 3 # psk/8psk, a definition
    assert rp.symbol.load("16QAM").name == "16QAM" # qam/16qam, a definition (bare names match either case)
    with pytest.raises(rp.errors.ConfigError, match="generate"):
        rp.symbol.load("64QAM")
    with pytest.raises(rp.errors.ConfigError):
        rp.symbol.load("nonsense")
    assert rp.symbol.load_or_generate("64QAM").order == 64 # Names from a detector, either kind

def test_bpsk_is_on_the_real_axis_however_made():
    for c in (rp.symbol.PSK(2), rp.symbol.generate("BPSK"), rp.symbol.load("psk/bpsk")):
        assert np.allclose(sorted(c.points.real), [-1, 1]) and np.allclose(c.points.imag, 0)

def test_rings_and_rotate_build_points(tmp_path, config_layer):
    from rpps._config import format_json
    d = tmp_path / "constellation" / "x"
    d.mkdir(parents=True)
    (d / "ring8.json").write_text(format_json({"comment": "8PSK as a ring", "rings": [{"n": 8}]}))
    (d / "ring8_axes.json").write_text(format_json({"extends": "x/ring8", "comment": "turned", "rotate": -22.5}))
    (d / "two.json").write_text(format_json({"comment": "4+12", "params": {"gamma": 2.0},
                                              "rings": [{"n": 4, "pha": 45}, {"n": 12, "mag": {"param": "gamma"}, "pha": 15}],
                                              "normalize": False}))
    config_layer(tmp_path)
    assert np.allclose(rp.symbol.load("x/ring8").points, rp.symbol.load("psk/8psk").points)
    assert np.allclose(np.angle(rp.symbol.load("x/ring8_axes").points[:2], deg=True), [0, 45])
    two = rp.symbol.load("x/two", gamma=3.0)
    assert np.allclose(np.abs(two.points), [1]*4 + [3]*12)
    assert np.allclose(np.abs(rp.symbol.load("x/two").points), [1]*4 + [2]*12)

NAMES = [n for cat, names in rp.symbol.ls().items() for n in names] # every constellation definition
assert NAMES, "no constellation definitions found" # an empty list would silently skip the tests below

def load(name):
    """With the example values of any parameters it takes (the APSK parents' radii)"""
    return rp.symbol.load(name, **rp._config.examples(rp._config.read(rp._config.find("constellation", name))))

@pytest.mark.parametrize("name", NAMES)
def test_constellation_normalised(name):
    pts = np.asarray(load(name).points)
    assert len(pts) == 2**int(np.log2(len(pts)))
    assert np.mean(np.abs(pts)**2) == pytest.approx(1.0, rel=0.05)

@pytest.mark.parametrize("name", NAMES)
def test_mod_demod_round_trip(name, rng):
    m = load(name)
    m.set_mapping(m.maps[0])
    msg = rp.Data(bytes(rng.integers(0, 256, 24).astype(np.uint8))).as_bits() # 192 bits: whole symbols for 1, 2, 3 bits/symbol
    out = (msg * m) / m
    assert out.as_bytes().hex == msg.as_bytes().hex

GENERATED = ["bpsk", "qpsk", "8psk", "16psk", "16qam", "32qam", "64qam", "128qam", "256qam", "4ask", "8ask", "ook", "16apsk", "32apsk"]

def bits_for(m, n_sym, rng):
    return rng.integers(0, 2, m.bits_per_symbol*n_sym).astype(bool)

@pytest.mark.parametrize("name", GENERATED)
def test_round_trip_and_unit_power(name, rng):
    m = rp.symbol.load_or_generate(name)
    assert len(set(m.mapping.arr.tolist())) == m.order
    bits = bits_for(m, 2000, rng)
    syms = rp.Data(bits) * m
    assert np.array_equal((syms / m).bits(), bits)
    if name != "ook":
        assert np.mean(np.abs(syms.data)**2) == pytest.approx(1.0, rel=0.1)

@pytest.mark.parametrize("M", [4, 16, 64, 256])
def test_square_qam_is_gray(M):
    pts, lab = shapes.qam(M)
    d = np.abs(pts[:, None] - pts[None, :])
    np.fill_diagonal(d, np.inf)
    near = np.argwhere(np.abs(d - d.min()) < 1e-9)
    assert all(bin(int(lab[i]) ^ int(lab[j])).count("1") == 1 for i, j in near)

@pytest.mark.parametrize("M", [32, 128])
def test_cross_qam_is_nearly_gray(M):
    pts, lab = shapes.qam(M)
    d = np.abs(pts[:, None] - pts[None, :])
    np.fill_diagonal(d, np.inf)
    near = np.argwhere(np.abs(d - d.min()) < 1e-9)
    assert np.mean([bin(int(lab[i]) ^ int(lab[j])).count("1") for i, j in near]) < 2.0
    assert sorted(lab.tolist()) == list(range(M))

def q(x):
    from math import erfc, sqrt
    return 0.5*erfc(x/sqrt(2))

@pytest.mark.parametrize("name,esn0,theory", [
    ("qpsk", 6.0, lambda e: q(np.sqrt(e))),            # per bit, Gray: Q(sqrt(Es/N0))
    ("16qam", 12.0, lambda e: 0.75*q(np.sqrt(e/5))),   # ~ (3/4) Q(sqrt(Es/(5 N0)))
])
def test_error_rate_matches_theory(name, esn0, theory, rng):
    m = rp.symbol.load_or_generate(name)
    bits = bits_for(m, 60000, rng)
    syms = (rp.Data(bits) * m).data
    noisy, _ = awgn(syms, esn0, rng)
    got = np.mean((rp.Data(noisy, sps=1) / m).bits() != bits)
    want = theory(10**(esn0/10))
    assert got == pytest.approx(want, rel=0.2)

def test_llr_signs_match_bits_and_grow_with_snr(rng):
    m = rp.symbol.load_or_generate("16qam")
    bits = bits_for(m, 4000, rng)
    syms = (rp.Data(bits) * m).data
    lo, _ = awgn(syms, 8.0, rng)
    hi, _ = awgn(syms, 20.0, rng)
    l_lo, l_hi = (rp.Data(x, sps=1) / m for x in (lo, hi))
    assert l_hi.is_soft
    assert np.mean((l_hi.data < 0) == bits) > 0.999
    assert np.mean(np.abs(l_hi.data)) > np.mean(np.abs(l_lo.data))

def test_generated_names_and_errors():
    assert rp.symbol.generate("16QAM").order == 16
    assert rp.symbol.generate("QAM64").order == 64
    with pytest.raises(rp.errors.ConfigError, match="generate"): # load reads definitions only, and says where shapes are
        rp.symbol.load("64QAM")
    assert rp.symbol.PSK(16).order == 16
    assert rp.symbol.APSK(rings=(8, 8)).order == 16
    with pytest.raises(rp.errors.ConfigError):
        rp.symbol.load("nonsense")
    with pytest.raises(rp.errors.ConfigError):
        rp.symbol.generate("nonsense")

def test_pipeline_with_a_generated_modulation(rng):
    ecc = rp.code.load("block/hamming/7_4")
    link = rp.code.scram.load("v35") * ecc * rp.symbol.QAM(16)
    raw = bytes(rng.integers(0, 256, 66).astype(np.uint8))
    assert (rp.Data(raw) * link / link).as_bytes().hex == raw.hex()

def test_a_modulation_starts_on_its_first_map_and_can_pick_another():
    m = rp.symbol.load_or_generate("QPSK")
    assert np.array_equal(m.mapping.arr, m.maps[0].arr)
    by_index = rp.symbol.load_or_generate("QPSK", 2).mapping.arr
    by_word = rp.symbol.load_or_generate("QPSK", "R180").mapping.arr
    assert np.array_equal(by_index, by_word) and not np.array_equal(by_index, m.maps[0].arr)
    assert np.array_equal(m.set_mapping([3, 2, 1, 0]).mapping.arr, [3, 2, 1, 0])
    with pytest.raises(ValueError):
        rp.symbol.load_or_generate("QPSK", "Grey") # Matches every map
    bits = np.random.default_rng(0).integers(0, 2, 200).astype(bool)
    for i in range(4):
        mm = rp.symbol.load_or_generate("QPSK", i)
        assert np.array_equal((rp.Data(bits) * mm / mm).bits(), bits)

@pytest.mark.parametrize("name", ["bpsk", "qpsk", "8psk", "16psk", "16qam", "32qam", "64qam", "4ask", "16apsk"])
def test_every_generated_map_undoes_its_channel(name, rng):
    """A signal sent on the first map and turned (and spectrally inverted) by the channel decodes on the map that says so"""
    base = rp.symbol.load_or_generate(name)
    # The first map's turns, which come first (a labelling of its own after them, 16QAM's 3GPP, is not one)
    maps = [m for m in base.maps if m.comment.startswith("R")]
    assert len({tuple(m.arr.tolist()) for m in maps}) == len(maps) # No duplicates
    assert sum(m.inverted for m in maps) in (0, len(maps)//2) or name in ("bpsk", "4ask")
    bits = rng.integers(0, 2, base.bits_per_symbol*400).astype(bool)
    tx = (rp.Data(bits) * base).data
    for i, m in enumerate(maps):
        rx = np.conj(tx) if m.inverted else tx
        rx = (rx*np.exp(1j*m.rotation)).astype(np.complex64)
        dem = rp.symbol.load_or_generate(name, i)
        assert np.array_equal((rp.Data(rx, sps=1) / dem).bits(), bits), m.comment

def test_the_map_counts_and_names():
    q = rp.symbol.load_or_generate("QPSK")
    names = [m.comment for m in q.maps]
    assert len(names) == 8 and names[0] == "R000 Grey Normal" and "R270 Grey Inverted" in names
    # 8 turns each way, and the labellings standards add to the points: 8PSK DVB-RCS2's and GSM's; 16QAM 3GPP's and DVB-RCS2's two
    assert len(rp.symbol.load_or_generate("8PSK").maps) == 18 and len(rp.symbol.load_or_generate("16QAM").maps) == 11
    assert rp.symbol.load_or_generate("QPSK", "R090 Inverted").mapping.inverted
    assert not rp.symbol.load_or_generate("QPSK", "R090").mapping.inverted # Normal unless it says inverted

def test_a_standards_labelling_is_a_named_map():
    """DVB-S2 QPSK is one of QPSK's turned maps under another name; DVB-S2 8PSK labels 8PSK turned onto k*45 degrees"""
    q = rp.symbol.load("psk/qpsk", "dvb-s2")
    assert np.array_equal(q.mapping.arr, rp.symbol.load("psk/qpsk", "R090 inverted").mapping.arr)
    assert np.array_equal(q.mapping.arr, [0, 2, 3, 1]) and q.mapping.comment == "R090 Grey Inverted (DVB-S2)"
    assert len({tuple(m.arr.tolist()) for m in q.maps}) == len(q.maps) # The name joins a map, adds none
    e = rp.symbol.load("psk/8psk", "dvb-s2")
    assert np.allclose(np.angle(e.points, deg=True) % 360, np.arange(8)*45)
    bits = np.random.default_rng(0).integers(0, 2, 3*200).astype(bool)
    assert np.array_equal((rp.Data(bits) * e / e).bits(), bits)
    e.set_mapping(0) # Back to the Gray map: the points as defined
    assert np.allclose(e.points, rp.symbol.load("psk/8psk").points)
    assert q.mapping.tags == rp.symbol.load("psk/8psk", "dvb-s2").mapping.tags == ["dvb-s2"] and rp.symbol.load("psk/qpsk").mapping.tags == []
    assert {"psk/qpsk (DVB-S2)", "psk/8psk (DVB-S2)"} <= set(rp.tagged("dvb-s2")["constellation"]) # the maps' own tags

def test_dvbs2_apsk_radii_follow_the_rate():
    for rate, gamma in (("2/3", 3.15), ("9/10", 2.57)):
        a = rp.symbol.load("apsk/dvbs2_16apsk", rate=rate)
        assert np.isclose(np.abs(a.points[4])/np.abs(a.points[0]), gamma)
    b = rp.symbol.load("apsk/dvbs2_32apsk", rate="4/5")
    assert np.allclose(np.abs(b.points[[4, 16]])/np.abs(b.points[0]), [2.72, 4.87])
    with pytest.raises(rp.errors.ConfigError):
        rp.symbol.load("apsk/dvbs2_16apsk", rate="1/2")

def test_dvbs2_apsk_is_the_generic_apsk_at_its_rates_radii():
    for M, rate, radii in ((16, "3/4", {"gamma": 2.85}), (32, "4/5", {"gamma1": 2.72, "gamma2": 4.87})):
        d, g = rp.symbol.load(f"apsk/dvbs2_{M}apsk", rate=rate), rp.symbol.load(f"apsk/{M}apsk", **radii)
        assert np.allclose(d.points, g.points) and [m.arr.tolist() for m in d.maps] == [m.arr.tolist() for m in g.maps]
    with pytest.raises(rp.errors.ConfigError): # the gammas are the rate's, not free
        rp.symbol.load("apsk/dvbs2_16apsk", rate="3/4", gamma=3.0)

def test_qam_definitions_are_the_generated_shapes():
    for M in (16, 32):
        d, g = rp.symbol.load(f"qam/{M}qam"), rp.symbol.generate(f"{M}QAM")
        assert np.allclose(d.points, g.points) and d.mapping.arr.tolist() == g.mapping.arr.tolist()

def test_16qam_3gpp_map_is_38_211():
    from rpps.grid.nr import phy
    bits = np.random.default_rng(1).integers(0, 2, 4000)
    c = rp.symbol.load("qam/16qam", "3GPP")
    assert c.mapping.tags == ["lte", "nr"] and np.allclose(c.modulate(bits), phy.qam(bits, 4), atol=1e-6)
    llr = (rp.Data(bits.astype(bool)) * c / c).data
    assert np.array_equal(llr < 0, bits.astype(bool))

def test_control_takes_a_definitions_params():
    c = rp.symbol.load("psk/qpsk", "dvb-s2")
    c.control(name="apsk/dvbs2_16apsk", params={"rate": "3/4"})
    assert np.allclose(c.points, rp.symbol.load("apsk/dvbs2_16apsk", rate="3/4").points)
    c.control(name="psk/8psk", mapping="dvb-s2")
    assert np.allclose(c.points, rp.symbol.load("psk/8psk", "dvb-s2").points)
