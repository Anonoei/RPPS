import numpy as np
import pytest

import rpps as rp
from support.signals import bits

ALL = [(k, n) for k, names in rp.code.scram.ls().items() for n in names]
MASKS = {"dmr_full_lc", "ieee80211ah_rep", "somfy_rts"} # fixed masks and obfuscations a standard puts on, not whiteners

def test_a_step_does_not_describe_its_data_when_nothing_logs_it(monkeypatch):
    """Every call of a scrambler or a code used to build its debug line (the block's text) whether anyone read it or not"""
    seen = []
    real = rp.base.data.DataBlock.__str__
    monkeypatch.setattr(rp.base.data.DataBlock, "__str__", lambda self: seen.append(1) or real(self))
    d = rp.Data(np.zeros(64, bool))
    d.derive(d.data, d.CAT, d.DT, rep=rp.base.types.Rep.DATA) / rp.code.scram.load("additive/atsc")
    d = rp.Data(np.zeros(60, bool))
    d.derive(d.data, d.CAT, d.DT, rep=rp.base.types.Rep.CHANNEL) / rp.code.load("block/hamming/7_4")
    assert not seen

def _load(folder, name):
    """With example values for the parameters a definition needs (a cell id, a WACN ...)"""
    return rp._config.load("scramble", name, folder, example=True)

@pytest.mark.parametrize("folder,name", ALL)
def test_scram_round_trip(folder, name, rng):
    s = _load(folder, name)
    msg = bits(rng, 8*204*8) # Whole frames for the frame-based scramblers
    scr = s.encode(msg)
    assert not np.array_equal(scr, msg)
    assert np.array_equal(np.asarray(s.decode(scr)).astype(bool), msg)

@pytest.mark.parametrize("folder,name", ALL)
def test_scram_whitens_constant_input(folder, name):
    if name == "nxdn":
        pytest.skip("turns symbols' signs only: at most one bit of a dibit, so a quarter of zeros come out ones")
    if name in MASKS:
        pytest.skip("a fixed mask, not a whitener")
    s = _load(folder, name)
    scr = np.asarray(s.encode(np.zeros(8*204*8, dtype=bool)))
    assert 0.4 < scr.mean() < 0.6

@pytest.mark.parametrize("name", ["v35", "g3ruh", "ieee80211b"])
def test_fdt_keystream_follows_polynomial(name):
    """The keystream is an LFSR sequence: s[n-N] = s[n] ^ (xor of s[n-t] for the other taps t)"""
    s = rp.code.scram.load(name)
    taps = [int(t) for t in s.s_lfsr._poly] if hasattr(s.s_lfsr, "_poly") else [int(t) for t in s.s_lfsr.taps]
    N = max(taps)
    y = np.asarray(s.encode(np.zeros(2000, dtype=bool))).astype(int)
    assert 0.45 < y.mean() < 0.55
    for i in range(N, len(y)):
        assert y[i-N] == y[i] ^ np.bitwise_xor.reduce([y[i-t] for t in taps if t < N])

FDT_DELAYS = {"g3ruh": (12, 17), "v35": (3, 20), "ieee80211b": (4, 7)}

@pytest.mark.parametrize("name", FDT_DELAYS)
def test_fdt_is_self_synchronizing(name, rng):
    """The scrambled bits feed the register: y[n] = d[n] ^ y[n-t], descrambled d[n] = y[n] ^ y[n-t]; a descrambler that
    joins mid-stream (wrong register) is right after one register length; one channel error is one error per tap plus itself"""
    delays, N = FDT_DELAYS[name], max(FDT_DELAYS[name])
    d = bits(rng, 600)
    y = np.asarray(rp.code.scram.load(name).encode(d)).astype(int)
    for n in range(N, len(y)):
        assert y[n] == int(d[n]) ^ np.bitwise_xor.reduce([y[n - t] for t in delays])
    assert np.array_equal(np.asarray(rp.code.scram.load(name).decode(y.astype(bool))).astype(bool), d)
    mid = np.asarray(rp.code.scram.load(name).decode(y[137:].astype(bool))).astype(bool)
    assert np.array_equal(mid[N:], d[137 + N:])
    bad = y.copy()
    bad[300] ^= 1
    ref = np.asarray(rp.code.scram.load(name).decode(y.astype(bool))).astype(int)
    got = np.asarray(rp.code.scram.load(name).decode(bad.astype(bool))).astype(int)
    assert (ref != got).sum() == len(delays) + 1

def test_fdt_matches_wifi_dsss_descrambler(rng):
    """802.11b DSSS: self-synchronizing x^7 + x^4 + 1, as projects/wifi/wifi_dsss.py descrambles"""
    from rpps.code.scram import serial
    s = serial.init("wifi_dsss", {"base": "scramble", "type": "feedthrough", "register": "fibonacci", "poly": [7, 4], "seed": [0]*7})
    b = bits(rng, 500).astype(np.uint8)
    want = np.zeros(len(b), np.uint8)
    for n in range(7, len(b)):
        want[n] = b[n] ^ b[n - 4] ^ b[n - 7]
    got = np.asarray(s.decode(b.astype(bool))).astype(np.uint8)
    assert np.array_equal(got[7:], want[7:])

def test_fdt_streams_continue_between_calls(rng):
    s = rp.code.scram.load("v35")
    msg = bits(rng, 1000)
    whole = rp.code.scram.load("v35").encode(msg)
    parts = np.concatenate((s.encode(msg[:300]), s.encode(msg[300:])))
    assert np.array_equal(whole, parts)

def test_ccsds_sequence():
    """CCSDS 131.0-B pseudo-random sequence: s[n] = s[n-1]^s[n-3]^s[n-5]^s[n-8] from all ones, FF 48 0E C0 9A 0D 70 BC..."""
    s = [1]*8
    for n in range(8, 255*2):
        s.append(s[n-1] ^ s[n-3] ^ s[n-5] ^ s[n-8])
    y = np.asarray(rp.code.scram.load("ccsds").encode(np.zeros(len(s), dtype=bool))).astype(int)
    assert list(y) == s
    assert bytes(np.packbits(y.astype(np.uint8)))[:8].hex() == "ff480ec09a0d70bc"

def test_additive_descrambler_keeps_llrs():
    """LLRs through an additive descrambler stay LLRs (signs flipped by the sequence), so a soft decoder after it loses
    nothing; their hard decisions are what descrambling hard bits gives, however the stream is cut"""
    s = rp.code.scram.load("dvb_energy") if "dvb_energy" in str(rp.code.scram.ls()) else rp.code.scram.load(rp.code.scram.ls()["additive"][0])
    rng = np.random.default_rng(7)
    llr = rng.standard_normal(204*8*3)*3
    out, ctx, i = [], None, 0
    for b in (1000, 7, 3889):
        d = rp.base.Mod(llr[i:i+b], ctx=ctx or {}, rep=rp.Rep.CHANNEL)
        r = d / s
        ctx = dict(r.ctx)
        assert r.DT == rp.dtype.LLR
        out.append(np.asarray(r.data))
        i += b
    soft = np.concatenate(out)
    hard = np.asarray((rp.base.Mod(llr < 0, rep=rp.Rep.CHANNEL) / s).data).astype(bool)
    assert np.array_equal(soft < 0, hard)
    assert np.allclose(np.abs(soft[np.abs(soft) < 40]), np.abs(llr[np.abs(soft) < 40])) # magnitudes kept (known marker bits are sure)

@pytest.mark.parametrize("name", rp.code.scram.ls()["feedthrough"])
@pytest.mark.parametrize("enc", [True, False])
def test_feedthrough_without_a_loop_is_the_register(name, enc, rng):
    """The keystream from the register's start state and its delays (a FIR / a recursion over GF(2)) is the register
    stepped a bit at a time, over any cut, short blocks (the register itself) and long ones alike"""
    scr = _load("feedthrough", name)
    x = rng.integers(0, 2, 5000).astype(bool)
    reg = (scr.s_lfsr if enc else scr.d_lfsr).fresh()
    step = reg.clone()
    want = np.array([step.advance(b, not enc) for b in x])
    for cuts in ([5000], [1, 3, 40, 4956], [777]*6 + [338], [10, 0, 4990], [30, 30, 4940]):
        r, outs, i = reg, [], 0
        for c in cuts:
            o, r = scr._run_bits(x[i:i + c], r, not enc)
            outs.append(o)
            i += c
        assert np.array_equal(np.concatenate(outs), want), cuts[:3]
    assert reg.lfsr.tolist() == reg.fresh().lfsr.tolist() # (the register given is not changed)
