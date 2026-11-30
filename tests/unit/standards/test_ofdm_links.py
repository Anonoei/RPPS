"""IEEE 802.11a/g, DVB-T and DAB from their resource maps and profiles: the 802.11a annex's example packet, and each
transmitted and received through echoes, a carrier offset and noise, however the samples are cut (the transmitters and
the channel are examples/ofdm_links.py's)"""
import runpy

import numpy as np
import pytest
from support.paths import ROOT

import rpps as rp
from rpps import _config

LINKS = runpy.run_path(str(ROOT/"examples"/"ofdm_links.py"), run_name="ofdm_links")

# IEEE Std 802.11a-1999 annex G: the message (table G.1) and, to three decimals, samples of the packet at 36 Mb/s (table
# G.24: the short and long training fields, SIGNAL and DATA symbols, whose scrambler starts from all ones)
PSDU = bytes.fromhex(
    "0402002e006008cd37a60020d6013cf1006008ad3baf00004a6f792c20627269676874207370"
    "61726b206f6620646976696e6974792c0a4461756768746572206f6620456c797369756d2c0a"
    "466972652d696e73697265642077652074726561da5799ed")
SAMPLES = {
    1: [-.132+.002j, -.013-.079j, .143-.013j, .092, .143-.013j, -.013-.079j],
    161: [.012-.098j, .092-.106j, -.092-.115j, -.003-.054j, .075+.074j, -.127+.021j],
    193: [-.005-.12j, .04-.111j, .097+.083j, .021+.028j, .06-.088j, -.115-.055j],
    321: [.033-.044j, -.002-.038j, -.081+.084j, .007-.1j, -.001-.113j, -.021-.005j],
    417: [-.034-.048j, .096-.015j, .018+.042j, -.168-.043j, -.066+.028j, -.065+.037j],
    817: [-.01-.053j, -.071+.058j, -.116+.01j, .067-.189j, .119-.07j, .02+.105j]}
# Table G.22: the first DATA symbol's carriers (x sqrt(10), the pilots left out), the scrambler from 1011101
FIRST_SYMBOL = """-1 1 -1 1 1 1 -3 -3 1 3 1 1 1 -3 -1 -3 -1 1 -3 1 -3 -3 -3 -3 3 1 1 1 -3 -1 -3 -1 -3 -1 -3 -3 3 -1 3 3 -3 -1 1 -1
-3 -1 -3 3 -1 3 1 3 -3 1 3 -3 1 1 -1 -1 -1 3 3 -1 -3 -1 3 1 -1 3 3 1 3 -1 3 -3 -1 -3 -3 1 -3 -3 -3 -3 -3 -3 1 -1 3 1 -3 1 -1 3
1 -1"""


def test_80211a_annex_packet():
    x = LINKS["wifi_burst"](PSDU, 36, seed=127)/8 # (the annex's IFFT divides by 64, RPPS's by 8)
    assert len(x) == 881 - 1 # (the annex's last sample is its window's tail)
    for at, want in SAMPLES.items():
        assert np.allclose(x[at:at + 6], want, atol=0.0016), at
    y = LINKS["wifi_burst"](PSDU, 36, seed=0b1011101)/8
    m = rp.symbol.load_map("ieee80211a/20mhz")
    cells = np.fft.fft(y[416:480])*8/np.sqrt(64)*np.sqrt(10)
    got = cells[m.bins[m.symbol(4).data]]
    want = np.array(FIRST_SYMBOL.split(), float).reshape(-1, 2) @ [1, 1j]
    assert np.allclose(got, want, atol=1e-3)


def keys(messages):
    return sorted((m.kind, bytes(m.payload) if m.payload is not None else b"", bool(m.crc_ok), m.sample) for m in messages)


def cuts_of(n, rng, most):
    sizes, total = [], 0
    while total < n:
        sizes.append(int(rng.integers(0, most)))
        total += sizes[-1]
    return sizes


@pytest.mark.parametrize("mbps, snr", [(6, 12), (9, 14), (12, 15), (18, 17), (24, 21), (36, 25), (48, 29), (54, 31)])
def test_80211a_every_rate(mbps, snr):
    rng = np.random.default_rng(mbps)
    sent = [LINKS["wifi_frame"](rng, n) for n in (14, 333, 1000)]
    gap = np.zeros(700, np.complex64)
    air = np.concatenate([np.concatenate((LINKS["wifi_burst"](f, mbps, int(rng.integers(1, 128))), gap)) for f in sent])
    y = LINKS["channel"](air, rng, snr, 180e3/20e6) # beyond the long training field's own +-156 kHz
    got = LINKS["receive"]("ieee80211a/ofdm", y, 20e6)
    assert [bytes(m.payload) for m in got if m.kind == "psdu" and m.crc_ok] == [f[:-4] for f in sent]
    assert [m.fields["length"] for m in got if m.kind == "signal"] == [14, 333, 1000]
    if mbps in (6, 54):
        again = LINKS["receive"]("ieee80211a/ofdm", y, 20e6, cuts_of(len(y), rng, 4000) + [len(y)])
        assert keys(again) == keys(got)


@pytest.mark.parametrize("params, snr, offset", [
    (dict(), 8, 3.37), (dict(constellation="16qam", rate="2/3", guard="1/8"), 18, -5.6),
    (dict(constellation="64qam", rate="3/4", guard="1/16"), 25, 0.4),
    (dict(constellation="64qam", rate="7/8", guard="1/4"), 30, -12.2),
    (dict(constellation="16qam", rate="5/6", mode="8k", guard="1/4"), 23, 7.2)])
@pytest.mark.kernels
def test_dvbt(params, snr, offset):
    rng = np.random.default_rng(2)
    n = {"2k": 2048, "8k": 8192}[params.get("mode", "2k")]
    packets = LINKS["ts_packets"](rng, 120)
    y = LINKS["channel"](LINKS["dvbt"](packets, **params), rng, snr, offset/n, ((0, 1), (7, 0.5j), (23, -0.25)))
    got = LINKS["receive"]("dvbt/native", y, 64e6/7, **params)
    good = [bytes(m.payload) for m in got if m.crc_ok]
    assert good == packets[:len(good)] and len(good) == len(got) >= len(packets) - 11
    if not params:
        again = LINKS["receive"]("dvbt/native", y, 64e6/7, cuts_of(len(y), rng, 40000) + [len(y)], **params)
        assert keys(again) == keys(got)


@pytest.mark.kernels
@pytest.mark.parametrize("sub", [dict(), dict(start=300, size=96, n=16, level="3-A"), dict(start=7, size=32, n=8, level="4-A")])
def test_dab(sub):
    rng = np.random.default_rng(3)
    x, fibs, logical = LINKS["dab"](rng, 7, **sub)
    y = LINKS["channel"](x, rng, 14, -7.4e3/2.048e6, ((0, 1), (60, 0.6j), (300, -0.3)), lead=70000)
    got = LINKS["receive"]("dab/mode1", y, 2.048e6, **sub)
    assert [bytes(m.payload) for m in got if m.kind == "fib" and m.crc_ok] == fibs
    msc = [bytes(m.payload) for m in got if m.kind == "msc"]
    assert len(msc) == len(logical) and msc[15:] == logical[:-15]
    if not sub:
        again = LINKS["receive"]("dab/mode1", y, 2.048e6, cuts_of(len(y), rng, 60000) + [len(y)], **sub)
        assert keys(again) == keys(got)
        late = LINKS["receive"]("dab/mode1", y[250000:], 2.048e6) # joined inside a frame: the next one on
        assert [bytes(m.payload) for m in late if m.kind == "fib" and m.crc_ok] == fibs[12:]


@pytest.mark.kernels
@pytest.mark.parametrize("mode, frames, sub", [
    (2, 24, dict()), (3, 24, dict()), (4, 12, dict()),
    (1, 6, dict(audio="128_3", n=16, size=96, start=100)), (2, 24, dict(audio="32_1", n=4, size=35)),
    (1, 6, dict(level="2-B", n=8, size=42)), (1, 6, dict(level="2-A", n=1, size=8))])
def test_dab_modes_and_protection(mode, frames, sub):
    """Every transmission mode, an unequal protection profile (one with padding bits), set B and 2-A at 8 kbit/s"""
    rng = np.random.default_rng(3)
    x, fibs, logical = LINKS["dab"](rng, frames, mode=mode, **sub)
    spacing = {1: 1, 2: 4, 3: 8, 4: 2}[mode]
    y = LINKS["channel"](x, rng, 14, -7.4*spacing/2048, ((0, 1), (20, 0.6j), (45, -0.3)), lead=70000)
    got = LINKS["receive"](f"dab/mode{mode}", y, 2.048e6, **sub)
    assert [bytes(m.payload) for m in got if m.kind == "fib" and m.crc_ok] == fibs
    msc = [bytes(m.payload) for m in got if m.kind == "msc"]
    assert len(msc) == len(logical) and msc[15:] == logical[:-15]


def test_weights_reach_a_branch():
    """The equalizer's weights go with the cells into a profile's branches"""
    seen = {}
    class Look(rp.Stage):
        WEIGHTS = True
        def step(self, x, st, meta):
            if len(x):
                seen["weights"] = meta.weights
            return x
    from rpps.profile.steps import register_step, REGISTRY, STAGE
    if "look" not in REGISTRY["sync"]:
        register_step("sync", "look")(lambda kind, spec, rep, ctx: ([(STAGE, Look())], [], rep))
    try:
        m = {"n_fft": 64, "cp": 16, "carriers": {"from": -26, "to": 26},
             "cells": [{"role": "pilot", "carriers": [-21, -7, 7, 21], "value": 1}]}
        p = _config.load_obj("profile", "test", {"base": "profile", "steps": [
            {"wave": "ofdm", "n_fft": 64, "n_cp": 16}, {"sync": "pilots", "map": m}, {"symbol": "carriers", "map": m},
            {"branch": "b", "frame": 49, "take": {"one": [[0, 10]]}, "branches": {"one": [{"sync": "look"}]}}]})
        x = rp.Data(np.random.default_rng(0).standard_normal(800).astype(np.complex64), Fs=1e6, flush=True)
        p.rx()(x)
        assert seen["weights"] is not None and len(seen["weights"]) == 100
    finally:
        REGISTRY["sync"].pop("look")
