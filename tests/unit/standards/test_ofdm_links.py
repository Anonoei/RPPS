"""IEEE 802.11a/g and DVB-T from their resource maps and profiles: the 802.11a annex's example packet, and each
transmitted and received through echoes, a carrier offset and noise, however the samples are cut (the transmitters and
the channel are examples/ofdm_links.py's)"""
import runpy
import zlib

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


def profile_burst(psdu, rate, seed=None):
    """The profile's own transmitter: one burst of the PSDU (less its FCS, which the header adds)"""
    tx = rp.profile.load("ieee80211a/ofdm").tx()
    fields = {"signal": {"rate": rate}, **({"scr": {"seed": seed}} if seed is not None else {})}
    body = np.unpackbits(np.frombuffer(psdu[:-4], np.uint8)).astype(bool)
    parts = [o for o in (tx({"data": body}, fields=fields, rate=20e6*64/80), tx.flush()) if o is not None and len(o.data)]
    assert all(o.Fs == 20e6 for o in parts) # (the rate of the carriers' values in, of the samples out)
    x = np.concatenate([np.asarray(o.data) for o in parts])
    on = np.flatnonzero(x) # (the burst, without the gap the burst step leaves around it)
    return x[on[0]:on[-1] + 1]


def test_80211a_profile_transmits_the_annex_packet():
    """tx(): the SIGNAL's LENGTH from the data, SERVICE, the FCS, tail and pad bits, the scrambler's seed as a field"""
    x = profile_burst(PSDU, 13)/8
    assert len(x) == 880
    for at, want in SAMPLES.items():
        if at < 800: # (the last symbol carries the FCS, and the 1999 annex's, DA5799ED, is not its message's CRC-32)
            assert np.allclose(x[at:at + 6], want, atol=0.0016), at
    fixed = PSDU[:-4] + zlib.crc32(PSDU[:-4]).to_bytes(4, "little")
    assert np.allclose(x, LINKS["wifi_burst"](fixed, 36, seed=127)/8, atol=1e-6)
    for mbps in (6, 54):
        row = next(r for r in rp.profile.table("ieee80211a/rate").rows.values() if r["mbps"] == mbps)
        assert np.allclose(profile_burst(PSDU, row["rate"], 93), LINKS["wifi_burst"](fixed, mbps, 93), atol=1e-5)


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


def test_80211a_one_burst_after_another_with_another_rate():
    """A burst's chain is used again for the next: nothing the last header set (rate, length, lock) may carry over"""
    rng = np.random.default_rng(5)
    frames = [(54, 1000), (6, 14), (36, 333), (6, 500), (54, 14), (12, 200)]
    sent = [LINKS["wifi_frame"](rng, n) for _, n in frames]
    gap = np.zeros(700, np.complex64)
    air = np.concatenate([np.concatenate((LINKS["wifi_burst"](f, mbps, 93), gap)) for (mbps, _), f in zip(frames, sent)])
    got = LINKS["receive"]("ieee80211a/ofdm", LINKS["channel"](air, rng, 32, 40e3/20e6), 20e6)
    assert [bytes(m.payload) for m in got if m.kind == "psdu" and m.crc_ok] == [f[:-4] for f in sent]
    assert [m.fields["length"] for m in got if m.kind == "signal"] == [n for _, n in frames]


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
    good = [bytes(m.payload) for m in got if m.crc_ok and bytes(m.payload)[1:3] != b"\x1f\xff"] # (not the null packets)
    assert good == packets and all(m.crc_ok for m in got) # every packet: the transmitter drains its interleaver
    if not params:
        again = LINKS["receive"]("dvbt/native", y, 64e6/7, cuts_of(len(y), rng, 40000) + [len(y)], **params)
        assert keys(again) == keys(got)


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
            {"wave": "ofdm", "n_fft": 64, "n_cp": 16}, {"sync": "equalize", "method": "pilots", "map": m}, {"symbol": "carriers", "map": m},
            {"branch": "b", "frame": 49, "take": {"one": [[0, 10]]}, "branches": {"one": [{"sync": "look"}]}}]})
        x = rp.Data(np.random.default_rng(0).standard_normal(800).astype(np.complex64), Fs=1e6, flush=True)
        p.rx()(x)
        assert seen["weights"] is not None and len(seen["weights"]) == 100
    finally:
        REGISTRY["sync"].pop("look")
