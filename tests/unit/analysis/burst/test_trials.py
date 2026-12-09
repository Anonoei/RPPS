"""What a group of bursts is (rpps.analysis.burst.trial): its modulation tried, its rate and its shipped profile named"""
import time

import numpy as np
import pytest

from rpps.analysis import burst
from support.bursts import noise_like, place_bursts, profile_bursts, scene
from support.lora import explicit_frame

def groups_of(x, Fs, cf=0.0):
    return burst.find(x, Fs, cf).groups()

def near(gs, f, tol=60e3):
    return [g for g in gs if abs(g.channels[0] - f) < tol][0]

@pytest.fixture(scope="module")
def tried():
    """The scene's four systems, each tried: {name: Trial}"""
    x, Fs, _ = scene(np.random.default_rng(1), seconds=1.0, snr_db=0.0)
    gs = groups_of(x, Fs)
    hop = [g for g in gs if g.hopping][0]
    return {"gfsk": burst.trial(hop, x, profiles=False), "qpsk": burst.trial(near(gs, 0.9e6), x, profiles=False),
            "ook": burst.trial(near(gs, 1.4e6), x, profiles=False), "chirp": burst.trial(near(gs, -1.6e6), x, profiles=False)}

def test_a_hopper_is_fsk_at_its_rate(tried):
    t = tried["gfsk"]
    assert t.kind == "constant" and t.fsk.M == 2 and abs(t.fsk.baud/100e3 - 1) < 0.02
    assert abs(t.fsk.h - 0.5) < 0.1 if hasattr(t.fsk, "h") else True
    assert t.sync_word is not None and len(t.sync_word) >= 12 # (the 32 preamble bits the scene's bursts share)

def test_qpsk_is_demodulated(tried):
    t = tried["qpsk"]
    assert t.kind == "linear" and t.linear is not None and abs(t.linear.baud/50e3 - 1) < 0.01
    assert len(t.bits) >= 20

def test_on_off_keying_has_its_rate(tried):
    t = tried["ook"]
    assert t.kind == "ook" and t.ook is not None and abs(t.ook["rate"]/5e3 - 1) < 0.1

def test_chirps_are_lora_shaped(tried):
    t = tried["chirp"]
    assert t.kind == "chirp" and t.lora["sf"] == 7 and t.lora["bw"] == 125e3

def lora_scene(seed, frames):
    """Real explicit-header frames: SF7 with the LoRaWAN sync word at -300 kHz, SF9 with Meshtastic's at +250 kHz"""
    rng = np.random.default_rng(seed)
    Fs = 1e6
    x = noise_like(rng, int(Fs*frames["seconds"]))
    out = []
    for (sf, sync, f, count) in frames["systems"]:
        fr = [explicit_frame(bytes(rng.integers(0, 256, 12).tolist()), sf, sync=sync).astype(np.complex64) for _ in range(count)]
        place_bursts(rng, x, Fs, fr, 125e3, [f], 10, t_from=0.003*(1 + len(out)), gap=(0.05, 0.1))
        out.append(f)
    return x, Fs

@pytest.mark.parametrize("sf, sync, label", [(7, 0x34, "LoRaWAN"), pytest.param(9, 0x2B, "Meshtastic", marks=pytest.mark.slow)])
def test_lora_frames_are_demodulated_and_named(sf, sync, label):
    """Real frames (explicit header, CRC) in noise 10 dB over their band: SF, bandwidth and sync word read off the chirps,
    nearly every frame's CRC passing (measured 7 of the 8 frames at SF7, a ninth burst being a piece of one; 5 of 5 at SF9)"""
    x, Fs = lora_scene(sf, {"seconds": 1.2 if sf == 7 else 1.6, "systems": [(sf, sync, -300e3, 8 if sf == 7 else 5)]})
    g = [g for g in groups_of(x, Fs) if len(g) >= 4][0]
    t = burst.trial(g, x)
    assert t.kind == "chirp" and t.lora["sf"] == sf and t.lora["bw"] == 125e3 and t.lora["sync"] == sync
    assert t.named == "lora/explicit"
    name, params, passed, failed, found = t.profiles[0]
    assert passed >= 0.7*len(g) and failed <= 2, (passed, failed, found, len(g))

@pytest.mark.slow
def test_two_lora_systems_are_two_groups():
    """SF7 and SF9 frames on two channels, overlapping in time now and then, are two systems, each with its own SF and
    sync word"""
    x, Fs = lora_scene(3, {"seconds": 1.6, "systems": [(7, 0x34, -300e3, 8), (9, 0x2B, 250e3, 5)]})
    gs = [g for g in groups_of(x, Fs) if len(g) >= 4]
    assert len(gs) == 2 and not any(g.hopping for g in gs)
    got = {burst.trial(g, x).lora["sf"]: burst.trial(g, x).lora["sync"] for g in gs}
    assert got == {7: 0x34, 9: 0x2B}

@pytest.mark.parametrize("name, channels, snr", [("zwave/r3", [-1.2e6, -0.8e6, -0.4e6], 20), ("ieee802154g/fsk", [0.6e6], 20)])
def test_a_shipped_profile_is_named(name, channels, snr):
    """Frames of a shipped sub-GHz profile, as the profile transmits them, in noise: found, grouped, read at the profile's
    rate and named (Z-Wave R3 by its CRC, 802.15.4g, whose frames carry none here, by a frame in most bursts)"""
    rng = np.random.default_rng(5)
    Fs = 4e6
    x = noise_like(rng, int(Fs*1.0))
    frames, bFs = profile_bursts(rng, name, 40 if len(channels) == 1 else 40, nbytes=16)
    place_bursts(rng, x, Fs, frames, bFs, channels, snr, gap=(1e-3, 4e-3))
    g = max(groups_of(x, Fs), key=len)
    t = burst.trial(g, x)
    assert t.named == name, t
