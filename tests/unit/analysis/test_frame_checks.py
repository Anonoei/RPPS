"""identify's burst step names a CRC the bursts carry, and the profile whose header checks it"""
import numpy as np

from rpps.analysis.identify.capture._result import SignalID
from rpps.analysis.identify.capture._waveforms import _ofdm_profile, frame_checks

def crc16(data):
    r = 0
    for byte in data:
        r ^= byte << 8
        for _ in range(8):
            r = ((r << 1) ^ 0x1021) & 0xFFFF if r & 0x8000 else (r << 1) & 0xFFFF
    return r

def rows(n=12, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        pkt = bytes([0x10, i, 0xA1, 0xB2, 0xC3, 0x00]) + bytes(int(v) for v in rng.integers(0, 256, 6))
        crc = ~crc16(pkt) & 0xFFFF
        out.append(np.unpackbits(np.frombuffer(pkt + crc.to_bytes(2, "big"), np.uint8)))
    return out

def test_a_crc_in_the_bursts_is_found_and_the_profile_that_checks_it_named():
    q = SignalID("x", None)
    frame_checks(q, "12 bursts", [rows()])
    step = [s for s in q.steps if s.kind == "check"]
    assert step and "16-bit CRC" in step[0].what
    assert "sigfox/uplink" in (step[0].note or "")

def test_random_bits_name_no_crc():
    rng = np.random.default_rng(3)
    q = SignalID("x", None)
    frame_checks(q, "12 bursts", [[rng.integers(0, 2, 120).astype(np.uint8) for _ in range(12)]])
    assert not q.steps

def test_an_ofdm_system_names_its_catalogue_profile():
    assert _ofdm_profile("Wi-Fi 802.11ax (78.125 kHz), GI 0.8 us") == "ieee80211ax/he_sig"
    assert _ofdm_profile("nothing like it") is None
