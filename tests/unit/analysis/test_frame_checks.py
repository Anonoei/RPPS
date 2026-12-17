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

def test_framed_symbols_payload_crc_and_header_are_found():
    """Continuous frames (a unique word, then uncoded payload: a constant, a counter, data and a CRC): identify's framed
    step looks at the payloads as the burst step does (`_frames.payload_checks`)"""
    from types import SimpleNamespace

    from rpps import symbol
    from rpps.analysis.framing import frames
    from rpps.analysis.identify.capture._frames import payload_checks
    rng = np.random.default_rng(5)
    c = symbol.load_or_generate("qpsk")
    pts = np.asarray(c.points)/np.sqrt(np.mean(np.abs(c.points)**2))
    lab = np.asarray(c.mapping.arr)
    to_sym = {int(v): pts[i] for i, v in enumerate(lab)}
    uw = pts[rng.integers(0, 4, 48)]
    out = []
    for i in range(40):
        pkt = bytes([0x47, 0x1F]) + i.to_bytes(2, "big") + bytes(int(v) for v in rng.integers(0, 256, 60))
        b = np.unpackbits(np.frombuffer(pkt + crc16(pkt).to_bytes(2, "big"), np.uint8))
        out += [uw, np.array([to_sym[int(2*b[k] + b[k + 1])] for k in range(0, len(b), 2)])]
    y = np.concatenate(out)*np.exp(1j*0.3)
    y = y + 0.15*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))
    fr = frames.find(y, "qpsk")
    assert fr is not None and fr.period == 48 + 264
    q = SignalID("x", None)
    payload_checks(None, q, frames.cut(y, fr, grid="qpsk"), fr, SimpleNamespace(mod="qpsk"))
    kinds = {s.kind: s for s in q.steps}
    assert "check" in kinds and "16-bit CRC" in kinds["check"].what
    assert "header" in kinds and "counter" in kinds["header"].what
