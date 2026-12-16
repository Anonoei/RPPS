"""Profiles that read a code alike and differ past it (a frame check) are told apart by their own checks"""
import json

import numpy as np
import pytest

import rpps as rp
from rpps import _config
from rpps.profile import _check

FRONT = [{"wave": "shape", "pulse": "rrc/0p35", "sps": 4}, {"sync": "timing"},
         {"sync": "carrier", "order": 4, "constellation": "psk/qpsk"}, {"symbol": "constellation", "name": "psk/qpsk"},
         {"sync": "puncture_phase", "conv": "k7_171_133/1_2"}, {"code": "conv", "name": "k7_171_133/1_2"}]
CHECKS = {"x25": "crc16_x25", "ccitt": "crc16_ccitt_false"}


@pytest.fixture
def mine(tmp_path, monkeypatch):
    """Two profiles with the same K=7 code and QPSK, HDLC frames with a different CRC-16"""
    monkeypatch.setattr(_config.current, "_EXTRA", list(_config.current._EXTRA))
    monkeypatch.setattr(_config.current, "_NAMES", dict(_config.current._NAMES))
    for tag, crc in CHECKS.items():
        hdlc = json.loads((_config.PATH_CONFIG / "frame" / "hdlc.json").read_text())
        hdlc["fcs"] = crc
        for ref, obj in ((f"frame/hdlc_{tag}", hdlc),
                         (f"profile/sib/{tag}", {"comment": tag, "steps": FRONT + [{"link": "framing", "name": f"hdlc_{tag}"}],
                                                 "requires": {"baud": None, "Fs": "baud*4", "bw": "1.5*baud", "min_samples": "80000"}})):
            f = tmp_path / f"{ref}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(obj))
    rp.add_config_path(tmp_path, "sib")


def capture(name, esn0=15.0):
    parts = list(_check.send(name, {}, {"frames": 6, "bytes": 200}, 1e6, []))
    x = np.concatenate([np.asarray(p.data).reshape(-1) for p in parts])
    rng = np.random.default_rng(3)
    z = np.concatenate((np.zeros(4000), x, np.zeros(4000))).astype(np.complex64)
    sigma = np.sqrt(np.mean(np.abs(x)**2)*4/10**(esn0/10)/2)
    return z + sigma*(rng.standard_normal(len(z)) + 1j*rng.standard_normal(len(z))).astype(np.complex64)


@pytest.mark.parametrize("blind", [False, True])
@pytest.mark.parametrize("want", CHECKS)
def test_the_frame_check_names_the_profile(mine, want, blind):
    q = rp.analysis.identify.signals(rp.source.Memory(capture(f"sib/{want}"), Fs=4e6), blind=blind)[0]
    assert q.fec.found and {q.fec.profile_name, *(n for n, _ in q.fec.profile_ties)} == {"sib/x25", "sib/ccitt"} # (the code ties them)
    assert q.profile_name == f"sib/{want}"


def test_a_first_window_can_follow_the_profiles_loaded(mine, monkeypatch):
    """Two profiles that ask 80000 samples at 4 a symbol: 20000 symbols, held in the smallest half of 65536 that has room (32768),
    with the shipped ones off. With them on, the most they ask: never under 65536 and with no cap of it (DVB-S2 asks 66564),
    except what the stage cannot hold (`most`: DVB-SH's TDM asks for 1.8 million symbols)"""
    from rpps.analysis.identify import window_symbols
    from rpps.analysis import settings as A
    assert rp.sync.settings.acquire_fec.FROM_CONFIGS is True
    monkeypatch.setattr(_config.current, "_SHIPPED", False)
    assert window_symbols(1e6) == 32768
    monkeypatch.setattr(_config.current, "_SHIPPED", True)
    assert window_symbols(1e6, most=2**18) > A.streams.MIN_SYMBOLS
    assert window_symbols(1e6, most=2**18) <= 2**18 < window_symbols(1e6)
