"""What a capture's file name says it was recorded with"""
import json

import numpy as np
import pytest

import rpps as rp
from rpps import _config
from rpps.source.formats import recorded


@pytest.mark.parametrize("name,said", [
    ("gqrx_20240101_120000_433920000_1800000_fc.raw", {"Fs": 1.8e6, "cf": 433.92e6, "fmt": "cf32"}),
    ("g001_433.92M_250k.cu8", {"Fs": 250e3, "cf": 433.92e6}),
    ("g002_868M_1M.cs16", {"Fs": 1e6, "cf": 868e6}),
    ("fm_2.4Msps_98.5MHz.cs16", {"Fs": 2.4e6, "cf": 98.5e6}),
    ("walk 250kS.cf32", {"Fs": 250e3}),
    ("beacon_1090MHz.cf32", {"cf": 1090e6}),
    ("ABC123_12330117000_100000000.cs16", {"Fs": 100e6, "cf": 12330117000.0}),
    ("/some/dir_5_6/plain.cs16", {}),
    ("capture_20240101_120000.cs16", {}),
    ("run_3_7.cs16", {}),
    ("notes_12330117000_100000000.txt", {}),
    ("capture.cf32", {}),
])
def test_recorded(name, said):
    assert recorded(name) == said


def test_a_file_takes_them(tmp_path):
    p = tmp_path / "x_2Msps_915MHz.cf32"
    np.zeros(64, np.complex64).tofile(p)
    src = rp.source.File(str(p))
    assert (src.Fs, src.cf, src.fmt.name) == (2e6, 915e6, "cf32")


def test_what_is_given_wins(tmp_path):
    p = tmp_path / "x_2Msps_915MHz.cf32"
    np.zeros(64, np.complex64).tofile(p)
    src = rp.source.File("cf32", str(p), Fs=1e6, cf=0.0)
    assert (src.Fs, src.cf) == (1e6, 0.0)


@pytest.fixture
def mine(tmp_path):
    """A config folder of the user's with one naming"""
    d = tmp_path / "cfg"
    (d / "filename").mkdir(parents=True)
    (d / "filename" / "site.json").write_text(json.dumps({
        "match": r"^site-(?P<cf>[\d.]+)-(?P<Fs>\d+)\.dat$", "scale": {"cf": 1e6, "Fs": 1e3}, "fmt": "ci16"}))
    _config.add_config_path(d)
    yield d
    _config.remove_config_path(d)


def test_a_naming_of_ones_own(mine, tmp_path):
    assert recorded("site-433.92-2400.dat") == {"Fs": 2.4e6, "cf": 433.92e6, "fmt": "ci16"}
    p = tmp_path / "site-915-250.dat"
    np.zeros(128, np.int16).tofile(p)
    src = rp.source.File(str(p))
    assert (src.Fs, src.cf, src.fmt.name) == (250e3, 915e6, "ci16")


def test_ones_own_come_before_the_shipped(mine):
    (mine / "filename" / "khz.json").write_text(json.dumps({"match": r"_(?P<Fs>\d+)ksamples", "scale": {"Fs": 1e3}}))
    assert recorded("x_48ksamples_2Msps.cf32")["Fs"] == 48e3
