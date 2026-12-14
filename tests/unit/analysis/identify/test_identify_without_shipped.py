"""identify and `rpps identify` with the shipped definitions left out: signals are found and measured, named by nothing"""
import shutil

import numpy as np
import pytest

import rpps as rp
from rpps._config import PATH_CONFIG
from rpps.cli import main
from tests.support.signals import rrc_psk

pytestmark = pytest.mark.usefixtures("without_shipped")

def signal(rng):
    x = rrc_psk(160000, 4)*np.exp(2j*np.pi*0.05*np.arange(160000))
    return (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

@pytest.mark.parametrize("blind", [False, True])
def test_signals_are_identified(rng, blind):
    x = signal(rng)
    found = rp.analysis.identify.signals(rp.source.Memory(x, Fs=1e6), seconds=len(x)/1e6, blind=blind)
    assert len(found) == 1 and not found[0].profile_name and found[0].det is None
    assert "no constellation to look for" in found[0].text() and "use_shipped" in " ".join(found[0].text().split())

def test_with_constellations_of_ones_own_the_signal_is_measured(rng, without_shipped):
    for name in ("constellation", "pulse"):
        shutil.copytree(PATH_CONFIG/name, without_shipped/name)
    x = signal(rng)
    found, = rp.analysis.identify.signals(rp.source.Memory(x, Fs=1e6), seconds=len(x)/1e6)
    assert found.det.baud == pytest.approx(250e3, rel=0.01) and found.det.mod == "qpsk" and not found.profile_name

def test_the_command(rng, tmp_path, capsys):
    path = tmp_path/"q.cf32"
    signal(rng).tofile(path)
    main(["identify", str(path), "--fs", "1M"])
    out = capsys.readouterr().out
    assert "1 signals" in out and "at acquire" in out

def test_bits_and_symbols(rng):
    assert rp.analysis.identify.bits(rng.integers(0, 2, 20000).astype(bool)) is not None
    x = ((rng.integers(0, 2, 8000)*2 - 1) + 1j*(rng.integers(0, 2, 8000)*2 - 1))/2**0.5
    rp.analysis.identify.symbols(x.astype(np.complex64), "qpsk")
