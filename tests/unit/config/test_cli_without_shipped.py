"""The commands with the shipped definitions left out and none of one's own: each runs on a file"""
import numpy as np
import pytest

from rpps.cli import main
from tests.support.signals import rrc_psk

pytestmark = pytest.mark.usefixtures("without_shipped")

@pytest.fixture
def capture(tmp_path, rng):
    x = rrc_psk(80000, 4)*np.exp(2j*np.pi*0.05*np.arange(80000))
    path = tmp_path/"q.cf32"
    (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64).tofile(path)
    return str(path)

@pytest.mark.parametrize("command", ["ls", "steps", "info"])
def test_what_there_is(command):
    assert not main([command])

@pytest.mark.parametrize("command", ["survey", "bursts", "monitor"])
def test_a_file_is_looked_at(command, capture, tmp_path):
    assert not main([command, capture, "--fs", "1M", *(["--out", str(tmp_path/"run")] if command == "monitor" else [])])
