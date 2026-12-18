"""The monitor with the shipped definitions left out: a signal is seen, measured and reported as unknown"""

import numpy as np
import pytest
from tests.support.signals import rrc_psk

import rpps as rp

pytestmark = pytest.mark.usefixtures("without_shipped")

def test_a_signal_is_followed(rng, tmp_path):
    n = 2_000_000
    y = 0.03*(rng.standard_normal(n) + 1j*rng.standard_normal(n))
    x = rrc_psk(400_000, 4)
    y[600_000:600_000 + len(x)] += x*np.exp(2j*np.pi*0.1*np.arange(len(x)))
    events = []
    mon = rp.analysis.Monitor(1e6, tmp_path, capture=0.3, jobs=1, report=lambda e, k, i: events.append((e, k, i)))
    for i in range(0, n, 65536):
        mon.feed(y[i:i + 65536].astype(np.complex64))
    mon.close()
    assert {"appeared", "identified"} <= {e for e, _, _ in events}, events
    assert all(not i.get("profile") for _, _, i in events)
    assert (tmp_path/"signals.json").exists()
