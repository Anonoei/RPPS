"""A value of rpps.analysis.settings changed while running holds at the next call"""
import numpy as np

import rpps as rp
from rpps.analysis.modulation import fsk


def test_a_changed_value_is_read_at_the_next_call(monkeypatch):
    x = np.exp(1j*np.cumsum(np.repeat(np.random.default_rng(1).choice([-0.5, 0.5], 4000), 8)*np.pi/8))
    assert fsk.analyze(x, 80e3).M is not None
    monkeypatch.setattr(rp.analysis.settings.fsk, "ENVELOPE", 0.5) # nothing is this constant
    assert fsk.analyze(x, 80e3).M is None


def test_a_default_argument_follows_its_setting(monkeypatch):
    symbols = np.tile(np.exp(2j*np.pi*np.random.default_rng(2).random(50)), 8)
    assert rp.analysis.identify.repeat_period(symbols) == 50
    monkeypatch.setattr(rp.analysis.settings.streams, "REPEAT_AGREE", 1.5) # nothing agrees this well
    assert rp.analysis.identify.repeat_period(symbols) is None
    assert rp.analysis.identify.repeat_period(symbols, agree=0.5) == 50
