"""A bare tone is a line, not a signal, wherever it falls between two bins (rpps.analysis.spectrum.boxes.read): seen, in
Survey.lines"""
import numpy as np
import pytest

import rpps as rp


@pytest.mark.parametrize("off", [0.0, 0.04, 0.25, 0.5]) # bins from a bin's centre
@pytest.mark.parametrize("snr_db", [10, 40, 70])
def test_a_bare_tone_is_no_signal(off, snr_db):
    L, nfft = 1 << 16, 4096
    rng = np.random.default_rng(0)
    noise = (rng.standard_normal(L) + 1j*rng.standard_normal(L))*np.sqrt(0.5)
    x = 10**(snr_db/20)*np.exp(2j*np.pi*(512 + off)/nfft*np.arange(L)) + noise
    sv = rp.analysis.survey(x.astype(np.complex64), Fs=1e6, baud=False)
    assert list(sv) == []
    assert len(sv.lines) == 1 and sv.lines[0].line and sv.lines[0].lo <= (512 + off)/nfft*1e6 <= sv.lines[0].hi
