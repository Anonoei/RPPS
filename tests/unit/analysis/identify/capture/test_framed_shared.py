"""rpps.analysis.identify.capture.framed: what its profiles share is worked out once"""
from types import SimpleNamespace

import numpy as np

from rpps import symbol
from rpps.analysis.identify import capture as SP
from rpps.analysis.identify.capture import _framed
from rpps.sync import inversion


def test_profiles_with_one_preamble_search_for_it_once(rng, monkeypatch):
    sent = np.asarray(symbol.load_header("dvbs2_pl").preamble)
    z = ((rng.choice([-1, 1], 40000) + 1j*rng.choice([-1, 1], 40000))/np.sqrt(2)).astype(np.complex64)
    for k in range(100, 39000, 3000): # (the preamble there to be found)
        z[k:k + len(sent)] = sent
    searched, offsets, ran = [], [], []
    real_sense, real_offset = inversion.sense, _framed.preamble_offset
    monkeypatch.setattr(inversion, "sense", lambda y, pre, *a: searched.append(1) or real_sense(y, pre, *a))
    monkeypatch.setattr(_framed, "preamble_offset", lambda y, pre, *a: offsets.append(1) or real_offset(y, pre, *a))
    monkeypatch.setattr(_framed, "_run", lambda prof, zz, *a, **k: ran.append((prof.name, zz)))
    SP.framed(z, SimpleNamespace(cfo=0.0, baud=1e6, mod="qpsk", rolloff=None), skip=0)
    assert len(ran) > 1 # (several profiles read this preamble)
    assert len(searched) == len(offsets) == 1
    assert all(np.array_equal(zz, ran[0][1]) for _, zz in ran) # each is given the symbols it was before
