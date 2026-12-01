"""rpps.analysis.modulation.cumulants.classify (stable API) moved to rpps.sync.cumulants: warns for one release"""
import numpy as np
import pytest

import rpps as rp

def test_the_old_name_warns_and_answers_the_same(rng):
    y = (rng.choice([-1, 1], 2000) + 1j*rng.choice([-1, 1], 2000))/np.sqrt(2)
    with pytest.warns(DeprecationWarning, match="rpps.sync.cumulants"):
        old = rp.analysis.modulation.cumulants.classify(y)
    new = rp.sync.cumulants.classify(y)
    assert [str(m) for m in old] == [str(m) for m in new] and new[0].name == "QPSK"
    assert not hasattr(rp.analysis.modulation.cumulants, "measure") # (only the stable name stays)
