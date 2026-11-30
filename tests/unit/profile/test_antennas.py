"""A multi-antenna profile, transmitted and received: per-port maps, per-channel prefix steps, the detector"""
import numpy as np
import pytest

import rpps as rp
from tests.support.mimo import cn, cuts
from tests.unit.sync.test_spatial import ofdm_map, multipath, TAPS

M = ofdm_map("cover")

def profile(detect):
    steps = [{"wave": "ofdm", "map": M, "per_channel": True}, {"sync": "ports", "map": M, "ports": 2, "span": [-2, 5], "snr": 30},
             {"symbol": "port_carriers", "map": M, "ports": 2}, *detect, {"code": "uncoded"}]
    return rp.profile.Profile("t/antennas", {"steps": steps})

MULTIPLEX = [{"sync": "spatial", "method": "mmse", "noise": 1e-3}, {"symbol": "layers", "args": {"layers": 2}},
             {"symbol": "constellation", "name": "psk/qpsk"}]
JOINT = [{"symbol": "spatial_demap", "constellation": {"name": "psk/qpsk"}, "layers": 2, "noise": 1e-3}]
BLOCK = [{"symbol": "spacetime", "name": "alamouti", "step": 48}, {"symbol": "constellation", "name": "psk/qpsk"}]

@pytest.mark.parametrize("detect, per_cell", [(MULTIPLEX, 4), (JOINT, 4), (BLOCK, 2)])
def test_transmit_and_receive(rng, detect, per_cell):
    p = profile(detect)
    n = rp.symbol.load_map(M).data_cells(0, 24)*per_cell
    bits = rng.integers(0, 2, n).astype(bool)
    x = p.tx()(rp.Data(bits, flush=True))
    assert x.data.shape == (2*12*80, 2)
    h = cn(rng, (2, 2, TAPS), 1/TAPS)
    h[:, :, 0] += np.eye(2)
    y = multipath(x.data, h, rng, 5e-4)
    whole = p.rx()(rp.Data(y, Fs=1e6, flush=True))
    assert np.mean(whole.bits() != bits) < 2e-3
    run, stream, out, at = p.rx(), None, [], 0
    for k in cuts(len(y), rng):
        d = rp.Data(y[at:at + k], Fs=1e6, stream=stream, flush=at + k >= len(y))
        stream, at = d.stream, at + k
        out.append(np.asarray(run(d).bits()))
    assert np.array_equal(np.concatenate(out), whole.bits())
