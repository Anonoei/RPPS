"""Channel estimates through a runner's cuts and joins when a control changes the port count inside a block"""
import numpy as np

import rpps as rp
from rpps.profile.runner import Runner

def block(pos, n, ports):
    d = rp.Data(np.arange(pos, pos + n).astype(np.complex64), Fs=1.0)
    d.meta.pos = pos
    d.csi = np.full((n, 1, ports), ports, np.complex64)
    return d

def test_pieces_of_differing_port_counts_join_and_part_again():
    joined = Runner._join([block(0, 6, 4), block(6, 5, 1), block(11, 4, 2)])
    assert joined.csi.shape == (15, 1, 4) and len(joined.data) == 15
    for a, b, ports in ((0, 6, 4), (6, 11, 1), (11, 15, 2), (7, 9, 1)):
        piece = Runner._slice(joined, a, b, {}, False)
        assert piece.csi.shape == (b - a, 1, ports) and np.all(piece.csi == ports)

def test_pieces_of_one_port_count_are_left_alone():
    joined = Runner._join([block(0, 3, 2), block(3, 3, 2)])
    assert joined.csi.shape == (6, 1, 2) and not np.isnan(joined.csi).any()
