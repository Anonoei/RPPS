"""What a control changes is put back by restoring a snapshot (rpps.base.Pipe.params_snapshot), as a profile runner's re-run does"""
import rpps as rp


def test_restoring_undoes_what_a_compression_control_marked():
    op = rp.link.PayloadCompression("t", {"type": "lzs"})
    before = op.params_snapshot()
    op.control(lost=True, reset=True)
    op.params_restore(before)
    assert not op._events

def test_the_default_control_does_nothing():
    op = rp.base.Pipe()
    assert not op.controllable
    op.control(anything=1)
    op.mark_frame()
