"""Building a profile loads each code step's definition once: receive and transmit have operators of their own over it"""
import rpps as rp


def test_a_code_step_is_loaded_once_a_build(monkeypatch):
    p = rp.profile.load("dvbs/qpsk")
    loads = []
    real = rp.code.load
    monkeypatch.setattr(rp.code, "load", lambda ref, *a, **k: loads.append(ref) or real(ref, *a, **k))
    p.rx() # (builds the operators again: a runner has its own)
    used_once = [r for r in loads if r.startswith(("block/", "interleave/"))] # (the puncture sync loads the conv code too)
    assert sorted(used_once) == ["block/rs/204_188", "interleave/forney/12_17"]
