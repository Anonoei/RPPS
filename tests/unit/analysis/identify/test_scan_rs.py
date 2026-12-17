"""What the Reed-Solomon scan runs to look for a code"""
import numpy as np

import rpps as rp
from rpps.analysis.identify import _scans


def test_an_interleaver_is_run_only_for_a_code_tried_behind_it(monkeypatch, rng):
    name = "rs/204_188"
    interleavers = [rp.code.cached(f"interleave/{n}").encoder for n in rp.code.names("interleave")]
    wide = [e for e in interleavers if hasattr(e, "M") and getattr(e, "I", 0) > rp.analysis.settings.scans.SCAN_BRANCHES and getattr(e, "symbol", 8) == 8
            and 204 % e.I]
    shipped = {i for i, b in _scans._behind(rp._config.state()) if b == name}
    behind = [rp.code.cached(f"interleave/{i}").encoder for i in shipped]
    skipped = {(e.I, e.M) for e in wide} - {(e.I, e.M) for e in behind if hasattr(e, "M")}
    assert skipped # (there is something it must not run)
    ran = set()
    for cls in {type(e) for e in wide}:
        real = cls.decode
        def decode(self, *a, real=real, **kw):
            ran.add((self.I, self.M))
            return real(self, *a, **kw)
        monkeypatch.setattr(cls, "decode", decode)
    _scans._scan_rs(rng.integers(0, 2, 8*204*20).astype(np.uint8), [name], True, _scans._rs_zero,
                    lambda code: 256.0**-code.nroots, False, 8)
    assert not ran & skipped

def test_a_search_scans_the_same_bits_once(monkeypatch, rng):
    bits = rng.integers(0, 2, 8*204*40).astype(np.uint8)
    runs, real = [], _scans._scan_rs
    monkeypatch.setattr(_scans, "_scan_rs", lambda *a: runs.append(a[0].tobytes()) or real(*a))
    from rpps.analysis.identify._window import forget
    forget()
    with rp.code.sharing():
        first = _scans.scan_rs(bits, ["rs/204_188"])
        n = len(runs)
        for h in first[0]:
            h.params["pattern"] = "mine" # (what a caller adds to its hypotheses is its own)
        again = _scans.scan_rs(bits.copy(), ["rs/204_188"])
        assert len(runs) == n and again[1:] == first[1:]
        assert all("pattern" not in h.params for h in again[0])
        _scans.scan_rs(bits ^ 1, ["rs/204_188"])
        assert len(runs) > n
    m = len(runs)
    _scans.scan_rs(bits, ["rs/204_188"]) # (outside a search too: the blind pass over a window asks for the same scan)
    assert len(runs) == m


def test_length_hint_is_never_long_for_a_lifted_code():
    """config_blocks leaves a quasi-cyclic code unbuilt by its length hint: never more than the bits it sends"""
    from rpps import _config
    state, seen = _config.state(), 0
    for name in _scans._block_names(state):
        obj = _config.expand(rp.code.serial.find(f"block/{name}"))
        hint = _scans._lifted_length(obj)
        if hint is not None and (entry := _scans._load_block(name)) is not None:
            seen += 1
            assert hint <= entry[3], name
    assert seen
