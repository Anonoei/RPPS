"""The readings that prove themselves by their own checks are tried before the blind tools, which wait until then"""
from types import SimpleNamespace

import numpy as np
import pytest

import rpps.analysis.identify as I
from rpps.analysis.identify.capture import _chain as C
from rpps.analysis.identify.capture import _run as R
from rpps.analysis.identify.capture import _verify as V

def chain(named=None):
    c = object.__new__(C._Chain)
    c.named, c.waiting, c.errors, c.measured = named, None, [], {}
    c.fec = SimpleNamespace(names=None)
    c.stream = SimpleNamespace(det=SimpleNamespace(mod="qpsk", baud=1e6), est={})
    return c

@pytest.fixture
def looked(monkeypatch):
    """The blind searches made: the window of each"""
    out = []
    monkeypatch.setattr(I, "symbols", lambda y, *a, **kw: out.append(len(y)) or SimpleNamespace(found=False))
    return out

def first(found=False):
    return SimpleNamespace(found=found, latency=0.5)

def test_the_blind_tools_wait_while_nothing_configured_fits(looked):
    c = chain()
    assert not c.hold(first(), np.zeros(100, np.complex64)) and not looked

def test_a_configured_code_has_its_inner_layers_searched_at_once():
    c = chain()
    assert c.hold(first(found=True), np.zeros(100, np.complex64)) and c.waiting is None

def test_what_waited_is_searched_when_nothing_proved_itself(looked):
    c = chain(named=lambda: [])
    c.hold(first(), np.zeros(100, np.complex64))
    new = c.look(first())
    assert looked == [100] and c.stream.est["fec"] is new and new.complete and new.n == 100 and new.latency == 0.5

def test_a_verified_fixed_rate_profile_leaves_the_blind_tools_out(looked):
    c, was = chain(named=lambda: [("ble/adv", {}, {})]), first()
    c.hold(was, np.zeros(100, np.complex64))
    assert c.look(was) is was and not looked

def test_nothing_waiting_is_nothing_to_search(looked):
    was = first()
    assert chain().look(was) is was and not looked

def test_a_try_that_fails_proves_nothing(looked):
    c = chain(named=lambda: 1/0)
    c.hold(first(), np.zeros(100, np.complex64))
    c.look(first())
    assert looked == [100]

def test_a_signals_fixed_rate_profiles_are_run_once(monkeypatch):
    from rpps.analysis.identify.capture import _framed
    calls = []
    monkeypatch.setattr(_framed, "shipped", lambda x, Fs, mid, width, **kw: calls.append(mid) or [])
    look = V._Shipped(SimpleNamespace(Fs=1e6, peek=lambda n: np.zeros(8, np.complex64)))
    a, b = SimpleNamespace(mid=1.0, width=2.0), SimpleNamespace(mid=3.0, width=2.0)
    assert look(a) == look(a) == look(b) == [] and calls == [1.0, 3.0]


def test_the_all_offsets_screen_changes_no_result():
    """scan_block's screen of every offset at once, from the first checks' taps, finds what the offset-by-offset screen finds:
    the code at its offset in a stream that holds codewords, and nothing in bits that do not"""
    from rpps import code
    from rpps.analysis.identify import _scans as S
    rng = np.random.default_rng(2)
    rows = {c[2]: c for c in S.config_blocks(2000)}
    names = [n for n in rows if rows[n][5].taps][:12] # (a code of every kind the screen has taps for)
    assert len(names) >= 6
    for name in names:
        _, _, _, n, r, fails = rows[name]
        enc = code.shared(f"block/{name}")
        k = enc.encoder.num
        msg = rng.integers(0, 2, k*80).astype(bool)
        cw = np.asarray(enc.encoder.encode(msg) if hasattr(enc.encoder, "encode") else enc.encode(msg)).astype(np.uint8).reshape(-1)
        stream = np.concatenate((rng.integers(0, 2, 37).astype(np.uint8), cw))
        for bits in (stream, rng.integers(0, 2, len(stream)).astype(np.uint8)):
            with_screen = S.scan_block(bits, fails, r, n, name)
            taps, fails.taps = fails.taps, None
            try:
                without = S.scan_block(bits, fails, r, n, name)
            finally:
                fails.taps = taps
            assert [(h.params["offset"], round(h.z, 6)) for h in with_screen[0]] == [(h.params["offset"], round(h.z, 6)) for h in without[0]]
            assert with_screen[1] == without[1]

