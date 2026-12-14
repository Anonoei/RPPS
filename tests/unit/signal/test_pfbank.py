"""rp.signal.PFBank: the band in equal channels, runs of them put together again"""
import numpy as np
import pytest

import rpps as rp

FS, M = 256.0, 256 # (a channel spacing of 1)

def tone(f, n):
    return np.exp(2j*np.pi*f/FS*np.arange(n)).astype(np.complex64)

def received(bank, span, x, cuts=None):
    """The span's samples of all of x, fed in pieces of the lengths `cuts` (again and again) -> (synthesis, samples)"""
    bank.reset()
    join, take = bank.synthesis(span), [bank.columns(span)]
    out, i, k = [], 0, 0
    cuts = cuts or [len(x)]
    while i < len(x):
        n, (Y,) = bank.step(x[i:i + cuts[k % len(cuts)]], take)
        i, k = i + cuts[k % len(cuts)], k + 1
        out.append(join.step(n, Y))
    n, (Y,) = bank.flush(take)
    out.append(join.step(n, Y))
    out = [(j, y) for j, y in out if len(y)]
    assert out[0][0] == 0
    for (j, y), (nj, _) in zip(out, out[1:]):
        assert nj == j + len(y)
    return join, np.concatenate([y for _, y in out])

# (signal at [spacings], its width): inside one channel, on an edge, across several, at the band's edge
@pytest.mark.parametrize("mid, width", [(3.0, 0.1), (3.5, 0.3), (3.49, 2.0), (-7.3, 5.5), (127.8, 1.0), (10.2, 12.0)])
def test_a_signal_comes_out_flat_and_in_place_wherever_it_lies_in_the_channels(mid, width):
    """A tone anywhere in the signal's band (and its guard) comes out at its amplitude and phase, at input sample j D,
    mixed down by the span's centre"""
    bank = rp.signal.PFBank(FS, M)
    span = bank.span(mid, width)
    n = M*100
    for f in np.linspace(mid - 0.65*width, mid + 0.65*width, 9):
        join, y = received(bank, span, tone(f, n))
        y = y[:n//join.D]
        want = tone(f - join.centre, n)[::join.D]
        middle = slice(len(y)//4, 3*len(y)//4)
        assert np.max(np.abs(y[middle] - want[middle])) < 4e-3

def test_what_lies_outside_the_channels_taken_is_gone():
    bank = rp.signal.PFBank(FS, M)
    span = bank.span(10.3, 3.0)
    for f in (span.first - 1.2, span.first + span.count + 0.2, span.first + span.size, 90.5):
        _, y = received(bank, span, tone(f, M*100))
        assert np.max(np.abs(y[len(y)//4:3*len(y)//4])) < 2e-4

def test_the_samples_do_not_depend_on_how_the_input_is_cut():
    rng = np.random.default_rng(1)
    x = (rng.standard_normal(40_000) + 1j*rng.standard_normal(40_000)).astype(np.complex64)
    bank = rp.signal.PFBank(FS, M)
    span = bank.span(-20.4, 6.0)
    join, want = received(bank, span, x)
    assert len(want) >= -(-len(x)//join.D)
    for cuts in ([7], [1000, 0, 1, 333], [4096]):
        _, got = received(bank, span, x, cuts)
        assert len(got) == len(want)
        np.testing.assert_allclose(got, want, atol=1e-5)

def test_taken_columns_are_those_of_the_whole_and_tail_leaves_the_stream():
    rng = np.random.default_rng(2)
    x = (rng.standard_normal(20_000) + 1j*rng.standard_normal(20_000)).astype(np.complex64)
    a, b = rp.signal.PFBank(FS, M), rp.signal.PFBank(FS, M)
    columns = a.columns(a.span(-2.0, 3.0))
    n, Y = a.step(x[:10_000])
    m, (part,) = b.step(x[:10_000], [columns])
    assert m == n < 0
    np.testing.assert_array_equal(part, Y[:, columns])
    at, (end,) = b.tail(x[10_000:], [columns])
    assert at == n + len(Y) and (at + len(end))*b.hop >= len(x)
    np.testing.assert_array_equal(b.step(x[10_000:])[1], a.step(x[10_000:])[1])

def test_a_synthesis_joining_late_gives_the_same_samples_from_where_it_is_whole():
    rng = np.random.default_rng(3)
    x = (rng.standard_normal(30_000) + 1j*rng.standard_normal(30_000)).astype(np.complex64)
    bank = rp.signal.PFBank(FS, M)
    span = bank.span(5.0, 2.0)
    _, want = received(bank, span, x)
    bank.reset()
    bank.step(x[:12_345])
    n, (Y,) = bank.step(x[12_345:], [bank.columns(span)])
    join = bank.synthesis(span)
    j, y = join.step(n, Y)
    assert j == (n + 2*bank.taps - 1)*(span.size//2)
    np.testing.assert_allclose(y, want[j:j + len(y)], atol=1e-5)

def test_spans_and_channel_counts():
    bank = rp.signal.PFBank(100e6, 2048)
    one = bank.span(20*bank.spacing, 12.5e3)
    assert one.count == 1 and one.size == 4 and one.middle == 20
    wide = bank.span(-10e6, 2e6)
    assert wide.count >= 2e6/bank.spacing and wide.size*bank.spacing >= 2*2e6
    assert bank.span(0.0, 40e6) is None # (it would take the stream's own rate)
    assert rp.signal.pfbank.channels_for(100e6, 50e3) == 2048
    assert rp.signal.pfbank.channels_for(20e6, 50e3) == 512
    with pytest.raises(ValueError):
        rp.signal.PFBank(1e6, 100)
