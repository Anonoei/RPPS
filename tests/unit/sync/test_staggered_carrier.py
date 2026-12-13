import numpy as np
import pytest

import rpps as rp

CODE = "ieee802154_2450"

def staggered(symbols, sps=4):
    """The code's symbols as half-sine offset QPSK, Q half a chip pair late (a transmitter's waveform)"""
    w = np.atleast_2d(rp.sequence.load(CODE).waveforms)
    chips = np.concatenate([w[i] for i in symbols])
    c = chips[0::2] + 1j*chips[1::2]
    pulse = np.sin(np.pi*(np.arange(sps) + 0.5)/sps)
    x = np.zeros(len(c)*sps + sps, np.complex128)
    for k, v in enumerate(c):
        x[k*sps:k*sps + sps] += v.real*pulse
        x[k*sps + sps//2:k*sps + sps//2 + sps] += 1j*v.imag*pulse
    return x[:len(c)*sps]

def carrier_off(y, **kw):
    d = rp.Data(y.astype(np.complex64), Fs=4e6, sps=4, flush=True)
    return np.asarray((d + rp.sync.phase.StaggeredCarrier(rp.sequence.load(CODE).waveforms[0], **kw)).data)

@pytest.mark.parametrize("shift", [0, 1, 2, 3])
@pytest.mark.parametrize("phase", [0.0, 0.8, 1.57, 2.4, 3.5, 4.7])
def test_the_phase_comes_off_with_the_rails_where_the_transmitter_put_them(shift, phase):
    """The rails left real and imaginary, up to a half turn, whichever the phase and wherever the samples start"""
    x = np.concatenate([np.zeros(8*64), staggered([0]*8 + [7, 10, 3, 5, 9, 12, 1]), np.zeros(8*64)])
    y = np.concatenate([np.zeros(shift), x])
    out = carrier_off(y*np.exp(1j*phase))
    body = slice(shift + 8*64 + 64, shift + 8*64 + 6*64)
    assert np.allclose(out[body], y[body], atol=0.2) or np.allclose(out[body], -y[body], atol=0.2)

def test_a_frequency_offset_is_followed_window_by_window():
    x = np.concatenate([np.zeros(8*64), staggered([0]*8 + [7, 10] + [2, 9, 4, 11, 6]*3), np.zeros(64)])
    n = np.arange(len(x))
    out = carrier_off(x*np.exp(1j*(1.0 + 2*np.pi*3000/4e6*n)))
    body = slice(8*64 + 64, 8*64 + 16*64)
    assert np.allclose(out[body], x[body], atol=0.35) or np.allclose(out[body], -x[body], atol=0.35)

@pytest.mark.parametrize("block", [1, 301, 4096])
def test_it_does_not_depend_on_how_the_stream_is_cut(block):
    x = (np.concatenate([np.zeros(300), staggered([0]*8 + [7, 10, 1, 2, 3]), np.zeros(300)])*np.exp(1j*2.2)).astype(np.complex64)
    def run(step):
        op, stream, out = rp.sync.phase.StaggeredCarrier(rp.sequence.load(CODE).waveforms[0]), None, []
        for i in range(0, len(x), step):
            d = rp.Data(x[i:i + step], Fs=4e6, sps=4, stream=stream, flush=i + step >= len(x))
            stream = d.stream
            out.append(np.asarray((d + op).data))
        return np.concatenate(out)
    whole = run(len(x))
    assert len(whole) == len(x)
    np.testing.assert_allclose(run(block), whole, atol=1e-5)

def test_a_frequency_offset_far_from_the_start_is_followed():
    x = np.concatenate([np.zeros(8*64), staggered([0]*8 + [7, 10] + [2, 9, 4, 11, 6]*3), np.zeros(64)])
    n = np.arange(len(x))
    out = carrier_off(x*np.exp(1j*(0.3 + 2*np.pi*-20000/4e6*n)))
    body = slice(8*64 + 64, 8*64 + 16*64)
    assert np.allclose(out[body], x[body], atol=0.5) or np.allclose(out[body], -x[body], atol=0.5)

def test_chips_that_are_not_pairs_are_refused():
    with pytest.raises(ValueError):
        rp.sync.phase.StaggeredCarrier(np.ones(7))

def test_a_long_frame_of_data_symbols_keeps_one_turn_and_one_drift():
    """Data windows resemble each other now and then: that is no preamble, its drift and turn are not taken"""
    rng = np.random.default_rng(3)
    x = np.concatenate([np.zeros(8*64 + 20), staggered([0]*8 + [7, 10] + list(rng.integers(0, 16, 200))), np.zeros(300)])
    for phase in (0.4, 2.0):
        out = carrier_off(x*np.exp(1j*phase))
        assert np.allclose(out, x, atol=0.1) or np.allclose(out, -x, atol=0.1)
