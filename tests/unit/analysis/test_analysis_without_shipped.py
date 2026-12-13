"""The blind tools with the shipped definitions left out (use_shipped(False)) and none of one's own: they try fewer
things, and nothing they need to run at all is missing"""
import numpy as np
import pytest

import rpps as rp
from rpps.analysis import burst, catalogue
from rpps.analysis.chain import Chain, Input, Kind
from tests.support import lora
from tests.support.signals import rrc_psk

pytestmark = pytest.mark.usefixtures("without_shipped")

def noisy(x, rng, sigma=0.03):
    return (x + sigma*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def ofdm(rng):
    s = np.fft.ifft(np.where(np.abs(np.fft.fftfreq(256)) < 0.35, rng.choice([-1, 1], (200, 256)) + 1j*rng.choice([-1, 1], (200, 256)), 0), axis=1)
    return noisy(8*np.concatenate([s[:, -16:], s], axis=1).ravel(), rng)

def fsk(rng):
    ph = 2*np.pi*0.025*np.cumsum(np.repeat(rng.integers(0, 2, 3000)*2 - 1, 20))
    return noisy(np.concatenate((np.zeros(20000), np.exp(1j*ph), np.zeros(20000))), rng, 0.01)

SIGNALS = {"linear": (lambda rng: rrc_psk(20000, 4).astype(np.complex64), 1e6), "fsk": (fsk, 1e6), "ofdm": (ofdm, 1.92e6),
           "noise": (lambda rng: noisy(np.zeros(100000), rng, 1.0), 1e6)}

@pytest.mark.parametrize("signal", SIGNALS)
def test_samples_are_searched_and_surveyed(rng, signal):
    make, Fs = SIGNALS[signal]
    x = make(rng)
    with Chain(x, "samples", Fs=Fs) as c:
        c.search()
        c.build()
    rp.analysis.survey(x, Fs)

@pytest.mark.parametrize("kind", ["random", "framed", "zeros"])
def test_bits_are_searched(rng, kind):
    marker = np.unpackbits(np.frombuffer(bytes.fromhex("1acffc1d"), np.uint8))
    bits = {"random": rng.integers(0, 2, 20000).astype(np.uint8), "zeros": np.zeros(20000, np.uint8),
            "framed": np.concatenate([np.concatenate((marker, rng.integers(0, 2, 480).astype(np.uint8))) for _ in range(60)])}[kind]
    with Chain(bits, "bits") as c:
        c.search()
        c.build()
        if kind == "framed":
            assert len(c.layers[-1]["messages"]) >= 55, c.steps

def test_symbols_are_searched(rng):
    x = ((rng.integers(0, 2, 8000)*2 - 1) + 1j*(rng.integers(0, 2, 8000)*2 - 1))/2**0.5
    with Chain(x.astype(np.complex64), "symbols", Fs=1e6) as c:
        c.build()
        assert c.layers[-1]["rep"] == "bits"

def test_chirp_bursts_are_tried_with_no_chirp_system(rng):
    quiet = np.zeros(20000)
    frames = [np.concatenate((quiet, lora.frame(bytes(rng.integers(0, 256, 16)), 8))) for _ in range(4)]
    x = noisy(np.concatenate(frames + [quiet]), rng, 0.02)
    data = Input(Kind.SAMPLES, x, 125e3, 4)
    from rpps.ui.bursts import Finding
    found = Finding(data, 0.0)
    assert found.groups
    found.trial(0)
    found.steps(0)

def test_the_names_and_tables_are_empty():
    from rpps.analysis.framing import payload
    from rpps.analysis.sequence import scrambler
    assert payload.known_words() == [] and scrambler.known_lfsr() == {}
    assert catalogue.family("QPSK") == "qpsk"

def test_the_sharded_trials_give_up_quietly(rng):
    """burst.trial of an FSK group: no profile to try, and the demodulation still said"""
    from rpps.ui.bursts import Finding
    found = Finding(Input(Kind.SAMPLES, fsk(rng), 1e6, 4), 0.0)
    for k in range(len(found.groups)):
        assert burst.trial(found._group(k), type("F", (), {"at": staticmethod(found.data.at)})()).profiles == []
