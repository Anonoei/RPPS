"""Signals the linear chain doesn't take, named by the shipped profile whose own receive verifies on their samples
(rpps.analysis.identify.capture._framed.shipped): each fixed-rate profile on its own channel of the capture"""
import runpy

import numpy as np
import pytest

import rpps as rp
from rpps.analysis.identify.capture import _framed as F
from rpps.analysis.survey import Signal, centre_band
from support.paths import ROOT


def _adsb(rng, n=40):
    """Extended squitters (DF 17) of random messages from adsb/mode_s's own transmit side, a quarter reply apart"""
    tx, s, waves = rp.profile.load("adsb/mode_s").tx(), None, []
    for i in range(n):
        d = rp.Data(rng.integers(0, 2, 83).astype(bool), Fs=2e6, sps=1, stream=s, flush=i == n - 1)
        s = d.stream
        o = tx(d, fields={"df": 17})
        waves += [np.asarray(o.data), np.zeros(len(o.data)//4, np.complex64)]
    return np.concatenate(waves), o.Fs

def _capture(x, Fs, at, rng, snr_db=15.0, wide=2):
    """x moved `at` of a capture `wide` x its rate off center, white noise over the capture"""
    n, m = len(x), wide*len(x)
    X = np.fft.fft(x)
    Z = np.zeros(m, complex)
    Z[:n//2], Z[m - (n - n//2):] = X[:n//2], X[n//2:]
    z = np.fft.ifft(Z)*wide*np.exp(2j*np.pi*at*np.arange(m))
    P = np.mean(np.abs(x[np.abs(x) > 0])**2)
    z += np.sqrt(wide*P/10**(snr_db/10)/2)*(rng.normal(size=m) + 1j*rng.normal(size=m))
    return z.astype(np.complex64), wide*Fs

def test_pulses_off_a_narrow_box_are_named_by_their_profile():
    """ADS-B replies (pulse position, 1 MHz): the survey takes the pulses' center line for a box a few kHz wide; the
    adsb/mode_s receive on its own 2 MHz channel there verifies its CRC-24 on every reply"""
    rng = np.random.default_rng(0)
    x, Fs = _adsb(rng)
    z, Fc = _capture(x, Fs, 0.125, rng)
    got = F.shipped(z, Fc, 0.125*Fc, 2e3)
    assert got and got[0][0] == "adsb/mode_s"
    passed, failed = next(iter(got[0][2]["checks"].values()))
    assert passed >= 10 and not got[0][2]["refuted"]

@pytest.mark.slow
@pytest.mark.kernels
@pytest.mark.parametrize("inverted", [False, True])
def test_an_fm_profile_is_named_either_way_up(inverted):
    """BLE advertising: turned over, its access address is only there in the discriminator turned back"""
    rng = np.random.default_rng(4)
    p = rp.profile.load("ble/adv")
    pdus = [rp.Data(rng.integers(0, 2, 8*30).astype(bool), Fs=1e6, sps=1) for _ in range(8)]
    o = p.tx()(pdus, fields={"type": 2, "txadd": 1}, flush=True)
    z, Fc = _capture(np.asarray(o.data), o.Fs, 0.125, rng, snr_db=20.0)
    got = F.shipped(np.conj(z) if inverted else z, Fc, (-0.125 if inverted else 0.125)*Fc, 1e6)
    assert got and got[0][0] == "ble/adv" and got[0][2]["inverted"] is inverted

@pytest.mark.kernels
def test_dmr_is_verified_by_its_csbks_and_guessed_by_its_sync_without_them():
    from support.lmr import dmr_bursts, fm4
    rng = np.random.default_rng(6)
    for data in (True, False):
        levels, _ = dmr_bursts(rng, n=16, data=data)
        z, Fc = _capture(np.asarray(fm4(levels, 0.27, rng, noise=0.0), np.complex64), 48000.0, 0.125, rng, snr_db=20.0)
        synced = []
        got = F.shipped(z, Fc, 0.125*Fc, 10e3, synced=synced)
        if data:
            assert got and got[0][0] == "dmr/burst" and "csbk" in got[0][2]["verified"]
        else:
            assert got == [] and synced and synced[0][0] == "dmr/burst" and synced[0][2]["syncs"][1] >= 12

def test_noise_is_no_shipped_profile():
    rng = np.random.default_rng(1)
    x = (rng.normal(size=400000) + 1j*rng.normal(size=400000)).astype(np.complex64)
    assert F.shipped(x, 4e6, 0.5e6, 0.1e6) == []

def test_the_centre_of_the_band_a_box_sits_in():
    """A band 4 MHz wide from +0.5 to +4.5 MHz, a box of a line at +1 MHz in it: its center is +2.5 MHz (+1.5 from the
    box), within a spectrum bin or two"""
    rng = np.random.default_rng(2)
    Fs, n = 16e6, 2**18
    X = np.zeros(n, complex)
    f = np.fft.fftfreq(n, 1/Fs)
    band = (f > 0.5e6) & (f < 4.5e6)
    X[band] = rng.normal(size=band.sum()) + 1j*rng.normal(size=band.sum())
    x = np.fft.ifft(X)*np.sqrt(n) + 0.05*(rng.normal(size=n) + 1j*rng.normal(size=n))
    c, w = centre_band(x, Fs, 1e6, 9e6)
    assert abs(c - 1.5e6) < 0.1e6 and abs(w - 4e6) < 0.2e6

def test_a_profile_is_run_once_a_band_whatever_box_asks(monkeypatch):
    """Two boxes of one signal (the survey cuts a pulse train into pieces) find the same band for adsb/mode_s: the
    second is given what the first run gave, nothing run again, and the same as it would get on its own"""
    rng = np.random.default_rng(0)
    x, Fs = _adsb(rng)
    z, Fc = _capture(x, Fs, 0.125, rng)
    alone = F.shipped(z, Fc, 0.125*Fc + 1e3, 2e3)
    runs, real = [], F._run
    monkeypatch.setattr(F, "_run", lambda prof, *a, **kw: runs.append(prof.name) or real(prof, *a, **kw))
    done = {}
    first = F.shipped(z, Fc, 0.125*Fc, 2e3, done=done)
    n = len(runs)
    again = F.shipped(z, Fc, 0.125*Fc + 1e3, 2e3, done=done)
    assert first and first[0][0] == "adsb/mode_s" and n
    assert len(runs) == n and again == alone

def test_candidates_on_one_channel_share_its_samples(monkeypatch, rng):
    from rpps.signal import sample
    first = rp.profile.variants("ble/adv")[0]
    monkeypatch.setattr(rp.profile, "candidates", lambda *a, **kw: [("ble/adv", first)]*3)
    made, real = [], sample.resample_poly
    monkeypatch.setattr(sample, "resample_poly", lambda *a, **kw: made.append(a) or real(*a, **kw))
    x = (rng.standard_normal(60000) + 1j*rng.standard_normal(60000)).astype(np.complex64)
    F.shipped(x, 10e6, 0.0, 1e6)
    assert len(made) == 1

def _two_channels(monkeypatch):
    """Candidates of two channel widths (BLE 1M and UAT's), their receivers not run: what each was given, by name"""
    names = ("ble/adv", "uat/adsb")
    monkeypatch.setattr(rp.profile, "candidates", lambda *a, **kw: [(n, rp.profile.variants(n)[0]) for n in names])
    given = {}
    monkeypatch.setattr(F, "_run", lambda prof, v, Fs, sps, **kw: given.setdefault(prof.name, (v, Fs)) and None)
    return given

def test_every_channel_comes_from_one_filter_bank(monkeypatch, rng):
    from rpps import signal
    banks = []
    class Counted(signal.FFTBank):
        def __init__(self, *a, **kw):
            banks.append(a[1])
            super().__init__(*a, **kw)
    monkeypatch.setattr(signal, "FFTBank", Counted)
    given = _two_channels(monkeypatch)
    x = (rng.standard_normal(2**18) + 1j*rng.standard_normal(2**18)).astype(np.complex64)
    F.shipped(x, 10e6, 0.0, 500e3)
    assert len(given) == 2 and len(banks) == 1 and len(banks[0]) == 2

def test_a_candidates_channel_holds_its_signal_at_the_profiles_rate(monkeypatch):
    """A tone 100 kHz above the box's center, in a capture at 10 MS/s: each receiver gets it at 100 kHz, its level kept"""
    given = _two_channels(monkeypatch)
    n = np.arange(2**18)
    x = np.exp(2j*np.pi*(1.5e6 + 100e3)/10e6*n).astype(np.complex64)
    F.shipped(x, 10e6, 1.5e6, 500e3)
    assert len(given) == 2
    for name, (v, Fs) in given.items():
        assert Fs == rp.profile.info(name).requires["Fs"] and abs(len(v) - len(x)*Fs/10e6) < 64
        k = np.arange(len(v))
        mid = v[64:-64]
        f = np.angle(np.vdot(mid[:-1], mid[1:]))*Fs/(2*np.pi)
        centred = centre_band(x, 10e6, 1.5e6, rp.profile.info(name).requires["bw"])[0]
        assert abs(f - (100e3 - centred)) < 200 and abs(np.mean(np.abs(mid)) - 1) < 0.02

def test_boxes_of_one_capture_share_its_spectrum(monkeypatch, rng):
    _two_channels(monkeypatch)
    x = (rng.standard_normal(2**18) + 1j*rng.standard_normal(2**18)).astype(np.complex64)
    spectra = {}
    F.shipped(x, 10e6, 0.0, 500e3, spectra=spectra)
    first = dict(spectra)
    F.shipped(x, 10e6, 2e6, 500e3, spectra=spectra)
    assert first and spectra.keys() == first.keys() and all(spectra[k] is first[k] for k in first)

def test_the_centre_from_a_shared_spectrum_is_the_centre():
    rng = np.random.default_rng(2)
    Fs, n = 16e6, 2**18
    X = np.zeros(n, complex)
    f = np.fft.fftfreq(n, 1/Fs)
    band = (f > 0.5e6) & (f < 4.5e6)
    X[band] = rng.normal(size=band.sum()) + 1j*rng.normal(size=band.sum())
    x = np.fft.ifft(X) + 1e-4*(rng.normal(size=n) + 1j*rng.normal(size=n))
    spectra = {}
    for mid in (1e6, 3e6):
        c, w = centre_band(x, Fs, mid, 9e6, spectra=spectra)
        assert abs(mid + c - 2.5e6) < 0.15e6 and abs(w - 4e6) < 0.2e6
    assert len(spectra) == 1

@pytest.mark.kernels
def test_a_profile_that_finds_its_parameters_is_reported_with_them():
    """A DRM transmission (mode B) named by drm/am, the mode it found given with it"""
    m = runpy.run_path(str(ROOT/"tests"/"unit"/"standards"/"test_drm_receiver.py"), run_name="drm")
    rng = np.random.default_rng(5)
    y = m["channel"](m["transmit"](8, rng)[0], rng, 24, 87.3)
    got = F.shipped(y, 48000.0, 0.0, 10e3)
    assert got and got[0][0] == "drm/am" and got[0][1] == {"mode": "b"}

def test_a_signal_the_survey_found_holding_others_is_named_by_its_profile_too():
    """The survey reports a wide signal it took apart (LTE's 1.1 MHz, 23 pieces on it) as a pedestal holding the pieces,
    which is also what a transponder's noise floor looks like: the profiles' own checks tell them apart"""
    rng = np.random.default_rng(0)
    x, Fs = _adsb(rng)
    z, Fc = _capture(x, Fs, 0.125, rng)
    box = Signal(0.125*Fc, 2e3, 0.0, 20.0, snr=20.0)
    box.holds = 3
    got = rp.analysis.identify.signals(rp.source.Memory(z, Fs=Fc), survey=[box], signals=[box], blind=True)[0]
    assert got.profile_name == "adsb/mode_s"


def test_wide_deviation_fsk_is_run_on_its_box():
    """2-FSK with its tones far apart: the band found about the box's center is one tone, and the receiver is run on the
    whole box all the same"""
    from rpps.analysis.identify.capture._framed import shipped
    enc = rp.profile.Encoder("zwave/r1", rate=19200)
    rng = np.random.default_rng(5)
    parts = []
    for _ in range(12):
        bits = np.unpackbits(rng.integers(0, 256, 16).astype(np.uint8)).astype(bool)
        y = np.concatenate([np.asarray(getattr(o, "data", o)) for o in (enc.bits(bits, last=True), enc.flush())])
        parts += [y, np.zeros(2400)]
    from rpps.signal.sample import resample_poly
    x = resample_poly(np.concatenate([np.zeros(3000)] + parts).astype(np.complex64), 2, 1)
    Fs, off = 307200.0, 38.4e3 # (twice the encoder's rate, at 15 dB a chip)
    x = x*np.exp(2j*np.pi*off/Fs*np.arange(len(x))) + 0.5*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    got = shipped(x.astype(np.complex64), Fs, off, 62e3)
    assert [name for name, _, _ in got][:1] == ["zwave/r1"], got
