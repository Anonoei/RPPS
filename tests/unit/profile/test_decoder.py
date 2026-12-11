"""What a profile needs before it runs (rp.profile.info, catalogue), and rp.profile.Decoder: a selected signal's samples
to a profile's messages"""
import json

import numpy as np
import pytest

import rpps as rp
from rpps import _config
from rpps.errors import ConfigError

def test_every_profile_says_what_it_needs():
    from rpps import _config
    cat = rp.profile.catalogue()
    assert {i.name for i in cat} == {f"{f}/{m}" for f, ms in rp.profile.ls().items() for m in ms}
    shipped = [i for i in cat if _config.PATH_CONFIG in _config.find("profile", i.name).parents] # (not a test's own)
    assert len(shipped) >= 19
    for i in shipped:
        r = i.requires
        assert r["input"] in ("baseband", "audio") and r["min_samples"] > 0
        if r["baud"] is None: # A rate the standard leaves open: Fs and bw wait for it
            assert r["Fs"] is None and r["bw"] is None
        else:
            assert r["Fs"] >= r["bw"] > 0
        assert i.kinds or i.name.startswith(("ieee80211b/1m", "ieee80211b/2m", "ieee802154/", "irig106/", "milstd188181/")) # (no frame step of their own)
        json.dumps(i.to_dict())

def test_requires_follow_the_params_and_baud():
    assert rp.profile.info("lte/downlink", n_rb=6).requires["Fs"] == 1.92e6
    assert rp.profile.info("adsb/mode_s", sps=2).requires["Fs"] == 4e6
    r = rp.profile.info("dvbs2/normal", baud=27.5e6).requires
    assert r["Fs"] == 4*27.5e6 and r["bw"] == pytest.approx(1.35*27.5e6)
    assert rp.profile.info("ble/adv").requires["from_cf"]["channel"]
    with pytest.raises(ValueError, match="rate is set"):
        rp.profile.info("ble/adv", baud=2e6)
    with pytest.raises(ConfigError, match="no params"):
        rp.profile.info("ble/adv", nope=1)

def test_requires_takes_only_its_keys(tmp_path, monkeypatch):
    from rpps import _config
    from rpps.profile.catalogue import requirements
    with pytest.raises(ConfigError, match="no \\['min_sample'\\]"): # A misspelt key isn't "says nothing"
        requirements({"baud": "1e6", "min_sample": "1e3"}, {})
    with pytest.raises(ConfigError, match="input 'video'"):
        requirements({"input": "video"}, {})
    d = tmp_path / "profile" / "demo"
    d.mkdir(parents=True)
    (d / "stray.json").write_text(json.dumps({"params": {"sps": 2},
                                              "requires": {"baud": "1e6", "from_cf": {"chan": "cf"}}, "steps": []}))
    monkeypatch.setattr(_config.current, "_EXTRA", [tmp_path])
    with pytest.raises(ConfigError, match="from_cf sets \\['chan'\\]"):
        rp.profile.info("demo/stray")

def test_fits_narrows_by_what_was_measured():
    assert rp.profile.fits("ble/adv") is None
    assert "rate is 1e+06" in rp.profile.fits("ble/adv", baud=250e3)
    assert rp.profile.fits("ble/adv", baud=1.01e6) is None                    # within a measurement's error
    assert rp.profile.fits("dvbs2/normal", baud=27.5e6, bw=36e6) is None      # an open rate: any, its width follows
    assert "channel is" in rp.profile.fits("dvbs2/normal", baud=1e6, bw=5e6)
    assert "takes audio" in rp.profile.fits("ax25/afsk1200", input="baseband")
    assert "a message takes" in rp.profile.fits("dvbs2/normal", baud=1e6, seconds=0.01)
    assert "Hz of channel" in rp.profile.fits("ieee80211b/1m", Fs=20e6)
    assert "channel is" in rp.profile.fits("lte/downlink", bw=9e6, n_rb=25)     # params change what it needs
    assert rp.profile.fits("lte/downlink", bw=9e6, n_rb=50) is None

def test_candidates_are_the_variants_that_fit():
    every = rp.profile.candidates()
    shipped = {f"{f}/{m}" for f, ms in rp.profile.ls(blind=True).items() for m in ms}
    covered = shipped - {n for n, _ in every} # Those marked "identify": false: another finds what they would
    assert covered and all(_config.read(_config.find("profile", n))["identify"] is False for n in covered)
    assert {n for n, _ in every} | covered == shipped
    sat = {n for n, _ in rp.profile.candidates(baud=27.5e6, input="baseband")}
    assert "dvbs2/normal" in sat and "dvbs/qpsk" in sat and "ble/adv" not in sat and "adsb/mode_s" not in sat
    assert {n for n, _ in rp.profile.candidates(baud=11e6)} >= {"ieee80211b/1m", "ieee80211b/long"}
    assert rp.profile.candidates(["ble/adv"], baud=2e6) == []

# ---- the Decoder

from rpps.signal.sample.fractional import fractional_resample

def adsb_capture(rng, frames=3):
    p = rp.profile.load("adsb/mode_s", sps=1)
    payloads = [rng.integers(0, 2, 83).astype(bool) for _ in range(frames)]
    tx, s, waves, starts, at = p.tx(), None, [], [], 4000
    for i, m in enumerate(payloads):
        d = rp.Data(m, Fs=2e6, sps=1, stream=s, flush=i == frames - 1)
        s = d.stream
        o = tx(d, fields={"df": 17})
        starts.append(at)
        waves += [o.data*0.5, np.zeros(3000, np.complex64)]
        at += len(o.data) + 3000
    x = np.concatenate([np.zeros(4000, np.complex64)] + waves + [np.zeros(4000, np.complex64)])
    return x, payloads, np.array(starts)

def foreign(x, Fs, ratio, shift):
    """A capture at another rate (Fs*ratio), the signal `shift` Hz off centre, a little noise"""
    y = fractional_resample(x, ratio, Fs)
    y = y*np.exp(2j*np.pi*shift/(Fs*ratio)*np.arange(len(y)))
    rng = np.random.default_rng(9)
    return (y + 0.01*(rng.normal(size=len(y)) + 1j*rng.normal(size=len(y)))).astype(np.complex64)

@pytest.mark.parametrize("late", [0, 3, 6, 8, 10, 13])
def test_adsb_between_the_samples_of_a_2_msps_receiver(late):
    """Transmitters share no clock with the receiver: a frame sampled `late` sixteenths of a chip off reads"""
    rng = np.random.default_rng(4)
    x, payloads, _ = adsb_capture(rng, frames=20)
    fine = np.zeros(16*len(x), np.complex128) # 16 samples a chip, through a receiver 1.4 times the chip rate wide
    spectrum = np.fft.fft(np.repeat(x, 16))
    f = np.fft.fftfreq(len(fine), 1/16)
    fine = np.fft.ifft(spectrum*np.exp(-0.5*(f/0.7)**8))
    y = fine[late + 8::16]
    y = (y + 0.015*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))).astype(np.complex64) # 27 dB under
    dec = rp.profile.Decoder("adsb/mode_s", Fs=2e6, cf=1090e6)
    good = {m.payload for m in dec.feed(y, flush=True) if m.crc_ok}
    sent = {np.packbits(b).tobytes() for b in payloads}
    assert good <= sent and len(good) >= (16 if late == 8 else 20) # (half a chip: every sample on an edge)

def test_adsb_at_another_rate_and_offset():
    x, payloads, starts = adsb_capture(np.random.default_rng(1))
    y = foreign(x, 2e6, 1.2, 150e3) # 2.4 MS/s, the channel at +150 kHz
    dec = rp.profile.Decoder("adsb/mode_s", Fs=2.4e6, offset=150e3, cf=1090e6 - 150e3)
    msgs = []
    for a in range(0, len(y), 5000):
        msgs += dec.feed(y[a:a + 5000], start=a, time=100.0 + a/2.4e6)
    msgs += dec.close()
    good = [m for m in msgs if m.crc_ok]
    assert [m.payload for m in good] == [np.packbits(b).tobytes() for b in payloads]
    for m, s in zip(good, starts*1.2): # In the caller's index (2.4 MS/s), after the preamble
        assert 0 <= m.sample - s <= 1.2*(16 + 12)
        assert m.time == pytest.approx(100.0 + m.sample/2.4e6, abs=1e-6) and m.freq == pytest.approx(1090e6)
    st = dec.status
    assert st["state"] == "locked" and st["good"] == 3 and st["Fs"] == 8e6 and st["load"] is not None
    json.dumps(st)

def test_gathering_after_the_front_end_gives_the_same():
    x, payloads, _ = adsb_capture(np.random.default_rng(1), frames=6)
    y = foreign(x, 2e6, 1.2, 150e3)
    got = {}
    for gather in (0.0, 0.003, 10.0):
        dec = rp.profile.Decoder("adsb/mode_s", Fs=2.4e6, offset=150e3, gather=gather)
        msgs = []
        for a in range(0, len(y), 700):
            msgs += dec.feed(y[a:a + 700], start=a)
        assert gather < 1 or not msgs # (held to the end)
        got[gather] = [(m.sample, m.payload) for m in msgs + dec.close() if m.crc_ok]
    assert len(got[0.0]) == len(payloads)
    for gather in (0.003, 10.0):
        assert [p for _, p in got[gather]] == [p for _, p in got[0.0]]
        assert [s for s, _ in got[gather]] == pytest.approx([s for s, _ in got[0.0]], abs=1)

def test_blocks_with_gaps_and_overlaps():
    """A display's reads: overlapping blocks are cut, a short gap filled, a long one starts over; frames clear of them all
    decode, placed in the caller's index"""
    x, payloads, starts = adsb_capture(np.random.default_rng(2), frames=6)
    dec = rp.profile.Decoder("adsb/mode_s", Fs=2e6, fill=0.001)
    msgs, a = [], 0
    for n, step in ((3000, 3000), (3000, 2500), (3000, 3000), (2000, 3500), (6000, 6000), (4000, 9000), (40000, 40000)):
        msgs += dec.feed(x[a:a + n], start=a)
        a += step # step < n: overlap; step > n: a gap (500 filled; 5000 > fill: a new stream)
    good = [m for m in msgs if m.crc_ok]
    want = {s: np.packbits(b).tobytes() for s, b in zip(starts, payloads)}
    assert good and all(any(0 <= m.sample - s <= 28 and m.payload == p for s, p in want.items()) for m in good)
    assert len({m.sample for m in good}) == len(good) # (no frame twice from an overlap)

def test_a_seek_back_starts_over():
    """File playback seeking back without reset(): a step back of more than a block is a seek, not an overlap to cut, so
    the frames decode again instead of every block being dropped until the index passes the old one"""
    x, payloads, _ = adsb_capture(np.random.default_rng(3))
    want = [np.packbits(b).tobytes() for b in payloads]
    dec = rp.profile.Decoder("adsb/mode_s", Fs=2e6)
    first = []
    for a in range(0, len(x), 4000):
        first += dec.feed(x[a:a + 4000], start=a)
    again = []
    for a in range(0, len(x), 4000): # from the start again
        again += dec.feed(x[a:a + 4000], start=a)
    again += dec.close()
    assert [m.payload for m in again if m.crc_ok][-3:] == want

def test_a_long_gap_keeps_held_frames_and_reset_forgets_times():
    x, payloads, starts = adsb_capture(np.random.default_rng(4), frames=1)
    want = np.packbits(payloads[0]).tobytes()
    end = int(starts[0]) + 300 # the frame whole, not yet given out by the profile
    dec = rp.profile.Decoder("adsb/mode_s", Fs=2e6, fill=0.001)
    held = dec.feed(x[:end], start=0, time=10.0)
    out = dec.feed(np.zeros(4000, np.complex64), start=end + 100000, time=99.0) # far past fill: a new stream
    got = [m for m in held + out if m.crc_ok]
    assert [m.payload for m in got] == [want] and got[0].time == pytest.approx(10.0 + got[0].sample/2e6)
    assert dec.status["state"] == "searching" # the last good message belonged to the stream before
    dec.reset()
    assert dec._anchors == [] and dec.status["state"] == "searching"

@pytest.mark.parametrize("given", [(), ("bw",), ("Fs",), ("min_samples",)])
def test_requires_may_leave_out_all_but_the_rate(tmp_path, monkeypatch, given):
    """A profile of your own says what it likes: without Fs it takes the samples' rate, without bw its Fs of channel,
    and without min_samples a good message counts for WINDOW_S"""
    own = _config.read(_config.find("profile", "adsb/mode_s"))
    own.pop("base", None)
    own["params"]["sps"]["default"] = 1 # (without requires Fs the samples given are the demodulator's: 2 MS/s)
    full = rp.profile.info("adsb/mode_s", sps=1).requires
    own["requires"] = {"baud": full["baud"], **{k: full[k] for k in given}}
    d = tmp_path / "profile" / "demo"
    d.mkdir(parents=True)
    (d / "bare.json").write_text(json.dumps(own))
    monkeypatch.setattr(_config.current, "_EXTRA", [tmp_path])
    x, payloads, _ = adsb_capture(np.random.default_rng(1))
    dec = rp.profile.Decoder("demo/bare", Fs=2e6)
    msgs = []
    for a in range(0, len(x), 5000):
        msgs += dec.feed(x[a:a + 5000], start=a)
        json.dumps(dec.status)
    msgs += dec.close()
    assert [m.payload for m in msgs if m.crc_ok] == [np.packbits(b).tobytes() for b in payloads]
    assert dec.status["state"] == "locked"
    said = [w for w in rp.profile.check("demo/bare").warnings if "requires says no" in w]
    assert len(said) == (0 if {"Fs", "bw"} <= set(given) else 1)
    assert rp.profile.fits("demo/bare", seconds=1.0) is None
    repr(rp.profile.info("demo/bare"))

def test_a_rate_too_low_is_refused():
    with pytest.raises(ValueError, match="needs"):
        rp.profile.Decoder("ble/adv", Fs=1e6)

def test_ble_channel_from_the_carrier():
    dec = rp.profile.Decoder("ble/adv", Fs=8e6, offset=1e6, cf=2425e6)
    assert dec.params["channel"] == 38 # 2426 MHz
    assert rp.profile.Decoder("ble/adv", Fs=8e6, offset=1e6, cf=2425e6, channel=37).params["channel"] == 37

def test_dvbs_rate_measured_then_decoded():
    rng = np.random.default_rng(5)
    p = rp.profile.load("dvbs/qpsk_1_2")
    pk = rng.integers(0, 256, (8*40, 188)).astype(np.uint8)
    pk[:, 0] = 0x47
    wave = p.tx()(rp.Data(pk.reshape(-1), Fs=250e3, sps=1, flush=True)) # 250 kBd at 4 samples a symbol: 1 MS/s
    y = foreign(np.asarray(wave.data), 1e6, 2.0, -300e3)                # at 2 MS/s, the carrier at -300 kHz
    dec = rp.profile.Decoder("dvbs/qpsk_1_2", Fs=2e6, offset=-300e3, bw=350e3)
    msgs, states = [], []
    for a in range(0, len(y), 50000):
        msgs += dec.feed(y[a:a + 50000], start=a)
        states.append(dec.status["state"])
    msgs += dec.close()
    assert states[0] == "measuring" and dec.status["baud"] == pytest.approx(250e3, rel=1e-3)
    good = [m for m in msgs if m.crc_ok and m.kind == "packet"]
    assert len(good) >= len(pk) - 40
    rows = {r.tobytes() for r in pk}
    assert all(m.payload in rows for m in good[1:] if m.fields["pid"] != 0x1FFF) # (the transmitter's null packets too)

def test_lte_through_a_resampler():
    from support.gridref import lte
    sib = np.random.default_rng(2).integers(0, 2, 224).astype(np.uint8)
    x = lte.tx.channel(lte.tx.downlink(pci=10, ports=1, n_rb=6, frames=4, sib=sib), cfo=0.0, fs=1.92e6, delay=700,
                       snr_db=25, seed=3)
    y = foreign(x, 1.92e6, 2.0, 400e3) # 3.84 MS/s, the cell 400 kHz up
    dec = rp.profile.Decoder("lte/downlink", Fs=3.84e6, offset=400e3, n_rb=6)
    msgs = []
    for a in range(0, len(y), 40000):
        msgs += dec.feed(y[a:a + 40000], start=a)
    sib1 = [m for m in msgs if m.kind == "pdsch" and m.crc_ok]
    assert sib1 and all(m.payload == np.packbits(sib).tobytes() for m in sib1)
    assert any(m.kind == "pbch" and m.crc_ok and m.fields["pci"] == 10 for m in msgs)
    assert dec.status["state"] == "locked"
    mibs = [m for m in msgs if m.kind == "pbch"]
    dec = rp.profile.Decoder("lte/downlink", Fs=3.84e6, offset=400e3, n_rb=6, kinds={"pbch"}) # (the MIB alone: no PDSCH)
    only = []
    for a in range(0, len(y), 40000):
        only += dec.feed(y[a:a + 40000], start=a)
    assert [(m.sample, m.fields) for m in only] == [(m.sample, m.fields) for m in mibs]
    assert dec.status["state"] == "locked" and dec.status["messages"] == len(mibs)
    with pytest.raises(ConfigError, match="no message kinds"):
        rp.profile.Decoder("lte/downlink", Fs=3.84e6, n_rb=6, kinds={"sib1"})

def test_ax25_from_an_fm_channel():
    """AX.25 takes an FM channel's audio: the Decoder demodulates the channel before the profile"""
    rng = np.random.default_rng(13)
    p = rp.profile.load("ax25/afsk1200")
    pk = [bytes(rng.integers(0, 256, n).astype(np.uint8)) for n in (20, 30)]
    tx, s, audio = p.tx(), None, []
    for i, f in enumerate(pk):
        d = rp.Data(f, Fs=1200.0, sps=1, stream=s, flush=i == len(pk) - 1)
        s = d.stream
        o = tx(d) # The tones about 0 Hz (transmit leaves out `centre`)
        audio.append(np.asarray(o.data))
    x = np.concatenate([np.zeros(4800, np.complex64)] + audio + [np.zeros(4800, np.complex64)])
    a = np.real(x*np.exp(2j*np.pi*1700/48e3*np.arange(len(x)))) # The audio: the tones at 1200 and 2200 Hz
    a = fractional_resample(a/np.max(np.abs(a)), 240e3/48e3, 48e3).real # Audio at 240 kHz
    ph = np.cumsum(2*np.pi*3e3/240e3*a) # 3 kHz deviation
    y = (np.exp(1j*ph)*np.exp(2j*np.pi*50e3/240e3*np.arange(len(a)))).astype(np.complex64) # The channel 50 kHz up
    dec = rp.profile.Decoder("ax25/afsk1200", Fs=240e3, offset=50e3)
    msgs = []
    for k in range(0, len(y), 24000):
        msgs += dec.feed(y[k:k + 24000])
    msgs += dec.close()
    assert [m.payload for m in msgs if m.crc_ok] == pk

def test_a_signal_narrower_than_min_bw_is_not_it():
    r = rp.profile.info("dab/auto").requires
    assert r["min_bw"] == r["bw"]/4
    assert "at least" in rp.profile.fits("dab/auto", bw=9e3)
    assert rp.profile.fits("dab/auto", bw=1.4e6) is None
    assert rp.profile.fits("adsb/mode_s", bw=9e3) is None # (a pulse train may survey as a line)
