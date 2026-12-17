"""802.11b through its profiles, with the PLCP rate announced late"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.types import Rep
from rpps.signal import channel as ch
from support.dvbs2 import KNOWN
from support.dvbs2 import seeded_bits as bits
from support.signals import hard


@pytest.mark.parametrize("rate,noise", [("1m", 0.4), ("2m", 0.28)]) # DQPSK needs about 3 dB more than DBPSK
def test_80211b_loopback_through_noise(rate, noise):
    rng = np.random.default_rng(1)
    p = rp.profile.load(f"ieee80211b/{rate}", sync=KNOWN)
    msg = rng.integers(0, 256, 40).astype(np.uint8)
    wave = p.tx()(rp.Data(msg, Fs=1e6, sps=1))
    noisy = rp.Data(wave.data + noise*(rng.normal(size=len(wave)) + 1j*rng.normal(size=len(wave))).astype(np.complex64), Fs=wave.Fs, sps=wave.sps, delay=wave.delay, flush=True)
    out = p.rx()(noisy)
    assert out.REP == Rep.DATA
    got, bits = hard(out), np.unpackbits(msg).astype(bool)
    assert len(got) >= len(bits) - 32
    # Past the differential start and the descrambler's first 7 bits; each channel error is 3 after the descrambler
    assert np.mean(got[16:] != bits[16:len(got)]) < 0.01

def test_80211b_finds_its_symbols_wherever_the_stream_starts():
    """5 chips of nothing first, 10 dB a chip: despread from the stream's start it would be on a Barker sidelobe"""
    p = rp.profile.load("ieee80211b/1m")
    sent = bits(8*200, 3)
    w = p.tx()(rp.Data(sent, Fs=1e6, sps=1, flush=True))
    x = np.concatenate((np.zeros(5*4, np.complex64), w.data, np.zeros(400, np.complex64)))
    y = rp.Data(x, Fs=w.Fs, sps=w.sps, flush=True) + ch.AWGN(esn0_db=10, power=float(np.mean(np.abs(w.data)**2)), seed=1)
    got = hard(p.rx()(y))
    errors = min(np.mean(got[16 + k:16 + k + 1500] != sent[16:1516]) for k in range(4))
    assert errors == 0

# ---- 802.11b: the PLCP rate, announced late

def b_transmit(packets, rates):
    """The packets as bursts of one stream, 20 us apart"""
    p = rp.profile.load("ieee80211b/long")
    o = p.tx()([rp.Data(psdu, Fs=1e6, sps=1) for psdu in packets], fields=[{"signal": r} for r in rates], flush=True)
    assert o.Fs == pytest.approx(22e6) # 11 Mchip/s at 2 samples a chip, whatever the rate
    return p, np.concatenate((np.asarray(o.data), np.zeros(4000, np.complex64))), o

def b_receive(p, x, o, cuts=None, esn0=None):
    """-> the packets' bits and their streams, a burst each"""
    if esn0 is not None:
        power = float(np.mean(np.abs(x[np.abs(x) > 0.1])**2))
        x = np.asarray((rp.Data(x, Fs=o.Fs, sps=o.sps) + ch.AWGN(esn0_db=esn0, power=power, seed=9)).data)
    rx, st, outs, i = p.rx(), None, [], 0
    cuts = cuts or [len(x)]
    for k, n in enumerate(cuts):
        d = rp.Data(x[i:i + n], Fs=o.Fs, sps=o.sps, stream=st, flush=k == len(cuts) - 1)
        st, i = d.stream, i + n
        outs += rx(d)
    return [np.asarray(b.data).astype(bool) for b in outs], [b.stream for b in outs]

def b_check(got, streams, packets, rates):
    """Every packet back whole, its header read and its payload re-run at the header's rate"""
    assert [len(g) for g in got] == [len(b) for b in packets]
    for g, ref, st, r in zip(got, packets, streams, rates):
        assert np.array_equal(g, ref) # (a frame comes out only when its CRC-32 passes)
        assert [f["signal"] for _, f, _ in st.control.fields("plcp") if "signal" in f] == [r]
        assert st.control.rerun == 1 and not st.control.reports

@pytest.fixture(scope="module")
def b_signal():
    packets = [bits(8*n, i) for i, n in enumerate([40, 25, 60, 33])]
    rates = [20, 10, 20, 20]
    p, x, o = b_transmit(packets, rates)
    return p, x, o, packets, rates

def test_80211b_rate_switches_mid_packet(b_signal):
    p, x, o, packets, rates = b_signal
    got, streams = b_receive(p, x, o)
    b_check(got, streams, packets, rates)
    assert [st.est["ieee80211b_plcp"]["crc_failed"] for st in streams] == [0]*len(packets)

def test_80211b_any_block_cut(b_signal):
    p, x, o, packets, rates = b_signal
    ref, _ = b_receive(p, x, o)
    for cuts in ([1000]*(len(x)//1000) + [len(x) % 1000], [37]*(len(x)//37) + [len(x) % 37], [5000, 3, 20000, len(x) - 25003]):
        got, streams = b_receive(p, x, o, cuts)
        assert len(got) == len(ref) and all(map(np.array_equal, got, ref)), cuts[:3]
        assert not any(st.control.reports for st in streams)

def test_80211b_through_noise(b_signal):
    p, x, o, packets, rates = b_signal
    b_check(*b_receive(p, x, o, esn0=15), packets, rates)

def test_80211b_a_burst_in_one_piece_is_a_burst_in_pieces(b_signal, monkeypatch):
    """settings.runner.WHOLE: a burst is run whole and cut only at the header's changes; the same bits as in pieces"""
    p, x, o, packets, rates = b_signal
    whole, _ = b_receive(p, x, o)
    monkeypatch.setattr(rp.profile.settings.runner, "WHOLE", 0)
    pieces, _ = b_receive(p, x, o)
    assert len(whole) == len(pieces) and all(np.array_equal(a, b) for a, b in zip(whole, pieces))

def test_too_late_is_dropped_and_reported(b_signal, monkeypatch):
    """A buffer too short for the header's reach: the change is applied from the oldest position still held, and the drop
    reported (which change, from where, how much was lost)"""
    p, x, o, packets, rates = b_signal
    monkeypatch.setattr(rp.profile.settings.runner, "MIN_SEGMENT", 4)
    monkeypatch.setattr(rp.profile.settings.runner, "WHOLE", 0) # (whole, a burst is never too late)
    p = rp.profile.load("ieee80211b/long")
    p.controls["plcp"].reach = 1
    _, streams = b_receive(p, x, o)
    drops = [r for st in streams for r in st.control.reports if r["what"] == "dropped"]
    assert drops and drops[0]["step"] == "plcp" and drops[0]["lost"] > 0 and drops[0]["applied"] > drops[0]["at"] - 1000

def test_80211b_transmit_fields_from_the_schedule():
    for given, sent in ((None, 10), ({"signal": 20}, 20)): # the parameter's, the caller's
        p = rp.profile.load("ieee80211b/long", signal=10)
        o = p.tx()(rp.Data(bits(80, 1), Fs=1e6, sps=1), fields=given, flush=True)
        _, (st,) = b_receive(p, np.concatenate((np.asarray(o.data), np.zeros(4000, np.complex64))), o)
        assert [f["signal"] for _, f, _ in st.control.fields("plcp") if "signal" in f] == [sent]

# ---- 5.5 and 11 Mb/s: complementary code keying behind the same header

@pytest.fixture(scope="module")
def cck_signal():
    # Octet counts whose LENGTH at 11 Mb/s needs the length extension bit (47, 3, 14) and ones that don't
    packets = [bits(8*n, i) for i, n in enumerate([40, 25, 47, 33, 3, 60, 14, 10])]
    rates = [110, 10, 110, 55, 110, 20, 110, 55]
    p, x, o = b_transmit(packets, rates)
    return p, x, o, packets, rates

def test_80211b_complementary_code_rates(cck_signal):
    p, x, o, packets, rates = cck_signal
    got, streams = b_receive(p, x, o, esn0=15)
    b_check(got, streams, packets, rates)
    heads = [f for st in streams for _, f, _ in st.control.fields("plcp") if "signal" in f]
    assert [f["bits"] for f in heads] == [len(b) for b in packets]
    for f, n in zip(heads, [len(b)//8 + 4 for b in packets]): # (the PSDU: the data and its CRC-32)
        if f["signal"] > 20: # 18.2.3.5: LENGTH is the PSDU's time in us, rounded up; at 11 Mb/s bit 7 of SERVICE says the smaller count
            exact = n*8/(f["signal"]/10)
            assert f["length"] == np.ceil(exact - 1e-9)
            assert f["service"] == (128 if f["signal"] == 110 and f["length"] - exact >= 8/11 - 1e-9 else 0)
    assert {f["service"] for f in heads} == {0, 128}

def test_80211b_complementary_code_any_block_cut(cck_signal):
    p, x, o, packets, rates = cck_signal
    ref, _ = b_receive(p, x, o, esn0=15)
    for cuts in ([1000]*(len(x)//1000) + [len(x) % 1000], [37]*(len(x)//37) + [len(x) % 37], [5000, 3, len(x) - 5003]):
        got, streams = b_receive(p, x, o, cuts, esn0=15)
        assert len(got) == len(ref) and all(map(np.array_equal, got, ref)), cuts[:3]
        assert not any(st.control.reports for st in streams)

def test_80211b_complementary_code_from_raw_samples():
    """The profile's own bursts, timing and carrier: 36 kHz of carrier (15 ppm), 20 ppm of clock, Es/N0 12 dB per sample rate"""
    packets, rates = [bits(8*n, i) for i, n in enumerate([300, 120, 500])], [110, 10, 55]
    p, x, o = b_transmit(packets, rates)
    power = float(np.mean(np.abs(x[np.abs(x) > 0.1])**2))
    x = np.concatenate([np.zeros(20000, np.complex64), x, np.zeros(20000, np.complex64)])
    y = rp.Data(x, Fs=o.Fs, sps=o.sps, flush=True) + ch.TimingOffset(0.37) + ch.ClockDrift(20) + ch.CFO(36e3) + ch.PhaseOffset(1.1) \
        + ch.AWGN(esn0_db=12, power=power, seed=3)
    out = p.rx()(y)
    b_check([np.asarray(b.data).astype(bool) for b in out], [b.stream for b in out], packets, rates)

def test_80211b_carrier_through_an_echo():
    """An echo between the chips puts lines in their 4th power every 250 kHz (the Barker word repeats each 11 chips):
    the carrier is searched only where a transmitter can be, so a side line can't be taken for it"""
    packets, rates = [bits(8*200, 4)], [10]
    p, x, o = b_transmit(packets, rates)
    power = float(np.mean(np.abs(x[np.abs(x) > 0.1])**2))
    x = np.concatenate([np.zeros(20000, np.complex64), x, np.zeros(20000, np.complex64)])
    echoed = x.copy()
    echoed[3:] += 0.8*np.exp(1.0j)*x[:-3] # 1.5 chips later
    y = rp.Data(echoed, Fs=o.Fs, sps=o.sps, flush=True) + ch.CFO(-65e3) + ch.AWGN(esn0_db=15, power=power, seed=3)
    out = p.rx()(y)
    assert len(out) == 1
    assert [f["signal"] for _, f, _ in out[0].stream.control.fields("plcp") if "signal" in f] == rates

@pytest.mark.parametrize("rate", [55, 110])
@pytest.mark.parametrize("octets", [40, 100])
def test_80211b_complementary_code_to_the_last_octet(rate, octets):
    """The payload has no Barker word: the chip alignment found on the header holds (a move would lose its end)"""
    packets = [bits(8*octets, 1), bits(8*octets, 2)]
    p, x, o = b_transmit(packets, [rate, rate])
    pad = np.zeros(20000, np.complex64)
    got, streams = b_receive(p, np.concatenate([pad, x, pad]), o)
    assert len(got) == 2 and all(map(np.array_equal, got, packets))

def test_80211b_chips_with_no_excess_bandwidth():
    """A transmitter filtering its chips to their own bandwidth leaves no chip-rate line: timing takes the Barker
    word's, and however the stream is cut"""
    packets = [bits(8*300, 1), bits(8*120, 2)]
    p, x, o = b_transmit(packets, [10, 20])
    x = np.concatenate([np.zeros(20000, np.complex64), x, np.zeros(20000, np.complex64)])
    f = np.fft.fftfreq(len(x), 1/o.Fs)
    x = np.fft.ifft(np.fft.fft(x)*(np.abs(f) < 5.5e6)).astype(np.complex64) # +-half the chip rate
    power = float(np.mean(np.abs(x[np.abs(x) > 0.1])**2))
    y = rp.Data(x, Fs=o.Fs, sps=o.sps, flush=True) + ch.TimingOffset(0.37) + ch.ClockDrift(20) + ch.CFO(36e3) \
        + ch.AWGN(esn0_db=15, power=power, seed=3)
    got, streams = b_receive(p, np.asarray(y.data), o)
    assert len(got) == 2 and all(map(np.array_equal, got, packets))
    n = len(y.data)
    cut, _ = b_receive(p, np.asarray(y.data), o, [4096]*(n//4096) + [n % 4096])
    assert len(cut) == 2 and all(map(np.array_equal, cut, got))

@pytest.mark.parametrize("rate", [10, 20, 55, 110])
def test_80211b_a_packet_lasts_what_its_length_says(rate):
    """16.2.3: the preamble and PLCP header are 192 us at 1 Mb/s, then the PSDU, FCS and all, for LENGTH us at its rate.
    (A loopback would not see the FCS sent at another rate: both ends would agree)"""
    octets = 220
    p, x, o = b_transmit([bits(8*octets, 1)], [rate])
    on = np.flatnonzero(np.abs(x) > 0.1)
    length = np.ceil((octets + 4)*80/rate - 1e-9)
    assert (on[-1] - on[0])/(o.Fs/1e6) == pytest.approx(192 + length, abs=2) # us

# ---- the short PLCP: its header at 2 Mb/s

def short_packets(rates, octets, sharp=False):
    """-> the packets and a noisy stream of them: 36 kHz of carrier, 20 ppm of clock, `sharp`: chips filtered to +-5.5 MHz"""
    packets = [bits(8*n, i) for i, n in enumerate(octets)]
    p = rp.profile.load("ieee80211b/short")
    o = p.tx()([rp.Data(b, Fs=1e6, sps=1) for b in packets], fields=[{"signal": r} for r in rates], flush=True)
    quiet = np.zeros(20000, np.complex64)
    x = np.concatenate((quiet, np.asarray(o.data), quiet))
    if sharp:
        x = np.fft.ifft(np.fft.fft(x)*(np.abs(np.fft.fftfreq(len(x), 1/o.Fs)) < 5.5e6)).astype(np.complex64)
    power = float(np.mean(np.abs(x[np.abs(x) > 0.1])**2))
    y = rp.Data(x, Fs=o.Fs, sps=o.sps, flush=True) + ch.TimingOffset(0.37) + ch.ClockDrift(20) + ch.CFO(36e3) \
        + ch.AWGN(esn0_db=15, power=power, seed=3)
    return packets, p, np.asarray(y.data), o

def test_80211b_short_preamble_every_rate_and_any_block_cut():
    rates = [20, 110, 55, 20, 110]
    packets, p, x, o = short_packets(rates, [200, 300, 40, 3, 900])
    got, streams = b_receive(p, x, o)
    assert len(got) == len(packets) and all(map(np.array_equal, got, packets))
    assert [[f["signal"] for _, f, _ in s.control.fields("plcp") if "signal" in f][-1] for s in streams] == rates
    cut, _ = b_receive(p, x, o, [4096]*(len(x)//4096) + [len(x) % 4096])
    assert len(cut) == len(got) and all(map(np.array_equal, cut, got))

def test_80211b_short_preamble_with_no_excess_bandwidth():
    packets, p, x, o = short_packets([20, 20], [200, 120], sharp=True)
    got, _ = b_receive(p, x, o)
    assert len(got) == 2 and all(map(np.array_equal, got, packets))

def test_80211b_short_preamble_lasts_what_the_standard_says():
    """16.2.2.3: 72 us of SYNC and SFD at 1 Mb/s, 24 us of header at 2 Mb/s, then the PSDU for LENGTH us"""
    p = rp.profile.load("ieee80211b/short")
    o = p.tx()([rp.Data(bits(8*220, 1), Fs=1e6, sps=1)], fields=[{"signal": 20}], flush=True)
    on = np.flatnonzero(np.abs(np.asarray(o.data)) > 0.1)
    assert (on[-1] - on[0])/(o.Fs/1e6) == pytest.approx(96 + 224*4, abs=2)

def test_80211b_each_preambles_receiver_leaves_the_other():
    packets, _, x, o = short_packets([20], [100])
    assert not any(len(g) for g in b_receive(rp.profile.load("ieee80211b/long"), x, o)[0])
    p, long, lo = b_transmit(packets, [20])
    assert not any(len(g) for g in b_receive(rp.profile.load("ieee80211b/short"),
                                            np.concatenate((np.zeros(20000, np.complex64), long)), lo)[0])

@pytest.mark.parametrize("n", range(1, 24))
def test_80211b_length_gives_back_the_octets(n):
    """18.2.3.5: the octet count survives LENGTH and the length extension bit at every CCK rate"""
    h = rp.link.load("header/ieee80211b_plcp")
    for signal in (55, 110):
        h.control(signal=signal)
        v = h._tx_values(8*n)
        assert h.payload_bits(v) == 8*n, (signal, v)
