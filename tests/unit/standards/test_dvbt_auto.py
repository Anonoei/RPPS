"""DVB-T found by itself (`dvbt/auto`): mode and guard at acquisition, constellation and rate by the transmission
parameter signalling (ETSI EN 300 744 4.6), written here from the text and put on the TPS carriers of the native
profile's transmission; a reconfiguration at a super-frame boundary"""
import runpy

import numpy as np
import pytest
from support.paths import ROOT

import rpps as rp

LINKS = runpy.run_path(str(ROOT/"examples"/"ofdm_links.py"), run_name="ofdm_links")
FS = 64e6/7
CONSTELLATIONS, RATES, GUARDS = ["qpsk", "16qam", "64qam"], ["1/2", "2/3", "3/4", "5/6", "7/8"], ["1/32", "1/16", "1/8", "1/4"]

def tps_block(frame, constellation, rate, guard, mode):
    """Bits s1 to s67 of a frame (tables 9 to 15), the BCH parity by long division with h(x) of 4.6.2.11"""
    def of(v, n):
        return [(v >> i) & 1 for i in range(n - 1, -1, -1)]
    info = [int(c) for c in ("0011010111101110" if frame % 2 == 0 else "1100101000010001")]
    info += (of(0b010111, 6) + of(frame % 4, 2) + of(constellation, 2) + of(0, 3) + of(rate, 3) + of(0, 3)
             + of(guard, 2) + of(mode, 2) + [0]*14)
    h = [1 if i in (14, 9, 8, 6, 5, 4, 2, 1, 0) else 0 for i in range(14, -1, -1)]
    r = info + [0]*14
    for i in range(len(info)):
        if r[i]:
            r[i:i + 15] = [a ^ b for a, b in zip(r[i:i + 15], h)]
    return info + r[-14:]

def with_tps(x, n, cp, mode, signalled):
    """The TPS carriers' signs put on (4.6.3: differentially from each frame's first symbol, which keeps the reference
    sequence's); signalled(frame): (constellation, rate, guard)"""
    bins = rp.symbol.load_map(f"dvbt/tps_{mode}").bins
    x, L = x.copy(), n + cp
    for s in range(len(x)//L):
        frame, l = divmod(s, 68)
        if l == 0:
            bits, sign = tps_block(frame, *signalled(frame), mode == "8k"), 1
        else:
            sign *= -1 if bits[l - 1] else 1
        X = np.fft.fft(x[s*L + cp:(s + 1)*L])
        X[bins] *= sign
        y = np.fft.ifft(X)
        x[s*L:(s + 1)*L] = np.concatenate((y[n - cp:], y))
    return x

def transmit(packets, mode, guard, constellation, rate, signalled=None):
    n = {"2k": 2048, "8k": 8192}[mode]
    cp = n//int(guard.split("/")[1])
    x = LINKS["dvbt"](packets, mode=mode, guard=guard, constellation=constellation, rate=rate)
    own = (CONSTELLATIONS.index(constellation), RATES.index(rate), GUARDS.index(guard))
    return with_tps(x, n, cp, mode, signalled or (lambda f: own))

def receive(y, sizes=None, **params):
    rx, stream, at, got = rp.profile.load("dvbt/auto", **params).rx(), None, 0, []
    for n in sizes or [len(y)]:
        d = rp.Data(y[at:at + n], Fs=FS, sps=1, stream=stream, flush=at + n >= len(y))
        stream, at = d.stream, at + n
        rx(d)
        got += rx.take_messages()
    return rx, got

def cuts_of(n, rng, most):
    sizes = []
    while sum(sizes) < n:
        sizes.append(int(rng.integers(0, most)))
    return sizes

def keys(messages):
    return [(m.kind, m.sample, m.crc_ok, m.payload) for m in messages]

@pytest.mark.kernels
@pytest.mark.parametrize("mode, guard, constellation, rate, snr", [("2k", "1/8", "16qam", "2/3", 22),
                                                                  ("8k", "1/32", "64qam", "3/4", 27)])
def test_finds_mode_guard_constellation_and_rate(mode, guard, constellation, rate, snr):
    rng = np.random.default_rng(1)
    packets = LINKS["ts_packets"](rng, 1500 if mode == "2k" else 1600)
    x = transmit(packets, mode, guard, constellation, rate)
    n = {"2k": 2048, "8k": 8192}[mode]
    y = LINKS["channel"](x, rng, snr, 3.3/n, ((0, 1), (7, 0.4j)))
    rx, got = receive(y)
    assert rx.found == {"mode": mode, "guard": guard, "constellation": constellation, "rate": rate}
    tps = [m for m in got if m.kind == "tps"]
    assert tps and all(m.crc_ok for m in tps)
    good = [m.payload for m in got if m.kind == "packet" and m.crc_ok and m.payload[1:3] != b"\x1f\xff"] # (not nulls)
    assert good == packets # (every one: the transmitter drains its interleaver)
    if mode == "2k":
        _, again = receive(y, cuts_of(len(y), rng, 60000) + [0])
        assert keys(again) == keys(got)

@pytest.mark.kernels
def test_a_new_super_frame_configuration_drives_the_data():
    """16-QAM 2/3 for two super-frames, the second of which announces QPSK 1/2 for the next (4.6.2)"""
    rng = np.random.default_rng(2)
    before, after = LINKS["ts_packets"](rng, 1500), LINKS["ts_packets"](rng, 400)
    super_frame = 4*68*(2048 + 256)
    x = np.concatenate((LINKS["dvbt"](before, guard="1/8", constellation="16qam", rate="2/3")[:2*super_frame],
                        LINKS["dvbt"](after, guard="1/8", constellation="qpsk", rate="1/2")[:super_frame]))
    x = with_tps(x, 2048, 256, "2k", lambda f: (1, 1, 2) if f < 4 else (0, 0, 2))
    y = LINKS["channel"](x, rng, 22, 3.3/2048)
    rx, got = receive(y)
    assert rx.found["constellation"] == "16qam"
    good = [m.payload for m in got if m.kind == "packet" and m.crc_ok]
    at = {p: i for i, p in enumerate(before)}
    old = sorted(at[p] for p in good if p in at)
    at = {p: i for i, p in enumerate(after)}
    new = sorted(at[p] for p in good if p in at)
    # all but those the change itself breaks (the outer interleaver holds 11 packets, each transmission starts afresh)
    assert old == list(range(len(old))) and len(old) >= 1320
    assert new[0] <= 2 and new == list(range(new[0], new[0] + len(new))) and len(new) >= 220
    # each packet is placed where it was sent (packets are evenly spread over their super-frames; the receiver places them
    # all a symbol late), the new configuration's too, though the decoder lost bits there and the packet sync locked again
    symbol = 2048 + 256
    packets = [m for m in got if m.kind == "packet" and m.crc_ok]
    for sent, start, per in ((before, 0, 672), (after, 2*super_frame, 252)):
        where = {p: i for i, p in enumerate(sent)}
        off = [m.sample - (start + where[m.payload]*super_frame/per) for m in packets if m.payload in where]
        assert max(abs(v - symbol) for v in off) < symbol/2
    assert np.all(np.diff([m.sample for m in packets]) > 0)
    _, again = receive(y, cuts_of(len(y), rng, 60000) + [0])
    assert keys(again) == keys(got)
