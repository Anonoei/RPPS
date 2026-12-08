"""ATSC 8VSB (profile atsc/8vsb): the sequences and field layout, and transport packets through transmitter, channel and
receiver"""
import numpy as np
import pytest

import rpps as rp
from rpps.math import interp

BAUD = 4.5e6*684/286
SEG, FIELD = 832, 313*832

def test_the_field_sync_sequences_start_as_the_standard_prints_them():
    s = lambda name, n: "".join(str(int(b)) for b in rp.sequence.load(name).bits(n))
    assert s("atsc_pn511", 32) == "00000001011111111100101010101110"
    assert s("atsc_pn63", 63) == "111001001011011101100110101011111100000100001100010100111101000"

def test_the_randomizer_starts_from_f180():
    # Stages 16, 15, 14, 13, 9, 8 set: D7..D0 (stages 14, 13, 12, 11, 7, 4, 3, 1) read 1100 0000 first
    assert np.packbits(rp.sequence.load("atsc_randomizer").bits(32)).tolist() == [0xC0, 0x6D, 0x3F, 0x99]

def test_the_field_layout():
    L = rp.symbol.load_layout("atsc/field")
    a, b = L.frame(0), L.frame(1)
    assert a.total == FIELD and a.data == 312*828 and L.cycle == 2
    differ = np.flatnonzero(a.values != b.values)
    assert differ[0] == 578 and differ[-1] == 640 # the middle PN63
    assert np.array_equal(a.values[SEG*5:SEG*5 + 4], [5, -5, -5, 5])

def channel(x, rng, snr_db, Fs, echoes, ppm, cfo):
    if echoes:
        h = np.zeros(48, np.complex64)
        h[0], h[5], h[23], h[41] = 1, 0.25*np.exp(1.1j), 0.15*np.exp(-2.2j), 0.08
        x = rp.signal.filters.convolve(x, h)
    x = interp.interpolate(x, np.arange(4.37, len(x) - 8, 1 + ppm*1e-6)).astype(np.complex64)
    x = x*np.exp(2j*np.pi*(cfo/Fs*np.arange(len(x)) + 0.123))
    x = np.concatenate((np.zeros(150000), x))
    n0 = np.mean(np.abs(x[150000:])**2)/10**(snr_db/10)*Fs/6e6 # in the 6 MHz channel
    x = x + np.sqrt(n0/2)*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    return x.astype(np.complex64)

@pytest.mark.parametrize("echoes,snr,cut", [(True, 21, 700_001), pytest.param(False, 16, 1 << 20, marks=pytest.mark.slow)])
def test_packets_through_echoes_offsets_and_noise(rng, echoes, snr, cut):
    p = rp.profile.load("atsc/8vsb")
    packets = rng.integers(0, 256, (312*4, 188), dtype=np.uint8)
    packets[:, 0] = 0x47
    sent = p.tx()(rp.Data(packets.reshape(-1), flush=True))
    assert sent.sps == 2
    # The receiver starts part way into the second field
    x = channel(np.asarray(sent.data)[int(1.2*FIELD)*2 + 33:], rng, snr, 2*BAUD, echoes, 18.0, 13700.0)
    rx = p.rx()
    st, out, messages = None, [], []
    for i in range(0, len(x), cut):
        d = rp.Data(x[i:i + cut], Fs=2*BAUD, sps=2, flush=i + cut >= len(x), stream=st)
        st = d.stream
        out.append(rx(d).data)
        messages += rx.take_messages()
    got = np.packbits(np.concatenate(out)).reshape(-1, 188)
    # Fields 3 and 4 are whole and the interleaver's start-up is behind them; after them, the transmitter's null
    # packets to the end of a field (its tail: the interleaver emptied)
    first = 312*2 # the first packet of the first whole field received
    data, after = got[:312*4 - first], got[312*4 - first:]
    assert np.array_equal(data, packets[first:])
    null = np.full(188, 255, np.uint8)
    null[:4] = [0x47, 0x1F, 0xFF, 0x10]
    assert len(after) >= 312 - 60 and (after == null).all()
    assert len(messages) == len(got) and all(m.crc_ok for m in messages)
    assert messages[0].fields["pid"] == ((int(packets[first, 1]) & 31) << 8 | int(packets[first, 2]))
    assert abs(st.est["timing"]["ppm"] - 18) < 1 and st.est["equalizer"]["lost"] == 0
    assert st.est["equalizer"]["snr"] > 16
