"""Bluetooth LE 2M (profile/ble/adv_2m): the packets of ble/adv at twice the rate"""
import numpy as np
import pytest

import rpps as rp


@pytest.fixture(scope="module")
def signal():
    rng = np.random.default_rng(11)
    p = rp.profile.load("ble/adv_2m", channel=11)
    pdus = [rng.integers(0, 2, 8*n).astype(bool) for n in (12, 40, 90)]
    out = p.tx()([rp.Data(pdu, Fs=2e6, sps=1) for pdu in pdus], fields={"type": 7}, flush=True)
    return p, np.asarray(out.data), out.Fs, pdus

def receive(p, x, Fs, block):
    rx, st, msgs = p.rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=Fs, sps=4, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return [m for m in msgs if m.crc_ok]

def test_rates(signal):
    p, _, Fs, _ = signal
    assert Fs == 8e6 and rp.profile.info("ble/adv_2m").requires["baud"] == 2e6
    assert rp.profile.info("ble/adv").requires["baud"] == 1e6

@pytest.mark.parametrize("block", [1 << 20, 999])
def test_round_trip(signal, block):
    p, x, Fs, pdus = signal
    got = receive(p, x, Fs, block)
    assert [len(m.payload) for m in got] == [12, 40, 90] and [m.fields["type"] for m in got] == [7]*3
    assert [m.payload for m in got] == [np.packbits(b, bitorder="big").tobytes() for b in pdus]

@pytest.mark.parametrize("seed", range(6))
def test_noise_and_carrier_offset(signal, seed):
    p, x, Fs, pdus = signal
    rng = np.random.default_rng(seed)
    noise = 0.07*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    y = (x*np.exp(2j*np.pi*100e3/Fs*np.arange(len(x))) + noise).astype(np.complex64)
    assert [len(m.payload) for m in receive(p, y, Fs, 1 << 20)] == [12, 40, 90]
