"""rp.parallel.Channels on profiles whose receivers go on to headers, bursts and branches: the front shared by the
channels, each channel's own runner behind it, give what the profile's receiver gives"""
import numpy as np
import pytest

import rpps as rp
from rpps import _accel


def _dvbs2(rng):
    p = rp.profile.load("dvbs2/normal")
    frames = [{"modcod": (4, 12)[i % 2], "pilots": 1} for i in range(4)]
    table = rp.profile.table("dvbs2/modcod")
    n = sum(table.row({**f, "short": 0})["kbch"] - 80 for f in frames)
    o = p.tx()(rp.Data(rng.integers(0, 2, n).astype(bool), Fs=1e6, sps=1, flush=True), fields=frames)
    return p, np.concatenate((np.asarray(o.data), np.zeros(400, np.complex64))), o.Fs, 4

def _ble(rng):
    p = rp.profile.load("ble/adv")
    tx = p.tx()
    pdus = [bytes.fromhex("112233445566") + bytes([2, 1, 6]) + bytes(rng.integers(0, 256, 12).astype(np.uint8)) for _ in range(5)]
    o = tx([rp.Data(u, Fs=1e6, sps=1) for u in pdus], fields={"type": 2, "txadd": 1}, flush=True)
    return p, np.asarray(o.data), o.Fs, o.meta.sps

def _noisy(y, rng, channels):
    y = np.concatenate((np.zeros(600, np.complex64), y.astype(np.complex64), np.zeros(600, np.complex64)))
    s = np.sqrt(np.mean(np.abs(y)**2)*10**(-25/10)/2)
    return np.stack([y + s*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y))) for _ in range(channels)]).astype(np.complex64)

def _said(messages):
    return [(m.kind, m.payload, m.crc_ok) for m in messages]

@pytest.mark.parametrize("make", [_dvbs2, _ble], ids=["header", "burst"])
@pytest.mark.parametrize("gpu", [False, True], ids=["host", "gpu"])
def test_channels_give_what_the_receiver_gives(make, gpu):
    if gpu and _accel.gpu() is None:
        pytest.skip("no GPU")
    rng = np.random.default_rng(3)
    p, y, Fs, sps = make(rng)
    x = _noisy(y, rng, 3)
    rx = rp.parallel.Channels(p, 3, Fs=Fs, sps=sps, gpu=gpu)
    assert bool(rx.on_device) == gpu, rx.describe()
    half = x.shape[1]//2
    rx(x[:, :half])
    rx(x[:, half:], flush=True)
    said = rx.take_messages()
    for c in range(3):
        one = p.rx()
        first = rp.Data(x[c, :half], Fs=Fs, sps=sps)
        one(first)
        one(rp.Data(x[c, half:], Fs=Fs, sps=sps, flush=True, stream=first.stream))
        want = one.take_messages()
        assert want and _said(said[c]) == _said(want), (c, len(said[c]), len(want))
        for m, w in zip(said[c], want):
            assert abs(m.sample - w.sample) <= 200

@pytest.mark.parametrize("gpu", [False, True], ids=["host", "gpu"])
def test_channels_of_a_profile_with_branches(gpu):
    """DVB-S2 multiple input streams: the steps before the trunk's headers shared, a dict of branches a channel"""
    if gpu and _accel.gpu() is None:
        pytest.skip("no GPU")
    rng = np.random.default_rng(4)
    p = rp.profile.load("dvbs2/mis")
    frames, sent = [], {"a": [], "b": []}
    for k in range(4):
        name = "ab"[k % 2]
        bits = rng.integers(0, 2, 32208 - 80).astype(bool)
        sent[name].append(bits)
        frames.append({name: bits})
    tx = p.tx()
    y = np.concatenate([np.asarray(o.data) for o in (tx(frames, fields=[{"pls": {"modcod": 4, "pilots": 1}}]*4, rate=1e6), tx.flush())])
    x = _noisy(np.concatenate((y, np.zeros(2000, np.complex64))), rng, 2)
    rx = rp.parallel.Channels(p, 2, Fs=4e6, sps=4, gpu=gpu)
    assert bool(rx.on_device) == gpu, rx.describe()
    half = x.shape[1]//2
    got = [rx(x[:, :half]), rx(x[:, half:], flush=True)]
    for c in range(2):
        for name, parts in sent.items():
            out = np.concatenate([np.asarray(g[c][name].data).astype(bool) for g in got])
            np.testing.assert_array_equal(out, np.concatenate(parts))

@pytest.mark.parametrize("inverted", [False, True], ids=["upright", "inverted"])
def test_an_inversion_search_waits_for_the_carrier_step(inverted):
    """DVB-S2: the carrier runs on the device ahead of the conjugating step, which the channel's runner then does"""
    if _accel.gpu() is None:
        pytest.skip("no GPU")
    rng = np.random.default_rng(5)
    p, y, Fs, sps = _dvbs2(rng)
    x = _noisy(np.conj(y) if inverted else y, rng, 2)
    rx = rp.parallel.Channels(p, 2, Fs=Fs, sps=sps)
    lines = rx.describe().splitlines()
    assert "MPower" in lines[0] and "Inversion" in lines[1], rx.describe()
    rx(x, flush=True)
    said = rx.take_messages()
    for c in range(2):
        one = p.rx()
        one(rp.Data(x[c], Fs=Fs, sps=sps, flush=True))
        want = one.take_messages()
        assert want and _said(said[c]) == _said(want), (c, len(said[c]), len(want))

def test_channels_share_their_codes_each_with_operators_of_its_own():
    rx = rp.parallel.Channels(rp.profile.load("dvbs2/normal"), 3, Fs=4e6, sps=4, gpu=False)
    rx.restart(1)
    steps = [{str(slot.op): slot.op for slot in tail.slots if "/" in str(slot.op) and hasattr(slot.op, "decoder")}
             for tail in rx._tails]
    assert steps[0] and len({len(s) for s in steps}) == 1
    for name, op in steps[0].items():
        assert all(s[name] is not op and s[name].decoder is op.decoder for s in steps[1:]), name
