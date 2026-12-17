"""A profile on many channels, its first steps on a GPU (rp.parallel.Channels), against the profile's own receiver"""
import numpy as np
import pytest

import rpps as rp
from support.gpu import needs_gpu


def _signals(p, rng, channels, packets=120):
    sent, out = [], []
    for c in range(channels):
        units = rng.integers(0, 256, (packets, 188)).astype(np.uint8)
        units[:, 0] = 0x47
        y = np.asarray(p.tx()(rp.Data(units.tobytes(), Fs=1e6, sps=1, flush=True))).astype(np.complex128).reshape(-1)
        y *= np.exp(1j*(2*np.pi*1e-4*(c - 1)*np.arange(len(y)) + 0.7))/np.sqrt(np.mean(np.abs(y)**2))
        noise = np.sqrt(4*10**(-14/10)/2)
        out.append((y + noise*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))).astype(np.complex64))
        sent.append({u.tobytes() for u in units})
    n = min(map(len, out))
    return sent, np.stack([y[:n] for y in out])

def _packets(bits):
    b = np.packbits(np.asarray(bits, bool))
    return [b[i:i + 188].tobytes() for i in range(0, len(b) - 187, 188)]

def _run(rx, x, block):
    got = [[] for _ in x]
    for a in range(0, x.shape[1], block):
        for c, y in enumerate(rx(x[:, a:a + block], flush=a + block >= x.shape[1])):
            got[c].append(y)
    return [np.concatenate(g) for g in got]

@pytest.fixture(scope="module")
def dvbs():
    p = rp.profile.load("dvbs/qpsk_3_4")
    sent, x = _signals(p, np.random.default_rng(1), 3)
    return p, sent, x

def test_without_a_gpu_it_is_the_receiver(dvbs):
    p, _, x = dvbs
    rx = rp.parallel.Channels(p, 3, Fs=4e6, sps=4, gpu=False)
    assert rx.on_device == 0 and "no GPU" in rx.describe()
    for c, got in enumerate(_run(rx, x, 70_000)):
        np.testing.assert_array_equal(got, np.asarray(p.rx()(rp.Data(x[c], Fs=4e6, sps=4, flush=True))))

@needs_gpu
@pytest.mark.parametrize("messages", (False, True))
def test_dvbs(dvbs, messages):
    p, sent, x = dvbs
    rx = rp.parallel.Channels(p, 3, Fs=4e6, sps=4, block=32768, messages=messages)
    assert rx.on_device == 10, rx.describe()
    got = _run(rx, x, 50_000)
    said = rx.take_messages()
    for c in range(3):
        out = _packets(got[c])
        assert len(out) >= 90 and sum(u in sent[c] for u in out) >= len(out) - 16, (c, len(out))
        assert (len(said[c]) >= 90) == messages, (c, len(said[c]))

@needs_gpu
@pytest.mark.parametrize("drop", (2, 5, 7))
def test_falls_back_where_a_step_has_no_form(dvbs, monkeypatch, drop):
    """The device stops at the first step without a form: the host takes the symbols, the soft values or the bits"""
    from rpps.parallel import channels
    p, sent, x = dvbs
    made, real = [], channels.gpu_form

    def limited(how, op, i, gpu, rows):
        made.append(op)
        return None if len(made) > drop else real(how, op, i, gpu, rows)
    monkeypatch.setattr(channels, "gpu_form", limited)
    rx = rp.parallel.Channels(p, 3, Fs=4e6, sps=4, messages=False)
    assert rx.on_device == drop, rx.describe()
    got = _run(rx, x, 65536)
    for c in range(3):
        out = _packets(got[c])
        assert len(out) >= 90 and sum(u in sent[c] for u in out) >= len(out) - 16, (c, len(out))

@needs_gpu
def test_a_profile_with_header_controls_shares_the_steps_before_them():
    p = rp.profile.load("dvbs2/normal")
    rx = rp.parallel.Channels(p, 2, Fs=4e6, sps=4)
    front = p.rx().front()
    assert 0 < rx.on_device <= front < len(p.rx()), rx.describe()

@pytest.mark.parametrize("gpu", (False, pytest.param(True, marks=needs_gpu)))
def test_reset_starts_new_streams(dvbs, gpu):
    p, _, x = dvbs
    rx = rp.parallel.Channels(p, 3, Fs=4e6, sps=4, gpu=gpu)
    first = _run(rx, x, 70_000)
    said = [[(m.payload, m.sample) for m in c] for c in rx.take_messages()]
    with pytest.raises(ValueError, match="reset"):
        rx(x[:, :100])
    rx.reset()
    for got, want in zip(_run(rx, x, 70_000), first):
        np.testing.assert_array_equal(got, want)
    assert [[(m.payload, m.sample) for m in c] for c in rx.take_messages()] == said

def test_refuses_other_shapes(dvbs):
    rx = rp.parallel.Channels(dvbs[0], 3, Fs=4e6, sps=4, gpu=False)
    with pytest.raises(ValueError, match="channels"):
        rx(np.zeros((2, 10)))

def _ccsds(rng, channels, esn0=12.0, broken=False):
    """(profile, samples): CCSDS concatenated frames of 5 interleaved RS words; broken: one frame's bytes spoiled
    before the inner code, beyond what RS corrects"""
    p = rp.profile.load("ccsds/tm_concat")
    x = []
    for c in range(channels):
        data = rng.integers(0, 256, 8*223*5, dtype=np.uint8)
        y = np.asarray(p.tx()(rp.Data(data.tobytes(), Fs=1e6, sps=1, flush=True))).astype(np.complex128).reshape(-1)
        y *= np.exp(1j*(2*np.pi*1e-4*c*np.arange(len(y)) + 0.4))/np.sqrt(np.mean(np.abs(y)**2))
        noise = np.sqrt(4*10**(-esn0/10)/2)
        y = y + noise*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))
        if broken: # (a stretch of noise in the fourth frame)
            at = int(3.4*len(y)/8)
            y[at:at + 12_000] = rng.standard_normal(12_000) + 1j*rng.standard_normal(12_000)
        x.append(y.astype(np.complex64))
    n = min(map(len, x))
    return p, np.stack([y[:n] for y in x])

def _said(messages):
    return [(m.kind, m.payload, m.bits, m.crc_ok, m.fields) for m in messages]

@needs_gpu
@pytest.mark.parametrize("broken", (False, True))
def test_ccsds_all_on_the_device(broken):
    """Samples to transfer frames: the host receiver's bytes and messages, the failed frame too"""
    p, x = _ccsds(np.random.default_rng(2), 2, broken=broken)
    rx = rp.parallel.Channels(p, 2, Fs=4e6, sps=4)
    assert rx.on_device == len(p.rx()), rx.describe()
    got = _run(rx, x, 60_000)
    said = rx.take_messages()
    for c in range(2):
        host = p.rx()
        want = np.asarray(host(rp.Data(x[c], Fs=4e6, sps=4, flush=True)))
        messages = host.take_messages()
        assert len(messages) >= 6 and len(got[c]) == len(want), (c, len(messages), len(got[c]), len(want))
        assert [m.crc_ok for m in said[c]] == [m.crc_ok for m in messages], c
        assert not broken or not all(m.crc_ok for m in messages)
        for m, w in zip(_said(said[c]), _said(messages)):
            assert (m == w) if w[3] else (m[0], m[2], m[3]) == (w[0], w[2], w[3]), c

@needs_gpu
def test_dvbs_messages_are_the_host_runners(dvbs):
    import copy
    import pickle
    p, _, x = dvbs
    rx = rp.parallel.Channels(p, 3, Fs=4e6, sps=4)
    _run(rx, x, 50_000)
    said = rx.take_messages()
    for c in range(3):
        host = p.rx()
        host(rp.Data(x[c], Fs=4e6, sps=4, flush=True))
        want = {m.payload: m for m in host.take_messages() if m.crc_ok}
        both = [m for m in said[c] if m.crc_ok and m.payload in want]
        assert len(both) >= 0.9*len(want)
        for m in both[:20]:
            assert (m.kind, m.fields, m.bits, m.check) == (want[m.payload].kind, want[m.payload].fields, 1504, m.check)
        assert copy.copy(both[30]).fields == both[30].fields == pickle.loads(pickle.dumps(both[30])).fields
        assert type(pickle.loads(pickle.dumps(both[31]))) is rp.profile.message.Message

@needs_gpu
@pytest.mark.parametrize("name", ("dvbs/qpsk_3_4", "ccsds/tm_concat"))
def test_a_pass_stays_on_the_device(name, dvbs, monkeypatch):
    """A profile with every step on the device: a pass uploads its samples and reads its output, nothing between"""
    p, x = (dvbs[0], dvbs[2][:2]) if name == "dvbs/qpsk_3_4" else _ccsds(np.random.default_rng(2), 2)
    rx = rp.parallel.Channels(p, 2, Fs=4e6, sps=4, messages=False)
    assert rx.on_device == len(p.rx()), rx.describe()
    block = 16384
    rx(x[:, :block])    # (makes what is kept: taps, tables)
    gpu = type(rx.gpu)
    run, write, uploads, asked = gpu.run, gpu.write, [], []

    def counted_run(self, steps, clear=(), reads=()):
        if reads:
            asked.append(len(reads))
        return run(self, steps, clear, reads)

    def counted_write(self, b, a):
        uploads.append(np.asarray(a).nbytes)
        return write(self, b, a)
    monkeypatch.setattr(gpu, "run", counted_run)
    monkeypatch.setattr(gpu, "write", counted_write)
    for k in range(1, 4):
        uploads.clear()
        asked.clear()
        rx(x[:, k*block:(k + 1)*block])
        assert uploads == [x[:, :block].nbytes], uploads
        assert asked == [1, 2], asked    # the rows' lengths, then the rows

@needs_gpu
def test_profile_counts_what_the_device_does(dvbs):
    p, _, x = dvbs
    rx = rp.parallel.Channels(p, 3, Fs=4e6, sps=4, block=32768, messages=False)
    with rp._accel.gpu().profile() as cost:
        rx(x[:, :65536])
    assert cost.submits and cost.waits and cost.up >= x[:, :65536].nbytes and cost.down
    assert cost.kernels["viterbi.decode"][0] and "viterbi.decode" in str(cost)
    if cost.timed:
        assert cost.kernels["viterbi.decode"][1] > 0
    before = cost.submits
    rx(x[:, 65536:131072])
    assert cost.submits == before # (nothing counted once it is over)

@needs_gpu
@pytest.mark.parametrize("name,steps", (("ccsds/tm_rs", 9), ("ccsds/aos", 9)))
def test_uncoded_frames_after_a_delimiter(name, steps):
    """The delimiter gets LLRs: sliced to bits on the device, as Reed-Solomon after it decides hard anyway. Both senses
    of the carrier, blocks of any size"""
    p, rng = rp.profile.load(name), np.random.default_rng(3)
    data = rng.integers(0, 256, 223*5*20, dtype=np.uint8).tobytes()
    y = np.asarray(p.tx()(rp.Data(data, Fs=1e6, sps=1, flush=True))).astype(np.complex128).reshape(-1)
    y /= np.sqrt(np.mean(np.abs(y)**2))
    noise = np.sqrt(4*10**(-12/10)/2)
    x = np.stack([y*np.exp(1j*turn) + noise*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))
                  for turn in (0.4, 0.4 + np.pi)]).astype(np.complex64)
    rx = rp.parallel.Channels(p, 2, Fs=4e6, sps=4, block=32768)
    assert rx.on_device == steps, rx.describe()
    got, a = [[], []], 0
    while a < x.shape[1]:
        n = int(rng.integers(1, 90_000))
        for c, out in enumerate(rx(x[:, a:a + n], flush=a + n >= x.shape[1])):
            got[c].append(out)
        a += n
    for c in range(2):
        want = np.asarray(p.rx()(rp.Data(x[c], Fs=4e6, sps=4, flush=True)))
        assert len(want) > 100_000
        np.testing.assert_array_equal(np.concatenate(got[c]), want)
