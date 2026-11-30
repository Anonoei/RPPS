"""Equalizers with known symbols (rpps.sync.equalize): BlockLS trained and with decision feedback, ProbeDFE and
ProbeDemap on static and fading channels, MLSE against the exact posterior, and any block cut"""
import itertools

import numpy as np
import pytest

import rpps as rp
from rpps.symbol import Layout, Run
from rpps.sync.equalize import BlockLS, ProbeDFE, ProbeDemap

FS = 2400.0
QPSK = rp.symbol.load("psk/qpsk")

def probe(n, seed=7):
    return np.exp(1j*np.pi/4*(2*np.random.default_rng(seed).integers(0, 4, n) + 1))

SERIAL = Layout([Run(32, probe(16))], data=32)                # 32 data, a 16-symbol probe, repeated
BURST = Layout([Run(0, [1, 1, 1]), Run(61, 1 - 2.0*np.array([int(c) for c in "00100101110000100010010111"])),
                Run(145, [1, 1, 1])], data=116)               # GSM's burst shape: tails and a midamble

def send(layout, c, frames, seed=1, scramble=None):
    """(data bits, symbols) of `frames` frames, the known symbols in"""
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, layout.data*frames*c.bits_per_symbol).astype(bool)
    op = ProbeDemap(layout, c, channel=1, repeat=True, scramble=scramble)
    x = rp.Data(bits, sps=1, Fs=FS, flush=True) * rp.code.Uncoded() * op
    return bits, np.asarray(x.data)

def channel(x, gains=(1, 0.6j, -0.3), noise=0.0, fd=None, delays=None, seed=2):
    if fd is None:
        y = np.convolve(x, gains)[:len(x)]
    else:
        y = (rp.Data(x, sps=1, Fs=FS) + rp.signal.channel.Watterson(delays, fd, seed=seed)).data
    rng = np.random.default_rng(seed + 100)
    return (y + noise*np.sqrt(0.5)*(rng.normal(size=len(y)) + 1j*rng.normal(size=len(y)))).astype(np.complex64)

def run(op, y, sizes=None, controls=()):
    """y through a stage (+) or a ProbeDemap (/) as blocks of `sizes`: (the output, the stream)"""
    sizes = [len(y)] if sizes is None else sizes
    stream, ctx, outs, i = None, {}, [], 0
    for k, n in enumerate(sizes):
        if i in controls:
            op.control(**controls[i])
        d = rp.Data(y[i:i + n], sps=1, Fs=FS, stream=stream, flush=k == len(sizes) - 1)
        d.ctx.update({a: b for a, b in ctx.items() if a != "flush"})
        stream = d.stream
        o = d / op if isinstance(op, rp.Pipe) and not isinstance(op, rp.Stage) else d + op
        ctx = o.ctx
        outs.append(np.asarray(o.data))
        i += n
    assert i == len(y)
    return np.concatenate(outs), stream

def pieces(n, seed=3):
    rng = np.random.default_rng(seed)
    out = [1, 0, 7]
    while sum(out) < n:
        out.append(min(int(rng.integers(0, 400)), n - sum(out)))
    return out

def errors(op, y, layout, c, bits, repeat=True):
    """Bit errors of an equalizer's output (symbols or LLRs), what it did not give counted as half wrong"""
    out, _ = run(op, y)
    if out.dtype.kind == "c":
        sym = rp.Data(out, sps=1, flush=True) / rp.symbol.Pilots(layout, repeat=repeat)
        out = np.asarray((sym / c).data)
    n = min(len(out), len(bits))
    return np.count_nonzero((out[:n] < 0) != bits[:n]) + (len(bits) - n)/2

MAKE = {
    "ls": lambda L, **kw: BlockLS(QPSK, 13, window=0, min_symbols=240, layout=L, **kw),
    "ls+feedback": lambda L, **kw: BlockLS(QPSK, 9, window=0, min_symbols=240, layout=L, feedback=2, **kw),
    "ls feedback alone": lambda L, **kw: BlockLS(QPSK, 9, window=0, min_symbols=240, feedback=2),
    "dfe": lambda L, **kw: ProbeDFE(L, QPSK, channel=3, **kw),
    "dfe smoothed": lambda L, **kw: ProbeDFE(L, QPSK, channel=3, smooth=2, **kw),
    "mlse": lambda L, **kw: ProbeDemap(L, QPSK, channel=3, **kw),
    "mlse smoothed": lambda L, **kw: ProbeDemap(L, QPSK, channel=3, smooth=2, **kw),
    "demap dfe": lambda L, **kw: ProbeDemap(L, QPSK, channel=3, method="dfe", **kw),
}

@pytest.mark.parametrize("name", MAKE)
def test_static_two_path(name):
    bits, x = send(SERIAL, QPSK, 60)
    y = channel(x, (1, 0, 0.5j), noise=0.05)
    assert errors(MAKE[name](SERIAL, repeat=True), y, SERIAL, QPSK, bits) == 0

@pytest.mark.parametrize("name", MAKE)
def test_any_block_cut(name):
    bits, x = send(SERIAL, QPSK, 40)
    y = channel(x, delays=[0, 2], fd=1.0, noise=0.2)[:-11] # a frame cut short at the end
    whole, _ = run(MAKE[name](SERIAL, repeat=True), y)
    for sizes in (pieces(len(y)), [1]*60 + [len(y) - 60], [48]*(len(y)//48) + [len(y) % 48, 0]):
        got, _ = run(MAKE[name](SERIAL, repeat=True), y, sizes)
        assert got.shape == whole.shape and np.allclose(got, whole, atol=1e-4), sizes[:5]

def test_noise_and_channel_estimates():
    bits, x = send(SERIAL, QPSK, 200)
    y = channel(x, (0.8, 0, -0.4j), noise=0.2)
    for op in (MAKE["dfe"](SERIAL, repeat=True), MAKE["mlse"](SERIAL, repeat=True)):
        _, stream = run(op, y)
        est = stream.est["equalizer"]
        assert 0.025 < est["noise"] < 0.06 and np.allclose(est["channel"], [0.8, 0, -0.4j], atol=0.12) # 0.04 sent
    assert len(est["soft"]) and est["probes"] == 200

def test_no_output_waits_past_the_next_probe():
    """Five frames and the next one's first symbol in: five frames out, three with two probes of smoothing ahead"""
    bits, x = send(SERIAL, QPSK, 10)
    for smooth, frames in ((0, 5), (2, 3)):
        first = rp.Data(x[:5*48 + 1], sps=1, Fs=FS) + ProbeDFE(SERIAL, QPSK, channel=3, repeat=True, smooth=smooth)
        assert len(first) == frames*48

@pytest.mark.parametrize("method", ["mlse", "dfe"])
def test_bursts_framed_by_controls(method):
    """Bursts (a frame each, not repeating) with guard symbols between, each started by a control: finished as soon as it
    is whole, the guard dropped; and the same cut anywhere between the starts"""
    c = rp.symbol.load("psk/bpsk")
    rng = np.random.default_rng(4)
    guard, bursts, sent, ys = 9, 6, [], []
    for k in range(bursts):
        bits, x = send(BURST, c, 1, seed=10 + k)
        h = (1, 0.7*np.exp(2j*k), 0.4j)
        sent.append(bits)
        ys.append(channel(np.concatenate((x, np.zeros(guard))), h, noise=0.05, seed=k))
    y, n = np.concatenate(ys), 148 + guard
    def go(sizes_of):
        op = ProbeDemap(BURST, c, channel=3, method=method)
        sizes = [s for k in range(bursts) for s in sizes_of(n)]
        starts = {k*n: {"frame": k} for k in range(bursts)}
        return run(op, y, sizes, starts)
    whole, stream = go(lambda n: [n])
    assert len(whole) == 116*bursts and np.array_equal(whole < 0, np.concatenate(sent))
    assert stream.est["equalizer"]["extra"] == guard*bursts
    cut, _ = go(lambda n: [50, 1, 0, 80, n - 131])
    assert np.allclose(cut, whole, atol=1e-4)
    op = ProbeDemap(BURST, c, channel=3, method=method)
    out = rp.Data(ys[0][:148], sps=1, Fs=FS) / op
    assert len(out) == 116 # no wait for what follows

def test_a_control_where_a_frame_is_due_changes_nothing():
    bits, x = send(SERIAL, QPSK, 12)
    y = channel(x, noise=0.1)
    plain, _ = run(MAKE["mlse"](SERIAL, repeat=True), y)
    got, _ = run(MAKE["mlse"](SERIAL, repeat=True), y, [96]*6, {i*96: {"frame": i} for i in range(6)})
    assert np.allclose(got, plain, atol=1e-4)

def test_mlse_is_the_exact_posterior():
    """One segment between two probes, small enough to enumerate: the LLRs against every data word's likelihood"""
    c = rp.symbol.load("psk/bpsk")
    L = Layout([Run(0, probe(8, 1).real*np.sqrt(2)), Run(15, probe(8, 2).real*np.sqrt(2))], data=7)
    h = np.array([0.7, 0.5j, -0.4])
    bits, x = send(L, c, 1)
    y = np.convolve(x, h)[:len(x)].astype(np.complex128)
    rng = np.random.default_rng(6)
    y[8:17] += 0.5*(rng.normal(size=9) + 1j*rng.normal(size=9)) # noise only where no probe is solved from
    N0 = 0.5
    llr, stream = run(ProbeDemap(L, c, channel=3, noise=N0), y.astype(np.complex64))
    assert np.allclose(stream.est["equalizer"]["channel"], h, atol=1e-5)
    words = np.array(list(itertools.product([0, 1], repeat=7)))
    logp = []
    for w in words:
        s = x.astype(np.complex128).copy()
        s[8:15] = c.modulate(w)
        r = np.convolve(s, h)[:len(s)]
        logp.append(-np.sum(np.abs(y[8:17] - r[8:17])**2)/N0)
    logp = np.array(logp)
    want = [np.logaddexp.reduce(logp[words[:, i] == 0]) - np.logaddexp.reduce(logp[words[:, i] == 1]) for i in range(7)]
    assert np.allclose(llr, want, rtol=1e-3, atol=1e-3)

def test_precursor_and_scrambled_data():
    """The strongest path second (the timing's), one before it; data symbols turned by a scrambler"""
    turns = np.exp(2j*np.pi*np.random.default_rng(8).integers(0, 8, 37)/8)
    c = rp.symbol.load("psk/qpsk")
    bits, x = send(SERIAL, c, 50, scramble=turns)
    data = x.reshape(-1, 48)[:, :32].reshape(-1)
    plain = c.modulate(bits)
    at = (np.arange(50)[:, None]*48 + np.arange(32)).reshape(-1)
    assert np.allclose(data, plain*turns[at % 37], atol=1e-6) # counted over the frames
    y = np.convolve(x, (0.45j, 1, 0.3))[1:len(x) + 1]
    y = channel(y, (1,), noise=0.05)
    for method in ("mlse", "dfe"):
        op = ProbeDemap(SERIAL, c, channel=3, pre=1, repeat=True, scramble=turns, method=method)
        assert errors(op, y, SERIAL, c, bits) <= 2
    ps = rp.symbol.PhaseScramble(rp.sequence.load("dvbs2_pl"), [131072, 0], length=48)
    bits, x = send(SERIAL, c, 20, scramble=ps)
    assert errors(ProbeDemap(SERIAL, c, channel=3, repeat=True, scramble=ps), channel(x, noise=0.05), SERIAL, c, bits) == 0

def test_mil_188_110_data_phase():
    """The shipped serial-tone layout (probes and scrambler its own): 8PSK through two paths 0.8 ms apart"""
    L = rp.symbol.load_layout("mil188110/serial_2400_short")
    c = rp.symbol.load("psk/8psk")
    bits, x = send(L, c, 70) # past the block's last two probes and the layout's cycle
    y = channel(x, (0.8, 0, 0.6j), noise=0.06)
    # (the first symbols may go wrong: what came before the stream is taken as unknown symbols, here it was silence)
    assert errors(ProbeDemap(L, c, channel=3, repeat=True), y, L, c, bits) <= 4

def test_trained_blockls_opens_a_closed_eye():
    """Two equal paths: decisions alone never start, the layout's known symbols give the taps"""
    bits, x = send(SERIAL, QPSK, 100)
    y = channel(x, (1, 0, 1j), noise=0.05)
    blind = BlockLS(QPSK, 13, window=0, min_symbols=480)
    trained = BlockLS(QPSK, 13, window=0, min_symbols=480, layout=SERIAL, repeat=True, feedback=2)
    assert errors(blind, y, SERIAL, QPSK, bits) > 0.1*len(bits)
    assert errors(trained, y, SERIAL, QPSK, bits) < 0.001*len(bits)

def test_fading_order():
    """Two Watterson paths 0.8 ms apart at 0.5 Hz, Es/N0 15 dB, 12 channels: sequence estimation beats the
    decision-feedback equalizer from the probes, which beats a least-squares equalizer trained on them. Over four sets
    of 12 channels the ratios were 0.60-0.68 (mlse/dfe) and 0.45-0.60 (dfe/ls)"""
    wrong = dict.fromkeys(("ls", "dfe", "mlse"), 0.0)
    for seed in range(12):
        bits, x = send(SERIAL, QPSK, 150, seed=seed)
        y = channel(x, delays=[0, 2], fd=0.5, noise=10**(-15/20), seed=seed)
        for name in wrong:
            wrong[name] += errors(MAKE[name](SERIAL, repeat=True), y, SERIAL, QPSK, bits)
    n = 12*150*64
    assert wrong["mlse"] < 0.85*wrong["dfe"] and wrong["dfe"] < 0.8*wrong["ls"] and wrong["mlse"] < 0.012*n

def test_settings_are_checked():
    with pytest.raises(ValueError, match="probes of 31"):
        ProbeDFE(SERIAL, QPSK, channel=16)
    with pytest.raises(ValueError, match="branches"):
        ProbeDemap(SERIAL, rp.symbol.load("psk/8psk"), channel=7)
    with pytest.raises(ValueError, match="blind"):
        BlockLS(QPSK, 7, blind=True, feedback=1)
    with pytest.raises(ValueError):
        ProbeDFE(SERIAL, QPSK, channel=3, pre=3)
    with pytest.raises(ValueError):
        ProbeDemap(SERIAL, QPSK, method="viterbi")
    op = ProbeDFE("dvbs2/pilots", QPSK, channel=4)
    op.control(data=3000) # the data length from a header
    x = (rp.Data(probe(3000, 3).astype(np.complex64), sps=1, flush=True) * rp.symbol.Pilots("dvbs2/pilots", data=3000)).data
    out = rp.Data(x, sps=1, Fs=FS, flush=True) + op
    assert len(out) == len(x)

@pytest.mark.parametrize("cut", [10**6, 1, 173])
def test_frames_alone_take_each_bursts_own_channel(rng, cut):
    """`alone`: bursts back to back, each with a channel and phase of its own"""
    qpsk = rp.symbol.load("bpsk")
    layout = rp.symbol.Layout([rp.symbol.Run(30, np.where(rng.integers(0, 2, 20), -1.0, 1.0))], data=60)
    bits = rng.integers(0, 2, (6, 60))
    x = []
    for b in bits:
        f = layout.frame(0)
        s = f.values.copy()
        s[~f.known] = 1 - 2*b
        h = np.array([0.1j, 1.0, -0.25])*np.exp(2j*np.pi*rng.random())
        x.append(np.convolve(s, h)[1:81])
    x = (np.concatenate(x) + 0.02*(rng.normal(size=480) + 1j*rng.normal(size=480))).astype(np.complex64)
    eq = rp.sync.equalize.ProbeDemap(layout, qpsk, channel=3, pre=1, alone=True)
    stream, ctx, out = None, None, []
    pieces = [x[:0]] + [x[i:i + cut] for i in range(0, len(x), cut)]
    for i, p in enumerate(pieces):
        d = rp.Data(p, ctx=ctx, stream=stream, flush=(i == len(pieces) - 1), sps=1)
        stream = d.stream
        o = d / eq
        ctx = o.ctx
        out.append(np.asarray(o.data))
    assert np.array_equal(np.concatenate(out) < 0, bits.reshape(-1).astype(bool))
