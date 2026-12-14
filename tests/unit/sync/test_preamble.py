"""rp.sync.Preamble: a burst's preamble found, by a known waveform or by its repetition, and its carrier offset"""
import numpy as np
import pytest

import rpps as rp

FS = 20e6

def ofdm_symbol(rng):
    X = np.exp(1j*np.pi/2*rng.integers(0, 4, 64))
    X[0] = 0
    return np.fft.ifft(X)*8

def frame(rng):
    """802.11a-shaped: an STF (ten 16-sample periods), a 32-sample guard, two copies of a 64-sample LTF symbol, data.
    Returns (samples, the LTF symbol, where the first LTF copy starts)"""
    period = ofdm_symbol(rng)[:16]
    stf = np.tile(period, 10)
    ltf = ofdm_symbol(rng)
    data = np.concatenate([ofdm_symbol(rng) for _ in range(6)])
    x = np.concatenate((stf, ltf[-32:], ltf, ltf, data))
    return x, np.concatenate((ltf, ltf)), 160 + 32 # (the template: both LTF copies, so the first is the one found)

def place(rng, x, at, n, cfo, noise=0.05):
    y = noise*(rng.standard_normal(n) + 1j*rng.standard_normal(n))
    y[at:at + len(x)] += x
    return (y*np.exp(2j*np.pi*cfo/FS*np.arange(n))).astype(np.complex64)

@pytest.mark.parametrize("block", [300, 4096, 100_000])
def test_known_template_finds_the_ltf_and_the_offset(rng, block):
    x, ltf, k = frame(rng)
    y = place(rng, x, 1234, 6000, cfo=40e3)
    pre = rp.sync.Preamble(ltf, repeat=64, window=64, offset=-k, correct=True)
    out = list(rp.source.Memory(y, Fs=FS)(block) + pre)
    est = out[-1].stream.est["preamble"]
    assert est["found"] and est["pos"] == 1234 + k and est["metric"] > 0.85 # (40 kHz turns the template 1.6 rad: sinc loss)
    assert est["cfo"] == pytest.approx(40e3, abs=1.5e3) # (of a 312.5 kHz subcarrier spacing)
    got = [b for b in out if len(b)]
    assert got[0].meta.pos == 1234 # The output starts at the STF, where the frame starts
    z = np.concatenate([np.asarray(b.data) for b in got])
    assert len(z) == 6000 - 1234
    # The offset taken off: the LTF's two halves at one phase against the template (40 kHz uncorrected turns 0.4 rad
    # between them), and its second copy the first
    seg, t = z[k:k + 64], ltf[:64]
    turn = np.angle(np.vdot(t[32:], seg[32:])*np.conj(np.vdot(t[:32], seg[:32])))
    assert abs(turn) < 0.05 and np.allclose(z[k + 64:k + 128], seg, atol=0.3)

def test_repetition_finds_the_stf_plateau(rng):
    x, _, _ = frame(rng)
    y = place(rng, x, 2000, 6000, cfo=-120e3)
    out = rp.Data(y, Fs=FS, flush=True) + rp.sync.Preamble(repeat=16, window=128, gate=0.8)
    est = out.stream.est["preamble"]
    assert est["found"] and 1990 <= est["pos"] <= 2010 and out.meta.pos == est["pos"]
    assert est["cfo"] == pytest.approx(-120e3, abs=2e3)

def test_noise_has_no_preamble(rng):
    _, ltf, _ = frame(rng)
    y = place(rng, np.zeros(0), 0, 5000, 0.0, noise=1.0)
    out = rp.Data(y, Fs=FS, flush=True) + rp.sync.Preamble(ltf, gate=0.6)
    assert len(out) == 0 and out.stream.est["preamble"] == {"found": False}

def test_search_limits_the_wait(rng):
    x, ltf, k = frame(rng)
    y = place(rng, x, 100, 50_000, 0.0)
    pre = rp.sync.Preamble(ltf, search=1000)
    out = list(rp.source.Memory(y, Fs=FS)(2048) + pre)
    assert sum(len(b) for b in out[:2]) > 0 # Decided once 1000 starts (and a template) were in: not at the end
    assert out[-1].stream.est["preamble"]["pos"] == 100 + k

def test_after_burst_each_burst_finds_its_own(rng):
    a, ltf, k = frame(rng)
    y = place(rng, a, 3000, 60_000, 25e3)
    y[30_000:30_000 + len(a)] += (a*np.exp(2j*np.pi*-60e3/FS*np.arange(len(a)))).astype(np.complex64)
    pre = rp.sync.Preamble(ltf, repeat=64, window=64, offset=-k)
    out = list(rp.source.Memory(y, Fs=FS)(8192) + rp.sync.Burst(win=16) + pre)
    found = [b.stream.est["preamble"] for b in out]
    assert [f["pos"] for f in found] == [3000 + k, 30_000 + k]
    assert [round(f["cfo"]/1e3) for f in found] == [25, -60]
    assert [b.meta.pos for b in out] == [3000, 30_000]

def test_needs_something_to_find():
    with pytest.raises(ValueError):
        rp.sync.Preamble()

def test_a_real_stream_is_matched_by_its_shape_and_its_level_taken_off(rng):
    """A discriminator's output: the carrier offset is a level under the waveform, which the correlation coefficient
    ignores and the fit gives"""
    t = np.repeat(rng.choice([-1.0, 1.0], 40), 4)
    x = 0.02*rng.standard_normal(3000)
    x[700:700 + len(t)] += 0.8*t
    x[700 + len(t):2500] += 0.8*rng.choice([-1.0, 1.0], 2500 - 700 - len(t))
    x = (x + 0.3).astype(np.float32)
    out = rp.Data(x, Fs=FS, flush=True) + rp.sync.Preamble(t, gate=0.8, correct=True)
    est = out.stream.est["preamble"]
    assert est["pos"] == 700 and est["metric"] > 0.95 and est["level"] == pytest.approx(0.3, abs=0.01)
    assert np.allclose(np.asarray(out.data)[:len(t)], 0.8*t, atol=0.1) # The level off: the waveform as sent

def test_a_burst_cut_inside_the_templates_leading_tail(rng):
    """A burst gate starts where the power rises: after the start of a shaped template, whose pulses leave a faint tail
    ahead of the first symbol. Those samples missing do not lose the preamble, and known timing reads from it"""
    sps, first = 4, 24
    symbols = np.exp(1j*np.pi/2*rng.integers(0, 4, 80))
    wave = np.zeros(first + sps*len(symbols) + first, np.complex128)
    t = np.arange(-first, first + 1)/sps
    pulse = np.sinc(t)*np.hamming(len(t))
    for k, s in enumerate(symbols):
        wave[k*sps:k*sps + len(pulse)] += s*pulse
    template = wave[:first + sps*32]
    for cut in (0, 9, 16):
        y = rp.Data(wave[cut:].astype(np.complex64), Fs=FS, sps=sps, flush=True)
        out = y + rp.sync.Preamble(template, first=first, name="p")
        est = out.stream.est["p"]
        assert est["found"] and est["first"] == first - cut and est["metric"] > 0.99
        got = np.asarray((out + rp.sync.time.Known(sps, anchor="p")).data)
        assert np.allclose(got[:60], symbols[:60], atol=0.05)

@pytest.mark.parametrize("k", [0, 3, 4, 6, 10, 30])
def test_an_offset_back_keeps_the_symbols_before_the_template_on_the_grid(rng, k):
    """`offset=-k` starts the output k samples before the template; with known timing anchored on the preamble the grid goes
    back from the template's first symbol by every whole symbol that start still holds, counted from that symbol's peak"""
    sps, first, lead = 4, 24, 12
    symbols = np.exp(1j*np.pi/2*rng.integers(0, 4, lead + 80))
    wave = np.zeros(first + sps*len(symbols) + first, np.complex128)
    t = np.arange(-first, first + 1)/sps
    pulse = np.sinc(t)*np.hamming(len(t))
    for j, s in enumerate(symbols):
        wave[j*sps:j*sps + len(pulse)] += s*pulse
    cut = lead*sps # the template: from the first of its symbols, its leading pulse tail with it
    template = wave[cut:cut + first + sps*32]
    y = rp.Data(wave.astype(np.complex64), Fs=FS, sps=sps, flush=True)
    out = y + rp.sync.Preamble(template, first=first, offset=-k, name="p")
    est = out.stream.est["p"]
    assert est["found"] and est["first"] == cut + first
    kept = k//sps # whole symbols before the template's start that the offset keeps
    got = np.asarray((out + rp.sync.time.Known(sps, anchor="p")).data)
    assert len(got) >= kept + 60
    # (the first symbol or so lack the pulse tails the output's start cut: compare from the second)
    assert np.allclose(got[kept + 1:kept + 60], symbols[lead + 1:lead + 60], atol=0.05)
    assert np.allclose(got[1:kept], symbols[lead - kept + 1:lead], atol=0.3) if kept > 1 else True
