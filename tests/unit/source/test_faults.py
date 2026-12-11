"""A radio that misbehaves (pysdrlib's simulator, on demand): samples that stop coming, a radio unplugged, a converter
overloaded, a strong signal notched out, and a transmission stopped with samples still queued"""
import contextlib
import inspect
import warnings

import numpy as np
import pytest

import rpps as rp
from rpps.analysis.spectrum.boxes.finder import find

pysdrlib = pytest.importorskip("pysdrlib")
pytestmark = pytest.mark.filterwarnings("ignore:Simulated") # (its watchdog, when this machine is slow to read)

def _read(src, n=4096, most=200, at=None):
    """Blocks of `src`; at = (block, call): called before that block is asked for"""
    out = []
    for i, b in enumerate(src(n)):
        out.append((b.meta.pos, len(b), b.flush))
        if at is not None and i == at[0]:
            at[1]()
        if i >= most:
            break
    return out

def test_a_stall_is_a_gap_in_the_positions():
    sdr = pysdrlib.device("sim", block_samples=4096)
    src = rp.source.Device(sdr, cf=100e6, Fs=1e6)
    blocks = _read(src, most=100, at=(10, lambda: sdr.stall(0.1)))
    jumps = [b[0] - (a[0] + a[1]) for a, b in zip(blocks, blocks[1:]) if b[0] != a[0] + a[1]]
    assert sum(jumps) == src.stream.dropped >= 0.05*1e6 and all(j > 0 for j in jumps)
    assert src.lost is None

def test_an_unplugged_radio_ends_the_blocks():
    sdr = pysdrlib.device("sim", block_samples=4096)
    src = rp.source.Device(sdr, cf=100e6, Fs=1e6)
    blocks = _read(src, at=(5, sdr.disconnect))
    assert 5 < len(blocks) < 200 and blocks[-1][2] and not any(f for _, _, f in blocks[:-1])
    assert "disconnected" in src.lost

def _strong():
    """A tone far over full scale, 3 MHz above where the stream is: the DDC of the LO offset takes it out of the samples,
    not out of the converter"""
    sdr = pysdrlib.device("sim", realtime=False, tones=[(3e6, 0)], gain_ref=10, noise=-60)
    return sdr, rp.source.Device(sdr, cf=100e6, Fs=1e6, rx_gain="60dB", lo_offset=2e6)

def test_an_overload_the_samples_cannot_show_is_said():
    sdr, src = _strong()
    said = []
    for i, b in enumerate(src(65536, progress=said.append)):
        if i == 3:
            break
    assert np.max(np.abs(b.data)) < 0.9 and b.meta.stream.overload > 0.5 and b.meta.stream.overload_at is not None
    assert [e.kind for e in said].count("overload") >= 1

def test_a_notch_takes_a_signal_out():
    level = {}
    for notch in ((), [100.1e6], [(100.1e6, 20e3)]):
        sdr = pysdrlib.device("sim", realtime=False, tones=[(100e3, -20)], noise=-70)
        for i, b in enumerate(rp.source.Device(sdr, cf=100e6, Fs=1e6, notch=notch)(65536)):
            if i == 2:
                break
        level[len(notch and np.ravel(notch))] = np.sqrt(np.mean(np.abs(b.data)**2))
    assert level[1] < 0.2*level[0] and level[2] < 0.2*level[0]

def test_a_rate_the_radio_does_not_carry_is_warned_of(monkeypatch):
    sdr = pysdrlib.device("sim", realtime=False)
    monkeypatch.setattr(type(sdr.caps), "max_rate", lambda self, channels=1: 2e6)
    with pytest.warns(UserWarning, match="lose samples"):
        next(iter(rp.source.Device(sdr, cf=100e6, Fs=4e6)(1024)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        next(iter(rp.source.Device(pysdrlib.device("sim", realtime=False), cf=100e6, Fs=1e6)(1024)))

@pytest.mark.parametrize("how", ["close", "with", "error"])
def test_a_transmission_goes_out_whole_unless_it_failed(how):
    """pysdrlib's stop_tx drops what is queued: the sink drains first, except out of a `with` that raised"""
    sdr = pysdrlib.device("sim", transmit=True, realtime=False)
    asked, stop = [], sdr.stop_tx
    sdr.open()
    sdr.stop_tx = lambda drain=False: (asked.append(drain), stop(drain=drain))
    sink = rp.source.DeviceSink(sdr, cf=100e6, Fs=1e6)
    if how == "close":
        sink.write(np.zeros(100, np.complex64)).close()
    elif how == "with":
        with sink:
            sink.write(np.zeros(100, np.complex64))
    else:
        with pytest.raises(KeyboardInterrupt), sink:
            raise KeyboardInterrupt
    sink.close() # (twice is once)
    assert asked == [how != "error"]
    sdr.close()

@pytest.mark.parametrize("lo", [None, "auto"])
def test_a_survey_boxes_the_signal_and_not_the_radio(lo, tmp_path):
    """LO leakage, a DC offset and spurs of the radio's own are lines, not signals; with the LO off, the leakage is not
    even in the samples. The signal (another sim's, through an air) stays at its frequency either way"""
    from pysdrlib.air import Air
    rng = np.random.default_rng(1)
    n, Fs = 1 << 20, 1e6
    X = (rng.standard_normal(n) + 1j*rng.standard_normal(n))*(np.abs(np.fft.fftfreq(n, 1/Fs)) < 20e3) # 40 kHz wide
    x = np.fft.ifft(X)
    air = Air("faults", directory=str(tmp_path), capacity=n)
    tx = pysdrlib.device("sim", transmit=True, realtime=False, air=air)
    tx.open()
    tx.set_tx_freq(100.2e6)
    tx.set_tx_sample_rate(Fs)
    tx.start_tx()
    tx.write((0.1*x/np.std(x)).astype(np.complex64))
    sdr = pysdrlib.device("sim", realtime=False, air=air, noise=-45, gain_ref=20, lo_leak=-25, dc=0.03, seed=1,
                          tones=[], spurs=[(-310e3, -35), (370e3, -40)])
    src = rp.source.Device(sdr, cf=100e6, Fs=Fs, rx_gain="20dB", lo_offset=lo)
    y = np.concatenate([np.asarray(b.data) for _, b in zip(range(12), src(65536))])
    tx.close()
    P = np.mean(np.abs(np.fft.fft(y[:len(y)//4096*4096].reshape(-1, 4096), axis=1))**2, axis=0)
    assert (P[0] > 100*np.median(P)) == (lo is None)
    found = find(y, Fs)
    assert len(found) == 1 and abs(found[0].freq - 200e3) < 20e3, list(found)

@pytest.mark.parametrize("fails", [False, True])
def test_what_is_queued_goes_out_when_the_sink_closes(fails):
    """With a transmit queue, as a radio has: a sink closed sends what it holds, one left by an error drops it"""
    from pysdrlib.sim import Sim
    if "tx_queue" not in inspect.signature(Sim).parameters:
        pytest.skip("this pysdrlib's Sim sends what is written at once (no tx_queue)")
    sdr = pysdrlib.device("sim", transmit=True, tx_queue=0.5)
    sdr.open()
    x = np.full(200_000, 0.5, np.complex64) # 0.2 s: far more than goes out ahead of its time
    with contextlib.suppress(KeyboardInterrupt), rp.source.DeviceSink(sdr, cf=100e6, Fs=1e6) as sink:
        sink.write(x)
        if fails:
            raise KeyboardInterrupt
    sent = sum(len(b) for b in sdr.transmitted[0])
    sdr.close()
    assert sent < len(x)//2 if fails else sent == len(x)
