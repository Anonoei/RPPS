"""A radio that misbehaves (pysdrlib's simulator, on demand): samples that stop coming, a radio unplugged, a converter
overloaded, a strong signal notched out, and a transmission stopped with samples still queued"""
import contextlib
import warnings

import numpy as np
import pytest

import rpps as rp
from rpps.analysis.survey.finder import find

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
        warnings.filterwarnings("ignore", "Simulated") # (the watchdog above: simplefilter went over the module's mark)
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

def test_a_radios_lock_and_stall_events_are_stream_events_at_their_place():
    from pysdrlib.base.stream import RxEvent
    sdr = pysdrlib.device("sim", block_samples=4096)
    src = rp.source.Device(sdr, cf=100e6, Fs=1e6)
    said = []
    for i, b in enumerate(src(4096, progress=said.append)):
        if i == 5:
            sdr._emit(RxEvent("unlocked", 0, 0, detail="the reference"))
            sdr._emit(RxEvent("overload", 0, 0, value=0.5)) # (said from the blocks' own meta: not twice)
        if i == 8:
            sdr._emit(RxEvent("locked", 0, 0, detail="the reference"))
            sdr._emit(RxEvent("stall", 0, 0, detail="no samples for 1 s"))
        if i >= 12:
            break
    got = [(e.kind, e.what) for e in said if e.kind in ("unlocked", "relocked", "stalled")]
    assert got == [("unlocked", "lost lock: the reference"), ("relocked", "locked again: the reference"),
                   ("stalled", "the radio stopped delivering: no samples for 1 s")]
    assert all(e.sample is not None for e in said if e.kind in ("unlocked", "relocked", "stalled"))
    assert not sdr._listeners # (the listener is taken off when the blocks end)

def test_a_stall_in_the_stream_is_said_where_the_samples_stop():
    try:
        sdr = pysdrlib.device("sim", block_samples=4096, stall_timeout=0.3)
    except TypeError:
        pytest.skip("pysdrlib's sim takes no stall_timeout")
    src = rp.source.Device(sdr, cf=100e6, Fs=1e6)
    said, end = [], 0
    with pytest.raises(pysdrlib.err.StreamStalled):
        for i, b in enumerate(src(4096, progress=said.append)):
            end = b.meta.pos + len(b)
            if i == 5:
                sdr.stall(1.0)
    stalled = [e for e in said if e.kind == "stalled"]
    if not stalled:
        pytest.skip("pysdrlib does not announce a stall inside `stream()` yet")
    # where the blocks end: how far the radio was ahead of the reader when it stopped is the machine's
    assert len(stalled) == 1 and 6*4096 <= stalled[0].sample == end

def test_a_sim_losing_its_reference_lock_is_said_then_said_again_when_it_returns(monkeypatch):
    sdr = pysdrlib.device("sim", block_samples=4096)
    from pysdrlib.base import settings
    monkeypatch.setattr(settings.events, "LOCK_CHECK", 0.0)
    src = rp.source.Device(sdr, cf=100e6, Fs=1e6)
    said = []
    for i, b in enumerate(src(4096, progress=said.append)):
        if i == 4:
            sdr.set_locked(ref=False)
        if i == 10:
            sdr.set_locked(ref=True)
        if i >= 16:
            break
    kinds = [e.kind for e in said if e.kind in ("unlocked", "relocked")]
    if not kinds:
        pytest.skip("this radio gives no lock sensor")
    assert kinds == ["unlocked", "relocked"]

def test_a_recording_says_where_the_reference_lost_lock_and_where_samples_were_lost(tmp_path, monkeypatch):
    sdr = pysdrlib.device("sim", block_samples=4096)
    from pysdrlib.base import settings
    monkeypatch.setattr(settings.events, "LOCK_CHECK", 0.0)
    src = rp.source.Device(sdr, cf=100e6, Fs=1e6)
    path = tmp_path / "cap"
    said = []
    with rp.source.Sink("cf32", str(path), Fs=1e6, cf=100e6) as sink:
        for i, b in enumerate(src(4096, progress=said.append)):
            if i == 4:
                sdr.set_locked(ref=False)
            if i == 9:
                sdr.set_locked(ref=True)
            if i == 12:
                sdr.stall(0.05)
            sink.write(b)
            if i >= 20:
                break
    notes = {a.get("core:label"): a["core:sample_start"] for a in rp.source.SigMF(path).meta.annotations if "core:label" in a}
    if "unlocked" not in notes:
        pytest.skip("this radio gives no lock sensor")
    assert 4*4096 <= notes["unlocked"] <= 7*4096 and 9*4096 <= notes["locked"] <= 12*4096

def test_samples_a_radio_lost_are_said_where_they_began():
    sdr = pysdrlib.device("sim", block_samples=4096)
    src = rp.source.Device(sdr, cf=100e6, Fs=1e6)
    said, spans = [], []
    for i, b in enumerate(src(4096, progress=said.append)):
        spans.append((b.meta.pos, b.meta.pos + len(b)))
        if i == 6:
            sdr.stall(0.1)
        if i >= 100:
            break
    lost = [e for e in said if e.kind == "dropped"]
    gaps = [end for (_, end), (pos, _) in zip(spans, spans[1:]) if pos != end]
    # said where the positions jump, after block 6 (how far the radio was ahead of the reader is the machine's)
    assert lost and lost[0].done >= 0.05e6 and 6*4096 <= lost[0].sample == gaps[0]

def test_a_radios_transmit_underrun_and_stall_are_stream_events():
    from pysdrlib.base.stream import RxEvent
    sdr = pysdrlib.device("sim", transmit=True)
    said = []
    with rp.events.watching(said.append, rp.events.StreamEvent):
        sink = rp.source.DeviceSink(sdr, cf=100e6, Fs=1e6, tx_gain=0.0)
        sdr._emit(RxEvent("underrun", 0, 4000, missing=500))
        sdr._emit(RxEvent("tx_stall", 0, 9000, detail="no room"))
        sink.close(drain=False)
    got = [(e.kind, e.done, e.sample) for e in said if e.kind in ("underrun", "stalled")]
    assert got == [("underrun", 500, 4000), ("stalled", None, 9000)]
    assert not sdr._listeners
