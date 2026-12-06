"""Sources and sinks beyond files and radios: sockets, SigMF recordings, WAV input"""
import json
import pickle
import socket
import threading

import numpy as np
import pytest

import rpps as rp

pytest.importorskip("pysdrlib")

def _tone(n=10000):
    return (0.5*np.exp(2j*np.pi*0.01*np.arange(n))).astype(np.complex64)

@pytest.mark.parametrize("kind", ["file", "sigmf"])
def test_a_pickled_source_reads_on_from_where_it_was(tmp_path, kind):
    """As a spawned process gets it (profile(jobs=)): the same position, even from an open file, and no samples inside"""
    x = _tone()
    with rp.source.Sink("cf32", tmp_path/"rec.sigmf", Fs=2e6) as s:
        s.write(x)
    if kind == "file":
        src = rp.source.File("cf32", tmp_path/"rec.sigmf-data", Fs=2e6)
        src.open()
        src.seek(1000)
    else:
        src = rp.source.SigMF(tmp_path/"rec")
    saved = pickle.dumps(src)
    assert len(saved) < x.nbytes//4
    again = pickle.loads(saved)
    start = 1000 if kind == "file" else 0
    assert again.Fs == 2e6 and np.array_equal(again.peek(100, 50), x[50:150])
    if kind == "file":
        assert again.cur_samp == start
    assert np.array_equal(np.concatenate([b.data for b in again(4096)]), x[start:])
    again.close()
    src.close()

@pytest.mark.parametrize("datatype", ["cf32_le", "ci16_le", "ci8", "cu8", "rf32_be"])
def test_sigmf_round_trip(tmp_path, datatype):
    x = _tone()
    if datatype.startswith("r"):
        x = x.real.copy()
    with rp.source.Sink(datatype, tmp_path/"rec.sigmf", Fs=2e6, cf=915e6) as s:
        s.annotate(start=10, label="a")
        for i in range(0, len(x), 3000):
            s.write(x[i:i + 3000])
    meta = json.loads((tmp_path/"rec.sigmf-meta").read_text())
    assert meta["global"]["core:datatype"] == datatype
    src = rp.source.SigMF(tmp_path/"rec.sigmf-data")
    assert (src.Fs, src.cf, len(src)) == (2e6, 915e6, len(x)) and src.annotations[0]["core:label"] == "a"
    blocks = list(src(4096))
    y = np.concatenate([b.data for b in blocks])
    tol = 1e-6 if "f" in datatype else (2/127 if "8" in datatype else 1e-4)
    assert np.allclose(y, x, atol=tol) and blocks[-1].flush and blocks[0].Fs == 2e6

@pytest.mark.parametrize("datatype", ["cf64_le", "ci16_le"])
def test_sigmf_closes_its_file(tmp_path, datatype):
    """`with` closes the data file (Windows can't delete or replace an open one), and reading after close opens it
    again"""
    x = _tone()
    with rp.source.Sink(datatype, tmp_path/"rec.sigmf", Fs=2e6) as s:
        s.write(x)
    with rp.source.SigMF(tmp_path/"rec") as src:
        blocks = list(src(4096))
    assert not src._f.is_open
    again = np.concatenate([b.data for b in src(4096)])
    assert np.allclose(again, np.concatenate([b.data for b in blocks]))
    src.close()
    (tmp_path/"rec.sigmf-data").unlink() # refused on Windows while open
    with rp.source.Sink(datatype, tmp_path/"rec.sigmf", Fs=2e6) as s: # and so is replacing it
        s.write(x[:100])
    with rp.source.SigMF(tmp_path/"rec") as src:
        assert len(src) == 100

def test_sigmf_rejects_unknown_datatypes(tmp_path):
    (tmp_path/"rec.sigmf-meta").write_text(json.dumps({"global": {"core:datatype": "cq16"}, "captures": []}))
    with pytest.raises(ValueError, match="cq16"):
        rp.source.SigMF(tmp_path/"rec")

def test_wav_in_mono_and_iq(tmp_path):
    a = np.sin(2*np.pi*440*np.arange(4800)/48000)*0.5
    rp.source.write_wav(tmp_path/"a.wav", a, 48000)
    src = rp.source.Wav(tmp_path/"a.wav")
    y = np.concatenate([b.data for b in src(1000)])
    assert src.Fs == 48000 and not src.iq and np.allclose(y, a, atol=1e-4)
    iq = _tone(4800)
    rp.source.write_wav(tmp_path/"iq.wav", np.stack((iq.real, iq.imag), axis=1), 96000)
    y = np.concatenate([b.data for b in rp.source.Wav(tmp_path/"iq.wav")(700)])
    assert np.allclose(y, iq, atol=1e-4)

def test_socket_whole_samples_whatever_the_cut():
    x = _tone(5000)
    src = rp.source.Socket("cf32", "udp://127.0.0.1:0", Fs=1e6)
    raw, left, got = x.tobytes(), b"", []
    for a, b in zip((0, 3, 1004, 1011, 5107), (3, 1004, 1011, 5107, len(raw))):
        y, left = src.decode(left + raw[a:b])
        got.append(y)
    assert np.array_equal(np.concatenate(got), x) and left == b""

def test_udp_source_ends_on_silence():
    src = rp.source.Socket("ci8t", "udp://127.0.0.1:0", Fs=1e6, timeout=0.5)
    s = src._open()
    port = s.getsockname()[1]
    s.close()
    src = rp.source.Socket("ci8t", f"udp://127.0.0.1:{port}", Fs=1e6, timeout=0.5)
    raw = (np.round(_tone(2000).view(np.float32)*127)).astype(np.int8).tobytes()
    def send():
        import time
        time.sleep(0.2)
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for i in range(0, len(raw), 1000):
            tx.sendto(raw[i:i + 1000], ("127.0.0.1", port))
        tx.close()
    threading.Thread(target=send, daemon=True).start()
    y = np.concatenate([b.data for b in src(512)])
    assert len(y) == 2000 and np.allclose(y, _tone(2000), atol=2/127)

def test_sigmf_samples_count_from_the_files_first(tmp_path):
    """A recording split over files (`core:offset`): captures and annotations number samples across all of them"""
    tone = np.arange(100, dtype=np.complex64)
    tone.tofile(tmp_path/"part.sigmf-data")
    meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": 1e6, "core:offset": 1000},
            "captures": [{"core:sample_start": 0, "core:frequency": 1e6},
                         {"core:sample_start": 900, "core:frequency": 2e6},
                         {"core:sample_start": 1050, "core:frequency": 3e6}],
            "annotations": [{"core:sample_start": 10, "core:sample_count": 5, "core:label": "before"},
                            {"core:sample_start": 990, "core:sample_count": 30, "core:label": "across"},
                            {"core:sample_start": 1040, "core:label": "within"}]}
    (tmp_path/"part.sigmf-meta").write_text(json.dumps(meta))
    with rp.source.SigMF(tmp_path/"part") as src:
        assert (src.cf, len(src)) == (2e6, 100) and np.array_equal(src.peek(100), tone)
        assert src.captures == [(0, 2e6), (50, 3e6)]
        assert [(a["core:label"], a["core:sample_start"], a.get("core:sample_count")) for a in src.annotations] == [
            ("across", 0, 20), ("within", 40, None)]

def test_bad_urls():
    with pytest.raises(ValueError):
        rp.source.Socket("cf32", "http://x:1")
    with pytest.raises(ValueError, match="tcpiq://"):
        rp.source.Socket("cf32", "tcp://x:1")

def test_an_old_pysdrlib_is_refused_by_name(monkeypatch):
    """A source refuses a pysdrlib older than it needs with the version and the fix, rather than giving samples """
    pysdrlib = pytest.importorskip("pysdrlib")
    monkeypatch.setattr(pysdrlib, "__version__", "0.7.0")
    with pytest.raises(ImportError, match=r"pysdrlib >= 0\.8\.0, this is 0\.7\.0"):
        rp.source.formats.get("cf32")

def test_a_sigmf_recording_says_what_its_blocks_did(tmp_path):
    """Rate and frequency from the blocks, a capture at a retune, a note where samples are missing"""
    x = _tone(100)
    s = rp.Data(x, Fs=2e6, cf=915e6)
    lost = rp.Data(x, Fs=2e6, cf=915e6, stream=s.meta.stream)
    lost.meta.pos = 150 # 50 samples after the first block's end
    retuned = rp.Data(x, Fs=2e6, cf=920e6, stream=s.meta.stream)
    retuned.meta.pos = 250
    path = tmp_path/"rec.sigmf"
    with rp.source.Sink("cf32", path) as sink:
        for block in (s, lost, retuned):
            sink.write(block)
    meta = json.loads((tmp_path/"rec.sigmf-meta").read_text())
    assert meta["global"]["core:sample_rate"] == 2e6
    assert [(c["core:sample_start"], c.get("core:frequency")) for c in meta["captures"]] == [(0, 915e6), (200, 920e6)]
    assert meta["captures"][0]["core:datetime"]
    assert [(a["core:sample_start"], a["core:comment"]) for a in meta["annotations"]] == [(100, "50 samples missing before")]
    src = rp.source.SigMF(path)
    assert (src.Fs, src.cf, len(src)) == (2e6, 915e6, 300)
    src.close()

def test_a_recording_has_one_sample_rate(tmp_path):
    with rp.source.Sink("cf32", tmp_path/"rec.sigmf") as sink:
        sink.write(rp.Data(_tone(100), Fs=2e6))
        with pytest.raises(ValueError, match="one sample rate"):
            sink.write(rp.Data(_tone(100), Fs=1e6))

def test_a_recording_stored_with_digital_gain_reads_at_the_level_received(tmp_path):
    x = _tone(1000)*0.01
    with rp.source.Sink("ci8t", tmp_path/"weak.sigmf", Fs=1e6, digital_gain=50.0) as s:
        s.write(x)
    with rp.source.SigMF(tmp_path/"weak") as src:
        assert np.allclose(src.peek(1000), x, atol=1/127/50*2)

def test_a_files_format_from_its_extension(tmp_path):
    x = _tone(1000)
    with rp.source.Sink(None, tmp_path/"a.cs16") as s:
        s.write(x)
    src = rp.source.File(None, tmp_path/"a.cs16")
    assert src.fmt.name == "ci16t" and np.allclose(src.peek(1000), x, atol=1e-4)

def test_a_format_names_its_own_files_too():
    # (pysdrlib's extensions are the common names, .cs16: its own formats' names, what a recorder writes, are read as well)
    for name in ("ci8t", "ci16t", "cf32", "cui8"):
        assert rp.source.formats.of(f"capture_2026.{name}").name == name
    assert rp.source.formats.of("capture.cs8").name == "ci8t" and rp.source.formats.of("capture.bin").name == "cf32"
    assert rp.source.formats.of("capture.ci8t", "cf32").name == "cf32" # (--fmt wins)

def test_socket_centres_unsigned_samples():
    x = _tone(1000)
    raw = (np.round(x.view(np.float32)*127.5 + 127.5)).astype(np.uint8).tobytes()
    y, _ = rp.source.Socket("cui8", "udp://127.0.0.1:0", Fs=1e6).decode(raw)
    assert np.allclose(y, x, atol=2/127)

def test_device_finds_its_gain_and_takes_what_was_discovered():
    import pysdrlib
    sdr = pysdrlib.device("sim", realtime=False)
    sdr.open()
    try:
        next(iter(rp.source.Device(sdr, cf=1e8, Fs=1e6, rx_gain="auto")(4096)))
        assert 0.0 <= sdr.get_rx_gain() <= 1.0 and not sdr.state["rx"]
        sdr.start_rx()
        blk = next(iter(rp.source.Device(sdr, cf=1.2e8, Fs=1e6)(4096)))
        assert blk.cf == 1.2e8 and sdr.state["rx"] # the caller's stream is left running
    finally:
        sdr.close()
    found = next(d for d in pysdrlib.find("sim", virtual=True))
    src = rp.source.Device(found, cf=1e8, Fs=1e6)
    assert src.sdr.state["open"]
    src.close()

def test_sigmf_sink_description_and_frequency_edges(tmp_path):
    pytest.importorskip("pysdrlib")
    with rp.source.Sink("cf32", tmp_path/"d.sigmf", Fs=2e6, cf=100e6, description="roof", extra={"core:author": "me"}) as sink:
        sink.write(np.zeros(100, np.complex64))
        sink.annotate(label="a", start=0, count=10, freq=(99.9e6, 100.1e6))
    src = rp.source.SigMF(tmp_path/"d.sigmf")
    assert src.meta.description == "roof"
    note = src.annotations[0]
    assert (note["core:freq_lower_edge"], note["core:freq_upper_edge"]) == (99.9e6, 100.1e6)
    src.close()

def test_a_replayed_recording_ends_with_a_flush(tmp_path):
    pysdrlib = pytest.importorskip("pysdrlib")
    np.zeros(10000, np.complex64).tofile(tmp_path/"a.cf32")
    sdr = pysdrlib.open("file", path=str(tmp_path/"a.cf32"), rate=1e6, realtime=False)
    got = [(len(b), b.flush) for b in rp.source.Device(sdr)(4096)]
    sdr.close()
    assert got == [(4096, False), (4096, False), (1808, False), (0, True)]


def test_program_name_is_the_command_or_script(monkeypatch):
    """What a pysdrlib server shows for this program: the rpps command or the script, not `__main__`"""
    import sys
    from rpps.source.source import program_name
    for argv, want in ((["/x/src/rpps/__main__.py", "rx", "p"], "rpps rx"), (["/x/src/rpps/__main__.py", "-h"], "rpps"),
                       (["projects/atsc/atsc_monitor.py", "--radio", "b210"], "rpps atsc_monitor"), (["-c"], "rpps"),
                       (["/usr/bin/rpps", "rx"], "rpps")):
        monkeypatch.setattr(sys, "argv", argv)
        assert program_name() == want
