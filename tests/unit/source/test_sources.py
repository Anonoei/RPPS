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
    with rp.source.SigMFSink(tmp_path/"rec", Fs=2e6, datatype="cf32_le") as s:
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
    with rp.source.SigMFSink(tmp_path/"rec", Fs=2e6, cf=915e6, datatype=datatype, annotations=[{"core:sample_start": 10, "core:label": "a"}]) as s:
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
def test_sigmf_closes_its_mapping(tmp_path, datatype):
    """`with` unmaps the data file (Windows can't delete or replace a mapped file); the blocks are copies, not views of
    the mapping, and reading after close maps it again"""
    x = _tone()
    with rp.source.SigMFSink(tmp_path/"rec", Fs=2e6, datatype=datatype) as s:
        s.write(x)
    with rp.source.SigMF(tmp_path/"rec") as src:
        blocks = list(src(4096))
        assert not any(np.shares_memory(b.data, src._map) for b in blocks)
    assert src._map is None
    again = np.concatenate([b.data for b in src(4096)])
    assert np.allclose(again, np.concatenate([b.data for b in blocks]))
    src.close()
    (tmp_path/"rec.sigmf-data").unlink() # refused on Windows while mapped
    with rp.source.SigMFSink(tmp_path/"rec", Fs=2e6, datatype=datatype) as s: # and so is replacing it
        s.write(x[:100])
    with rp.source.SigMF(tmp_path/"rec") as src:
        assert len(src) == 100

def test_sigmf_rejects_unknown_datatypes():
    with pytest.raises(ValueError):
        rp.source.sigmf.dtype_of("cq16")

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

def _serve_tcp(payload, cuts):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    def run():
        c, _ = srv.accept()
        i = 0
        for n in cuts: # odd chunk sizes: samples split across sends
            c.sendall(payload[i:i + n])
            i += n
        c.sendall(payload[i:])
        c.close()
        srv.close()
    threading.Thread(target=run, daemon=True).start()
    return srv.getsockname()[1]

def test_tcp_source_whole_samples_whatever_the_cut():
    x = _tone(5000)
    port = _serve_tcp(x.tobytes(), [3, 1001, 7, 4096])
    blocks = list(rp.source.Socket("cf32", f"tcp://127.0.0.1:{port}", Fs=1e6)(1024))
    y = np.concatenate([b.data for b in blocks])
    assert np.array_equal(y, x) and [len(b) for b in blocks[:-1]] == [1024]*4 and blocks[-1].flush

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
        assert [(c["core:sample_start"], c["core:frequency"]) for c in src.captures] == [(0, 2e6), (50, 3e6)]
        assert [(a["core:label"], a["core:sample_start"], a.get("core:sample_count")) for a in src.annotations] == [
            ("across", 0, 20), ("within", 40, None)]

def test_bad_urls():
    with pytest.raises(ValueError):
        rp.source.Socket("cf32", "http://x:1")

def test_an_old_pysdrlib_is_refused_by_name(monkeypatch):
    """A source refuses a pysdrlib older than it needs with the version and the fix, rather than giving samples (before
    0.5, "cf32" named two float16s: files read as noise)"""
    pysdrlib = pytest.importorskip("pysdrlib")
    monkeypatch.setattr(pysdrlib, "__version__", "0.5.2")
    with pytest.raises(ImportError, match=r"pysdrlib >= 0\.6, this is 0\.5\.2"):
        rp.source.formats.get("cf32")

@pytest.mark.parametrize("kind", ["Sink", "SigMFSink"])
def test_a_sigmf_recording_says_what_its_blocks_did(tmp_path, kind):
    """Rate and frequency from the blocks, a capture at a retune, a note where samples are missing"""
    x = _tone(100)
    s = rp.Data(x, Fs=2e6, cf=915e6)
    lost = rp.Data(x, Fs=2e6, cf=915e6, stream=s.meta.stream)
    lost.meta.pos = 150 # 50 samples after the first block's end
    retuned = rp.Data(x, Fs=2e6, cf=920e6, stream=s.meta.stream)
    retuned.meta.pos = 250
    path = tmp_path/"rec.sigmf"
    with (rp.source.Sink("cf32", path) if kind == "Sink" else rp.source.SigMFSink(path)) as sink:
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
    with rp.source.SigMFSink(tmp_path/"rec") as sink:
        sink.write(rp.Data(_tone(100), Fs=2e6))
        with pytest.raises(ValueError, match="one sample rate"):
            sink.write(rp.Data(_tone(100), Fs=1e6))
