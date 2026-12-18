"""The files a page is given to keep (`GET /download/<kind>`): what the workbench holds (its profile, a layer's bits,
messages, packets and samples, a recording of the work folder's) and what the run shown holds (packets and messages, of
all of it or one signal, and the samples kept of a signal). Each gives (the file's name, its content type, its bytes)"""
import io
import json
import re
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from rpps._compat import StrEnum

from .. import _strings
from ..profile import packets as packets_of
from ..source import PcapSink, Sink
from . import settings

_s = _strings.of(__name__)

class Download(StrEnum):
    PROFILE = "profile"            # ?name=family/mode
    BITS = "bits"                  # ?layer=
    MESSAGES = "messages"          # ?layer=
    PCAP = "pcap"                  # ?layer=
    SAMPLES = "samples"            # ?layer=&first=&stop=
    CAPTURE = "capture"            # ?name= a recording of the work folder's
    RUN_PCAP = "run-pcap"
    RUN_MESSAGES = "run-messages"
    RUN_SIGNALS = "run-signals"
    SIGNAL_PCAP = "signal-pcap"    # ?id=
    SIGNAL_MESSAGES = "signal-messages"
    SIGNAL_SAMPLES = "signal-samples"

BINARY, PCAPNG, ZIP = "application/octet-stream", "application/vnd.tcpdump.pcap", "application/zip"
LINES = "application/jsonl"

def safe(name):
    """A file name made of `name`: nothing a header or a path reads as more than a name"""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._")[:80] or "rpps"

def _limit(size):
    if size > settings.server.DOWNLOAD:
        raise ValueError(_s.mb_too_large_to_download_mb(size=size / 1000000.0, settings_server_download=settings.server.DOWNLOAD / 1000000.0))

def zipped(files):
    """A zip of (name, path or bytes) pairs"""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        total = 0
        for name, f in files:
            data = f if isinstance(f, bytes) else Path(f).read_bytes()
            _limit(total := total + len(data))
            z.writestr(name, data)
    return out.getvalue()

def pcap(named):
    """A pcapng of (interface name or None, packets) pairs, in the order of their times"""
    out = io.BytesIO()
    sink = PcapSink(out)
    rows = sorted(((p, name) for name, packets in named for p in packets), key=lambda r: r[0].time or 0.0)
    if not rows:
        raise ValueError(_s.no_packets_nothing_was_decoded_or())
    for p, name in rows:
        sink.write(p, interface=name)
    return out.getvalue()

def lines(path):
    """The objects of a JSON lines file (a line still being written is left out)"""
    out = []
    with open(path, "rb") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict):
                out.append(obj)
    return out

def recording(path, name):
    """A SigMF recording as a zip of its two files, called `name`"""
    path = Path(path)
    files = [path.with_suffix(s) for s in (".sigmf-meta", ".sigmf-data")]
    if not all(f.is_file() for f in files):
        raise ValueError(_s.no_recording(name=name))
    _limit(sum(f.stat().st_size for f in files))
    return f"{safe(name)}.zip", ZIP, zipped((f.name, f) for f in files)

# ---- the workbench's

def _layer(bench, q):
    layer = int(q.get("layer", -1))
    drawn = bench.drawn()
    layer = layer + len(drawn) if layer < 0 else layer
    if not 0 <= layer < len(drawn):
        raise ValueError(_s.no_such_layer())
    return layer, drawn[layer]

def of_workbench(bench, kind, q):
    stem = safe(bench.path.stem)
    if kind == Download.PROFILE:
        ref = str(q.get("name") or "downloaded/chain")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", ref) or ".." in ref:
            raise ValueError(_s.name_it_family_mode())
        with tempfile.TemporaryDirectory(prefix="rpps-download-") as d:
            files = bench.save(ref, d)
            return f"{safe(ref)}.zip", ZIP, zipped((f.relative_to(d).as_posix(), f) for f in files)
    layer, y = _layer(bench, q)
    stem = f"{stem}-layer{layer}"
    if kind == Download.BITS:
        if y["rep"] != "bits" or not len(y["data"]):
            raise ValueError(_s.this_layer_holds_no_bits())
        return f"{stem}.bits", BINARY, np.packbits(np.asarray(y["data"], np.uint8)).tobytes()
    if kind in (Download.MESSAGES, Download.PCAP):
        if not y["messages"]:
            raise ValueError(_s.this_layer_holds_no_messages())
        if kind == Download.MESSAGES:
            return f"{stem}.jsonl", LINES, "".join(json.dumps(m) + "\n" for m in y["messages"]).encode()
        return f"{stem}.pcapng", PCAPNG, pcap([(None, packets_of(y["messages"]))])
    if kind == Download.SAMPLES:
        if y["rep"] not in ("samples", "symbols"):
            raise ValueError(_s.this_layer_holds_no_samples())
        x = y["data"]
        first = max(0, int(q.get("first", 0)))
        x = x[first:min(len(x), int(q.get("stop", len(x))))]
        if not len(x):
            raise ValueError(_s.no_samples_in_that_span())
        fmt = "cf32" if np.iscomplexobj(x) else "f32"
        _limit(x.nbytes)
        with tempfile.TemporaryDirectory(prefix="rpps-download-") as d:
            path = Path(d)/f"{stem}.sigmf"
            cf = bench.cf if layer == 0 else None
            with Sink(fmt, str(path), Fs=y["Fs"], cf=cf or 0.0) as out:
                out.write(np.ascontiguousarray(x))
            return recording(path.with_suffix(".sigmf-meta"), stem)
    raise ValueError(_s.no_download(kind=kind))

# ---- the run's

def _signal_files(folder, key):
    """The messages.jsonl of signal `key`: one a time it was received under another name"""
    return sorted(folder.path.glob(f"{int(key)}_*/messages.jsonl"))

def of_run(folder, kind, q):
    """folder: the run shown (rpps.ui.folder.Folder)"""
    run = safe(folder.monitor["folder"])
    if kind == Download.RUN_SIGNALS:
        path = folder.path/"signals.json"
        if not path.is_file():
            raise ValueError(_s.no_signals_json_yet())
        return f"{run}-signals.json", "application/json", path.read_bytes()
    if kind in (Download.RUN_PCAP, Download.RUN_MESSAGES):
        found = {int(p.parent.name.split("_")[0]) for p in folder.path.glob("*_*/messages.jsonl") if p.parent.name.split("_")[0].isdigit()}
        keys, name = sorted(found), run
    else:
        keys = [int(q.get("id", -1))]
        name = f"{run}-signal{keys[0]}"
    if kind == Download.SIGNAL_SAMPLES:
        path = folder.capture(keys[0])
        return recording(path.with_suffix(".sigmf-meta"), name)
    files = {k: _signal_files(folder, k) for k in keys}
    _limit(sum(f.stat().st_size for fs in files.values() for f in fs))
    messages = {k: [m for f in fs for m in lines(f)] for k, fs in files.items()}
    if not any(messages.values()):
        raise ValueError(_s.no_messages_were_received() if kind.startswith('run') else _s.no_messages_were_received_of_this_signal())
    if kind in (Download.RUN_MESSAGES, Download.SIGNAL_MESSAGES):
        return f"{name}.jsonl", LINES, "".join(json.dumps({"signal": k, **m}) + "\n" for k, ms in messages.items() for m in ms).encode()
    return f"{name}.pcapng", PCAPNG, pcap((f"signal {k}", packets_of(ms)) for k, ms in messages.items())
