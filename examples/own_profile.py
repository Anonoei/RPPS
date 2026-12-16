"""Find your own signal in a capture: a profile in your own directory, results as they come

    python examples/own_profile.py

The profile (BPSK, a convolutional code, a line code and HDLC frames) is written to a directory of its own. A blind
search finds the convolutional code on the signal; no shipped profile has just that, so those that hold it and more are
run, and the one whose own check (the HDLC frame check) passes names the signal. `progress` gets each event, and each
signal's profile as soon as it is final.
"""
import json
import tempfile
from pathlib import Path

import numpy as np

import rpps as rp

STEPS = [{"wave": "shape", "pulse": "rrc/0p35", "sps": 4}, {"sync": "timing"},
         {"sync": "carrier", "order": 2, "constellation": "bpsk"}, {"symbol": "constellation", "name": "bpsk"},
         {"sync": "puncture_phase", "conv": "k7_171_133/ccsds_1_2"}, {"code": "conv", "name": "k7_171_133/ccsds_1_2"},
         {"code": "line", "name": "nrzm"}, {"link": "framing", "id": "frame", "name": "hdlc"}]

def capture(frames, rng):
    """The frames sent with the profile, in noise"""
    tx, stream, waves = rp.profile.load("mine/telemetry").tx(), None, []
    for i, f in enumerate(frames):
        d = rp.Data(f, Fs=1e6, sps=1, stream=stream, flush=i == len(frames) - 1)
        stream = d.stream
        waves.append(np.asarray(tx(d).data))
    x = np.concatenate(waves)
    x = x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    return rp.source.Memory(x.astype(np.complex64), Fs=1e6)

def main():
    mine = Path(tempfile.mkdtemp())
    (mine/"profile"/"mine").mkdir(parents=True)
    (mine/"profile"/"mine"/"telemetry.json").write_text(json.dumps(
        {"requires": {"baud": None, "Fs": "baud*4", "bw": "1.35*baud"}, "steps": STEPS}))
    rp.add_config_path(mine)
    assert rp.profile.unreachable("mine/telemetry") is None # a search can name it
    rng = np.random.default_rng(0)
    mem = capture([bytes(rng.integers(0, 256, 100).astype(np.uint8)) for _ in range(400)], rng)

    done = []
    def progress(ev):
        if ev.kind == "done":
            done.append(ev.profile)
            print(ev.profile.text(short=True))
        elif ev.kind != "read":
            print(ev)

    rp.analysis.identify.signals(mem, blind=False, seconds=len(mem.samples)/mem.Fs, progress=progress)
    assert [p.profile_name for p in done] == ["mine/telemetry"]

if __name__ == "__main__":
    main()
