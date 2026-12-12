"""Taking a signal apart by hand: read a demodulated signal as bits, erase what is not the signal, name the fields

    python examples/by_hand.py

What the workbench's Slicer, span tools and Table do (`rpps serve`), as the library calls they are. A 2-FSK signal, 10 kBd,
sends frames of a start byte, a counter and two random bytes, with a burst of another transmitter across a few of them:

 1. `analysis.modulation.slicer` reads the demodulated signal as a person does off a plot: a threshold, the samples a bit
    and where in them each bit is decided, each found where not said. `slicer.steps` are the steps that give the same
    bits, so that a profile keeps them.
 2. `Chain.erase` mutes (or deletes) a span of samples as a step, in front of the steps that read them.
 3. `Chain.label` names the bits of frames and reads each by those names, a header saved with the profile.
"""
import numpy as np

import rpps as rp
from rpps.analysis.chain import Chain
from rpps.analysis.modulation import slicer

Fs, sps, rng = 250e3, 25, np.random.default_rng(3)

# frames: 0xAA, a counter, two random bytes, as bits, then 2-FSK at +-20 kHz, 25 samples a bit
frames = [np.unpackbits(np.array([0xAA, i, *rng.integers(0, 256, 2)], np.uint8)) for i in range(30)]
bits = np.concatenate(frames)
phase = 2*np.pi*np.cumsum(np.repeat(np.where(bits, 1, -1)*20e3, sps))/Fs
x = 0.5*np.exp(1j*phase) + 0.02*(rng.standard_normal(len(phase)) + 1j*rng.standard_normal(len(phase)))
glitch = slice(9*32*sps, 10*32*sps + 40)                      # (another transmitter, across frames 9 and 10)
x[glitch] = 2.0*np.exp(2j*np.pi*0.3*np.arange(len(x[glitch])))
x = x.astype(np.complex64)

with Chain(x, "samples", Fs=Fs, sps=sps) as chain:
    # 1. the frequency of the signal, read as bits (a glitch spoils the levels: this is read before it)
    trace = slicer.trace(x, "frequency", Fs)
    h = slicer.index(trace[:glitch.start], sps, Fs)                          # (the tones' distance over the bit rate: 40 kHz / 10 kBd)
    assert abs(h - 4.0) < 0.3
    chain.add({"wave": "fm", "sps": sps, "h": round(h, 4)})
    soft = chain.layers[-1]["data"]
    read = slicer.slice(soft[:glitch.start], sps)             # (the stretch before the other transmitter: it would be the levels)
    assert abs(read.threshold) < 0.2 and read.opening > 0.7   # (two levels about 0: one in each direction)
    n = len(read.bits) - 2
    best = max(range(3), key=lambda j: (read.bits[j:n] == bits[:n - j]).mean())
    assert (read.bits[best:n] == bits[:n - best]).all()

    # 2. mute the span that is not the signal: a step, after the samples it is of and before the demodulator
    chain.remove(0)
    said = chain.erase(0, [(glitch.start, glitch.stop)])
    assert said == "muted 1 span" and chain.steps[0]["signal"] == "erase"
    chain.add({"wave": "fm", "sps": sps, "h": round(h, 4)})

    # the steps that read the bits, for a profile: they give what the slicer showed (a high level is a 1)
    chain.add(*slicer.steps(sps, read.offset % sps, read.threshold))
    got = chain.layers[-1]["data"]
    assert got.dtype == np.uint8 and len(got) > 0.9*len(bits)

    # 3. the frames are 32 bits, found by where they start: 0xAA, then the fields named
    start = int(np.argmax([(got[k:k + 8] == np.unpackbits(np.array([0xAA], np.uint8))).all() for k in range(64)]))
    with Chain(got[start:], "bits") as framed:
        said = framed.label(0, [{"name": "start", "start": 0, "bits": 8, "type": "constant"},
                                {"name": "count", "start": 8, "bits": 8, "type": "counter"}], 32)
        assert said.startswith("named 2 fields")
        messages = framed.layers[-1]["messages"]
        assert [m["fields"]["count"] for m in messages[:5]] == [0, 1, 2, 3, 4]    # (read by its name)
        ok = [m["fields"]["start"] == 0xAA for m in messages]
        assert sum(ok) >= 28 and not ok[9]                                         # (but the frame the glitch covered)
print("read", len(got), "bits; the fields of", len(messages), "frames named")
