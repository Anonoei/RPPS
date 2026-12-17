"""Files with layers you know, to take apart with `rpps serve <file>`

    python examples/workbench_files.py practice/     # then: rpps serve practice/qpsk_hdlc.cf32 --fs 4M --dest my_config

qpsk_hdlc.cf32: I/Q samples at 4 MS/s: HDLC frames of text, the V.35 scrambler, QPSK at 1 MBd (root raised cosine 0.35),
    800 Hz off centre, with noise.
qpsk_conv.npy: QPSK symbols, one a symbol: random data in the K=7 rate 1/2 convolutional code, a quarter turn off.
rs_scrambled.bin: bits: random data in Reed-Solomon (204, 188) words, then the V.35 scrambler.
hdlc_scrambled.bin: bits: HDLC frames of text, then the V.35 scrambler.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

import rpps as rp

rng = np.random.default_rng(1)
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
out.mkdir(parents=True, exist_ok=True)
scrambler = rp.load("scramble/feedthrough/v35")

def write(name, bits):
    """Packed, the first bit the most significant"""
    np.packbits(bits).tofile(out/name)
    return np.unpackbits(np.fromfile(out/name, np.uint8))

# Reed-Solomon behind a scrambler
data = rng.integers(0, 256, 188*60, dtype=np.uint8)
coded = (rp.Data(data) * rp.load("fec/block/rs/204_188")).data
bits = write("rs_scrambled.bin", np.asarray((rp.Data(coded) * scrambler).data))
found = [h.name for h, _ in rp.analysis.identify.bits(bits)]
assert found == ["feedthrough/v35", "rs/204_188"], found

# HDLC frames behind a scrambler
hdlc = rp.link.load("frame/hdlc")
frames = [f"frame {i:04d}: the quick brown fox jumps over the lazy dog".encode() for i in range(400)]
coded = np.concatenate([(rp.Data(f) * hdlc).data for f in frames])
bits = write("hdlc_scrambled.bin", np.asarray((rp.Data(coded) * scrambler).data))
found = [h.kind for h, _ in rp.analysis.identify.bits(bits)]
assert found == ["scrambler", "hdlc"], found

def noise(n, level):
    return level*(rng.standard_normal(n) + 1j*rng.standard_normal(n))

# Convolutionally coded symbols, a quarter turn off
data = rng.integers(0, 2, 20000).astype(bool)
points = rp.Data(data) * rp.load("fec/conv/k7_171_133/1_2") * rp.symbol.load("qpsk")
symbols = (1j*np.asarray(points.data) + noise(len(points.data), 0.15)).astype(np.complex64)
np.save(out/"qpsk_conv.npy", symbols)
found = rp.analysis.identify.symbols(symbols, "qpsk")
assert found.found and found.name in ("k7_171_133/1_2", "k7_133_171/1_2"), found # (a quarter turn of QPSK swaps the outputs: either)

# I/Q samples: the HDLC frames again, on a QPSK carrier
send = rp.profile.Profile("practice", {"steps": [{"wave": "shape", "pulse": "rrc/0p35", "sps": 4},
                                                  {"symbol": "constellation", "name": "qpsk"}]}).tx()
x = np.asarray(send(rp.Data(bits.astype(bool), sps=1, flush=True)).data)
x = 0.5*x/np.sqrt(np.mean(np.abs(x)**2))*np.exp(2j*np.pi*800/4e6*np.arange(len(x)))
x = (x + noise(len(x), 0.02)).astype(np.complex64)
x.tofile(out/"qpsk_hdlc.cf32")
signal, = rp.analysis.identify.signals(rp.source.Memory(x, Fs=4e6), blind=False)
steps, sps, why = signal.symbol_steps() # what gets from the samples to its symbols
assert why is None and signal.det.mod == "qpsk" and abs(signal.det.baud - 1e6) < 100, signal.text()

print(f"wrote qpsk_hdlc.cf32, qpsk_conv.npy, rs_scrambled.bin and hdlc_scrambled.bin in {out}")
