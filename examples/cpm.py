"""Continuous-phase modulation: transmit, a channel, and a soft-output coherent receiver

    python examples/cpm.py

`rp.wave.CPM` turns bits into the constant-envelope signal of a modulation definition (config/cpm: MSK, GMSK, PCM/FM,
SOQPSK, ARTM CPM). The receiver is two stages: `rp.sync.CPMSync` finds the symbol timing and coarse frequency from
blocks of samples, `rp.wave.CPMDemod` tracks the carrier phase block by block and gives one LLR a bit, which a decoder
takes as it takes a demapper's. Both are stages of a stream: the output does not depend on how the input is cut.

This script sends coded SOQPSK-TG (IRIG 106) through noise with an unknown carrier and clock and decodes it, then
loops the MIL-STD-188-181 profile back.
"""
import numpy as np

import rpps as rp

SPS = 8

def channel(x, ebn0, rate, rng, cfo=0.002, phase=2.0):
    """White noise at Eb/N0 (dB, `rate` information bits a symbol), a carrier offset (cycles a symbol) and phase"""
    n = np.arange(len(x))
    y = x*np.exp(1j*(phase + 2*np.pi*cfo*n/SPS))
    sigma = np.sqrt(SPS/rate/2/10**(ebn0/10))
    return (y + sigma*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def main(ebn0=7.0, nbytes=4000):
    rng = np.random.default_rng(0)
    conv = rp.code.load("conv/k7_171_133/1_2")
    data = rng.integers(0, 256, nbytes).astype(np.uint8)
    sent = np.unpackbits(data).astype(bool)

    tx = rp.Data(data, Fs=1e6, flush=True) * conv                   # coded bits, one a symbol: 1 Mbit/s on the air
    x = tx + rp.wave.CPM("soqpsk/irig106", SPS)
    y = rp.Data(channel(x.data, ebn0, 0.5, rng), Fs=SPS*1e6, sps=SPS, flush=True)

    llr = y + rp.sync.CPMSync("soqpsk/irig106") + rp.wave.CPMDemod("soqpsk/irig106")
    llr.data = llr.data[:len(tx)] # (past the last symbol come the pulses' tail)
    coded = llr.data
    got = (llr / conv).as_bits().data[:len(sent)]
    channel_ber = float(np.mean((coded < 0) != tx.as_bits().data[:len(coded)]))
    ber = float(np.mean(got != sent[:len(got)]))
    est = llr.stream.est
    print(f"SOQPSK-TG, Eb/N0 {ebn0:g} dB, K=7 rate 1/2: channel BER {channel_ber:.1e}, decoded BER {ber:.1e} over "
          f"{len(got)} bits")
    print(f"carrier found at {est['cpm_sync']['frequency']:.0f} Hz of {0.002e6:.0f}, fit {est['cpm']['fit']:.2f}")
    assert len(got) >= len(sent) - 64 and ber < 2e-3

    # A profile does the same from its definition, both directions
    p = rp.profile.load("milstd188181/soqpsk")
    bits = rng.integers(0, 2, 20000).astype(bool)
    wave = p.tx()(rp.Data(bits, Fs=4800.0, flush=True))
    back = p.rx()(rp.Data(wave.data, Fs=wave.Fs, sps=wave.sps, flush=True))
    errors = int(np.sum(back.bits()[:len(bits)] != bits))
    print(f"MIL-STD-188-181 profile loopback: {errors} errors in {len(bits)} bits")
    assert errors < 5

if __name__ == "__main__":
    main()
