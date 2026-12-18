"""The bursts of a capture: found, grouped into systems, and tried

    python examples/bursts.py

`rp.analysis.burst.find(x, Fs)` lists every burst at every frequency (time, frequency, width, SNR, level) in one pass;
`.groups()` joins the bursts of one system (one width, one channel grid, one at a time: a hopper's channels); and
`rp.analysis.burst.trial(group, x)` says what a group is: its modulation and rate, the bits the bursts share, and the
shipped profile that reads them. `rpps bursts capture.sigmf` prints the same.

Here: Z-Wave R3 frames hopping over three channels, and 802.15.4g FSK frames on one, as their profiles transmit them.
"""
import numpy as np

import rpps as rp
from rpps.analysis import burst

Fs, seconds = 4e6, 1.0

def frames(rng, name, count, channels, snr_db, x):
    """`count` frames of profile `name`, each its own transmission, put one after another on `channels` (Hz)"""
    req = rp.profile.info(name).requires
    out = []
    for _ in range(count):
        data = rp.Data(rng.integers(0, 256, 16).astype(np.uint8).tobytes(), Fs=float(req["baud"]), sps=1, flush=True)
        tx = rp.profile.load(name).tx()
        o = tx(data)
        out.append(np.concatenate([np.asarray(p.data).ravel() for p in (o, tx.flush()) if p is not None and len(p)])
                   .astype(np.complex64))
    from fractions import Fraction

    from rpps.signal.sample import resample_poly
    q = Fraction(Fs/req["Fs"]).limit_denominator(1000)
    t = 0.002
    for y in out:
        z = resample_poly(y, q.numerator, q.denominator)
        amp = np.sqrt(10**(snr_db/10)*req["Fs"]/Fs/np.mean(np.abs(z[np.abs(z) > 1e-6])**2))
        a = int(t*Fs)
        if a + len(z) > len(x):
            break
        f = rng.choice(channels)
        x[a:a + len(z)] += (amp*z*np.exp(2j*np.pi*f*np.arange(len(z))/Fs)).astype(np.complex64)
        t += len(z)/Fs + rng.uniform(1e-3, 4e-3)

def main():
    rng = np.random.default_rng(5)
    x = ((rng.standard_normal(int(Fs*seconds)) + 1j*rng.standard_normal(int(Fs*seconds)))*np.sqrt(0.5)).astype(np.complex64)
    frames(rng, "zwave/r3", 40, [-1.2e6, -0.8e6, -0.4e6], 20, x)
    frames(rng, "ieee802154g/fsk", 40, [0.6e6], 20, x)

    inv = burst.find(x, Fs, cf=915e6)
    print(inv)
    groups = inv.groups()
    for g in groups:
        print(" ", g)
        t = burst.trial(g, x)
        print("    ", t)
    hop = [g for g in groups if g.hopping][0]
    one = [g for g in groups if not g.hopping][0]
    assert len(hop.channels) == 3 and abs(hop.spacing - 400e3) < 10e3
    assert len(one.channels) == 1 and abs(one.channels[0] - (915e6 + 0.6e6)) < 40e3
    assert burst.trial(hop, x).named == "zwave/r3"             # by its CRC: 40 of 40
    assert burst.trial(one, x).named == "ieee802154g/fsk"      # by a frame in most bursts (its frames carry no check here)

if __name__ == "__main__":
    main()
