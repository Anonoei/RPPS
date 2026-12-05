"""Channel occupancy of one capture: which narrowband channels are active, how often, and which are probably HackRF spurs

    python projects/spectrum/channel_watch.py data/avi/avi_125.cf32 --fs 8M --cf 125M --lo 121M --hi 129M          # a saved cf32 capture
    python projects/spectrum/channel_watch.py --tune 163M --fs 4M --seconds 30 --gain 0.67 --keep data/ais/ais_163.cf32
    python projects/spectrum/channel_watch.py data/ais/ais_163.cf32 --fs 4M --cf 163M --at 161.975M 162.025M 162.55M   # duty at named frequencies only

Spectrogram with `--bin` kHz channels and `--frame` ms frames; a frame is *active* in a channel when it is more than `--thresh` dB above the capture's median. Per channel: duty (share of
active frames) and the strongest excess. Adjacent channels are merged. `spur?` marks lines within 3 kHz of a whole MHz: the HackRF's own spurs sit on multiples of its sample and clock
rates, while a real transmitter is a clock-error away (about +15 ppm, so +2 kHz at 140 MHz) from its nominal frequency. Combs of evenly spaced 100 %-duty lines (2.35 MHz apart at 20 MS/s, 0.6 MHz at
8 MS/s) are an artifact whose spacing changes with the sample rate; change the sample rate and see which lines move. Pick the gain first with gain_search.py.
For the details of one bursty signal use burst_tones.py. Meant to be upstreamed into RPPS.
"""
import argparse
import sys
import time

import numpy as np

import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import _paths  # noqa: E402,F401
import capture_file  # noqa: E402
from quantities import db, khz, mhz, milliseconds, seconds  # noqa: E402
import radio_io


def spectrogram(x, fs, cf, bin_hz, frame_s):
    """(freqs Hz, power array (frames, bins)): FFT size fs/bin_hz, averaged to frame_s frames"""
    nfft = int(round(fs/bin_hz)); n = len(x)//nfft
    X = x[:n*nfft].reshape(n, nfft)*np.hanning(nfft)
    P = np.abs(np.fft.fftshift(np.fft.fft(X, axis=1), axes=1))**2
    per = max(1, int(frame_s*fs/nfft)); m = n//per
    return cf + np.fft.fftshift(np.fft.fftfreq(nfft, 1/fs)), P[:m*per].reshape(m, per, nfft).mean(1)


def channels(x, fs, cf, lo, hi, bin_hz=12.5e3, frame_s=0.01, thresh=8.0, min_duty=0.005, min_peak=14.0, dc_hz=100e3):
    """Active channels: list of dicts(freq MHz, duty, peak dB, width kHz, spur)"""
    f, P = spectrogram(x, fs, cf, bin_hz, frame_s)
    ex = 10*np.log10(P + 1e-20); ex -= np.median(ex)
    duty = (ex > thresh).mean(0); peak = ex.max(0)
    sel = np.where((abs(f - cf) > dc_hz) & (f >= lo) & (f <= hi) & ((duty >= min_duty) | (peak >= min_peak)))[0]
    out = []; i = 0
    while i < len(sel):
        j = i
        while j + 1 < len(sel) and sel[j + 1] - sel[j] <= 2:
            j += 1
        b = sel[i:j + 1]; k = b[np.argmax(peak[b])]
        at = f[k]/1e6
        out.append(dict(freq=at, duty=float(duty[b].max()), peak=float(peak[b].max()), width=len(b)*bin_hz/1e3, spur=abs(at - round(at)) < 0.003))
        i = j + 1
    return out, f, ex


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", help="cf32 capture (omit with --tune)")
    ap.add_argument("--fs", type=mhz, required=True, help="sample rate [samples/s, as 8M]")
    ap.add_argument("--cf", type=mhz, help="capture centre [Hz, as 409M] (file mode)")
    ap.add_argument("--tune", type=mhz, help="capture live at this centre [Hz, as 409M]")
    ap.add_argument("--seconds", type=seconds, default=10.0)
    radio_io.add_gain_arg(ap, 0.67)
    ap.add_argument("--keep", help="save the live capture here (cf32)")
    ap.add_argument("--lo", type=mhz, help="lowest frequency to list [Hz, as 409M] (default: whole capture)")
    ap.add_argument("--hi", type=mhz)
    ap.add_argument("--bin", type=khz, default=12.5, help="channel width [Hz, as 12.5k]")
    ap.add_argument("--frame", type=milliseconds, default=10.0, help="frame length [ms]")
    ap.add_argument("--thresh", type=db, default=8.0, help="active when this many dB over the median")
    ap.add_argument("--min-duty", type=float, default=0.005)
    ap.add_argument("--at", type=mhz, nargs="+", help="report duty only at these frequencies [Hz, as 409M] (+-10 kHz)")
    a = ap.parse_args(argv)
    fs = a.fs*1e6
    if a.tune is not None:
        cf = a.tune*1e6
        sdr = radio_io.open_radio(cf=cf, fs=fs); radio_io.set_gain(sdr, a.gain); sdr.start_rx(); time.sleep(0.2)
        try:
            x = radio_io.grab(sdr, int(fs*a.seconds))
        finally:
            sdr.close()
        print(f"captured {a.seconds:g} s at {a.tune:g} MHz, {a.fs:g} MS/s, clipped {radio_io.clipped(x):.1e}")
        if a.keep:
            capture_file.save(a.keep, x, fs, cf)
    else:
        if not a.file or a.cf is None:
            ap.error("file mode needs FILE and --cf")
        cf = a.cf*1e6; x = capture_file.load(a.file)
    x = x.astype(np.complex64)
    lo = (a.lo if a.lo is not None else cf/1e6 - a.fs/2)*1e6; hi = (a.hi if a.hi is not None else cf/1e6 + a.fs/2)*1e6
    chs, f, ex = channels(x, fs, cf, lo, hi, a.bin*1e3, a.frame/1e3, a.thresh, a.min_duty)
    if a.at:
        for at in a.at:
            j = np.argmin(abs(f - at*1e6)); w = ex[:, max(0, j - 1):j + 2].max(1)
            print(f"{at:9.4f} MHz: median {np.median(w):+5.1f} dB, p99 {np.percentile(w, 99):+5.1f}, max {w.max():+5.1f}, active {100*(w > a.thresh).mean():5.2f}% of frames")
        return chs
    print(f"{len(chs)} active channels ({a.bin:g} kHz, {a.frame:g} ms frames, > {a.thresh:g} dB over median):")
    for c in chs:
        print(f"  {c['freq']:9.4f} MHz  duty {100*c['duty']:5.1f}%  peak +{c['peak']:4.1f} dB  width {c['width']:5.1f} kHz" + ("  spur? (whole MHz)" if c["spur"] else ""))
    return chs


if __name__ == "__main__":
    main()
