"""The spectrum `rpps extcap` records in the capture, for Wireshark's I/O Graph

`Spectrum` is called with each block `rx` and `monitor` receive (and the capture's PcapSink), and writes the interface
`rpps:sweep` (USER1), which RPPS's dissector (`rpps wireshark --install`) shows as fields. Wireshark's I/O Graph has only
time for an x axis, so a spectrum is laid on it as a sweep: 128 packets a millisecond apart, a packet a bin, low frequency
first (`rpps.spectrum.bin_level` at a 1 ms interval draws one spectrum across each 128 ms), four times a second.
"""
import struct
import time
import numpy as np
from rpps._sentinel import SENTINEL
from . import settings

USER1 = 148
SWEEP = ">4sBBHHdb" # a sweep's packet: magic "RPSB", version, flags, index, bins, frequency, level

class Spectrum:
    """The spectrum of what is received: called with each block and the capture's PcapSink (or None)

    Written to the capture as the interface rpps:sweep: every `every` seconds of the stream, the block's spectrum (`bins` bins
    averaged, relative to full scale) cut to `sweep_bins` int8 dB levels (the strongest of each group), a packet each, 1 ms apart"""
    def __init__(self, bins=SENTINEL, every=SENTINEL, wall=False, sweep_bins=SENTINEL):
        st = settings.extcap_spectrum
        pick = lambda v, default: default if v is SENTINEL else v
        self.bins, self.every, self.sweep_bins = pick(bins, st.BINS), pick(every, st.EVERY), pick(sweep_bins, st.SWEEP_BINS)
        self.wall, self.cf, self.fs = wall, 0.0, 0.0
        self.window = np.hanning(self.bins).astype(np.float32)
        self._written = -1e9

    def row(self, x):
        """int8 dB bins of complex samples x: the segments of `bins` averaged, low to high frequency (None: too few)"""
        n, k = self.bins, len(x) // self.bins
        if k == 0:
            return None
        seg = np.asarray(x[:k*n]).reshape(k, n).astype(np.complex64) * self.window
        psd = (np.abs(np.fft.fft(seg, axis=1)) ** 2).mean(axis=0) / self.window.sum() ** 2 # (a tone of amplitude 1 is 0 dB)
        db = 10 * np.log10(np.fft.fftshift(psd) + 1e-20)
        return np.clip(np.round(db), -128, 127).astype(np.int8)

    def __call__(self, block, sink):
        meta = block.meta
        t = meta.pos / meta.Fs
        if sink is None or t - self._written < self.every:
            return
        row = self.row(block.data)
        if row is None:
            return
        self._written = t
        self.cf, self.fs = float(meta.cf), float(meta.Fs)
        stamp = time.time() if self.wall else t
        for i, packet in enumerate(self.sweep(row)):
            sink.raw("rpps:sweep", USER1, packet, stamp + i*1e-3,
                     description="RPPS spectrum, a packet a bin, 1 ms apart: I/O graph rpps.spectrum.bin_level")

    def sweep(self, row):
        """The packets of one sweep: the row cut to `sweep_bins` (the strongest of each group), a packet a bin"""
        low = row.reshape(self.sweep_bins, -1).max(axis=1)
        n = self.sweep_bins
        return [struct.pack(SWEEP, b"RPSB", 1, 0, i, n, self.cf + (i - n/2 + 0.5) * self.fs / n, int(low[i])) for i in range(n)]
