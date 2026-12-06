"""The spectrum `rpps extcap` records in the capture, for Wireshark's own graphs

`Spectrum` is called with each block `rx` and `monitor` receive (and the capture's PcapSink), and writes two interfaces
(USER1) that RPPS's dissector (`rpps wireshark --install`) shows as fields: `rpps:spectrum`, a row about four times a
second (the peak, the mean and the power of 16 equal slices of the received bandwidth, `rpps.spectrum.b00`..`b15`, each Fs/16 wide, a line each in an I/O Graph), and
`rpps:sweep`, which gives a spectrum a time axis: a packet a bin, a millisecond apart (`rpps.spectrum.bin_level` at a
1 ms interval draws one spectrum across each 128 ms).
"""
import struct
import time
import numpy as np
from rpps._sentinel import SENTINEL
from . import settings

# control commands (Wireshark's extcap_control.h)
USER1 = 148
MAGIC = b"RPSP" # the spectrum row's header: magic, version, flags, bins, centre, rate, peak dB, peak Hz, mean dB; then int8 dB bins
HEADER = ">4sBBHddfdf" # then BANDS int8 band levels
BANDS = 16
SWEEP = ">4sBBHHdb" # a sweep's packet: magic "RPSB", version, flags, index, bins, frequency, level

class Spectrum:
    """The spectrum of what is received: called with each block and the capture's PcapSink (or None)

    Written to the capture as the interface rpps:spectrum, a row of `bins` int8 dB levels (relative to full scale) every
    `every` seconds of the stream, and rpps:sweep (`sweep_bins` packets, 1 ms apart) every `sweep_every` s"""
    def __init__(self, bins=SENTINEL, every=SENTINEL, wall=False, sweep_every=SENTINEL, sweep_bins=SENTINEL):
        st = settings.extcap_spectrum
        pick = lambda v, default: default if v is SENTINEL else v
        self.bins, self.every = pick(bins, st.BINS), pick(every, st.EVERY)
        self.sweep_every, self.sweep_bins = pick(sweep_every, st.SWEEP_EVERY), pick(sweep_bins, st.SWEEP_BINS)
        self.wall, self.cf, self.fs = wall, 0.0, 0.0
        self.window = np.hanning(self.bins).astype(np.float32)
        self._written = self._swept = -1e9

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
        sink.raw("rpps:spectrum", USER1, self.packet(row), stamp, description=f"RPPS spectrum, {self.bins} bins")
        if self.sweep_every and t - self._swept >= self.sweep_every:
            self._swept = t
            for i, packet in enumerate(self.sweep(row)):
                sink.raw("rpps:sweep", USER1, packet, stamp + i*1e-3,
                         description="RPPS spectrum, a packet a bin, 1 ms apart: I/O graph rpps.spectrum.bin_level")

    def packet(self, row):
        peak = int(row.argmax())
        off = (peak - self.bins // 2) * self.fs / self.bins
        head = struct.pack(HEADER, MAGIC, 1, 0, self.bins, self.cf, self.fs, float(row[peak]), self.cf + off,
                           float(row.astype("float32").mean()))
        return head + self.bands(row).tobytes() + row.tobytes()

    def bands(self, row):
        """BANDS int8 levels: the power of each band (its bins' powers added, as dB)"""
        power = (10 ** (row.astype("float64") / 10)).reshape(BANDS, -1).sum(axis=1)
        return np.clip(np.round(10 * np.log10(power + 1e-20)), -128, 127).astype(np.int8)

    def sweep(self, row):
        """The packets of one sweep: the row cut to `sweep_bins` (the strongest of each group), a packet a bin"""
        low = row.reshape(self.sweep_bins, -1).max(axis=1)
        n = self.sweep_bins
        return [struct.pack(SWEEP, b"RPSB", 1, 0, i, n, self.cf + (i - n/2 + 0.5) * self.fs / n, int(low[i])) for i in range(n)]
