"""The spectrum `rpps extcap` records in the capture, for Wireshark's live spectrum window (Tools > RPPS live spectrum)

`Spectrum` is called with each block `rx` and `monitor` receive (and the capture's PcapSink, and for `monitor` the signals it
has found), and writes the interface `rpps:sweep` (USER1): four times a second one packet, the spectrum of the block as
`out_bins` (4096) int8 dB levels relative to full scale, low to high frequency, and the signals found, each with where it is, its width and
the profile it was identified as; and as `rpps:status` each line of the monitor's log (a signal appeared, was identified or not
and why, is being received, is gone), a packet whose Info column reads it. RPPS's dissector (`rpps wireshark --install`) shows them and draws the window.
"""
import struct
import time

import numpy as np

from rpps._sentinel import SENTINEL

from . import settings

USER1 = 148
SWEEP = ">4sBBHddH" # a sweep: magic "RPSW", version, flags, bins, center, rate, signals; then `bins` int8 dB levels, then each signal:
STATUS = ">4sBB" # a status line: magic "RPST", version, flags; then the UTF-8 text
SIGNAL = ">ddBBB" # offset [Hz], width [Hz], flags (1: received), id, the profile's length; then the profile's UTF-8 bytes

class Spectrum:
    """The spectrum of what is received: called with each block and the capture's PcapSink (or None)

    Written to the capture as the interface rpps:sweep: every `every` seconds of the stream, the block's spectrum (`bins` bins
    averaged, relative to full scale) cut to `sweep_bins` int8 dB levels (the strongest of each group), a packet each, 1 ms apart"""
    def __init__(self, bins=SENTINEL, every=SENTINEL, wall=False, out_bins=SENTINEL):
        st = settings.extcap_spectrum
        pick = lambda v, default: default if v is SENTINEL else v
        self.bins, self.every, self.out_bins = pick(bins, st.BINS), pick(every, st.EVERY), pick(out_bins, st.OUT_BINS)
        self.wall = wall
        self.window = np.hanning(self.bins).astype(np.float32)
        self._written = -1e9
        self._log = [] # (lines the monitor reported, from whichever thread: written to the capture by the next block)

    def log(self, text):
        """A line of the monitor's status (a signal appeared, was identified or not, is received...): in the capture as rpps:status"""
        self._log.append(text)

    def row(self, x):
        """int8 dB bins of complex samples x: the segments of `bins` averaged, low to high frequency (None: too few)"""
        n, k = self.bins, len(x) // self.bins
        if k == 0:
            return None
        seg = np.asarray(x[:k*n]).reshape(k, n).astype(np.complex64) * self.window
        psd = (np.abs(np.fft.fft(seg, axis=1)) ** 2).mean(axis=0) / self.window.sum() ** 2 # (a tone of amplitude 1 is 0 dB)
        db = 10 * np.log10(np.fft.fftshift(psd) + 1e-20)
        return np.clip(np.round(db), -128, 127).astype(np.int8)

    def __call__(self, block, sink, signals=None):
        meta = block.meta
        t = meta.pos / meta.Fs
        while self._log and sink is not None:
            sink.raw("rpps:status", USER1, struct.pack(STATUS, b"RPST", 1, 0) + self._log.pop(0).encode(),
                     time.time() if self.wall else t, description="RPPS signal status: the monitor's log")
        if sink is None or t - self._written < self.every:
            return
        row = self.row(block.data)
        if row is None:
            return
        self._written = t
        sink.raw("rpps:sweep", USER1, self.packet(row, float(meta.cf), float(meta.Fs), signals or ()), time.time() if self.wall else t,
                 description="RPPS spectrum: Tools > RPPS live spectrum")

    def packet(self, row, cf, fs, signals=()):
        """The packet of one sweep: the row cut to `out_bins` levels (the strongest of each group), then the signals"""
        levels = row.reshape(self.out_bins, -1).max(axis=1).astype(np.int8)
        out = [struct.pack(SWEEP, b"RPSW", 1, 0, self.out_bins, cf, fs, len(signals)), levels.tobytes()]
        for sig in signals:
            name = (sig.get("profile") or "").encode()[:60]
            out.append(struct.pack(SIGNAL, sig["offset"], sig["width"], 1 if sig.get("receiving") else 0, sig["id"] & 0xFF, len(name)) + name)
        return b"".join(out)
