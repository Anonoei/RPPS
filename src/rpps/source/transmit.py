"""Transmitting with a radio: blocks of samples out of a pysdrlib device (`DeviceSink`)

    with rp.source.DeviceSink("hackrf", cf=433.92e6, Fs=2e6, tx_gain=0.3) as radio:
        enc.packet(pkt) >> radio                          # rp.profile.Encoder: a packet's samples

The device starts transmitting when the sink is made and stops when it is closed, after what is queued has gone out (a
`with` block left by an error or Ctrl-C drops it instead); `write` queues samples (complex, full
scale +-1) and blocks while the device's queue is full. A block's rate must be the sink's (be explicit: resample first,
or make the sink at the block's rate). Receive with rp.source.Device.
"""
import numpy as np

from .. import base
from .source import open_device

class DeviceSink:
    """Transmit blocks with a pysdrlib device: `block >> sink`, `blocks >> sink`

    device: a pysdrlib driver name ("hackrf"), a target string ("hackrf@SERIAL", "radiohost/hackrf-0"), a
    `pysdrlib.Radio` or `DeviceInfo` (opened here, closed by `close()`), or a device you made (left open). cf, Fs: the transmit frequency and rate (None: the device's own).
    tx_gain: the transmit gain as a fraction 0-1 of the device's range, or decibels
    (`pysdrlib.units.dB(30)` or "30dB"). channel: the transmit channel. scale: multiplies
    the samples (headroom: clipping at +-1 is the radio's). count: samples queued (fewer than were written when another
    thread closed the device or stopped its transmit stream during a `write`)"""
    def __init__(self, device, cf=None, Fs=None, tx_gain=None, channel=0, scale=1.0, **open_args):
        device, open_args, self._opened = open_device(device, open_args)
        self.sdr, self.channel, self.scale = device, channel, float(scale)
        if not self.sdr.state["open"]:
            self.sdr.open(**open_args)
            self._opened = True
        try:
            if not self.sdr.caps.channels.get("tx"): # (what the device can do as opened: a sim made with transmit=True can)
                name = type(self.sdr).NAME
                raise ValueError(f"DeviceSink: {name} can't transmit")
            if cf is not None:
                self.sdr.set_tx_freq(cf, channel=channel)
            if Fs is not None:
                self.sdr.set_tx_sample_rate(Fs, channel=channel)
            from pysdrlib import units
            gain = units.parse_gain(tx_gain) if isinstance(tx_gain, str) else tx_gain
            if isinstance(gain, str):
                raise ValueError('DeviceSink: "auto" finds a receive gain; give a fraction or decibels')
            if gain is not None:
                self.sdr.set_tx_gain(gain, channel=channel)
            self.cf, self.Fs = self.sdr.get_tx_freq(channel=channel), self.sdr.get_tx_sample_rate(channel=channel)
            self.sdr.start_tx([channel])
        except BaseException: # (a setting the radio refuses: one opened here is not left open; nothing to stop yet)
            if self._opened and self.sdr.state["open"]:
                self.sdr.close()
            self.sdr = None
            raise
        self.count = 0

    def write(self, data):
        """Queue a block (rp.Data at the sink's rate, or an array) for transmission; returns the sink"""
        if isinstance(data, base.data.DataBlock):
            Fs = data.meta.Fs
            if Fs and self.Fs and abs(Fs - self.Fs) > 1e-6*self.Fs:
                from pysdrlib import units
                raise ValueError(f"DeviceSink: a block at {units.format(Fs, 'Hz')}, the device transmits at "
                                 f"{units.format(self.Fs, 'Hz')} (resample first)")
            data = data.data
        x = np.asarray(data, dtype=np.complex64)
        if self.scale != 1.0:
            x = x*np.float32(self.scale)
        if len(x):
            self.count += self.sdr.write(x, channel=self.channel)
        return self

    def __rrshift__(self, blocks):
        """blocks >> sink (a list or generator of blocks)"""
        for b in blocks:
            self.write(b)
        return self

    def close(self, drain=True):
        """Stop transmitting. drain: first wait until everything written has been transmitted (pysdrlib's
        `stop_tx(drain=True)`; `err.StreamStalled` if the radio stops taking it); False drops what is queued"""
        if self.sdr is None:
            return
        try:
            if self.sdr.state["open"] and self.sdr.state.get("tx"):
                self.sdr.stop_tx(drain=drain)
        finally:
            if self._opened and self.sdr.state["open"]:
                self.sdr.close()
            self.sdr = None

    def __enter__(self):
        return self
    def __exit__(self, kind, *a):
        self.close(drain=kind is None)
