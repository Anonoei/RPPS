"""Shared capture helpers for the scanners and tools (wifi/, ble/, spectrum/, p25_dmr/, lte/, gain_search.py): open the radio, set its gain, grab samples, count clipping

    import radio_io as io
    sdr = io.open_radio(); io.start_rx(sdr)
    io.set_gain(sdr, 0.5); x = io.grab(sdr, n); io.clipped(x)

Works on any pysdrlib radio, chosen as pysdrlib's options choose one (`pysdrlib.options.request`): `driver=` (a driver, a
target, "host/": that server picks), `remote=`, `serial=`, `label=` (or a script's `--radio`, `--remote`, `--serial`,
`--label`: `add_radio_args`), else $PYSDRLIB_RADIO, else the first radio attached. A server picks the radio that can
tune and sample as asked; with no server named, $PYSDRLIB_SERVERS lists the ones to look on.

Gain is a fraction of the radio's own range, as pysdrlib's `set_rx_gain` takes it: 0.0 the least, 1.0 the most (linear in dB). The same fraction is the same place in the range on a
HackRF (which splits it over amp / LNA / VGA) and on a B210 (0-76 dB), so a ladder is a descent in gain on either. `describe(sdr)` prints what a fraction came to in dB.

A radio with two receive channels (B210) can use the second: `start_rx(sdr, 2)` (a script's `--rx-channels 2`) streams both, `capture_clean` finds each channel's gain, and gain_search.search tries two gains at once, one per channel.
That needs the same signal on both inputs (a splitter from one antenna to both ports); pysdrlib picks each channel's port by the frequency (its frontends file says which antenna is on which port).

`capture_clean` implements the rule used for bursty signals: take the highest gain that does not clip (pysdrlib's `find_gain`), checked over a window long enough to contain bursts and over the capture.
`blocks` reads a running stream in fixed blocks for the live monitors.
"""
import os

import numpy as np
from pysdrlib import options, units
import pysdrlib
from rpps.source.source import program_name

LADDER = [round(1 - i/12, 4) for i in range(13)] # gain fractions, highest first: the descent the clipping searches take (about 7 dB a rung on a HackRF, 6 on a B210)
GAINS_FINE = [round(0.1*i, 1) for i in range(11)] # the steps a gain search that tries each one takes (a fraction of the range; 8 dB on a HackRF)
DEFAULT_GAIN = 0.4 # what a script that was not told a gain starts at (a HackRF: about 33 dB)

# what a radio or the link to it raises
ERRORS = (pysdrlib.err.Timeout, pysdrlib.err.StreamStalled, pysdrlib.err.Lost, pysdrlib.err.NoDevice, pysdrlib.err.Busy,
          pysdrlib.err.NotOpen, pysdrlib.err.NotStreaming, pysdrlib.err.NotController, pysdrlib.err.RemoteError,
          pysdrlib.err.ProtocolError, OSError, RuntimeError)

def request(driver=None, remote=None, serial=None, label=None):
    """What pysdrlib's options ask for (`pysdrlib.options.Request`): the radio `driver` names (a driver, a target,
    "host/"; None: $PYSDRLIB_RADIO, else the first attached), on the server `remote`, the unit `serial` / `label`"""
    return options.request({"remote": remote, "serial": serial, "label": label}, driver)

def driver_name(driver=None, remote=None):
    """The radio asked for, in words (nothing is opened): the target, else $PYSDRLIB_RADIO, else the first radio found"""
    return request(driver, remote).target or os.environ.get("PYSDRLIB_RADIO") or "the first radio found"

def rate_limits(sdr=None, driver=None, remote=None):
    """(lowest, highest) sample rate in MS/s the radio supports, from pysdrlib's device caps (`caps.rx_rates`: what it can receive at, below and between the hardware's own rates too). An open radio
    is asked directly; else `pysdrlib.capabilities` of the radio named (nothing is opened). None for a bound the caps do
    not give, or a radio not named (a server's choice)."""
    try:
        if sdr is None:
            name = request(driver, remote).target or os.environ.get("PYSDRLIB_RADIO")
            if not name or name.endswith("/"):
                return None, None
        rates = list((sdr.caps if sdr is not None else pysdrlib.capabilities(name)).rx_rates)
    except (pysdrlib.err.Error, RuntimeError, ImportError, OSError, ValueError): # no such driver or radio: no limit known
        rates = []
    if not rates:
        return None, None
    return min(r.lo for r in rates)/1e6, max(r.hi for r in rates)/1e6

def device(driver=None, remote=None, program=None, want=None):
    """The radio for an `rp.source.Device`, opened (the source leaves it open): see `request`"""
    return request(driver, remote).open(program=program or program_name(), want=want)

def add_gain_arg(ap, default=DEFAULT_GAIN):
    """`--gain` for an argparse parser: a fraction 0-1 of the radio's range, decibels (30dB) or auto (see `set_gain`)"""
    ap.add_argument("--gain", type=units.parse_gain, default=default, help=f"receive gain: a fraction of the radio's range, 0-1, decibels (30dB) or auto (default {default})")

def describe(sdr, channel=0):
    """The gain in effect as text: the fraction and what it came to in dB (a HackRF rounds to its steps)"""
    g = sdr.get_rx_gain(channel=channel)
    db = sdr.get_rx_gain_db(channel=channel)
    return f"{g:.2f}" if g is not None and db is None else f"{g:.2f} ({db:.0f} dB)"

def add_radio_args(ap, channels=False):
    """`--radio DRIVER`, `--remote SERVER`, `--serial` and `--label` for an argparse parser: which radio a script uses, so
    two scripts (or two radios of one script) can each have their own; channels: `--rx-channels N` too (see `start_rx`)"""
    options.add_device_args(ap, "--radio", dest="radio", settings=False,
                            help="pysdrlib driver or target (hackrf@SERIAL, server/hackrf-0, server/: it picks) to use "
                                 "(default $PYSDRLIB_RADIO, else the first radio found)")
    if channels:
        ap.add_argument("--rx-channels", type=int, default=1, choices=(1, 2),
                        help="receive channels: 2 tries two gains a capture on a radio with two (the same signal on both inputs)")

def chosen(args):
    """The radio `add_radio_args`'s options choose, as `open_radio`'s arguments"""
    return {"driver": args.radio, "remote": args.remote, "serial": args.serial, "label": args.label}

def open_radio(cf=2437e6, fs=20e6, remote=None, driver=None, gain=DEFAULT_GAIN, program=None, serial=None, label=None, need=None, want=None):
    """Open a radio (`request`) and tune it. need (a radio that cannot is never used) / want (the nearest wins): dicts of
    freq (Hz, or a (low, high) span), rate, bandwidth, channels, tx, for a server's choice; `want` has cf and fs unless it
    says otherwise. program: the name a server shows next to the radio. Start it with `start_rx(sdr)`."""
    want = {"freq": cf, "rate": fs, **(want or {})}
    sdr = request(driver, remote, serial, label).open(need=need, want=want, program=program or program_name())
    sdr.initialize(freq=cf, rate=fs, rx_gain=gain)
    got = sdr.get_rx_sample_rate()
    if got and abs(got - fs) > 1e-3*fs: # a radio that cannot make the rate (past its `rx_rates`) snaps to the nearest: the scripts' filters and timing are for `fs`, so a radio that cannot run at it is the wrong one
        sdr.close()
        raise RuntimeError(f"{getattr(sdr, 'id', None) or sdr.NAME} runs at {units.format(got, 'S/s')}, not the {fs/1e6:g} requested: pick another radio (--radio DRIVER, --serial, --label)")
    return sdr

def start_rx(sdr, channels=1):
    """Start receiving on channels 0 to `channels` - 1 (as many as the radio has); pysdrlib picks each one's port by the
    frequency"""
    n = min(int(channels), sdr.caps.channels.get("rx", 1) or 1)
    sdr.start_rx(channels=tuple(range(n)))

def dual(sdr):
    """True when the receive stream carries two channels"""
    return len(sdr.rx_channels) > 1

def tune(sdr, freq, flush=True):
    """Tune channel 0 to `freq` Hz; False, saying so, where the radio can't (pysdrlib refuses: a scan goes on without it)"""
    try:
        sdr.set_rx_freq(freq, flush=flush)
    except pysdrlib.err.InvalidValue as e:
        print(f"skipping {freq/1e6:g} MHz: {e}", flush=True)
        return False
    return True

def reachable(sdr, freqs):
    """Of `freqs` Hz, those channel 0 can be tuned to (nothing is tuned), saying how many were left out"""
    ranges = sdr.get_rx_freq_range()
    got = [f for f in freqs if any(f in r for r in ranges)]
    if len(got) < len(freqs):
        print(f"skipping {len(freqs) - len(got)} of {len(freqs)} frequencies: out of the radio's range", flush=True)
    return got

def set_gain(sdr, gain, channel=0, flush=True):
    """Set a channel's receive gain, as `pysdrlib.units.parse_gain` gives it: a fraction 0-1 of the radio's range,
    `units.dB(30)`, "auto" or "auto-clip" (`find_gain` on the signal there is now: for SNR, or the most without clipping). flush: while receiving, the next read starts after
    the change has settled (pysdrlib discards what came before)"""
    sdr.set_rx_gain(gain, channel=channel, flush=flush)

def gain_db(sdr, channel=0):
    """The gain in effect on a channel in dB, the total over its stages (0.0 if the radio does not say)"""
    db = sdr.get_rx_gain_db(channel=channel)
    return float(db) if db is not None else 0.0

def grab(sdr, n):
    """`n` samples (channel 0) from the running stream, starting now. Lost samples are reported by pysdrlib itself (`pysdrlib.warn.Dropped`, counts in `sdr.stats`)"""
    if dual(sdr):
        return grab2(sdr, n)[0]
    sdr.flush() # drop what queued while we were busy
    return sdr.read(n)

def grab2(sdr, n):
    """`n` samples of both channels, the same instants, starting now: a (2, n) array"""
    sdr.flush()
    return sdr.read(n, channel=sdr.rx_channels)

def blocks(sdr, n, stop=None, meta=False):
    """Blocks of `n` samples (channel 0) from the running stream, in order from what is queued, until `stop` (a
    threading.Event) is set (pysdrlib's `stream`); a radio that stops delivering raises StreamStalled (or Lost).
    meta: yield (samples, RxMeta) pairs (`m.dropped`: samples lost before or inside the block)"""
    with sdr.stream(n, stop=stop, meta=meta, flush=False) as rx:
        yield from rx

def clipped(x):
    """The fraction of samples with I or Q at 0.98 of full scale or beyond (pysdrlib's `clip_fraction`)"""
    return pysdrlib.clip_fraction(np.ravel(x))

def capture_clean(sdr, fs, seconds, check_seconds=0.3, limit=2e-5):
    """`seconds` of samples at the highest gain whose clipping, over `check_seconds` and then over the capture itself, is
    at most `limit` (pysdrlib's `find_gain`, on both channels when two stream). Returns (samples of channel 0, gain
    fraction, clipped fraction)"""
    channel = list(sdr.rx_channels) if dual(sdr) else 0
    g, x = sdr.find_gain(channel=channel, count=int(fs*check_seconds), max_clip=limit, confirm=0, # the capture is the longer look
                         capture=int(fs*seconds))
    if dual(sdr):
        g, x = g[0], x[0]
    return x, g, clipped(x)
