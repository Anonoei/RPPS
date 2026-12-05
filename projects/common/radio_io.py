"""Shared capture helpers for the scanners and tools (wifi/, ble/, spectrum/, p25_dmr/, lte/, gain_search.py): open the radio, set its gain, grab samples, count clipping

    import radio_io as io
    sdr = io.open_radio(); io.start_rx(sdr)
    io.set_gain(sdr, 0.5); x = io.grab(sdr, n); io.clipped(x)

Works on any pysdrlib radio. Which one: `driver=`, else $RPPS_RADIO (a pysdrlib driver name), else the first radio pysdrlib finds.
With `remote=` (or PYSDRLIB_REMOTE=tcp://host:5555) the radio is the one a pysdrlib server hosts.

Gain is a fraction of the radio's own range, as pysdrlib's `set_rx_gain` takes it: 0.0 the least, 1.0 the most (linear in dB). The same fraction is the same place in the range on a
HackRF (which splits it over amp / LNA / VGA) and on a B210 (0-76 dB), so a ladder is a descent in gain on either. `describe(sdr)` prints what a fraction came to in dB.

A radio with two receive channels (B210) can use the second: with $RPPS_CHANNELS=2 `start_rx` streams both, `capture_clean` finds each channel's gain, and gain_search.search tries two gains at once, one per channel.
That needs the same signal on both inputs (a splitter from one antenna to TX/RX and RX2; $RPPS_ANTENNA=name sets channel 0's input, and channel 1's is the other of TX/RX, RX2).

`capture_clean` implements the rule used for bursty signals: take the highest gain that does not clip (pysdrlib's `find_gain`), checked over a window long enough to contain bursts.
`blocks` reads a running stream in fixed blocks for the live monitors.
"""
import os
import sys
from argparse import Namespace

import numpy as np
from pysdrlib import options, units
import pysdrlib

LADDER = [round(1 - i/12, 4) for i in range(13)] # gain fractions, highest first: the descent the clipping searches take (about 7 dB a rung on a HackRF, 6 on a B210)
GAINS_FINE = [round(0.1*i, 1) for i in range(11)] # the steps a gain search that tries each one takes (a fraction of the range; 8 dB on a HackRF)
DEFAULT_GAIN = 0.4 # what a script that was not told a gain starts at (a HackRF: about 33 dB)

# what a radio or the link to it raises
ERRORS = (pysdrlib.err.Timeout, pysdrlib.err.StreamStalled, pysdrlib.err.Lost, pysdrlib.err.NoDevice, pysdrlib.err.Busy,
          pysdrlib.err.NotOpen, pysdrlib.err.NotStreaming, pysdrlib.err.NotController, pysdrlib.err.RemoteError,
          pysdrlib.err.ProtocolError, OSError, RuntimeError)

_driver = None

def driver_name(driver=None, remote=None):
    """The radio to use: `driver` (a pysdrlib driver name or target), else $RPPS_RADIO, else the driver of the first radio
    the server `remote` has, else of the first attached here, else the target of the first on $PYSDRLIB_SERVERS"""
    global _driver
    if driver or os.environ.get("RPPS_RADIO"):
        return driver or os.environ["RPPS_RADIO"]
    if remote:
        errors = []
        found = pysdrlib.discover(servers=[remote], local=False, errors=errors)
        if not found:
            raise RuntimeError(f"the pysdrlib server at {remote} " + (f"did not answer: {errors[0][1]}" if errors else "has no radio"))
        return found[0].driver
    if _driver is None:
        found = pysdrlib.discover()
        if not found:
            raise RuntimeError("no radio found: plug one in, or set RPPS_RADIO to a pysdrlib driver or target (or --remote / PYSDRLIB_REMOTE)")
        _driver = found[0].driver if found[0].server is None else found[0].target
    return _driver

def rate_limits(sdr=None, driver=None, remote=None):
    """(lowest, highest) sample rate in MS/s the radio supports, from pysdrlib's device caps (`caps.rates`). An open radio is asked directly; else the driver's class caps (no hardware needed).
    None for a bound the caps do not give."""
    try:
        caps = sdr.caps if sdr is not None else pysdrlib.device(driver_name(driver, remote or os.environ.get("PYSDRLIB_REMOTE"))).caps
        rates = list(caps.rates)
    except (pysdrlib.err.NoDevice, RuntimeError, ImportError, OSError): # no such driver here (a target, a remote radio of a type this machine lacks) or no radio: no limit known
        rates = []
    if not rates:
        return None, None
    return min(r.lo for r in rates)/1e6, max(r.hi for r in rates)/1e6

def device(args=None, driver=None):
    """The radio for an `rp.source.Device`: with $PYSDRLIB_REMOTE one a pysdrlib server hosts, connected (the source leaves
    it open), else a local one, not yet opened (see `driver_name`; a target is opened now). `args` is unused (kept for
    scripts that pass their argparse namespace)"""
    global _remote_dev
    remote = os.environ.get("PYSDRLIB_REMOTE")
    if remote:
        if _remote_dev is None: # One connection for the program: a second would ask the server for another radio
            _remote_dev = pysdrlib.connect(remote, driver or os.environ.get("RPPS_RADIO"), reuse=True)
        return _remote_dev
    name = driver_name(driver)
    return pysdrlib.open(name) if pysdrlib.targets.is_target(name) else pysdrlib.device(name)

_remote_dev = None

def add_gain_arg(ap, default=DEFAULT_GAIN):
    """`--gain` for an argparse parser: a fraction 0-1 of the radio's range, decibels (30dB) or auto (see `set_gain`)"""
    ap.add_argument("--gain", type=units.parse_gain, default=default, help=f"receive gain: a fraction of the radio's range, 0-1, decibels (30dB) or auto (default {default})")

def describe(sdr, channel=0):
    """The gain in effect as text: the fraction and what it came to in dB (a HackRF rounds to its steps)"""
    g = sdr.get_rx_gain(channel=channel)
    db = sdr.get_rx_gain_db(channel=channel)
    return f"{g:.2f}" if g is not None and db is None else f"{g:.2f} ({db:.0f} dB)"

def add_radio_args(ap):
    """`--radio DRIVER` and `--remote ADDRESS` for an argparse parser: which radio a script uses, so two scripts (or two radios of one script) can each have their own"""
    options.add_device_args(ap, "--radio", dest="radio", settings=False,
                            help="pysdrlib driver or target (hackrf@SERIAL, server/hackrf-0) to use (default $RPPS_RADIO, else the first radio found)")
    ap.add_argument("--remote", metavar="ADDRESS", help="use a radio hosted by a pysdrlib server, e.g. tcp://HOST:5555 (default $PYSDRLIB_REMOTE, else a local radio)")

def channels_wanted():
    """1, or 2 when $RPPS_CHANNELS asks for both channels of a two-channel radio"""
    return int(os.environ.get("RPPS_CHANNELS", "1"))

def open_radio(cf=2437e6, fs=20e6, remote=None, driver=None, gain=DEFAULT_GAIN, program=None, serial=None, label=None, need=None, want=None):
    """Open a radio and tune it. program / serial / label / need / want say who this program is and what it needs, for a remote radio (pysdrlib >= 0.4.3): the server shows `program` next to the radio it has
    taken, `serial` / `label` pick a unit, and `need` (a radio that cannot is never used) / `want` (the nearest wins) are dicts of freq (Hz, or a (low, high) span), rate, bandwidth, channels, tx. With no
    driver (`driver=`, $RPPS_RADIO) the server chooses the radio. A local radio takes serial and label, and ignores the rest. remote: a pysdrlib server address (tcp://host:5555, see `pysdrlib server`) to use a radio on another machine; defaults to the
    PYSDRLIB_REMOTE environment variable, so every script that opens its radio here can be pointed at a remote one without a flag. The returned object has the same
    methods either way (initialize, start_rx, read, set_rx_gain, close...). Start it with `start_rx(sdr)`."""
    remote = remote or os.environ.get("PYSDRLIB_REMOTE")
    driver = driver or os.environ.get("RPPS_RADIO")
    if driver and pysdrlib.targets.is_target(driver): # a target says where it is itself
        sdr = pysdrlib.open(driver)
    elif remote: # takes over a hosted radio nobody controls, else opens one; no driver: the server chooses. Already open
        choice = {k: v for k, v in dict(serial=serial, label=label, need=need, want=want).items() if v is not None}
        sdr = pysdrlib.connect(remote, driver, reuse=True, program=program, **choice)
    elif serial or label: # chosen among the radios attached here
        sdr = options.open_device(Namespace(serial=serial, label=label), driver)
    else:
        sdr = device(driver=driver)
        if not sdr.state["open"]:
            sdr.open()
    sdr.initialize(cf=cf, Fs=fs, rx_gain=gain)
    got = sdr.get_rx_sample_rate()
    if got and abs(got - fs) > 1e-3*fs: # a radio that only has fixed rates (an RX-888) snaps to the nearest: the scripts' filters and timing are for `fs`, so a radio that cannot run at it is the wrong one
        sdr.close()
        raise RuntimeError(f"{getattr(sdr, 'id', None) or sdr.NAME} runs at {units.format(got, 'S/s')}, not the {fs/1e6:g} requested: pick another radio (--radio DRIVER, --serial, --label)")
    antenna = os.environ.get("RPPS_ANTENNA")
    if antenna:
        sdr.set_rx_antenna(antenna)
    return sdr

def start_rx(sdr):
    """Start receiving: channel 0, or channels 0 and 1 when $RPPS_CHANNELS=2 and the radio has two (the second on the input the first is not)"""
    n = min(channels_wanted(), sdr.caps.channels.get("rx", 1) or 1)
    if n > 1:
        ants = list(sdr.rx_antennas())
        if len(ants) > 1:
            first = sdr.get_rx_antenna(0) or ants[0] # unknown until set: then the first listed
            sdr.set_rx_antenna(first, channel=0)
            sdr.set_rx_antenna(next(a for a in ants if a != first), channel=1)
        sdr.start_rx(channels=tuple(range(n)))
    else:
        sdr.start_rx()

def dual(sdr):
    """True when the receive stream carries two channels"""
    return len(sdr.rx_channels) > 1

def set_gain(sdr, gain, channel=0, flush=True):
    """Set a channel's receive gain, as `pysdrlib.units.parse_gain` gives it: a fraction 0-1 of the radio's range,
    ("db", decibels), or "auto" (`find_gain` on the signal there is now). flush: while receiving, the next read starts after the change has settled (pysdrlib discards what came before)"""
    if isinstance(gain, tuple):
        sdr.set_rx_gain_db(gain[1], channel=channel, flush=flush)
    elif gain == "auto":
        sdr.find_gain(channel=channel)
    else:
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

def blocks(sdr, n, stop=None, timeout=1.0, meta=False):
    """Blocks of `n` samples (channel 0) from the running stream, in order, until `stop` (a threading.Event) is set. A wait of `timeout`
    seconds with nothing arriving only checks `stop` again; a radio that stops delivering raises pysdrlib's StreamStalled (or Lost).
    meta: yield (samples, RxMeta) pairs (`m.dropped`: samples lost before or inside the block)"""
    while stop is None or not stop.is_set():
        try:
            x, m = sdr.read(n, timeout=timeout, meta=True)
        except pysdrlib.err.Timeout:
            continue
        yield (x, m) if meta else x

def clipped(x):
    return float(np.mean((np.abs(x.real) > 0.98) | (np.abs(x.imag) > 0.98)))

def capture_clean(sdr, fs, seconds, check_seconds=0.3, limit=2e-5, final_limit=1e-4):
    """The highest gain whose clipping over `check_seconds` is below `limit` (pysdrlib's `find_gain`, on both channels when
    two stream); capture `seconds`; if the capture itself clipped more than `final_limit` (a burst the check window missed)
    step down a ladder rung (1/12 of the range) and capture again. Returns (samples of channel 0, gain fraction, clipped
    fraction)"""
    channel = list(sdr.rx_channels) if dual(sdr) else 0
    found = sdr.find_gain(channel=channel, count=int(fs*check_seconds), max_clip=limit, confirm=0) # the capture below is the longer look
    g = found[0] if dual(sdr) else found
    while True:
        x = grab(sdr, int(fs*seconds))
        c = clipped(x)
        if c < final_limit or g <= 0:
            return x, g, c
        g = max(0.0, round(g - 1/12, 4))
        set_gain(sdr, g)
