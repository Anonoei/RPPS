"""The keyed signals of a block of samples, two-tone FSK and on-off keying, each with the steps that receive it

    for k in rp.analysis.burst.keyed(x, Fs):
        k.freq, k.trial, k.steps, k.sps      # its centre [Hz], what it is (a Trial), profile steps to its bits

The bursts the finder sees are grouped and tried. A signal that never stops sets its own bins' noise level and is often
no burst to the finder (inventory): where nothing comes of the bursts, the survey's boxes are tried as signals that are
on all the time, the widest first. A `region` (rp.analysis.Region) keeps to the bursts and boxes whose centre is in its
band, before any is tried."""
from dataclasses import dataclass

from ... import events
from ..._sentinel import SENTINEL
from .. import settings
from .grouping import group
from .inventory import BurstFinder, Inventory, find
from .trials import trial

@dataclass
class Keyed:
    """freq: its centre from the capture's [Hz]; group, trial: the bursts and what they are; steps, sps: from the
    capture's samples to bits, and the samples a symbol of the capture they take (Trial.symbol_steps)"""
    freq: float
    group: object
    trial: object
    steps: list
    sps: float

def _steady(x, Fs, region, band):
    """A group of one burst, all of x, for each of the survey's boxes, the widest first"""
    from ..spectrum.boxes import survey
    seconds, nfft = len(x)/Fs, BurstFinder(Fs).nfft
    boxes = survey(x, Fs, baud=False, band=band)
    for b in sorted(boxes if region is None else region.of(boxes), key=lambda b: -b.width):
        one = Inventory(Fs, 0.0, nfft, seconds, t0=[0.0], t1=[seconds], freq=[b.mid], width=[b.width], snr=[0.0],
                        level=[0.0], cells=[1], artifact=[0])
        yield from group(one, min_bursts=1)

def keyed(x, Fs, tries=SENTINEL, region=None, band=None):
    """[Keyed] of the samples x at Fs, of `tries` groups at most [settings.trial_steps.TRIES]. region: a Region the
    signals are in. band: (low, high) Hz that a filter left of the samples: only that is looked at"""
    tries = settings.trial_steps.TRIES if tries is SENTINEL else int(tries)
    def read(groups):
        out = []
        for g in groups:
            events.emit("trying", f"bursts at {g.channels[0]/1e3:+.1f} kHz: FSK or on-off keying?")
            t = trial(g, x, profiles="keyed")
            steps, sps, _ = t.symbol_steps(Fs)
            if steps is not None:
                out.append(Keyed(g.channels[0], g, t, steps, sps))
        return out
    inventory = find(x, Fs)
    groups = inventory.groups() or group(inventory, min_bursts=1)
    for low, high in ([] if region is None else [(region.low, region.high)]) + ([] if band is None else [band]):
        groups = [g for g in groups if (-Fs/2 if low is None else low) <= g.channels[0] <= (Fs/2 if high is None else high)]
    if found := read(groups[:tries]):
        return found
    from itertools import islice
    return read(islice(_steady(x, Fs, region, band), tries))[:1]
