"""The named systems (config/system) a signal's measures fit, where no profile names it (rpps.analysis.identify.capture)"""
from ... import catalogue, settings
from ._result import UNSOLVED

def measured(p, cf=0.0):
    """The catalogue's features of what SignalID p's own steps measured: a doubtful reading gives none"""
    f = {}
    by = {s.kind: s for s in p.steps}
    acq, demod, wave = by.get("acquire"), by.get("demodulate"), by.get("waveform")
    if acq is not None and acq.status != UNSOLVED and "doubtful" not in (acq.note or ""):
        f.update(modulation=acq.detail.get("mod"), baud=acq.detail.get("baud"), beta=acq.detail.get("beta"))
    if wave is not None:
        o = wave.detail.get("ofdm")
        if o:
            f.update(modulation="ofdm", scs=1/o["tu"], cp=o["tcp"])
        if wave.detail.get("bursts"):
            f["burst"] = (wave.detail["bursts"].get("duty") or 1.0) < 0.9
    if demod is not None:
        d = demod.detail
        if demod.what.startswith("nothing: unmodulated"):
            f["modulation"] = "cw"
        elif d.get("M"): # FSK
            f.update(modulation=d.get("name"), baud=d.get("baud"), h=d.get("h"))
        elif d.get("mod"): # bursts
            f.update(modulation=d["mod"], baud=d.get("baud"), burst=True)
    if cf and getattr(p.signal, "mid", None) is not None:
        f["frequency"] = cf + p.signal.mid
    if getattr(p.signal, "width", None):
        f["bandwidth"] = p.signal.width
    return {k: v for k, v in f.items() if v is not None}

def name_systems(p, cf=0.0):
    """p.systems: the systems (rpps.analysis.catalogue.match) what was measured fits, when no profile names it. A guess
    by features, not a decode, so it is not one of p's steps"""
    if p.profile_name:
        return
    f = measured(p, cf)
    if "modulation" in f: # (a width and a frequency alone name nothing)
        p.systems = [m for m in catalogue.match(f) if m.score >= settings.systems.SCORE][:settings.systems.TOP]
