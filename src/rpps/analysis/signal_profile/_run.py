"""Profiling a capture: every signal through the chain, in parallel (rpps.analysis.signal_profile)"""
import contextlib
import warnings
from pathlib import Path
import numpy as np
from ... import events
from ._events import SignalEvent
from ._jobs import _parallel
from ._reading import _profile

def profile(source, signals=None, freq=None, *, seconds=None, max_seconds=None, blind=True, survey=None, symbols=2**18,
            progress=None, jobs=1, hint=None, paths=None, tags=None, gpu=False, budget=None, blocks=None, block=None, max_blocks=None):
    """Profiles of signals in a capture: [SignalProfile], in the order chosen

    source: an rp.source Source (File, Memory: a live device is best captured into Memory first, as the chains run slower
        than it does). It is read once, `seconds` of it, every chosen signal processed along the way.
    signals: which ones: None (every one the survey finds), an index or indices into the survey, or Signal objects
    freq: instead, the one nearest this frequency (Hz from the capture's centre)
    seconds: how much of the capture each signal's chain runs over (None: 450 blocks of 16384 samples)
    symbols, max_seconds: a signal whose code is not decided yet and that has fewer than `symbols` symbols keeps reading
        past `seconds`, up to `max_seconds` (default 8 x seconds): a narrow signal gets symbols enough for the code scans
        (and the layers inside a code) instead of the few thousand a fixed stretch of a wide capture holds
    blind: run the blind tools where no definition fits (tens of seconds a signal). False: no blind framing, block-code,
        burst or trellis search, no cyclic spectrum (nor a second pass from it), no other readings of a signal
    survey: the rp.analysis.survey of `source` already made (the indices refer to it; it isn't surveyed again)
    progress: called with an rp.analysis.SignalEvent as the work goes: what was found, what is being tried on which signal,
        and each profile as it is final (rpps.events: percent done and time left). progress=print shows it all. One that raises ends the run
    jobs: profile this many signals at once, each in a process with its own reading of the source from where this one
        starts (a File seeks back, Memory starts over). The processes are forked where the platform can, else spawned
        (Windows): `source` and `hint` must then pickle (a hint defined at a module's top level, not a lambda), a script
        needs its `if __name__ == "__main__"` guard, and definitions made in code stay with the parent (the config paths,
        selected tags and effort level go along)
    hint: hint(signal) -> None or {"baud": the symbol rate, "codes": the convolutional definitions to try (names in
        config/fec/conv), "blind": False to skip the blind tools}: what an earlier look at the same signal (another
        capture of it) found, so it is not searched for again
    paths, tags: narrow what is tried to these config paths / tags, for this call (rp.selecting); None: as selected. A
        path may be a directory not added yet: it is added (rp.add_config_path), and stays so. What those definitions
        use from others is still found
    budget: seconds of work a signal: once spent it is not read further, nor read other ways, and says it is unfinished
        (a step under way is finished first)
    gpu: the channel bank (every signal's baseband from one FFT per hop) on the GPU of rpps._accel.gpu() (the host
        without one), with blocks of settings.run.GPU_BLOCK samples. The first call in
        a process compiles the GPU's kernels, seconds. With `jobs` the bank runs once, in this process, and each worker is
        given its signals' channel samples (no worker reads the capture through a bank)
    blocks, block, max_blocks: deprecated (`seconds`, `max_seconds`), and gone the release after"""
    if blocks is not None or block is not None or max_blocks is not None:
        if (seconds is not None and blocks is not None) or (max_seconds is not None and max_blocks is not None):
            raise ValueError("give seconds or blocks, not both")
        warnings.warn("rp.analysis.profile: blocks, block and max_blocks are deprecated, use seconds and max_seconds",
                      DeprecationWarning, stacklevel=2)
    block = 16384 if block is None else block
    count = lambda t: max(1, int(np.ceil(t*source.Fs/block - 1e-9)))
    blocks = (450 if blocks is None else blocks) if seconds is None else count(seconds)
    if max_seconds is not None:
        max_blocks = count(max_seconds)
    narrowed = contextlib.nullcontext()
    if paths is not None or tags is not None:
        from ... import _config
        if paths is not None:
            paths = [_path_name(p) for p in ([paths] if isinstance(paths, str) else paths)]
        narrowed = _config.selecting(_config.KEEP if paths is None else paths, _config.KEEP if tags is None else tags)
    with narrowed, events.watching(progress, SignalEvent):
        return _profile(source, signals, freq, blocks, block, blind, survey, symbols, max_blocks, jobs, hint, gpu, budget=budget,
                        fan_out=_parallel)

def _path_name(p):
    """The config path name `p` stands for: a name, or a directory (added when it is not one yet)"""
    from ... import _config
    names = dict(_config.config_paths())
    p = str(p)
    if p in names:
        return p
    d = Path(p)
    if not d.is_dir():
        return p # (refused by `selecting`, which says what there is)
    for name, have in _config.config_paths():
        if Path(have).resolve() == d.resolve():
            return name
    _config.add_config_path(d)
    return next(name for name, have in _config.config_paths() if Path(have) == d)
