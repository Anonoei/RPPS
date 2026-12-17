"""Signals profiled in processes of their own (rpps.analysis.identify.capture)"""
from .... import _memory, events
from ....code import sharing
from ... import settings
from ._events import SignalEvent
from ._reading import _analog, _merged, _prepare, _profile, bank_length


def processes(wanted, samples):
    """How many of `wanted` processes, each identifying from `samples` samples, memory holds (rpps._memory.fits)"""
    return _memory.fits(wanted, settings.run.PROCESS_BYTES + settings.run.SAMPLE_BYTES*int(samples))

def _parallel(source, picked, sv, jobs, kw, index, eff):
    """signals() of `picked` in `jobs` processes (forked, else spawned), results in their order: a box split into
    carriers gives more, listed after. A task is a batch of signals read through one channel bank, a batch a process (a
    task a signal would read and transform the whole capture once for each), the signals dealt out widest last so the
    batches cost alike"""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from .... import _config, _effort
    method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    start = getattr(source, "cur_samp", None)
    picked = _prepare(source, picked, sv, index) # (all together, as one process does: a merged box is one signal)
    for s in picked:
        s.index_hint = index.get(id(s))
    read, blocks, cap = eff
    total = source._total() if hasattr(source, "_total") else None
    n = read*blocks if total is None else min(read*blocks, total)
    jobs = max(1, min(jobs, len(picked)))
    if (held := processes(jobs, n)) < jobs:
        events.emit("read", f"{held} processes of {jobs}: the memory free holds no more")
        jobs = held
    own = {**kw, "prepared": True, "bank_n": bank_length(source.Fs, picked)} # (one length for every batch: _Reading)
    analog, picked = _analog(source, picked, sv, index)
    if not picked:
        return analog
    jobs = min(jobs, len(picked))
    ctx = mp.get_context(method)
    queue = ctx.Queue() if events.watched() else None
    job = (source, start, sv, own) # (forked: inherited; spawned: pickled)
    with ProcessPoolExecutor(jobs, mp_context=ctx, initializer=_parallel_init,
                             initargs=(job, _config.state(), _effort.level(), queue)) as ex:
        if start is not None and hasattr(source, "seek"):
            source.seek(start)
        # The narrowest first (it reads longest), so the workers are never left with one slow signal; equal shares of the run
        weight = [1]*len(picked)
        at = {id(s): k for k, s in enumerate(picked)}
        order = sorted(picked, key=lambda s: s.width or 0)
        batches = [b for b in (order[i::jobs] for i in range(jobs)) if b]
        asked = [ex.submit(_parallel_part, k, b) for k, b in enumerate(batches)]
        weight = [sum(weight[at[id(s)]] for s in b) for b in batches]
        try:
            _wait(asked, queue, weight)
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        first, extra = {}, {} # (a task's profiles: its signals', then what their boxes split into)
        for b, f in zip(batches, asked):
            out = f.result()
            first.update({id(s): p for s, p in zip(b, out)})
            extra[id(b[0])] = out[len(b):]
    return _merged(analog, [first[id(s)] for s in picked]) + [p for s in picked for p in extra.get(id(s), [])]

def _wait(futures, queue, weight):
    """Until every task is done, its events given here as they come. Each task ends with a None on the queue, so none
    of its events is left behind"""
    import queue as Q
    from concurrent.futures import FIRST_EXCEPTION, wait
    if queue is None:
        wait(futures, return_when=FIRST_EXCEPTION)
        for f in futures:
            if f.done():
                f.result()
        return
    left, far = len(futures), [0.0]*len(weight)
    while left:
        try:
            item = queue.get(timeout=0.1)
        except Q.Empty:
            for f in futures: # (a worker that died sends no end)
                if f.done():
                    f.result()
            continue
        if item is None:
            left -= 1
        else:
            k, ev = item
            far[k] = ev.percent
            events.advance(sum(w*f for w, f in zip(weight, far))/sum(weight))
            events.forward(ev)
            events.check()

def _parallel_init(job, config, effort, queue):
    """In each of signals()'s processes: its job, and the parent's definitions and effort (a spawned one starts without)"""
    global _JOB, _MEMO, _QUEUE
    from .... import _config, _effort
    _JOB, _QUEUE = job, queue
    _config.restore(config)
    _effort.set_effort(effort)
    # (one search memo for the worker's life: what a search loads, the profiles and the block codes, is loaded once however
    # many signals it is given, one at a time)
    _MEMO = sharing()
    _MEMO.__enter__()

def _parallel_part(k, sigs):
    """A batch of signals (already merged and fitted)"""
    source, start, sv, kw = _JOB
    if start is not None and hasattr(source, "seek"):
        source.seek(start)
    try:
        with events.watching(None if _QUEUE is None else lambda ev: _QUEUE.put((k, ev)), SignalEvent):
            return _profile(source, sigs, survey=sv, **kw)
    finally:
        if _QUEUE is not None:
            _QUEUE.put(None)
