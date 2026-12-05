"""Signals profiled in processes of their own (rpps.analysis.identify.capture)"""
from .... import _memory
from .... import events
from ....code import sharing
from ... import settings
from ._reading import _prepare, _profile
from ._events import SignalEvent

def processes(wanted, samples):
    """How many of `wanted` processes, each identifying from `samples` samples, memory holds (rpps._memory.fits)"""
    return _memory.fits(wanted, settings.run.PROCESS_BYTES + settings.run.SAMPLE_BYTES*int(samples))

def _parallel(source, picked, sv, jobs, kw, index, eff):
    """signals() of `picked` in `jobs` processes (forked, else spawned), results in their order: a box split into
    carriers gives more, listed after. A task is a batch of signals read through one channel bank, a batch a process (a
    task a signal would read and transform the whole capture once for each), the signals dealt out widest last so the
    batches cost alike. With `gpu` the capture goes through the GPU bank once, here, after
    the workers are forked (a fork copies the GPU runtime's mappings, which is slow), and each worker is given its
    signal's channel samples; else each worker reads the capture through a bank of its signal's channel"""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from .... import _config, _effort
    method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    start = getattr(source, "cur_samp", None)
    events.emit("trying", "fitting the survey's boxes to their signals")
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
    gpu = kw.get("gpu") and hasattr(source, "peek") and method == "fork"
    own = {**kw, "prepared": True}
    if gpu:
        own.update(blocks=blocks, block=read, max_blocks=cap, gpu=False)
    ctx = mp.get_context(method)
    queue = ctx.Queue() if events.watched() else None
    job = (source, start, sv, own) # (forked: inherited; spawned: pickled)
    with ProcessPoolExecutor(jobs, mp_context=ctx, initializer=_parallel_init,
                             initargs=(job, _config.state(), _effort.level(), queue)) as ex:
        channels = {}
        if gpu:
            ex.submit(int).result() # (the workers forked before the GPU is touched)
            events.emit("read", f"the capture on the GPU, {len(picked)} signals")
            channels = _extract(source, picked, read, cap)
        if start is not None and hasattr(source, "seek"):
            source.seek(start)
        # The longest first (what a signal costs follows its channel's samples; without them, a narrow one reads longest)
        # so the workers are never left with one slow signal
        key = lambda s: (s.mid, s.width)
        cost = lambda s: sum(len(a) for a in channels[key(s)][2]) if key(s) in channels else -(s.width or 0)
        # (each signal's share of the run: by its channel's samples, else equal)
        weight = [max(cost(s), 0) or 1 for s in picked] if channels else [1]*len(picked)
        at = {id(s): k for k, s in enumerate(picked)}
        order = sorted(picked, key=cost, reverse=True)
        # (with the bank's output made here, a task has nothing to share: one a signal, the longest first)
        batches = [[s] for s in order] if channels else [b for b in (order[i::jobs] for i in range(jobs)) if b]
        asked = [ex.submit(_parallel_part, k, b, {key(s): channels[key(s)] for s in b if key(s) in channels} or None)
                 for k, b in enumerate(batches)]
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
    return [first[id(s)] for s in picked] + [p for s in picked for p in extra.get(id(s), [])]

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

def _extract(source, sigs, read, cap):
    """{(mid, width): (Fs_out, D, [the channel's samples from each block of the capture, then from the flush])} of the signals
    with a channel, from one bank (on the GPU), over the stretch `profile` plans to read"""
    from ....signal import FFTBank
    live = [s for s in sigs if not getattr(s, "holds", 0)]
    if not live:
        return {}
    bank = FFTBank(source.Fs, [(s.mid, s.width) for s in live], gpu=True)
    n, total = read*cap, source._total() if hasattr(source, "_total") else None
    _memory.need(8*sum(bank.Fs_out)/source.Fs*(n if total is None else min(n, total)),
                 f"the channels of {len(live)} signals", "profile fewer signals or seconds at once, or gpu=False")
    cuts = [[] for _ in live]
    for i, blk in enumerate(source(read)):
        if i >= cap:
            break
        for j, o in enumerate(bank.step(blk.data)):
            cuts[j].append(o)
    for j, o in enumerate(bank.flush()):
        cuts[j].append(o)
    return {(s.mid, s.width): (bank.Fs_out[j], bank.D[j], cuts[j]) for j, s in enumerate(live)}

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

def _parallel_part(k, sigs, channels):
    """A batch of signals (already merged and fitted), and with `channels` their channel samples"""
    source, start, sv, kw = _JOB
    if start is not None and hasattr(source, "seek"):
        source.seek(start)
    try:
        with events.watching(None if _QUEUE is None else lambda ev: _QUEUE.put((k, ev)), SignalEvent):
            return _profile(source, sigs, survey=sv, channels=channels, **kw)
    finally:
        if _QUEUE is not None:
            _QUEUE.put(None)
