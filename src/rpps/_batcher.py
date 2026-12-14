"""Work of many tasks run as batches: tasks that each follow their own course (a signal being identified, a guess being
tried), whose array operations of one kind and size run together

    batcher = Batcher()                                   # Batcher(rpps._accel.gpu()): large batches on the device
    answers = batcher.map(identify_one, signals)          # each in a thread of its own
    y = current().call(("fft", n), many_ffts, x)          # inside a task: many_ffts([x, ...]) -> [y, ...]

A task calling `call` waits until every task is waiting (or done); then the kind most asked for runs once, over all that
asked for it, and each of those tasks goes on with its own result. So a task's decisions are as before, and only its arithmetic is shared.
Outside a task the same code runs at once, a batch of one. Tasks may `map` again (the guesses of one signal): the caller
stands aside until they are done."""
import threading

import numpy as np

from ._sentinel import SENTINEL


_local = threading.local()

def current():
    """The batcher of this thread's task, or None"""
    return getattr(_local, "batcher", None)

class _Request:
    __slots__ = ("row", "result", "error", "done")
    def __init__(self, row):
        self.row, self.result, self.error, self.done = row, None, None, False

class Batcher:
    def __init__(self, gpu=None, patience=SENTINEL):
        if patience is SENTINEL:
            from .parallel import settings
            patience = settings.batcher.PATIENCE
        self.gpu = gpu # (a backend, rpps._accel.gpu(): an operation may run its batch on it; its results are float32)
        self.patience = patience
        self._cond = threading.Condition()
        self._running = 0  # tasks not waiting, in `call` or for their own tasks
        self._pending = {} # key -> (run, [requests])
        self.batches, self.requests = 0, 0 # (what it did: requests / batches is the mean width)

    def map(self, fn, items):
        """[fn(item)], each a task in a thread of its own; the first exception is raised once all are done"""
        items = list(items)
        out, errors = [None]*len(items), []
        nested = current() is self
        def task(i, item):
            _local.batcher = self
            try:
                out[i] = fn(item)
            except BaseException as e:
                errors.append(e)
            finally:
                _local.batcher = None
                with self._cond:
                    self._running -= 1
                    self._cond.notify_all()
        threads = [threading.Thread(target=task, args=(i, item), daemon=True) for i, item in enumerate(items)]
        with self._cond:
            self._running += len(threads) - nested # (all counted before any can find itself alone)
            self._cond.notify_all()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if nested:
            with self._cond:
                self._running += 1
        if errors:
            raise errors[0]
        return out

    def call(self, key, run, row, patience=None):
        """run(rows)'s result for `row`, `rows` being what every task asked of `key` meanwhile. run gives one result a row.
        patience: [s] how long this request waits for more of its kind (work so large that a wider batch pays for it)"""
        me = _Request(row)
        with self._cond:
            self._pending.setdefault(key, (run, []))[1].append(me)
            self._running -= 1 # (given back by the batch that serves it, so every task of a batch counts again at once)
            while not me.done:
                waited = self._running <= 0 or not self._cond.wait(self.patience if patience is None else patience)
                if waited and not me.done and self._pending:
                    self._run()
        if me.error is not None:
            raise me.error
        return me.result

    def together(self, key, run, arrays, patience=None):
        """run(*arrays) for this task's rows, as one call for every task's of `key` on the GPU's own thread: each of
        `arrays` (rows, ...) joined with the other tasks', and what run gives (an array of as many rows, or a tuple of
        them) cut back to each"""
        def joined(asked):
            got = self.gpu.on_own_thread(run, *(np.concatenate(a) for a in zip(*asked)))
            cuts = np.cumsum([len(a[0]) for a in asked])[:-1]
            if isinstance(got, tuple):
                return list(zip(*(np.split(g, cuts) for g in got)))
            return np.split(got, cuts)
        return self.call(key, joined, arrays, patience)

    def _run(self):
        """The kind most asked for, as one batch (the lock held on entry and exit, not while running). The others stay, to be
        joined by more of their kind as the tasks of this batch go on"""
        key = max(self._pending, key=lambda k: len(self._pending[k][1])) # (ties: the one asked first)
        run, asked = self._pending.pop(key)
        self._cond.release()
        try:
            self.batches, self.requests = self.batches + 1, self.requests + len(asked)
            try:
                for r, result in zip(asked, run([r.row for r in asked]), strict=True):
                    r.result = result
            except BaseException as e: # (each caller's to deal with)
                for r in asked:
                    r.error = e
            for r in asked:
                r.done = True
        finally:
            self._cond.acquire()
            self._running += len(asked)
            self._cond.notify_all()
