"""Each page (tab) has a workbench of its own, kept over a reconnection; a saved profile is replaced only when asked"""
import asyncio
import tempfile
from pathlib import Path

import numpy as np
import pytest

from rpps.ui.generator import Generator
from rpps.ui.views import App
from rpps.ui.work import Work
from rpps.ui.workbench import Workbench


class Server:
    def __init__(self):
        self.said = []
    async def send(self, ws, obj):
        self.said.append(obj)
    def push(self, ws, obj):
        self.said.append(obj)

@pytest.fixture
def capture(tmp_path, rng):
    x = (rng.standard_normal(1 << 14) + 1j*rng.standard_normal(1 << 14))*0.1
    path = tmp_path/"c.cf32"
    x.astype(np.complex64).tofile(path)
    return path

STEP = {"signal": "resample", "up": 1, "down": 2}

def layers_of(app, ws):
    return len(app.bench_of(ws).bench.layers)

def test_two_pages_do_not_share_a_chain(capture):
    async def run():
        app, server = App(capture, fs=1e6), Server()
        a, b = object(), object()
        await app.start()
        await app.join(a, server, "page-aaaaaaaa")
        await app.join(b, server, "page-bbbbbbbb")
        await app.message(b, {"type": "add", "step": STEP}, server)
        await asyncio.gather(*app.bench_of(b)._busy)
        out = layers_of(app, a), layers_of(app, b)
        # (a page that goes and comes back has its chain)
        app.leave(b)
        await app.join(b := object(), server, "page-bbbbbbbb")
        out += (layers_of(app, b),)
        app.close()
        return out
    assert asyncio.run(run()) == (1, 2, 2)

def test_a_page_with_no_id_is_forgotten_when_it_goes(capture):
    async def run():
        app, server, ws = App(capture, fs=1e6), Server(), object()
        await app.start()
        await app.join(ws, server)
        assert len(app.sessions) == 1
        app.leave(ws)
        left = len(app.sessions)
        app.close()
        return left
    assert asyncio.run(run()) == 0

def test_a_saved_profile_is_replaced_only_when_asked(capture, tmp_path):
    dest = tmp_path/"mine"
    async def run():
        app, server, ws = App(capture, dest=dest, fs=1e6), Server(), object()
        await app.start()
        await app.join(ws, server)
        say = lambda **m: app.message(ws, m, server)
        await say(type="add", step=STEP)
        await asyncio.gather(*app.bench_of(ws)._busy)
        await say(type="save", name="mine/test")
        await say(type="save", name="mine/test")
        await say(type="save", name="mine/test", replace=True)
        app.close()
        return [m["type"] for m in server.said if m["type"] in ("saved", "exists", "error")]
    assert asyncio.run(run()) == ["saved", "exists", "saved"]

def test_a_frame_is_selected_from_where_it_starts_to_where_it_ends(tmp_path):
    """Manchester halves the bits: a frame's 112 bits are 224 chips, 896 samples at 4 a chip (not 448)"""
    gen = Generator(Work(tmp_path))
    name, _ = gen.make("adsb/mode_s", None, "test", "", repeat=1)
    with Workbench(gen.work.capture(name), dest=tmp_path/"cfg") as w:
        w.start_from("adsb/mode_s")
        last = len(w.layers) - 1
        spans = w.trace_message(last, 0)
        first_sample, stop = spans[0]
        assert stop - first_sample == pytest.approx(896, abs=8)

def test_a_search_keeps_no_steps_that_give_nothing(capture, monkeypatch):
    with Workbench(capture, fs=1e6) as w:
        w.add(STEP)
        steps, n = list(w.steps), len(w.layers)
        gave_nothing = {**w.layers[-1], "data": w.layers[-1]["data"][:0], "messages": []}
        def reached(self, steps, layers, sps, mod, far, left):
            return [*steps, {"code": "line", "name": "invert"}], [*layers, gave_nothing], sps
        monkeypatch.setattr(type(w), "_extend", reached)
        said = w.build()
        assert w.steps == steps and len(w.layers) == n and said.startswith("nothing more")

def test_a_page_that_closes_while_the_monitor_reads_anothers_messages_does_not_end_the_follower(capture):
    from rpps.ui.views import Monitor

    class Tail:
        def read(self):
            monitor.chosen.pop(gone) # (the page left, as the follower waited on this read)
            of.pop(gone)
            return []

    class Folder:
        def poll(self):
            return None
        def tail(self, key):
            return None

    class Pushed:
        def push(self, ws, obj):
            pass

    stayed, gone = object(), object()
    of = {stayed: object(), gone: object()}
    monitor = Monitor(None, Work(capture.parent/"w"), lambda ws: type("B", (), {"samples_file": lambda s: None, "opened": lambda s: None})(), None)
    monitor._of = lambda ws: {} if ws in of else (_ for _ in ()).throw(KeyError(ws))
    monitor.folders = type("F", (), {"names": lambda s: []})()
    monitor.folder = Folder()
    monitor.chosen = {stayed: [1, Tail()], gone: [None, None]}
    asyncio.run(monitor.follow(Pushed()))
    monitor.work.close()

def test_two_sockets_of_one_page_that_come_together_are_one_workbench(capture):
    async def run():
        app, server = App(capture, fs=1e6), Server()
        await app.start()
        a, b = object(), object()
        await asyncio.gather(app.join(a, server, "page-aaaaaaaa"), app.join(b, server, "page-aaaaaaaa"))
        out = len(app.sessions), app.bench_of(a) is app.bench_of(b)
        app.close()
        return out
    assert asyncio.run(run()) == (1, True)

def test_a_workbench_forgotten_leaves_the_file_a_run_reads(capture, tmp_path):
    async def run():
        app, server, ws = App(capture, fs=1e6), Server(), object()
        await app.start()
        await app.join(ws, server, "page-aaaaaaaa")
        sent = tempfile.TemporaryDirectory(prefix="rpps-upload-")
        (Path(sent.name)/"x.cf32").write_bytes(b"")
        app.bench_of(ws)._sent = sent
        app.work.running = "run"
        app.work._about["run"] = {"file": {"path": str(Path(sent.name)/"x.cf32")}}
        app.leave(ws)
        app._forget(app.sessions["page-aaaaaaaa"])
        kept = (Path(sent.name)/"x.cf32").exists()
        app.work.running = None
        app._release()
        out = kept, Path(sent.name).exists()
        app.close()
        return out
    assert asyncio.run(run()) == (True, False)
