"""`rpps serve` with the shipped definitions left out: the page opens on every view, a file is searched, and what needs
a definition that is not there is refused in words"""
import asyncio
import json
import shutil

import numpy as np
import pytest

from rpps._config import PATH_CONFIG
from rpps.errors import ConfigError
from rpps.ui.generator import Generator
from rpps.ui.server import Server
from rpps.ui.work import Work
from rpps.ui.workbench import Workbench, forms, profiles
from tests.support.signals import rrc_psk

pytestmark = pytest.mark.usefixtures("without_shipped")

@pytest.fixture
def capture(tmp_path, rng):
    x = rrc_psk(80000, 4)*np.exp(2j*np.pi*0.05*np.arange(80000))
    path = tmp_path/"q.cf32"
    (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64).tofile(path)
    return path

def test_there_are_no_profiles_and_no_definitions_to_pick():
    assert profiles() == []
    assert forms()["symbol"]["constellation"]["names"] == []

def test_the_workbench_searches_and_saves(capture, tmp_path):
    with Workbench(capture, fs=1e6, dest=tmp_path/"mine") as w:
        for plot in ("spectrum", "waterfall", "iq", "constellation"):
            w.view(0, plot, 0, 4096)
        w.survey(0)
        w.search()
        w.build()
        if w.steps:
            w.view(len(w.layers) - 1, "raster", 0, 4096)
            w.save("test/mine")
        with pytest.raises(FileNotFoundError, match="not found"):
            w.start_from("zwave/r2")

def test_search_all_with_only_constellations_and_pulses_of_ones_own(capture, without_shipped):
    for name in ("constellation", "pulse"):
        shutil.copytree(PATH_CONFIG/name, without_shipped/name)
    with Workbench(capture, fs=1e6) as w:
        assert any(f["steps"] for f in w.search())
        w.build()
        assert w.layers[-1]["rep"] == "bits", w.steps

def test_the_generator_refuses_a_profile_that_is_not_there(tmp_path):
    with pytest.raises((ConfigError, FileNotFoundError)):
        Generator(Work(tmp_path/"work")).form("zwave/r2")

def test_the_page_gets_every_view(capture, tmp_path):
    connect = pytest.importorskip("websockets.asyncio.client").connect
    async def run():
        async with Server(capture, port=0, work=tmp_path/"work", dest=tmp_path/"mine", fs=1e6) as s:
            async with connect(f"ws://127.0.0.1:{s.port}/ws") as ws:
                seen = {}
                async def until(done):
                    while not done():
                        if isinstance(text := await asyncio.wait_for(ws.recv(), 120), str):
                            msg = json.loads(text)
                            assert msg["type"] != "error", msg
                            seen.setdefault((msg.get("view"), msg["type"]), msg)
                await until(lambda: {(v, "state") for v in ("workbench", "monitor", "bursts", "generator")} <= set(seen))
                for type_, view, reply in (("build", "workbench", "idle"), ("bursts_find", "bursts", "idle")):
                    seen.pop((view, reply), None)
                    await ws.send(json.dumps({"type": type_, "view": view}))
                    await until(lambda: (view, reply) in seen)
    asyncio.run(run())
