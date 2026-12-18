"""The bursts view (rpps.ui.bursts): a file's bursts, a system's time plan, a burst cut out and a system's receive steps"""
import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("websockets")
from websockets.asyncio.client import connect

from rpps.ui.server import Server
from support.hopper import CHANNELS, FS, hopper


async def until(ws, kind, view="bursts"):
    while True:
        async with asyncio.timeout(60):
            said = await ws.recv()
        if isinstance(said, str) and (msg := json.loads(said))["type"] == kind and msg.get("view") == view:
            return msg

def test_find_plan_save_and_open(tmp_path):
    async def run():
        async with Server(hopper(tmp_path/"hop.cf32"), port=0, poll=0.02, fs=FS, dest=tmp_path/"config") as s:
            async with connect(f"ws://127.0.0.1:{s.port}/ws", max_size=None) as ws:
                send = lambda **m: ws.send(json.dumps(m))
                state = await until(ws, "state")
                assert (state["file"], state["found"]) == ("hop.cf32", None)
                await send(type="bursts_plan", group=0)
                assert "find the bursts first" in (await until(ws, "error"))["text"]
                await send(type="bursts_find")
                found = (await until(ws, "state"))["found"]
                await until(ws, "idle")
                (system,) = found["groups"]
                assert system["bursts"] == 99 and len(system["channels"]) == CHANNELS
                await send(type="bursts_plan", group=0)
                plan = await until(ws, "plan")
                await until(ws, "idle")
                assert plan["frame"] == pytest.approx(80e-3, rel=1e-3) and len(plan["slots"]) == CHANNELS
                at = plan["channels"].index(0)
                assert plan["channels"][at:] + plan["channels"][:at] == [(3*k) % CHANNELS for k in range(CHANNELS)]
                await send(type="bursts_save", group=0, name="hop")
                (file,) = (await until(ws, "saved"))["files"]
                assert file == str(tmp_path/"config"/"plan"/"guess"/"hop.json")
                assert json.loads(Path(file).read_text())["sequences"]
                await until(ws, "idle")
                await send(type="bursts_open", burst=next(i for i, b in enumerate(found["bursts"]) if b[5] == 0 and i > 3))
                said = await until(ws, "state", "workbench")
                assert [layer["step"] is None for layer in said["layers"]][:1] == [True] and len(said["layers"]) > 1
                await until(ws, "idle", "workbench")
                await send(type="bursts_demod", group=0) # (its steps, in place of the burst cut out)
                said = await until(ws, "state", "workbench") # (a second chain, the file's own kept as the first)
                assert said["tab"] == 1 and said["tabs"] == ["hop.cf32", "System 1"]
                assert said["layers"][1]["step"]["sync"] == "burst" and len(said["layers"][1]["step"]["carriers"]) == CHANNELS
                await until(ws, "idle", "workbench")
                await send(type="tab", tab=0)
                said = await until(ws, "state", "workbench")
                assert said["tab"] == 0 and len(said["layers"]) > 1
                await send(type="tab", tab=1)
                said = await until(ws, "state", "workbench")
                assert said["tab"] == 1
                last = said["layers"][-1]
                cut = last["count"]/last["Fs"] # [s]: the bursts, one after another
                assert last["rep"] == "samples" and not last["error"] and 40*2e-3 < cut < 99*3e-3
    asyncio.run(run())


def test_a_system_set_up_by_hand_is_planned_and_demodulated(tmp_path):
    async def run():
        async with Server(hopper(tmp_path/"hop.cf32"), port=0, poll=0.02, fs=FS, dest=tmp_path/"config") as s:
            async with connect(f"ws://127.0.0.1:{s.port}/ws", max_size=None) as ws:
                send = lambda **m: ws.send(json.dumps(m))
                await until(ws, "state")
                await send(type="bursts_measure", low=50e3, high=500e3)
                measured = await until(ws, "measured")
                await until(ws, "idle")
                assert measured["count"] == CHANNELS and measured["bursts"] > 90 and measured["period"] == pytest.approx(10e-3, rel=0.05)
                assert measured["length"] == pytest.approx(2e-3, rel=0.3) and measured["start"] == pytest.approx(3e-3, abs=2e-3) and measured["hops"]
                await send(type="bursts_measure", low=-400e3, high=-300e3)
                assert "no bursts" in (await until(ws, "error"))["text"]
                await until(ws, "idle")
                await send(type="bursts_add", center=100e3, spacing=45e3, count=CHANNELS, width=20e3, length=2e-3, period=10e-3, start=3e-3)
                found = (await until(ws, "state"))["found"]
                await until(ws, "idle")
                (system,) = found["groups"]
                assert system["hand"] and system["bursts"] == 100 and len(system["channels"]) == CHANNELS and len(found["bursts"]) == 100
                await send(type="bursts_plan", group=0)
                assert (await until(ws, "plan"))["frame"] > 0
                await until(ws, "idle")
                await send(type="bursts_open", burst=5)
                await until(ws, "state", "workbench")
                await until(ws, "idle", "workbench")
                await send(type="bursts_find") # (what was set up stays)
                found = (await until(ws, "state"))["found"]
                await until(ws, "idle")
                assert [g["hand"] for g in found["groups"]] == [False, True]
                await send(type="bursts_add", center=100e3, width=-1, length=2e-3)
                assert "needs a frequency" in (await until(ws, "error"))["text"]
                await send(type="bursts_add", center=400e3, spacing=45e3, count=8, width=20e3, length=2e-3, period=10e-3)
                assert "not all within" in (await until(ws, "error"))["text"]
    asyncio.run(run())
