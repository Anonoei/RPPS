"""The bursts view (rpps.ui.bursts): a file's bursts, a system's time plan, a burst cut out and a system's receive steps"""
import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("websockets")
from websockets.asyncio.client import connect

from rpps.ui.server import Server

FS, CHANNELS = 1e6, 8

def hopper(path):
    """A 2 ms burst every 10 ms, hopping over 8 channels 45 kHz apart from +100 kHz (away from the centre, where a radio
    leaks) in the order 3k mod 8, for 1 s"""
    rng = np.random.default_rng(1)
    x = (rng.standard_normal(int(FS)) + 1j*rng.standard_normal(int(FS)))*np.sqrt(0.5)*0.01
    n, sps = int(2e-3*FS), 50
    for k in range(99):
        at = int((0.003 + k*0.01)*FS)
        tone = np.repeat(rng.integers(0, 2, n//sps)*2 - 1, sps)*5e3 + 45e3*((3*k) % CHANNELS) + 100e3
        x[at:at + n] += 0.2*np.exp(2j*np.pi*np.cumsum(tone)/FS)
    x.astype(np.complex64).tofile(path)
    return path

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
                said = await until(ws, "state", "workbench")
                assert said["layers"][1]["step"]["sync"] == "burst" and len(said["layers"][1]["step"]["carriers"]) == CHANNELS
                last = said["layers"][-1]
                cut = last["count"]/last["Fs"] # [s]: the bursts, one after another
                assert last["rep"] == "samples" and not last["error"] and 40*2e-3 < cut < 99*3e-3
    asyncio.run(run())
