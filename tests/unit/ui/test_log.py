"""What `rpps serve` says: browsers, refusals and faults, runs"""
import asyncio
import json
import logging

import pytest

pytest.importorskip("websockets")
from websockets.asyncio.client import connect

from rpps.ui._log import refused
from rpps.ui.server import Server


def test_a_refusal_is_a_line_and_a_fault_has_its_traceback(caplog):
    from rpps.errors import ConfigError, StreamError
    with caplog.at_level(logging.INFO, logger="rpps"):
        refused("monitor start", ValueError("no run"))
        for e in (ConfigError("no such definition"), StreamError("wrong kind of data")):
            refused("generator gen_make", e)
        try:
            {}.nothing
        except AttributeError as e:
            refused("workbench run", e)
    refusal, *library, fault = caplog.records
    assert [r.levelno for r in library] == [logging.WARNING]*2
    assert refusal.levelno == logging.WARNING and refusal.getMessage() == "monitor start: ValueError: no run"
    assert fault.levelno == logging.ERROR and "Traceback" in fault.getMessage() and "a fault" in fault.getMessage()

def test_browsers_and_what_is_refused_are_logged(tmp_path, caplog):
    async def run():
        async with Server(port=0, poll=0.05, work=tmp_path/"work") as s:
            assert any("Ctrl-C" in line for line in s.describe()) and s.describe()[0].startswith("showing the workbench")
            async with connect(f"ws://127.0.0.1:{s.port}/ws", max_size=None) as ws:
                await ws.send(json.dumps({"type": "start", "from": "stream", "via": "radio", "device": "192.168.1.10:5555", "fs": 1e6}))
                async with asyncio.timeout(30):
                    while json.loads(await ws.recv()).get("type") != "error":
                        pass
    with caplog.at_level(logging.INFO, logger="rpps"):
        asyncio.run(run())
    said = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("browser connected") for m in said) and any(m.startswith("browser from") and m.endswith("left") for m in said)
    assert any("monitor start: ValueError: 192.168.1.10:5555 is a server" in m for m in said)
