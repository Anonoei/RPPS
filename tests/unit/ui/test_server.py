"""`rpps serve`: the page, the token, and what the socket gives (rpps.ui.server)"""
import asyncio
import json
import urllib.error
import urllib.request

import pytest

pytest.importorskip("websockets")
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from rpps.ui.server import FILES, STATIC, Server

def folder(path):
    (path/"1_a").mkdir()
    (path/"1_a"/"messages.jsonl").write_text('{"n": 0}\n')
    (path/"status.jsonl").write_text(json.dumps({"event": "receiving", "id": 1, "time": 1.0, "folder": "1_a"}) + "\n")
    return path

def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.headers, r.read()

async def read(ws):
    async with asyncio.timeout(10):
        return json.loads(await ws.recv())

def test_the_page_is_served_and_only_it(tmp_path):
    async def run():
        async with Server(folder(tmp_path), port=0) as s:
            base = f"http://127.0.0.1:{s.port}"
            for path in FILES:
                status, headers, body = await asyncio.to_thread(get, base + path)
                assert status == 200 and body and "default-src 'self'" in headers["Content-Security-Policy"]
            for path in ("/../server.py", "/status.jsonl", "/1_a/messages.jsonl"):
                with pytest.raises(urllib.error.HTTPError, match="404"):
                    await asyncio.to_thread(get, base + path)
    asyncio.run(run())
    assert {p.name for p in STATIC.iterdir()} == {name for name, _ in FILES.values()}

def test_only_its_own_address_and_page_are_answered(tmp_path):
    """No password: another web page in the same browser, or a name pointed at this machine, gets nothing"""
    async def run():
        async with Server(folder(tmp_path), port=0) as s:
            url = f"ws://127.0.0.1:{s.port}/ws"
            for origin in ("http://evil.example", f"http://127.0.0.1:{s.port + 1}", "null"):
                with pytest.raises(InvalidStatus):
                    async with connect(url, origin=origin):
                        pass
            async with connect(url, origin=f"http://127.0.0.1:{s.port}") as ws:
                assert (await read(ws))["type"] == "state"
            page = urllib.request.Request(f"http://127.0.0.1:{s.port}/", headers={"Host": f"evil.example:{s.port}"})
            with pytest.raises(urllib.error.HTTPError, match="403"):
                await asyncio.to_thread(get, page)
    asyncio.run(run())

def test_state_messages_and_what_follows(tmp_path):
    async def run():
        async with Server(folder(tmp_path), port=0, poll=0.02) as s:
            assert s.url == f"http://127.0.0.1:{s.port}/"
            async with connect(f"ws://127.0.0.1:{s.port}/ws") as ws:
                state = await read(ws)
                assert (state["type"], state["view"], state["signals"][0]["id"]) == ("state", "monitor", 1)
                assert (await read(ws))["view"] == "workbench" # (there too, with no file yet)
                assert (await read(ws))["view"] == "bursts"
                assert (await read(ws))["view"] == "generator"
                assert (await read(ws))["view"] == "profiles"
                assert (await read(ws))["type"] == "work"
                await ws.send("not json") # (passed over)
                await ws.send(json.dumps({"type": "select", "id": 1}))
                assert await read(ws) == {"type": "messages", "view": "monitor", "id": 1, "items": [{"n": 0}], "reset": True}
                with open(tmp_path/"1_a"/"messages.jsonl", "a") as f:
                    f.write('{"n": 1}\n')
                while (msg := await read(ws))["type"] != "messages":
                    pass
                assert msg["items"] == [{"n": 1}] and not msg["reset"]
    asyncio.run(run())
