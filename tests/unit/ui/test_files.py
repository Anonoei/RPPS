"""Files of the server's folders, and what Start does with each kind (rpps.ui.files)"""
import asyncio
import json

import numpy as np
import pytest

pytest.importorskip("websockets")
from websockets.asyncio.client import connect

from rpps.cli import service
from rpps.ui.files import Folders
from rpps.ui.server import Server


def test_a_folder_is_listed_and_nothing_outside_it_is_reached(tmp_path):
    top = tmp_path/"top"
    (top/"sub").mkdir(parents=True)
    (tmp_path/"secret").write_text("no")
    (top/"a.cf32").write_bytes(bytes(80))
    (top/"r.sigmf-meta").write_text("{}")
    (top/"r.sigmf-data").write_bytes(bytes(40))
    (top/".hidden").write_text("")
    (top/"out").symlink_to(tmp_path/"secret")
    folders = Folders([top])
    got = folders.list(0)
    assert got["dirs"] == ["sub"]
    assert got["files"] == [{"name": "a.cf32", "size": 80}, {"name": "r.sigmf-meta", "size": 40}]
    assert folders.list(0, "sub")["path"] == "sub"
    for bad in ("../secret", str(tmp_path/"secret"), "out", "sub/../../secret"):
        with pytest.raises(ValueError, match="outside"):
            folders.file(0, bad)
    for root in (1, -1, None, "0"):
        with pytest.raises(ValueError, match="no such folder"):
            folders.list(root)
    with pytest.raises(ValueError, match="no such folder"):
        Folders([tmp_path/"nothing"])

async def until(ws, kind, check=lambda m: True):
    while True:
        got = await asyncio.wait_for(ws.recv(), 60)
        if isinstance(got, str):
            m = json.loads(got)
            assert m["type"] != "error", m["text"]
            if m["type"] == kind and check(m):
                return m

def test_bits_of_the_servers_are_picked_and_started(tmp_path):
    frame = np.unpackbits(np.frombuffer(b"\x1a\xcf\xfc\x1d" + bytes(range(40)), np.uint8))
    np.packbits(np.tile(frame, 40)).tofile(tmp_path/"took.bin")
    async def run():
        async with Server(port=0, poll=0.05, work=tmp_path/"work", files=[tmp_path]) as s:
            async with connect(f"ws://127.0.0.1:{s.port}/ws", max_size=None) as ws:
                await until(ws, "work", lambda m: m["roots"] == [tmp_path.name] and m["opened"] is None)
                say = lambda **m: ws.send(json.dumps(m))
                await say(type="browse", root=0, path="")
                assert "took.bin" in [f["name"] for f in (await until(ws, "files"))["files"]]
                await say(type="pick", root=0, path="took.bin", kind="bits", format="bytes")
                await until(ws, "work", lambda m: m["opened"] == {"name": "took.bin", "kind": "bits", "fs": None})
                await say(type="start", **{"from": "file"})
                await until(ws, "show", lambda m: True)
                await until(ws, "state", lambda m: m.get("view") == "workbench" and len(m.get("layers", [])) > 1)
                assert s.app.work.running is None
    asyncio.run(run())

def test_the_config_file_names_folders(tmp_path):
    (tmp_path/"serve.toml").write_text('files = ["/a", "/b"]\n')
    assert service.config_args(tmp_path/"serve.toml") == ["--files=/a", "--files=/b"]

def test_a_file_is_in_the_servers_folders_or_not(tmp_path):
    from rpps.ui.files import Folders
    (tmp_path/"in").mkdir()
    (tmp_path/"in"/"a.cf32").write_bytes(b"")
    (tmp_path/"b.cf32").write_bytes(b"")
    folders = Folders([tmp_path/"in"])
    assert folders.has(tmp_path/"in"/"a.cf32")
    assert not folders.has(tmp_path/"b.cf32") and not folders.has(tmp_path/"in"/"none")
