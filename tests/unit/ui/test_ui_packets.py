"""The workbench cuts raw bits into packets, finds their check and names their fields"""
import json

import numpy as np
import pytest

from rpps.cli import main
from rpps.ui.workbench import Workbench


def _crc16(data):
    r = 0xFFFF
    for byte in data:
        r ^= byte << 8
        for _ in range(8):
            r = ((r << 1) ^ 0x1021 if r & 0x8000 else r << 1) & 0xFFFF
    return r.to_bytes(2, "big")

def _file(path, word, payload, rng, frames=300):
    """Frames of `word`, a type byte, a counter, a length, some bytes and a CRC-16, behind a few stray bits"""
    out = []
    for i in range(frames):
        body = bytes([0xA5, i & 255, 16]) + rng.integers(0, 256, 3, np.uint8).tobytes() + payload(i)
        out.append(word + body + _crc16(body))
    bits = np.concatenate((rng.integers(0, 2, 137, np.uint8), np.unpackbits(np.frombuffer(b"".join(out), np.uint8))))
    path.write_bytes(np.packbits(bits).tobytes())
    return path

TEXT = lambda i: b"HELLO %05d " % i

@pytest.mark.parametrize("word,text", [(bytes.fromhex("1acffc1d"), True),   # a shipped marker
                                       (bytes.fromhex("934b7e1c"), False),  # no one's: a constant at a period
                                       (bytes.fromhex("934b7e1c"), True)])  # with constant text longer than it
@pytest.mark.kernels
def test_bits_become_checked_packets(tmp_path, rng, word, text):
    payload = TEXT if text else lambda i: rng.integers(0, 256, 12, np.uint8).tobytes()
    with Workbench(_file(tmp_path/"frames.bin", word, payload, rng), dest=tmp_path/"mine") as w:
        said = w.build()
        assert w.steps[-1]["link"] == "header", (said, w.steps)
        messages = w.messages(len(w.steps))
        assert w.state()["layers"][-1]["messages"] >= 290 and all(m["crc_ok"] for m in messages)
        assert messages[1]["fields"], messages[1]
        w.save("mine/packets") # (with the header and the crc it guessed)
        assert {f.parts[-3] if f.parts[-2] == "guess" else f.parts[-2] for f in (tmp_path/"mine").rglob("*.json")} \
            >= {"crc", "link"}

@pytest.mark.kernels
def test_a_report_of_the_messages(tmp_path, rng):
    with Workbench(_file(tmp_path/"frames.bin", bytes.fromhex("1acffc1d"), TEXT, rng), dest=tmp_path/"mine") as w:
        w.add(*w.search()[0]["steps"])
        assert w.messages(len(w.steps))[0]["crc_ok"] is not False
        found = w.search()
        assert found[0]["drop"] == 1 and found[0]["steps"][-1]["link"] == "header"
        assert "CRC-16" in found[-1]["report"] and "counter" in found[-1]["report"]
        w.apply(0)
        assert w.steps[-1]["link"] == "header" and all("message" not in s for s in w.steps)

@pytest.mark.kernels
def test_rpps_rx_reads_the_bits_a_profile_was_made_from(tmp_path, rng, capsys, config_layer): # (--config adds)
    path = _file(tmp_path/"frames.bin", bytes.fromhex("1acffc1d"), TEXT, rng)
    with Workbench(path, dest=tmp_path/"mine") as w:
        w.build()
        w.save("mine/packets")
        assert " --as bits " in w.use("mine/packets")
    for said in (["--as", "bits"], []): # (said, or by what the profile's first step takes)
        assert main(["rx", "mine/packets", str(path), *said, "--config", str(tmp_path/"mine"), "--messages"]) == 0
        lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert len(lines) >= 290 and all(m["crc_ok"] for m in lines)
