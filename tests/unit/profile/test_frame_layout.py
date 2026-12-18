"""rp.profile.layout: where a decoded frame's fields are among its bits"""
import numpy as np

import rpps as rp
from rpps.link.fields import Schema


def test_spans_of_fields_groups_and_conditions():
    s = Schema([{"name": "n", "bits": 4}, {"name": "skip", "bits": 4, "if": "n == 0"},
                {"name": "items", "repeat": "n", "fields": [{"name": "v", "bits": 3}]}])
    bits = np.array([0, 0, 1, 0, 1, 0, 1, 0, 1, 1], bool)
    assert s.spans(bits) == [("n", 0, 4), ("items[0].v", 4, 3), ("items[1].v", 7, 3)]
    assert s.spans(bits[:8]) == [("n", 0, 4), ("items[0].v", 4, 3)]

def test_an_ais_frames_fields_are_where_they_were_read():
    payload = bytes.fromhex("0468656c6c6f20727070732074657374206d657373616765")
    m = rp.profile.Message("ais/vhf", "frame", payload=payload, bits=192, crc_ok=True, frame=payload + bytes.fromhex("43e6"),
                           frame_bits=208, parts={"payload": (0, 192), "fcs": (192, 16)})
    out = rp.profile.layout(m)
    assert [p["name"] for p in out["parts"]] == ["payload", "fcs"] and len(out["bits"]) == 208
    by = {f["name"]: f for f in out["fields"]}
    assert by["mmsi"]["ranges"] == [[8, 30]] and by["mmsi"]["value"] == int(out["bits"][8:38], 2)
    assert by["status"]["label"] == "at anchor"

def test_a_message_of_no_known_profile_has_its_parts_alone():
    out = rp.profile.layout({"profile": "not/here", "kind": "frame", "payload": "f0", "bits": 8})
    assert out == {"bits": "11110000", "parts": [{"name": "payload", "first": 0, "bits": 8}], "fields": []}
