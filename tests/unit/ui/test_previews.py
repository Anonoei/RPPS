"""The pictures of definitions: each kind that has one gives parts the page can draw"""
import pytest

from rpps.ui import previews, settings

CASES = {
    ("fec", "block/ldpc/dvbs2_64800_2_3"): {"facts", "ldpc"},
    ("fec", "conv/k7_133_171/3_4"): {"facts", "trellis", "puncture"},
    ("crc", "crc10_gsm"): {"facts", "register"},
    ("scramble", "feedthrough/g3ruh"): {"facts", "register"},
    ("interleave", "block/aero"): {"facts", "scatter"},
    ("constellation", "apsk/16apsk"): {"facts", "points", "map"},
    ("pulse", "rrc/0p35"): {"curve", "eye", "response"},
    ("filter", "iir/butter/lowpass_4_0p1"): {"curve", "response"},
    ("ofdm", "dvbt/1k"): {"facts", "carriers", "cells"},
    ("table", "dab/uep"): {"facts", "table"},
}


@pytest.mark.parametrize("key", CASES, ids=lambda k: "/".join(k))
def test_a_definition_gives_its_pictures(key):
    got = previews.of(*key)
    assert got and got["show"] == "parts"
    assert CASES[key] <= {p["show"] for p in got["parts"]}


def test_a_domain_without_a_builder_gives_none():
    assert previews.of("sequence", "word/p25_fs") is None


def test_a_header_with_no_fields_is_drawn_as_its_payload_and_check():
    fields = previews.of("header", "link/aero_su")["parts"][1]["fields"]
    assert [f["part"] for f in fields] == ["payload", "fcs"] and fields[1]["bits"] == "16"


def test_a_trellis_gives_the_known_free_distance():
    facts = dict(previews.of("fec", "conv/k7_133_171/1_2")["parts"][0]["facts"])
    assert facts["free distance"] == "10" and facts["states"] == "64"


def test_a_spectrum_of_a_signal_finds_its_width():
    import numpy as np
    rng = np.random.default_rng(0)
    x = np.convolve(rng.standard_normal(40000) + 1j*rng.standard_normal(40000), np.hanning(16)/8, "same") # (low pass)
    got = previews.spectrum(x, 1e6)
    assert got["complex"] and len(got["db"]) == 512 and 1e5 < got["obw"] < 4e5


def test_what_a_code_does_is_made_on_request_and_says_how_far_it_is():
    assert previews.of("fec", "block/bch/ccsds_tc")["behavior"] is True
    assert not any(p["show"] == "lines" for p in previews.of("fec", "block/bch/ccsds_tc")["parts"])
    said = []
    made = previews.behavior("fec", "block/bch/ccsds_tc", lambda fraction, text: said.append(fraction))
    lines = [p for p in made["parts"] if p["show"] == "lines"]
    assert len(lines) == 2 and lines[1]["ylim"] == [settings.previews.BLER_FLOOR, 1] and lines[1]["x"][-1] == settings.previews.EBN0_TOP
    assert said == sorted(said) and said[-1] == 1.0


def test_a_constellation_gives_its_symbol_errors_against_es_n0():
    line = previews.behavior("constellation", "psk/qpsk")["parts"][0]
    assert line["x"][0] == 0 and line["series"][0]["y"][0] > line["series"][0]["y"][-1]


def test_a_definition_with_nothing_to_run_has_no_behavior():
    assert previews.behavior("crc", "crc16_x25") is None


def test_a_pulse_a_scrambler_and_a_frame_do_what_they_are_asked():
    pulse = previews.behavior("pulse", "rrc/0p35")["parts"]
    assert pulse[0]["series"][1]["name"] == "ideal BPSK" and pulse[0]["x"][-1] == settings.previews.PULSE_EBN0_TOP
    dip = pulse[1]["series"][0]["y"]
    assert min(dip) == dip[len(dip)//2]  # (the best moment to decide is the middle)
    runs, spectrum = previews.behavior("scramble", "additive/dvb_energy")["parts"]
    zeros, alternating, ideal = (s["y"] for s in runs["series"])
    assert abs(zeros[0] - 0.5) < 0.05 and ideal[1] == 0.25  # (half the runs are one bit long)
    assert max(spectrum["series"][1]["y"]) < 6 and max(spectrum["series"][0]["y"]) == 15  # (the pattern's line, spread flat)
    size, share = previews.behavior("frame", "hdlc")["parts"]
    assert all(b > 8*k for k, b in zip(size["x"], size["series"][0]["y"])) and share["series"][0]["y"][-1] > share["series"][0]["y"][0]


def test_a_beacon_has_charts_of_what_it_does_when_asked_for():
    assert previews.behaves("beacon", {"base": "beacon"}) and not previews.behaves("beacon", {"abstract": True})


def test_a_beacons_build_can_be_given_up_on_in_the_middle():
    import time

    from rpps.ui import profiles
    calls = []
    def give_up(fraction, text):
        calls.append(text)
        if len(calls) > 2:
            raise previews.Stopped()
    began = time.time()
    done = profiles.behaved("beacon/lte", give_up)
    assert done == {"ref": "beacon/lte", "stopped": True} and time.time() - began < 15 and len(calls) > 2
