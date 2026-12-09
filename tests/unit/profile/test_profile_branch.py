"""Profiles that fan out: a trunk, then branches reading the same blocks, a header in one driving another
(rpps.profile.branch)"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.types import Rep
from rpps.errors import ConfigError
from rpps.profile.branch import Taken, Counters, take_index, in_items
from rpps.profile.profile import Profile
from support.signals import hard as bits_of

def channel_bits(bits, flush=True, stream=None):
    d = rp.Data(np.asarray(bits, bool), flush=flush, stream=stream)
    return d.derive(d.data, d.CAT, d.DT, rep=Rep.CHANNEL)

@pytest.fixture(autouse=True)
def codes_table(tmp_path, monkeypatch):
    """A table from the header's length field to a code name (a control's strings come from fields or a table's columns)"""
    d = tmp_path / "table" / "test_branch"
    d.mkdir(parents=True)
    (d / "codes.json").write_text('{"comment": "test", "key": "length", "columns": ["length", "code"], '
                                  '"rows": [[20, "hamming/15_11"]]}')
    monkeypatch.setattr(rp._config.current, "_EXTRA", [tmp_path] + list(rp._config.current._EXTRA))

def profile(order=("head", "body"), drive="fec", frame=None):
    """head: the BLE advertising header (CRC-24) of the bits; body: a Hamming code over the same bits, its code switched to
    (15, 11) by a header of 20 bytes in the head branch"""
    return Profile("test/branch", {
        "steps": [{"branch": "split", "order": list(order), "frame": frame, "branches": {
            "head": [{"code": "uncoded", "id": "unc"}, {"link": "header", "id": "hdr", "name": "ble_adv"}],
            "body": [{"code": "block", "id": "fec", "name": "hamming/7_4"}]}}],
        "controls": {"hdr": {"table": "test_branch/codes", "drive": {drive: {"name": "code"}}}}})

@pytest.fixture
def framed(rng):
    msg = rng.integers(0, 2, 8*20).astype(bool)
    return np.asarray((rp.Data(msg) * rp.link.load("header/ble_adv")).data).astype(bool) # 16 + 160 + 24 = 200 bits

def test_branches_read_the_same_block_and_give_each_their_output(framed):
    out = profile().rx()(channel_bits(framed))
    assert set(out) == {"head", "body"}
    assert out["head"].stream is not out["body"].stream # each branch is a stream of its own
    assert out["head"].stream.est["ble_adv"]["frames"] == 1

def test_a_header_in_one_branch_drives_the_next(framed):
    """The header's fields apply from its payload's first bit (16): the body decodes (7, 4) up to there (bits 14 and 15, a
    codeword cut short, dropped) and (15, 11) from there"""
    out = profile().rx()(channel_bits(framed))
    h = lambda name, b: bits_of(channel_bits(b) / rp.code.load(f"block/hamming/{name}"))
    want = np.concatenate((h("7_4", framed[:14]), h("15_11", framed[16:16 + (200 - 16)//15*15])))
    assert np.array_equal(bits_of(out["body"]), want)
    undriven = bits_of(channel_bits(framed[:len(framed)//7*7]) / rp.code.load("block/hamming/7_4"))
    assert not np.array_equal(bits_of(out["body"]), undriven[:len(want)])

def test_a_branch_cannot_drive_one_that_ran_before_it(framed):
    with pytest.raises(ConfigError, match="runs before it"):
        profile(order=("body", "head")).rx()

def test_branch_step_is_last_and_its_frame_transmits():
    with pytest.raises(ConfigError, match="the last"):
        Profile("t", {"steps": [{"branch": "b", "branches": {"a": [{"code": "uncoded"}]}}, {"code": "uncoded"}]})
    assert type(profile().tx()).__name__ == "BranchTxRunner" # (the branch step describes the frame: no "tx" needed)
    with pytest.raises(ConfigError, match="several branches"):
        Profile("t", {"steps": [{"branch": "b", "branches": {"a": [{"code": "uncoded", "id": "u"}],
                                                           "c": [{"code": "uncoded", "id": "u"}]}}]})

def test_a_unit_counts_the_frame_in_its_items():
    """`frame` and fixed `take` ranges count frame items (symbols), the receiver reads `unit` trunk items each"""
    spec = {"frame": 10, "unit": 4, "take": {"a": [[0, 3], [5, None]], "b": {"ranges": [[0, 1]], "every": 2, "unit": 1}}}
    assert in_items(spec, "t") == (40, {"a": [[0, 12], [20, None]], "b": {"ranges": [[0, 4]], "every": 8, "unit": 4}})
    assert in_items({"take": {"a": [[0, 3]]}}, "t") == (None, {"a": [[0, 3]]})
    with pytest.raises(ConfigError, match="fixed ranges"):
        in_items({"unit": 2, "take": {"a": {"step": "h", "ranges": [[0, 1]]}}}, "t")
    with pytest.raises(ConfigError, match="whole number"):
        in_items({"unit": 1.5}, "t")

def test_transmit_only_branches_are_built_to_transmit_alone():
    spec = lambda only, order=None: Profile("t", {"steps": [{"branch": "b", "transmit_only": only,
        **({"order": order} if order else {}), "branches": {"a": [{"code": "uncoded", "id": "u"}],
                                                            "c": [{"code": "uncoded", "id": "v"}]}}]})
    p = spec(["c"])
    assert list(p.rx().chains) == ["a"] and set(p.tx().chains) == {"a", "c"}
    with pytest.raises(ConfigError, match="transmit_only"):
        spec(["x"])
    with pytest.raises(ConfigError, match="branches read"):
        spec(["c"], ["a", "c"])

def test_a_known_word_from_a_step_names_one_that_has_words():
    p = Profile("t", {"steps": [{"branch": "b", "known": [{"range": [0, 4], "sequence": {"step": "u"}}],
                                 "branches": {"a": [{"code": "uncoded", "id": "u"}]}}]})
    with pytest.raises(ConfigError, match="names a step with"):
        p.tx()

def test_counters_count_both_ways():
    """One counter from a step's fields and their age on receive, from k on transmit; the rest worked out from it"""
    c = Counters({"fn": {"step": "h", "rx": "10*n", "tx": "f0 + k", "mod": 26, "values": {"f0": 3}}, "half": "fn // 13"}, "t")
    assert c.step == "h" and c.names == ["fn", "half"]
    assert c.receive({"n": 2, "age": 3}) == {"fn": 23, "half": 1} and c.receive({"n": 2, "age": 4}) == {"fn": 24, "half": 1}
    assert c.receive({"n": 2, "age": 6}) == {"fn": 0, "half": 0} # (mod 26)
    assert c.receive({}) == {} and c.receive({"m": 1, "age": 0}) == {} # (nothing published yet, or not its fields)
    assert [c.transmit(k)["fn"] for k in (0, 22, 23)] == [3, 25, 0]
    with pytest.raises(ConfigError, match="the first is the one counted"):
        Counters({"half": "fn // 13", "fn": {"step": "h", "rx": "n", "tx": "k"}}, "t")
    with pytest.raises(ConfigError, match="takes"):
        Counters({"fn": {"step": "h", "rx": "n"}}, "t")

def test_a_select_names_the_branch_step_for_its_counters():
    with pytest.raises(ConfigError, match="has no \"counters\""):
        Profile("t", {"steps": [{"branch": "b", "frame": 8, "select": {"a": {"step": "b", "when": "fn > 1"}},
                                 "branches": {"a": [{"code": "uncoded"}]}}]}).rx()

def test_controls_name_steps_inside_branches():
    with pytest.raises(ConfigError, match="no such step"):
        profile(drive="nope")

@pytest.mark.parametrize("cut", [10, 16, 17, 100])
def test_the_block_cut_does_not_matter(framed, cut):
    """The body may have read part of the stream when the header's fields arrive: they apply at their own position"""
    whole = profile(frame=200).rx()(channel_bits(framed))
    rx = profile(frame=200).rx() # The header's frame is 200 bits: the branches read it whole
    a = rx(channel_bits(framed[:cut], flush=False))
    b = rx(channel_bits(framed[cut:], stream=a["body"].stream)) # (any stream: the runner keeps its branches' own)
    assert np.array_equal(np.concatenate((bits_of(a["body"]), bits_of(b["body"]))), bits_of(whole["body"]))

@pytest.mark.parametrize("ranges", [[(0, 4), (6, 9)], [(6, 9), (0, 4)], [(7, None), (0, 2), (3, 5)]])
def test_taken_positions_whatever_the_order_of_the_ranges(ranges):
    """A trunk position's branch position: of the first item, in the order the branch reads them, at or after it"""
    t = Taken(ranges, 1)
    for k in range(3):
        t.add(100 + 10*k, 10, take_index(ranges, 1, 10))
    read = [100 + 10*k + int(i) for k in range(3) for i in take_index(ranges, 1, 10)] # trunk positions, in branch order
    n = len(read)//3
    for pos in range(95, 130):
        frame = max((pos - 100)//10, 0)
        want = next((b for b in range(frame*n, len(read)) if read[b] >= pos), len(read))
        assert t.to_branch(pos) == want, pos
    assert [t.to_trunk(b) for b in range(len(read))] == read

def test_a_position_a_hair_past_a_frames_start_is_its_first_item():
    """Positions carried through rates are floats: a change at a frame's start must not skip the frame's first item"""
    from rpps.profile.branch import Taken
    taken = Taken([[0, None]], 1)
    taken.add(1000, 100, taken.index(100))
    assert taken.to_branch(1000 + 1e-9) == 0 and taken.to_branch(1000 - 1e-9) == 0 and taken.to_branch(1000.5) == 1
