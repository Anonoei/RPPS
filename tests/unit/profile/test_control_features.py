"""Generic control features of profiles (rpps.profile.control, rpps.profile.branch, rpps.sync.FrameSync), on synthetic
signals: load arguments set by a header ("args.<key>"), an additive scrambler's offset and seed, a branch selected by an
earlier branch's header, and frames that overlap (two time slots)"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.types import Rep
from rpps.errors import ConfigError
from rpps._config import format_json
from support.blocks import cuts

def put(root, path, obj):
    f = root / f"{path}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(format_json(obj))

@pytest.fixture
def defs(tmp_path, config_layer):
    """A repetition code of a loaded length, a header giving it, a sequence and its scrambler, a header of a seed and slot"""
    put(tmp_path, "fec/block/test_ctl/rep", {"type": "expr", "params": {"n": {"default": 1, "min": 1}},
                                             "k": 1, "bits": {"each": "'m0'", "n": {"param": "n"}}})
    put(tmp_path, "header/link/test_ctl_rate", {"type": "link", "fields": [{"name": "n", "bits": 8}],
                                                "payload": "24", "framed": True, "length": 32})
    put(tmp_path, "sequence/test_ctl/pn9", {"type": "recurrence",
                                            "sequences": [{"length": 9, "taps": [0, 4], "init": 511}]})
    put(tmp_path, "scramble/additive/test_ctl", {"type": "additive", "sequence": "test_ctl/pn9"})
    put(tmp_path, "sequence/test_ctl/gold", {"type": "recurrence", "params": {"init": 5},
                                             "sequences": [{"length": 9, "taps": [0, 4], "init": 511},
                                                           {"length": 9, "taps": [0, 5], "init": {"param": "init"}}]})
    put(tmp_path, "scramble/additive/test_ctl_gold", {
        "type": "additive", "params": {"init": 5},
        "sequence": {"name": "test_ctl/gold", "args": {"init": {"param": "init"}}}})
    put(tmp_path, "header/link/test_ctl_seed", {"type": "link", "fields": [{"name": "seed", "bits": 12},
                                                                          {"name": "slot", "bits": 4}],
                                                "payload": "0", "framed": True, "length": 16})
    put(tmp_path, "header/link/test_ctl_kind", {"type": "link", "fields": [{"name": "kind", "bits": 8}], "crc": "crc8_dvbs2",
                                                "payload": "0", "framed": True, "length": 16})
    config_layer(tmp_path)
    return tmp_path

def channel_bits(bits, flush=True, stream=None):
    d = rp.Data(np.asarray(bits, bool), flush=flush, stream=stream)
    return d.derive(d.data, d.CAT, d.DT, rep=Rep.CHANNEL)

def feed(runner, bits, blocks):
    """The runner's outputs for bits cut into blocks (`blocks`, the last ending the stream): per call"""
    stream, outs, i = None, [], 0
    blocks = [b for b in blocks if b > 0]
    for k, b in enumerate(blocks):
        d = channel_bits(bits[i:i + b], flush=k == len(blocks) - 1, stream=stream)
        stream, i = d.stream, i + b
        outs.append(runner(d))
    return outs, stream

def joined(outs, branch=None):
    return np.concatenate([np.asarray((o if branch is None else o[branch]).data) for o in outs]).astype(bool)

def reports(runner, stream, what):
    if isinstance(runner, rp.profile.Runner):
        return [r for r in stream.control.reports if r["what"] == what]
    return [r for r in stream.states[runner][what[0]].control.reports if r["what"] == what[1]]

# ---- load arguments set by a header

RATE = {"steps": [{"code": "block", "id": "rep", "name": "test_ctl/rep", "args": {"n": 1}},
                  {"link": "header", "id": "hdr", "name": "test_ctl_rate"}],
        "controls": {"hdr": {"default": {"n": 1}, "reach": 64, "drive": {"rep": {"args.n": "n"}}}}}

def rate_frames(rng, rates):
    """Frames of an 8-bit header (the payload's repetition n, sent once each bit) and 24 payload bits sent n times"""
    sent, payloads = [], []
    for n in rates:
        head = ((n >> np.arange(7, -1, -1)) & 1).astype(bool)
        p = rng.integers(0, 2, 24).astype(bool)
        sent += [head, np.repeat(p, n)]
        payloads.append(p)
    return np.concatenate(sent), np.concatenate(payloads)

@pytest.mark.parametrize("block", [None, 1, 7, 100])
def test_a_late_header_restarts_an_earlier_step_with_new_arguments(defs, rng, block):
    """The header is read after the step it drives: the runner re-runs from the payload, at a new rate, and the positions
    go on right through both changes (the payload, then back to the default for the next header)"""
    rates = [3, 3, 1, 5, 5, 2]
    sent, payload = rate_frames(rng, rates)
    p = rp.profile.Profile("test/rate", RATE)
    rx = p.rx()
    outs, stream = feed(rx, sent, [len(sent)] if block is None else [block]*(len(sent)//block) + [len(sent) % block])
    assert np.array_equal(joined(outs), payload)
    got = rx.take_messages()
    assert [m.fields["n"] for m in got] == rates
    assert [m.sample for m in got] == list(np.cumsum([0] + [8 + 24*n for n in rates[:-1]]))
    assert not reports(rx, stream, "refused") and reports(rx, stream, "restart")

def test_the_same_value_restarts_nothing(defs, rng):
    """A header repeating the step's own value: no restart at all"""
    sent, payload = rate_frames(rng, [1, 1, 1])
    rx = rp.profile.Profile("test/rate", RATE).rx()
    outs, stream = feed(rx, sent, [len(sent)])
    assert np.array_equal(joined(outs), payload)
    assert not reports(rx, stream, "restart")

def test_a_value_the_definition_refuses_is_reported(defs, rng):
    sent, payload = rate_frames(rng, [1])
    bad = np.concatenate((np.zeros(8, bool), payload, sent)) # n = 0: below the definition's minimum
    rx = rp.profile.Profile("test/rate", RATE).rx()
    outs, stream = feed(rx, bad, [len(bad)])
    assert reports(rx, stream, "refused")[0]["params"] == {"args.n": 0}
    assert np.array_equal(joined(outs), np.concatenate((payload, payload)))

def test_load_arguments_are_checked_on_loading(defs):
    bad = {**RATE, "controls": {"hdr": {"drive": {"rep": {"args.m": "n"}}}}}
    with pytest.raises(ConfigError, match="takes \\['n'\\]"):
        rp.profile.Profile("t", bad)
    with pytest.raises(ConfigError, match="cannot take"):
        rp.profile.Profile("t", {**RATE, "controls": {"hdr": {"drive": {"rep": {"params.n": "n"}}}}})

def test_a_step_built_again_shares_the_loaded_definition(defs):
    """A step built again for the same parameters is the one built before, and a new name loads with the step's args"""
    p = rp.profile.Profile("t", {"steps": [{"code": "block", "id": "rep", "name": "test_ctl/rep", "args": {"n": 2}}]})
    step = p.steps[0]
    a, b = step.rebuild({"args.n": 3}), step.rebuild({"args.n": 3})
    assert a is b and a.rx[0][1] is not step.rx[0][1] # (built again for the same parameters: the one built before)
    assert step.rebuild({"args.n": 4}).rx[0][1].decoder is not a.rx[0][1].decoder
    assert a.rx[0][1].load_args == {"n": 3} and a.rx[0][1].d_den == 3 and step.rx[0][1].d_den == 2
    op = a.rx[0][1]
    op.control(name="test_ctl/rep")
    assert op.d_den == 3

def test_constellation_params_are_load_arguments():
    p = rp.profile.Profile("t", {"steps": [{"symbol": "constellation", "id": "map", "name": "apsk/dvbs2_16apsk",
                                            "params": {"rate": "3/4"}}]})
    st = p.steps[0]
    assert st.takes_change("params.rate") == "restart" and st.takes_change("args.rate") is None
    assert not np.allclose(st.rebuild({"params.rate": "2/3"}).rx[0][1].points, st.rx[0][1].points)

def test_load_arguments_are_not_for_a_parallel_region(defs):
    obj = {"steps": [{"code": "uncoded", "id": "u"}, {"code": "block", "id": "rep", "name": "test_ctl/rep"}],
           "controls": {"u": {"drive": {"rep": {"args.n": "n"}}}}, "parallel": "rep"}
    with pytest.raises(ConfigError, match="parallel region"):
        rp.profile.Profile("t", obj)

# ---- an additive scrambler's offset and seed

def pn(seed, n, start=0):
    return rp.sequence.load("test_ctl/pn9").seeded(seed).bits(n, start).astype(bool)

def test_scrambler_offset_holds_at_every_frame(defs, rng):
    s = rp.code.scram.load("additive/test_ctl")
    s.control(length=50, offset=100)
    x = rng.integers(0, 2, 130).astype(bool)
    y = np.asarray((channel_bits(x) / s).data).astype(bool)
    want = np.concatenate([x[i:i + 50] ^ pn(511, len(x[i:i + 50]), 100) for i in range(0, 130, 50)])
    assert np.array_equal(y, want)

def descramble(s, x, blocks, at=None):
    """x through the scrambler block by block, its stream's state carried; at: {position: control arguments}"""
    stream, ctx, out, i = None, {}, [], 0
    for k, b in enumerate(blocks):
        if at and i in at:
            s.control(**at[i])
        d = channel_bits(x[i:i + b], flush=k == len(blocks) - 1, stream=stream)
        stream, i = d.stream, i + b
        y = d.derive(d.data, d.CAT, d.DT, ctx={**ctx, "flush": d.flush}, rep=d.REP) / s
        ctx = y.ctx
        out.append(np.asarray(y.data).astype(bool))
    return np.concatenate(out)

@pytest.mark.parametrize("frames", ["length", "period"])
def test_a_seed_alone_holds_from_the_next_frame(defs, rng, frames):
    """Set 20 bits into a frame: the frame is finished with the old one, whatever the block cut"""
    x = rng.integers(0, 2, 150).astype(bool)
    want = x ^ np.concatenate((pn(511, 50), pn(77, 50), pn(77, 50)))
    for blocks in ([20, 30, 100], [20, 110, 20], [20] + [1]*130):
        s = rp.code.scram.load("additive/test_ctl")
        if frames == "length":
            s.control(length=50)
        else:
            s.period = 50
        assert np.array_equal(descramble(s, x, blocks, {20: {"seed": 77}}), want)

def test_a_seed_with_no_frames_restarts_there(defs, rng):
    s = rp.code.scram.load("additive/test_ctl")
    x = rng.integers(0, 2, 60).astype(bool)
    y = descramble(s, x, [20, 40], {20: {"seed": 77, "offset": 3}})
    assert np.array_equal(y, x ^ np.concatenate((pn(511, 20), pn(77, 40, 3))))

def test_seed_needs_a_component_when_there_are_several(defs):
    assert "seed" not in rp.code.scram.load("additive/test_ctl_gold").CONTROLS
    p = rp.profile.Profile("t", {"steps": [{"code": "scramble", "id": "s", "name": "additive/test_ctl_gold",
                                            "seed_component": 1, "seed": 9}]})
    op = p.steps[0].rx[0][1]
    x = np.zeros(40, bool)
    want = rp.sequence.load("test_ctl/gold", init=9).bits(40).astype(bool)
    assert np.array_equal(np.asarray((channel_bits(x) / op).data).astype(bool), want)
    with pytest.raises(ConfigError, match="seed"):
        op.control(seed=1 << 9)
    with pytest.raises(ConfigError, match="cannot take"):
        rp.profile.Profile("t", {"steps": [{"code": "uncoded", "id": "u"},
                                           {"code": "scramble", "id": "s", "name": "additive/test_ctl_gold"}],
                                 "controls": {"u": {"drive": {"s": {"seed": "x"}}}}})

def test_scrambler_arguments_set_by_a_header(defs):
    """(transmitting: the schedule's field, through "calc")"""
    p = rp.profile.Profile("t", {"steps": [{"code": "uncoded", "id": "u"},
                                           {"code": "scramble", "id": "s", "name": "additive/test_ctl_gold"}],
                                 "controls": {"u": {"schedule": [{"c": 3}], "drive": {"s": {"args.init": {"calc": "c"}}}}}})
    x = np.zeros(40, bool)
    y = np.asarray(p.tx()(rp.Data(x)).data).astype(bool)
    assert np.array_equal(y, rp.sequence.load("test_ctl/gold", init=3).bits(40).astype(bool))

def seeded_profile():
    """Frames of 16 + 48 bits: a header (seed, slot) in one branch; the other's descrambler takes the seed and starts at
    slot * 48 of its sequence"""
    return rp.profile.Profile("test/seed", {
        "steps": [{"branch": "split", "frame": 64, "take": {"info": [[0, 16]], "data": [[16, 64]]}, "branches": {
            "info": [{"code": "uncoded", "id": "u"}, {"link": "header", "id": "lich", "name": "test_ctl_seed"}],
            "data": [{"code": "scramble", "id": "scr", "name": "additive/test_ctl", "length": 48}]}}],
        "controls": {"lich": {"drive": {"scr": {"seed": "seed", "offset": {"calc": "slot*48"}}}}}})

def test_a_seed_from_an_earlier_branch(defs, rng):
    frames = [(0x155, 0), (0x155, 1), (0x0A7, 2), (0x0A7, 3), (0x1FF, 0)]
    sent, payload = [], []
    for seed, slot in frames:
        head = np.concatenate((((seed >> np.arange(11, -1, -1)) & 1), ((slot >> np.arange(3, -1, -1)) & 1))).astype(bool)
        p = rng.integers(0, 2, 48).astype(bool)
        sent += [head, p ^ pn(seed, 48, slot*48)]
        payload.append(p)
    sent, payload = np.concatenate(sent), np.concatenate(payload)
    for blocks in cuts(len(sent))[:1] + ([13]*(len(sent)//13) + [len(sent) % 13], [100, 1, len(sent) - 101]):
        outs, _ = feed(seeded_profile().rx(), sent, blocks)
        assert np.array_equal(joined(outs, "data"), payload)

# ---- a branch selected by an earlier branch's header

def kinds_profile(fresh=True, order=("info", "voice")):
    return {"steps": [{"branch": "split", "frame": 32, "order": list(order),
                       "take": {"info": [[0, 16]], "voice": [[16, 32]]},
                       "select": {"voice": {"step": "lich", "when": "kind == 1", **({"fresh": True} if fresh else {})}},
                       "branches": {"info": [{"code": "uncoded", "id": "u"},
                                             {"link": "header", "id": "lich", "name": "test_ctl_kind"}],
                                    "voice": [{"code": "uncoded", "id": "v"}]}}]}

def kind_frames(rng, kinds):
    """Frames of a header (kind, CRC-8; None: a header that fails its check) and 16 bits"""
    h = rp.link.load("header/test_ctl_kind")
    sent, payloads = [], []
    for k in kinds:
        head = h.build({"kind": 1 if k is None else k})
        if k is None:
            head = head.copy()
            head[-1] ^= True
        p = rng.integers(0, 2, 16).astype(bool)
        sent += [head, p]
        payloads.append(p)
    return np.concatenate(sent), payloads

@pytest.mark.parametrize("fresh", [True, False])
def test_select_by_a_header_of_an_earlier_branch(defs, rng, fresh):
    kinds = [1, 2, 1, None, 2, None, 1]
    sent, payloads = kind_frames(rng, kinds)
    read = [0, 2, 6] if fresh else [0, 2, 3, 6] # (not fresh: an unread header leaves the last one's kind)
    want = np.concatenate([payloads[i] for i in read])
    for blocks in ([len(sent)], [1]*len(sent), [45]*(len(sent)//45) + [len(sent) % 45]):
        outs, _ = feed(rp.profile.Profile("t", kinds_profile(fresh)).rx(), sent, blocks)
        assert np.array_equal(joined(outs, "voice"), want)

def test_select_names_an_earlier_step(defs):
    with pytest.raises(ConfigError, match="does not run before"):
        rp.profile.Profile("t", kinds_profile(order=("voice", "info"))).rx()
    bad = kinds_profile()
    bad["steps"][0]["select"]["voice"]["step"] = "nope"
    with pytest.raises(ConfigError, match="no such step"):
        rp.profile.Profile("t", bad).rx()

def test_selecting_keeps_the_header_a_wanted_kind_needs(defs):
    obj = kinds_profile()
    obj["steps"][0]["branches"]["voice"][0]["message"] = {"bits": 16, "kind": "voice"}
    p = rp.profile.Profile("t", obj)
    assert p.needed({"voice"}) == {"v", "lich"}
    assert set(p.rx(kinds={"voice"}).chains) == {"info", "voice"}
    assert set(p.rx(kinds={"lich"}).chains) == {"info"}

# ---- frames that overlap: two time slots

def tdma(rng, n=6):
    """Two slots taking turns, a burst of 13 known symbols (each slot's own) and 51 of data: (symbols, preambles)"""
    pre = {name: np.exp(2j*np.pi*rng.integers(0, 4, 24)/4) for name in ("a", "b")}
    x = [np.exp(2j*np.pi*rng.integers(0, 4, 17)/4)]
    for i in range(n):
        x += [pre["ab"[i % 2]], np.exp(2j*np.pi*rng.integers(0, 4, 40)/4)]
    return np.concatenate(x).astype(np.complex64), pre

def frame_run(x, blocks, **kw):
    """(output, the frames published: (word, start)) of a frame sync over x cut into blocks"""
    fs = rp.sync.FrameSync(**kw)
    stream, out, i = None, [], 0
    blocks = [b for b in blocks if b > 0]
    for k, b in enumerate(blocks):
        d = rp.Data(x[i:i + b], stream=stream, flush=k == len(blocks) - 1)
        stream, i = d.stream, i + b
        out.append(np.asarray((d + fs).data))
    return np.concatenate(out), [(f["word"], at) for _, f, at, _, _, _ in
                                 [p for p in stream.control.published]]

def test_overlapping_frames_of_two_slots(rng):
    x, pre = tdma(rng)
    kw = dict(preamble=pre, length=192, threshold=0.8) # (a frame of three bursts: the other slot's syncs inside it)
    alone, found = frame_run(x, [len(x)], **kw)
    assert [at for _, at in found] == [17, 17 + 192] # without: one slot's, the other's inside them passed over
    whole, found = frame_run(x, [len(x)], overlap=True, **kw)
    starts = [17 + 64*i for i in range(6)]
    assert found == [("ab"[i % 2], s) for i, s in enumerate(starts)]
    frames = [x[s:s + 192] for s in starts]
    assert len(whole) == sum(len(f) for f in frames)
    assert np.allclose(np.abs(whole - np.concatenate(frames)), 0, atol=1e-3)
    for blocks in cuts(len(x))[2:] + ([1]*len(x), [64]*(len(x)//64) + [len(x) % 64]):
        y, f = frame_run(x, blocks, overlap=True, **kw)
        assert f == found and np.allclose(y, whole, atol=1e-5)

def test_the_batch_kernel_takes_offset_and_seed(defs):
    s = rp.code.scram.load("additive/test_ctl")
    k = s.kernel({"length": 50, "offset": 3, "seed": 77}, "/")
    y = np.asarray((channel_bits(np.zeros(50, bool)) / s).data).astype(bool)
    assert np.array_equal(y, pn(77, 50, 3)) and k is not None
    assert np.array_equal(np.asarray(k.mask).astype(bool).reshape(-1)[:50], y)

def test_none_for_offset_and_seed_keeps_them(defs):
    s = rp.code.scram.load("additive/test_ctl")
    s.control(length=50, offset=3)
    s.control(offset=None, seed=None)
    assert s.length == 50 and s.offset == 3

def test_overlap_needs_a_length(rng):
    with pytest.raises(ValueError, match="length"):
        rp.sync.FrameSync(np.ones(8), overlap=True)

def test_a_profile_reads_both_slots_of_overlapping_frames(rng):
    """The frame sync's `word` selects the branch that reads each slot's frames, three bursts long, through the runner's
    position maps"""
    x, pre = tdma(rng)
    obj = {"steps": [{"sync": "find_word", "id": "fs", "zc": {"length": 23, "roots": [5, 7]}, "length": 180, "overlap": True,
                      "threshold": 0.8},
                     {"branch": "slots", "take": {"one": [[0, None]], "two": [[0, None]]},
                      "select": {"one": {"step": "fs", "when": "root == 5"}, "two": {"step": "fs", "when": "root == 7"}},
                      "branches": {"one": [{"signal": "conjugate", "id": "c1"}],
                                   "two": [{"signal": "conjugate", "id": "c2"}]}}],
           "controls": {"fs": {"drive": {"slots": {"frame": "frame"}}}}}
    words = [rp.sequence.zadoff_chu(u, 23) for u in (5, 7)]
    x = [np.exp(2j*np.pi*rng.integers(0, 4, 11)/4)]
    bursts = []
    for i in range(6):
        bursts.append(np.concatenate((words[i % 2], np.exp(2j*np.pi*rng.integers(0, 4, 37)/4))))
    x = np.concatenate(x + bursts).astype(np.complex64)
    starts = [11 + 60*i for i in range(6)]
    want = {name: np.conj(np.concatenate([x[s:s + 180] for s in starts[k::2]])) for k, name in enumerate(("one", "two"))}
    for blocks in ([len(x)], [50]*(len(x)//50) + [len(x) % 50], [1]*len(x)):
        rx = rp.profile.Profile("t", obj).rx()
        stream, out, i = None, [], 0
        for k, b in enumerate([b for b in blocks if b > 0]):
            d = rp.Data(x[i:i + b], stream=stream, flush=i + b == len(x))
            stream, i = d.stream, i + b
            out.append(rx(d))
        for name in want:
            got = np.concatenate([np.asarray(o[name].data) for o in out])
            assert len(got) == len(want[name]) and np.allclose(got, want[name], atol=1e-3)

# ---- headers whose fields are lists

def test_a_header_with_a_repeated_group_publishes(defs):
    """A group that repeats until a flag publishes a list of dicts: still one publication a header"""
    put(defs, "header/link/test_ctl_group", {"type": "link", "payload": "8", "fields": [
        {"name": "addr", "fields": [{"name": "a", "bits": 7}, {"name": "ext", "bits": 1}], "until": "ext == 1"}]})
    h = rp.link.load("header/test_ctl_group")
    word = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1], bool)
    frames = [[{"a": 1, "ext": 0}, {"a": 2, "ext": 1}], [{"a": 3, "ext": 1}]]
    sent = np.concatenate([np.concatenate((word, h.build({"addr": f}), np.zeros(8, bool))) for f in frames])
    p = rp.profile.Profile("t", {"steps": [{"code": "uncoded", "id": "u"},
                                           {"sync": "find_word", "id": "sfd", "word": "0xf0f5", "bits": 16, "insert": False},
                                           {"link": "header", "id": "hdr", "name": "test_ctl_group"}],
                                 "controls": {"sfd": {"drive": {"hdr": {"frame": "frame"}}}}})
    for blocks in ([len(sent)], [1]*len(sent)):
        rx = p.rx()
        _, stream = feed(rx, sent, blocks)
        assert [m.fields["addr"] for m in rx.take_messages()] == frames
        assert [f["addr"] for _, f, _ in stream.control.fields("hdr") if "addr" in f] == frames

def test_a_list_field_crosses_branches(defs):
    put(defs, "header/link/test_ctl_group", {"type": "link", "payload": "8", "fields": [
        {"name": "addr", "fields": [{"name": "a", "bits": 7}, {"name": "ext", "bits": 1}], "until": "ext == 1"}]})
    p = rp.profile.Profile("t", {"steps": [{"branch": "split", "frame": 16, "branches": {
        "info": [{"code": "uncoded", "id": "u"}, {"link": "header", "id": "hdr", "name": "test_ctl_group"}],
        "data": [{"code": "scramble", "id": "scr", "name": "additive/test_ctl", "length": 16}]}}],
        "controls": {"hdr": {"drive": {"scr": {"offset": {"calc": "addr[0]['a']"}}}}}})
    sent = rp.link.load("header/test_ctl_group").build({"addr": [{"a": 5, "ext": 1}]})
    sent = np.concatenate((sent, np.zeros(16 - len(sent), bool)))
    outs, _ = feed(p.rx(), sent, [len(sent)])
    want = np.concatenate((pn(511, 8), pn(511, 8, 5))) # the new offset from the header's end on
    assert np.array_equal(joined(outs, "data"), sent ^ want)

# ---- the steps of cells and multilevel codes, and a resource map a header chooses

def test_qdelay_and_multilevel_steps(rng):
    spec = {"steps": [{"symbol": "qdelay", "length": 237, "delay": 1},
                      {"symbol": "multilevel", "name": "drm/4qam", "args": {"n_b": 237}}]}
    p = rp.profile.load_obj(spec) if hasattr(rp.profile, "load_obj") else rp.profile.Profile("t", spec)
    mlc = rp.symbol.load_multilevel("drm/4qam", n_b=237)
    bits = rng.integers(0, 2, 3*mlc.data_bits).astype(bool)
    d = rp.Data(bits, flush=True)
    syms = p.tx()(d)
    np.testing.assert_allclose(syms.data, (rp.Data(bits, flush=True) * mlc * rp.symbol.QDelay(237)).data, atol=1e-6)
    got = p.rx()(rp.Data(syms.data, sps=1, flush=True))
    assert np.array_equal(got.data, bits)

@pytest.mark.parametrize("drive", [{"args.width": "n"}, {"map": {"calc": "'test_ctl/wide' if n == 6 else 'test_ctl/narrow'"}}])
def test_a_header_chooses_a_branchs_resource_map(tmp_path, config_layer, rng, drive):
    """Frames of an 8-bit header (BPSK) and two OFDM symbols whose data cells the header names: by the map's argument, or
    by its name"""
    narrow = {"n_fft": 16, "cp": 4, "carriers": {"from": 1, "to": 7}, "frame": 2,
              "params": {"width": {"default": 2, "type": "int", "min": 1}},
              "cells": [{"role": "reserved", "where": "k > width"}]}
    put(tmp_path, "ofdm/test_ctl/narrow", narrow)
    put(tmp_path, "ofdm/test_ctl/wide", {**narrow, "params": {"width": {"default": 6, "type": "int"}}})
    put(tmp_path, "header/link/test_ctl_width", {"type": "link", "fields": [{"name": "n", "bits": 8}],
                                                 "payload": "32", "framed": True, "length": 40}) # (it holds to the frame's end)
    config_layer(tmp_path)
    p = rp.profile.Profile("test/map", {
        "steps": [{"branch": "split", "frame": 40, "take": {"data": [[8, 40]]}, "branches": {
            "sig": [{"symbol": "constellation", "name": "psk/bpsk"}, {"code": "uncoded", "id": "u"},
                    {"link": "header", "id": "hdr", "name": "test_ctl_width"}],
            "data": [{"symbol": "carriers", "map": "test_ctl/narrow"}]}}],
        "controls": {"hdr": {"drive": {"carriers": drive}}}})
    bpsk = rp.symbol.load("psk/bpsk")
    sent, want = [], []
    for n in (2, 6, 6, 2, 6):
        grid = (rng.normal(size=(2, 16)) + 1j*rng.normal(size=(2, 16))).astype(np.complex64)
        head = ((n >> np.arange(7, -1, -1)) & 1).astype(bool)
        sent += [(rp.Data(head) * bpsk).data, grid.reshape(-1)]
        want.append(grid[:, 1:1 + n].reshape(-1))
    sent, want = np.concatenate(sent).astype(np.complex64), np.concatenate(want)
    for blocks in ([len(sent)], [7]*(len(sent)//7) + [len(sent) % 7], [0, 41, 1, len(sent) - 42]):
        rx, stream, out, at = p.rx(), None, [], 0
        blocks = [b for b in blocks if b >= 0]
        for k, b in enumerate(blocks):
            d = rp.Data(sent[at:at + b], sps=1, stream=stream, flush=k == len(blocks) - 1)
            stream, at = d.stream, at + b
            out.append(np.asarray(rx(d)["data"].data))
        np.testing.assert_allclose(np.concatenate(out), want, atol=1e-6)
