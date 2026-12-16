"""Branches that read the ranges a header signalled (`take` naming a step), frame lengths to a branch's own steps, and
controls that drive only on a change (rpps.profile.branch, rpps.profile.control)"""
import numpy as np
import pytest

import rpps as rp
from rpps.base.types import Rep
from rpps.errors import ConfigError
from rpps.profile.profile import Profile

FRAME = 96

@pytest.fixture(autouse=True)
def definitions(tmp_path, monkeypatch):
    """"sig": a frame's signalling, start and count (units of 8 bits) and a CRC-16; "raw": frames of a controlled length,
    no fields; a table giving a count by a kind"""
    def put(path, text):
        f = tmp_path / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    put("header/link/test_take/sig.json", '{"type": "link", "comment": "test", "framed": true, "length": 32,'
        ' "fields": [{"name": "start", "bits": 8}, {"name": "kind", "bits": 8}], "crc": "crc16_genibus"}')
    put("header/link/test_take/raw.json", '{"type": "link", "comment": "test", "framed": true,'
        ' "length": 8, "fields": []}')
    put("table/test_take/counts.json", '{"comment": "test", "key": "kind", "columns": ["kind", "count"],'
        ' "rows": [[1, 1], [2, 2], [3, 3], [9, 40]]}')
    monkeypatch.setattr(rp._config.current, "_EXTRA", [tmp_path] + list(rp._config.current._EXTRA))

TAKE = {"step": "sig", "table": "test_take/counts", "values": {"unit": 8},
        "ranges": [[{"calc": "start*unit"}, {"calc": "(start + count)*unit"}]]}

def profile(take=TAKE, body=None, controls=None, trunk=(), frame=FRAME, select=None):
    spec = {"branch": "split", "frame": frame, "take": {"head": [[0, 32]], "body": take}, "branches": {
        "head": [{"code": "uncoded", "id": "u"}, {"link": "header", "id": "sig", "name": "test_take/sig"}],
        "body": body or [{"code": "uncoded", "id": "v"}]}}
    if select:
        spec["select"] = select
    return Profile("test/take", {"steps": list(trunk) + [spec], "controls": controls or {}})

def frames(signals, rng, bad=()):
    """Frames of random bits with a signalling word [(start, kind)] each, those in `bad` with a broken CRC: (bits, the
    frames)"""
    head = rp.link.load("header/test_take/sig")
    out = []
    for k, (start, kind) in enumerate(signals):
        f = rng.integers(0, 2, FRAME).astype(bool)
        f[:32] = head.build({"start": start, "kind": kind})
        if k in bad:
            f[20] ^= True
        out.append(f)
    return np.concatenate(out), out

def run(p, bits, cuts=None):
    """(the body branch's bits, the take reports, the messages) of bits given in blocks of `cuts`"""
    rx, stream, at, got, messages = p.rx(), None, 0, [], []
    for n in cuts if cuts is not None else [len(bits)]:
        d = rp.Data(bits[at:at + n], stream=stream, flush=at + n >= len(bits))
        d, stream, at = d.derive(d.data, d.CAT, d.DT, rep=Rep.CHANNEL), d.stream, at + n
        out = rx(d)
        got.append(np.asarray(out["body"].bits() if len(out["body"]) else np.zeros(0, bool), bool))
        messages += rx.take_messages()
    reports = [r for r in (stream.control.reports if stream.control else []) if r["what"] == "take"]
    return np.concatenate(got), reports, messages

def cuts_of(n, rng):
    sizes = [0]
    while sum(sizes) < n:
        sizes.append(int(rng.integers(0, 150)))
    return sizes

SIGNALS = [(4, 1), (6, 2), (6, 2), (4, 3), (8, 2)]

def want(sent, signals, which=None):
    counts = {1: 1, 2: 2, 3: 3}
    out = []
    for k, f in enumerate(sent):
        j = k if which is None else which[k]
        if j is not None:
            start, kind = signals[j]
            out.append(f[start*8:(start + counts[kind])*8])
    return np.concatenate(out) if out else np.zeros(0, bool)

def test_ranges_by_each_frames_signalling_however_cut(rng):
    bits, sent = frames(SIGNALS, rng)
    got, reports, _ = run(profile(), bits)
    assert not reports and np.array_equal(got, want(sent, SIGNALS))
    for _ in range(4):
        again, reports, _ = run(profile(), bits, cuts_of(len(bits), rng))
        assert not reports and np.array_equal(again, got)

def test_the_last_signalling_holds_or_fresh(rng):
    bits, sent = frames(SIGNALS, rng, bad={0, 2})
    got, reports, _ = run(profile(), bits)
    assert [r["at"] for r in reports] == [0] and reports[0]["why"] == "no fields yet"
    assert np.array_equal(got, want(sent, SIGNALS, [None, 1, 1, 3, 4]))
    got, reports, _ = run(profile(take={**TAKE, "fresh": True}), bits, cuts_of(len(bits), rng))
    assert [r["at"] for r in reports] == [0, 2*FRAME]
    assert np.array_equal(got, want(sent, SIGNALS, [None, 1, None, 3, 4]))

def test_delay_reads_a_frame_by_the_signalling_before_it(rng):
    bits, sent = frames(SIGNALS, rng)
    for cuts in (None, cuts_of(len(bits), rng), [FRAME]*len(SIGNALS)):
        got, reports, _ = run(profile(take={**TAKE, "delay": 1}), bits, cuts)
        assert [r["at"] for r in reports] == [0]
        assert np.array_equal(got, want(sent, SIGNALS, [None, 0, 1, 2, 3]))
    got, _, _ = run(profile(take={**TAKE, "delay": 3}), bits, [FRAME]*len(SIGNALS))
    assert np.array_equal(got, want(sent, SIGNALS, [None, None, None, 0, 1]))

def test_repeated_ranges_in_the_order_given(rng):
    bits, sent = frames(SIGNALS, rng)
    take = {"step": "sig", "ranges": [{"count": {"calc": "kind"}, "range": [{"calc": "88 - 16*i"}, {"calc": "96 - 16*i"}]}]}
    got, reports, _ = run(profile(take=take), bits)
    assert not reports
    assert np.array_equal(got, np.concatenate([f[88 - 16*i:96 - 16*i] for f, (_, n) in zip(sent, SIGNALS) for i in range(n)]))

@pytest.mark.parametrize("signal, why", [((11, 2), "of a frame"), ((4, 9), "of a frame"), ((4, 7), "count")])
def test_ranges_that_do_not_fit_are_reported(rng, signal, why):
    """past the frame's end, a count the table doesn't give"""
    signals = [(4, 1), signal, (5, 1)]
    bits, sent = frames(signals, rng)
    got, reports, _ = run(profile(take={**TAKE, "fresh": True}), bits, cuts_of(len(bits), rng))
    assert [r["at"] for r in reports] == [FRAME] and why in reports[0]["why"]
    assert np.array_equal(got, want(sent, signals, [0, None, 2]))

def test_overlapping_ranges_are_reported(rng):
    bits, _ = frames([(4, 1)], rng)
    take = {"step": "sig", "ranges": [[32, {"calc": "start*8 + 16"}], [40, 56]]}
    got, reports, _ = run(profile(take=take), bits)
    assert not len(got) and reports[0]["why"] == "ranges overlap"

def test_a_trunk_step_signals_the_ranges(rng):
    """A framed header in the trunk reading every frame whole: its fields hold from where its payload starts (bit 32), for
    the frames that start at or after it"""
    bits, sent = frames(SIGNALS, rng)
    with pytest.raises(ConfigError, match="fresh"): # (a step that publishes no fields to be fresh)
        profile(take={"step": "t", "fresh": True, "ranges": [[0, 8]]}, trunk=({"signal": "conjugate", "id": "t"},)).rx()

@pytest.mark.parametrize("take", [
    {"step": "nope", "ranges": [[0, 8]]},
    {"step": "sig", "ranges": []},
    {"step": "sig", "ranges": [[0, "start"]]},
    {"step": "sig", "ranges": [[None, 8]]},
    {"step": "sig", "ranges": [[0, 8]], "delay": -1},
    {"step": "sig", "ranges": [[0, 8]], "sticky": True},
    {"step": "v", "ranges": [[0, 8]]}])
def test_a_wrong_take_is_refused(take):
    with pytest.raises(ConfigError):
        profile(take=take).rx()

def test_frame_lengths_drive_the_branchs_own_steps(rng):
    """The branch step's controls entry: each frame's items, from its first: a framed header cuts one frame per frame read"""
    bits, sent = frames(SIGNALS, rng)
    body = [{"code": "uncoded", "id": "v"}, {"link": "header", "id": "raw", "name": "test_take/raw"}]
    p = lambda: profile(body=body, controls={"split": {"drive": {"raw": {"length": "items"}}}})
    for cuts in (None, cuts_of(len(bits), rng)):
        got, reports, messages = run(p(), bits, cuts)
        raw = [m for m in messages if m.kind == "raw"]
        assert [m.bits for m in raw] == [8, 16, 16, 24, 16]
        assert [bytes(m.payload) for m in raw] == [np.packbits(want([f], [s])).tobytes() for f, s in zip(sent, SIGNALS)]
        assert np.array_equal(got, want(sent, SIGNALS))
    with pytest.raises(ConfigError, match="inside its branches"):
        trunk = ({"sync": "find_word", "id": "t", "word": 126, "bits": 8, "insert": False},)
        profile(trunk=trunk, controls={"split": {"drive": {"t": {"length": "items"}}}}).rx()

def test_on_change_drives_only_when_a_value_differs(rng):
    """A header repeating itself every frame would start the driven frame anew each time: here every 16 bits of a frame
    are a unit that crosses the frames the branch reads 8 bits of"""
    signals = [(4, 1)]*6
    bits, sent = frames(signals, rng)
    body = [{"code": "uncoded", "id": "v"}, {"link": "header", "id": "raw", "name": "test_take/raw"}]
    def got(on_change):
        controls = {"sig": {"on_change": on_change, "drive": {"raw": {"length": {"calc": "(kind + 1)*8"}}}}}
        _, _, messages = run(profile(body=body, controls=controls), bits, cuts_of(len(bits), rng))
        return [bytes(m.payload) for m in messages if m.kind == "raw"]
    read = np.packbits(want(sent, signals)).tobytes()
    assert got(True) == [read[i:i + 2] for i in range(0, 6, 2)]
    assert got(False) != got(True)

def test_a_message_cut_by_a_controlled_size(rng):
    signals = [(4, 2), (4, 2), (6, 3), (6, 3)]
    bits, sent = frames(signals, rng)
    body = [{"code": "scramble", "id": "s", "name": "additive/drm_energy",
             "message": {"kind": "unit", "bits": {"calc": "length"}}}]
    controls = {"sig": {"on_change": True, "table": "test_take/counts", "drive": {"s": {"length": {"calc": "count*8"}}}}}
    got, _, messages = run(profile(body=body, controls=controls), bits, cuts_of(len(bits), rng))
    units = [m for m in messages if m.kind == "unit"]
    assert [m.bits for m in units] == [16, 16, 24, 24]
    assert b"".join(bytes(m.payload) for m in units) == np.packbits(got).tobytes()

def test_select_latch_and_a_count_of_frames_read(rng):
    """Every frame from the first whose signalling holds, the first of each three of them without its first 8 items"""
    signals = [(0, 1), (0, 2), (0, 9), (0, 1), (0, 1), (0, 2), (0, 1)]
    bits, sent = frames(signals, rng, bad=(4,))
    take = {"step": "sig", "values": {"skip": 8}, "ranges": [[{"calc": "32 + (skip if read % 3 == 0 else 0)"}, None]]}
    p = profile(take, select={"body": {"step": "sig", "when": "kind == 9", "fresh": True, "latch": True}})
    got, reports, _ = run(p, bits)
    expect = np.concatenate([f[32 + (8 if n % 3 == 0 else 0):] for n, f in enumerate(sent[2:])])
    assert np.array_equal(got, expect) and not reports
    for _ in range(3):
        assert np.array_equal(run(p, bits, cuts_of(len(bits), rng))[0], expect)

def test_control_values_are_named_by_its_calcs_and_a_first_change_to_what_is_built_does_nothing(rng):
    bits, sent = frames([(0, 2), (0, 2), (0, 3)], rng)
    controls = {"sig": {"on_change": True, "values": {"unit": 8}, "drive": {"raw": {"length": {"calc": "kind*unit"}}}}}
    p = profile(body=[{"code": "uncoded", "id": "v"}, {"link": "header", "id": "raw", "name": "test_take/raw",
                                                     "length": 16}], controls=controls, take=[[32, None]])
    rx = p.rx()
    d = rp.Data(bits, flush=True)
    rx(d.derive(d.data, d.CAT, d.DT, rep=Rep.CHANNEL))
    raw = rx.chains["body"]
    applied = [ch for ch in raw.slots if ch.step.id == "raw"][0].params
    assert applied == {"length": 24} # (the first two frames' 16 is what the step was built with: nothing driven)

# ---- `select`: the age of the fields, and where reading starts

def test_select_counts_on_from_the_last_signalling_and_starts_at_a_block(rng):
    """A frame number sent now and then (frames 1 and 6 read here, `start` holding it), counted on by `age`: frames
    whose number is even are read, from the first whose number divides by 4"""
    numbers = [3 + k for k in range(14)]
    signals = [(numbers[k], 1) for k in range(14)]
    bad = set(range(14)) - {1, 6}
    bits, sent = frames(signals, rng, bad=bad)
    select = {"body": {"step": "sig", "when": "(start + age) % 2 == 0", "start": "(start + age) % 4 == 0"}}
    p = profile(take=[[40, 48]], select=select)
    got, _, _ = run(p, bits)
    first = next(k for k in range(1, 14) if numbers[k] % 4 == 0)
    expect = np.concatenate([sent[k][40:48] for k in range(first, 14) if numbers[k] % 2 == 0])
    assert np.array_equal(got, expect)
    for _ in range(4):
        assert np.array_equal(run(p, bits, cuts_of(len(bits), rng))[0], expect)

def test_select_age_with_a_delay_counts_from_the_frame_read(rng):
    numbers = [10 + k for k in range(8)]
    bits, sent = frames([(n, 1) for n in numbers], rng, bad=set(range(1, 8)))
    select = {"body": {"step": "sig", "delay": 2, "when": "(start + age) % 3 == 0"}}
    got, _, _ = run(profile(take=[[40, 48]], select=select), bits, cuts_of(len(bits), rng))
    assert np.array_equal(got, np.concatenate([sent[k][40:48] for k in range(2, 8) if numbers[k] % 3 == 0]))

def test_an_address_space_and_two_headers_fields(rng, tmp_path):
    """"within": the ranges count in an address space cut from the frame; "step": a list, the fields taken together (here
    the start from one header, the count of bytes from another branch's)"""
    (tmp_path / "header/link/test_take/size.json").write_text('{"type": "link", "comment": "test", "framed": true,'
        ' "length": 24, "fields": [{"name": "size", "bits": 8}], "crc": "crc16_genibus"}')
    more = rp.link.load("header/test_take/size")
    signals = [(0, 2), (1, 3), (3, 4), (2, 1)]
    bits, sent = frames([(start, 1) for start, _ in signals], rng, bad={2})
    for k, (_, size) in enumerate(signals):
        bits[k*FRAME + 32:k*FRAME + 56] = more.build({"size": size})
        sent[k] = bits[k*FRAME:(k + 1)*FRAME]
    take = {"step": ["sig", "size"], "fresh": True, "within": [[88, 96], [56, 80]],
            "ranges": [[{"calc": "start*8"}, {"calc": "min((start + size)*8, 32)"}]]}
    spec = {"branch": "split", "frame": FRAME, "order": ["head", "sizes", "body"],
            "take": {"head": [[0, 32]], "sizes": [[32, 56]], "body": take},
            "branches": {"head": [{"code": "uncoded", "id": "u"}, {"link": "header", "id": "sig", "name": "test_take/sig"}],
                         "sizes": [{"code": "uncoded", "id": "w"}, {"link": "header", "id": "size", "name": "test_take/size"}],
                         "body": [{"code": "uncoded", "id": "v"}]}}
    space = [np.r_[f[88:96], f[56:80]] for f in sent]
    right = np.concatenate([s[a*8:min(a + n, 4)*8] for k, (s, (a, n)) in enumerate(zip(space, signals)) if k != 2])
    for cuts in (None, cuts_of(len(bits), rng)):
        got, reports, _ = run(Profile("test/take", {"steps": [spec]}), bits, cuts)
        assert [r["at"] for r in reports] == [2*FRAME] and np.array_equal(got, right)

def test_controls_from_the_frames_start(rng):
    """A header at its frame's end drives a later branch's step from the frame's start with "at": "frame", from behind
    itself without"""
    head = rp.link.load("header/test_take/sig")
    counts = [1, 2, 2, 1]
    bits = rng.integers(0, 2, FRAME*len(counts)).astype(bool)
    for k, n in enumerate(counts):
        bits[k*FRAME + 64:(k + 1)*FRAME] = head.build({"start": n, "kind": 0})
    spec = {"branch": "split", "frame": FRAME, "order": ["head", "body"], "take": {"head": [[64, 96]], "body": [[0, 32]]},
            "branches": {"head": [{"code": "uncoded", "id": "u"}, {"link": "header", "id": "sig", "name": "test_take/sig"}],
                         "body": [{"code": "uncoded", "id": "v"}, {"link": "header", "id": "raw", "name": "test_take/raw"}]}}
    def sizes(at):
        drive = {"frame": 0, "length": {"calc": "start*8"}}
        controls = {"sig": {**at, "drive": {"raw": drive}}}
        _, _, messages = run(Profile("test/take", {"steps": [spec], "controls": controls}), bits, cuts_of(len(bits), rng))
        return [(m.bits, m.sample//32) for m in messages if m.kind == "raw"]
    got = sizes({"at": "frame"})
    assert [b for b, _ in got] == [8*n for n in counts for _ in range(4//n)] # each body frame cut as its own header says
    assert [b for b, _ in sizes({})] != [b for b, _ in got]
    trunk = {"sync": "find_word", "id": "t", "word": 126, "bits": 8, "insert": False}
    controls = {"t": {"at": "frame", "drive": {"raw": {"length": 32}}}}
    with pytest.raises(ConfigError, match="a header's in a branch"):
        Profile("test/take", {"steps": [trunk, spec], "controls": controls}).rx()

@pytest.mark.parametrize("cuts", [None, "random"])
def test_select_missing_values_and_a_second_rule(rng, cuts):
    """A rule's "and" must hold too, "values" are constants its expression names, "missing" reads the frames whose
    header published nothing (here: a broken CRC)"""
    bits, sent = frames(SIGNALS, rng, bad={1})
    cuts = cuts and cuts_of(len(bits), rng)
    fresh = {"step": "sig", "fresh": True}
    kinds = {**fresh, "when": "kind >= low", "values": {"low": 2}}
    for rule, which in (({**kinds}, [2, 3, 4]), ({**kinds, "missing": True}, [1, 2, 3, 4]),
                        ({**kinds, "missing": True, "and": {**fresh, "when": "kind < 3", "missing": True}}, [1, 2, 4])):
        got, _, _ = run(profile(take=[[32, 40]], select={"body": rule}), bits, cuts)
        assert np.array_equal(got, np.concatenate([sent[k][32:40] for k in which]))
