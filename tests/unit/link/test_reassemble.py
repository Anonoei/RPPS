"""Messages split across frames (rpps.link.reassemble): flags, segment numbers, address words, lengths and checks over the
whole message, however the stream is cut, a lost, repeated or misplaced fragment dropping only its own message"""
import json

import numpy as np
import pytest

import rpps as rp
from rpps.base.types import Rep
from rpps.errors import ConfigError
from rpps.link.reassemble import Reassemble


def bits(v, n):
    return ((int(v) >> np.arange(n - 1, -1, -1)) & 1).astype(bool)

def raw(data):
    return np.unpackbits(np.frombuffer(data, np.uint8)).astype(bool)

def frag(head, data=b""):
    """A fragment: its header fields [(value, bits)], then its data"""
    return np.concatenate([bits(v, n) for v, n in head] + [raw(data)])

def run(spec, frames, cuts=None, failed=(), lengths=True, seed=None):
    """Each frame started by control(frame=, length=) and fed in pieces: (messages, output bits, est). failed: the frames a
    decoder before could not decode; seed: cut each frame at random"""
    op = Reassemble({"link": "reassemble", **spec}, "m")
    rng = np.random.default_rng(seed)
    stream, ctx, got, out, pos = None, {}, [], [], 0
    for k, f in enumerate(frames):
        params = f[1] if isinstance(f, tuple) else {}
        f = f[0] if isinstance(f, tuple) else f
        op.control(frame=k, **({"length": len(f)} if lengths else {}), **params)
        i = 0
        while True:
            n = len(f) - i if seed is None else min(int(rng.integers(0, 30)), len(f) - i)
            d = rp.Data(f[i:i + n], Fs=1e3, sps=1, stream=stream, flush=k == len(frames) - 1 and i + n == len(f))
            stream = d.stream
            d.ctx = {**ctx, **d.ctx} # (what a pipe keeps between calls, as a profile's runner carries it)
            d.meta.pos = pos + i
            if k in failed:
                d.failed = np.ones(n, bool)
            y = d / op
            ctx = {k: v for k, v in y.ctx.items() if not isinstance(k, str)}
            out.append(np.asarray(y.data))
            if stream.control is not None:
                got += stream.control.messages
                stream.control.messages = []
            i += n
            if i >= len(f):
                break
        pos += len(f)
    msgs = [dict(fields=m[2], data=np.packbits(m[3]).tobytes(), ok=m[4], at=m[5]) for m in got]
    return msgs, np.packbits(np.concatenate(out)).tobytes(), stream.est["m"]

def datas(msgs):
    return [m["data"] for m in msgs]

# ---- first and last flags, channels, counts

FLAGS = {"fields": [{"name": "ch", "bits": 2}, {"name": "f", "bits": 1}, {"name": "l", "bits": 1}, {"name": "n", "bits": 4}],
         "channel": "ch", "count": "n", "modulo": 16, "first": "f", "last": "l"}
A = [b"alpha-one ", b"alpha-two ", b"alpha-end"]
B = [b"beta ", b"gamma"]

def flagged(ch, parts, n0=0):
    return [frag([(ch, 2), (i == 0, 1), (i == len(parts) - 1, 1), ((n0 + i) % 16, 4)], p) for i, p in enumerate(parts)]

def two_channels():
    """A twice on channel 1 (its count running on), B once on channel 2, interleaved"""
    a = flagged(1, A, 14) + flagged(1, A, 1)
    b = flagged(2, B)
    return [a[0], b[0], a[1], a[2], a[3], b[1], a[4], a[5]]

@pytest.mark.parametrize("seed", [None, 1, 2, 3])
def test_flags_and_channels_however_cut(seed):
    frames = two_channels()
    msgs, out, est = run(FLAGS, frames, seed=seed)
    assert datas(msgs) == [b"".join(A), b"".join(B), b"".join(A)] and out == b"".join(datas(msgs))
    assert [m["fields"]["channel"] for m in msgs] == [1, 2, 1] and [m["fields"]["fragments"] for m in msgs] == [3, 2, 3]
    assert [m["ok"] for m in msgs] == [None]*3 # (nothing checked them)
    assert [m["at"] for m in msgs] == [0, len(frames[0]), sum(map(len, frames[:4]))] # Where each one's first fragment is
    assert est["messages"] == 3 and est["lost"] == 0 and est["fragments"] == 8

@pytest.mark.parametrize("drop", [0, 1, 2])
def test_a_lost_fragment_drops_its_message_only(drop):
    a = flagged(1, A) + flagged(1, [b"next ", b"one"], 3)
    msgs, _, est = run(FLAGS, [f for i, f in enumerate(a) if i != drop])
    assert datas(msgs) == [b"next one"]
    assert (est["orphan"], est["lost"]) == ((2, 0) if drop == 0 else (1, 1) if drop == 1 else (0, 1))

def test_a_repeated_fragment_is_passed_over():
    a = flagged(1, A)
    msgs, _, est = run(FLAGS, [a[0], a[0], a[1], a[1], a[2], a[2]])
    assert datas(msgs) == [b"".join(A)] and est["duplicate"] == 3 and est["lost"] == 0

def test_out_of_order_flags_lose_the_message():
    a = flagged(1, A) + flagged(1, B, 3)
    msgs, _, est = run(FLAGS, [a[0], a[2], a[1], a[3], a[4]])
    assert datas(msgs) == [b"".join(B)] and est["lost"] == 1

def test_open_at_the_end_of_the_stream():
    msgs, _, est = run(FLAGS, flagged(1, A)[:2])
    assert not msgs and est["lost"] == 1

def test_message_id_instead_of_a_count():
    spec = {"fields": [{"name": "id", "bits": 7}, {"name": "l", "bits": 1}], "message": "id", "last": "l"}
    f = lambda i, last, d: frag([(i, 7), (last, 1)], d)
    msgs, _, est = run(spec, [f(1, 0, b"ab"), f(2, 0, b"cd"), f(2, 1, b"ef")]) # (message 1 never ends)
    assert datas(msgs) == [b"cdef"] and est["lost"] == 1

# ---- address words (paging, trunking data): unit words, the message from one to the next or to an idle word

WORDS = {"unit": 24, "fields": [{"name": "flag", "bits": 1}, {"name": "value", "bits": 7}], "data": {"from": "8"},
         "end": "flag and value == 127", "first": "flag", "set": {"address": "value*8 + slot % 8"}}

def word(flag, value, data=b"\0\0"):
    return frag([(flag, 1), (value, 7)], data)

def paging():
    idle = word(1, 127)
    words = [idle, word(1, 5, b"A:"), word(0, 0, b"he"), word(0, 0, b"ll"), word(0, 0, b"o "), word(0, 0, b"yo"), idle,
             word(0, 0, b"??"), word(1, 9, b"B:"), word(1, 11, b"C:"), word(0, 0, b"hi")]
    return [np.concatenate(words[:4]), np.concatenate(words[4:8]), np.concatenate(words[8:])] # (across frames)

@pytest.mark.parametrize("seed", [None, 1, 2])
def test_from_an_address_word_to_the_next_or_idle(seed):
    msgs, _, est = run(WORDS, paging(), seed=seed)
    assert datas(msgs) == [b"A:hello yo", b"B:", b"C:hi"]
    assert [m["fields"]["address"] for m in msgs] == [41, 72, 89] # slot restarts at each frame
    assert [m["at"] for m in msgs] == [24, 192, 216] and est["orphan"] == 1 and est["lost"] == 0

@pytest.mark.parametrize("failed", ["keep", "skip"])
def test_a_failed_fragment(failed):
    w = [word(1, 5, b"A:"), word(0, 0, b"he"), word(0, 0, b"ll"), word(1, 6, b"B:"), word(0, 0, b"ok")]
    msgs, out, est = run({**WORDS, "unit": None, "decoder": "x", "failed": failed}, w, failed={2})
    assert est["failed_fragments"] == 1
    if failed == "keep": # Its data joins, the message bad and not given out
        assert datas(msgs) == [b"A:hell", b"B:ok"] and [m["ok"] for m in msgs] == [False, True] and out == b"B:ok"
    else: # As if never received: whose it was is unknown
        assert datas(msgs) == [b"B:ok"] and msgs[0]["ok"] is True and est["lost"] == 1

# ---- segment numbers

SEG = {"fields": [{"name": "i", "bits": 4}, {"name": "n", "bits": 4}], "index": "i", "segments": "n"}
TEXT = [b"one ", b"two ", b"three"]

def segs(parts, order=None):
    return [frag([(i, 4), (len(parts), 4)], parts[i]) for i in (range(len(parts)) if order is None else order)]

@pytest.mark.parametrize("seed", [None, 4])
def test_segments_in_turn(seed):
    msgs, out, est = run(SEG, segs(TEXT) + segs([b"x", b"y"]), seed=seed)
    assert datas(msgs) == [b"".join(TEXT), b"xy"] and est["lost"] == 0

@pytest.mark.parametrize("order, got, lost", [([0, 2, 0, 1, 2], 1, 1), ([1, 2, 0, 1, 2], 1, 0), ([0, 1, 1, 2], 1, 0),
                                              ([0, 1, 0, 1, 2], 1, 0), ([2, 1, 0], 0, 1)])
def test_rising_segments_lost_repeated_and_out_of_order(order, got, lost):
    msgs, _, est = run(SEG, segs(TEXT, order))
    assert datas(msgs) == [b"".join(TEXT)]*got and est["lost"] == lost

@pytest.mark.parametrize("order", [[2, 0, 1], [1, 1, 2, 2, 0], [2, 1, 0]])
def test_segments_in_any_order(order):
    msgs, _, est = run({**SEG, "order": "any"}, segs(TEXT, order))
    assert datas(msgs) == [b"".join(TEXT)] and msgs[0]["at"] == 0 and est["duplicate"] == len(order) - 3

def test_a_changed_segment_starts_a_new_message():
    old, new = segs(TEXT), segs([b"ONE ", b"TWO ", b"THREE"])
    msgs, _, est = run({**SEG, "order": "any"}, [old[0], old[1], new[1], new[2], new[0]])
    assert datas(msgs) == [b"ONE TWO THREE"] and est["lost"] == 1

def test_a_failed_segment():
    s = segs(TEXT)
    msgs, _, est = run({**SEG, "order": "any"}, s + s, failed={1}) # The next round brings it
    assert datas(msgs)[0] == b"".join(TEXT) and est["failed_fragments"] == 1
    msgs, _, _ = run({**SEG, "failed": "keep"}, s, failed={1})
    assert datas(msgs) == [b"".join(TEXT)] and msgs[0]["ok"] is False

def test_numbers_counting_down_and_out_of_range():
    """A structure field counting 3, 2, 1, 0 (the 1st to the 4th of four)"""
    spec = {"fields": [{"name": "sr", "bits": 8}], "index": "3 - sr", "segments": "4"}
    f = [frag([(3 - i, 8)], bytes([65 + i])) for i in range(4)]
    msgs, _, est = run(spec, [frag([(200, 8)], b"z")] + f)
    assert datas(msgs) == [b"ABCD"] and est["invalid"] == 1

@pytest.mark.parametrize("start", [0, 2, 5])
def test_a_message_sent_round_and_round_with_its_check(start):
    """Six chunks with a counter, the last two bytes a CRC over the 28 before: joined from wherever reception began"""
    spec = {"fields": [{"name": "cnt", "bits": 8}], "index": "cnt", "segments": "6", "order": "any", "check": "crc16_x25"}
    crc = rp.link.load("crc/crc16_x25").encoder
    body = bytes(range(28))
    whole = np.concatenate((raw(body), crc.field(raw(body))))
    f = [np.concatenate((bits(i % 6, 8), whole[40*(i % 6):40*(i % 6) + 40])) for i in range(start, start + 12)]
    msgs, out, est = run(spec, f)
    assert datas(msgs) == [body]*2 and [m["ok"] for m in msgs] == [True]*2 and out == body*2
    f[3][20] ^= True
    msgs, out, est = run(spec, f)
    assert [m["ok"] for m in msgs] == [False, True] and out == body and est["check_failed"] == 1

def test_a_length_from_the_first_fragment_and_a_check():
    """A length in the first fragment: complete there, the padding cut off"""
    spec = {"fields": [{"name": "f", "bits": 1}, {"name": "x", "bits": 7},
                       {"name": "size", "bits": 8, "if": "f"}], "first": "f", "length": "8*size", "check": "crc16_x25"}
    crc = rp.link.load("crc/crc16_x25").encoder
    body = b"a header of some length"
    whole = np.concatenate((raw(body), crc.field(raw(body)), np.zeros(24, bool)))
    f = [np.concatenate((bits(0x80, 8), bits(len(body) + 2, 8), whole[:80]))]
    f += [np.concatenate((bits(0, 8), whole[i:i + 80])) for i in range(80, len(whole), 80)]
    msgs, out, _ = run(spec, f)
    assert datas(msgs) == [body] and out == body and msgs[0]["ok"] is True
    msgs, out, est = run(spec, f[:-1] + f) # One short, then the next first: the first is lost
    assert datas(msgs) == [body] and est["lost"] == 1

def test_the_last_flag_with_a_data_length():
    """Blocks of up to five bytes, a count in each, the message ending at a short one"""
    spec = {"fields": [{"name": "n", "bits": 8}], "data": {"bits": "8*n"}, "last": "n < 5"}
    f = [frag([(5, 8)], b"HELLO"), frag([(1, 8)], b"!\0\0\0\0")]
    msgs, _, _ = run(spec, f + f)
    assert datas(msgs) == [b"HELLO!"]*2

def test_params_from_a_header_before():
    spec = {"params": ["fn", "end"], "count": "fn", "modulo": 32768, "first": "fn == 0", "last": "end"}
    frames = [(raw(bytes([k])), {"fn": k % 4, "end": int(k % 4 == 3)}) for k in range(8)]
    msgs, _, est = run({**spec, "modulo": 4}, frames)
    assert datas(msgs) == [bytes(range(4)), bytes(range(4, 8))] and msgs[0]["fields"] == {"fn": 0, "end": 0, "fragments": 4}

@pytest.mark.parametrize("spec, why", [({}, "needs a way"), ({"index": "i"}, "both"), ({"order": "any", "first": "1"}, "order"),
                                       ({"index": "i", "segments": "2", "first": "1"}, "not both"),
                                       ({"first": "1", "failed": "drop"}, "skip"), ({"first": "1", "pointer": "0"}, "unknown")])
def test_definitions_are_checked(spec, why):
    with pytest.raises(ConfigError, match=why):
        Reassemble(spec)

# ---- transmit

SEGS = {"fields": [{"name": "fn", "bits": 5, "tx": "i"}, {"name": "ft", "bits": 5, "tx": "n - 1"}],
        "data": {"bits": "8"}, "index": "fn", "segments": "ft + 1", "check": "crc16_x25", "unit": 32}
PACKS = {"fields": [{"name": "chunk", "type": "bytes", "bytes": 3}, {"name": "eof", "bits": 1, "tx": "1 if i == n - 1 else 0"},
                    {"name": "cnt", "bits": 3, "tx": "i if i < n - 1 else bits//8"}],
         "data": {"from": "0", "bits": "24 if eof == 0 else 8*cnt"}, "tx": {"split": 24}, "unit": 32,
         "first": "eof == 0 and cnt == 0 or eof == 1 and held == 0", "last": "eof == 1", "check": "crc16_x25"}

def sent(spec, messages, cuts=None):
    """Each message given after a frame start, in pieces of `cuts` bits"""
    op, stream, ctx, out = Reassemble({"link": "reassemble", **spec}, "m"), None, {}, []
    for k, m in enumerate(messages):
        op.control(frame=k)
        x = raw(m)
        step = cuts or len(x) or 1
        for a in range(0, max(len(x), 1), step):
            d = rp.Data(x[a:a + step], Fs=1e3, sps=1, stream=stream, flush=k == len(messages) - 1 and a + step >= len(x))
            stream = d.stream
            d.ctx = {**ctx, **d.ctx}
            y = d * op
            ctx = {k: v for k, v in y.ctx.items() if not isinstance(k, str)}
            out.append(np.asarray(y.data))
    return np.concatenate(out)

@pytest.mark.parametrize("cuts", [None, 1, 7])
@pytest.mark.parametrize("spec", [SEGS, PACKS], ids=["segments", "flags"])
def test_transmit_splits_what_receive_joins(spec, cuts):
    msgs = [b"the first message", b"two", b"", b"a third, longer"]
    y = sent(spec, msgs, cuts)
    unit = spec.get("unit", 32)
    got, _, est = run(spec, [y[a:a + unit] for a in range(0, len(y), unit)])
    assert datas(got) == [m for m in msgs if m] and all(m["ok"] for m in got)

def test_transmit_cycles_segments():
    """cycle: a message a frame, the k-th sending its segment k mod segments"""
    spec = {**SEGS, "segments": "3", "data": {"bits": "16"}, "check": None, "tx": {"cycle": True},
            "fields": [{"name": "fn", "bits": 4, "tx": "i"}, {"name": "ft", "bits": 4}]}
    y = sent(spec, [b"abcdef"]*4)
    assert [int(f[:4].dot(1 << np.arange(3, -1, -1))) for f in y.reshape(-1, 32)] == [0, 1, 2, 0]
    got, _, _ = run({**spec, "order": "any"}, list(y.reshape(-1, 32)))
    assert datas(got) == [b"abcdef"]

def test_transmit_checks_the_fields_tx():
    with pytest.raises(ConfigError, match="split"):
        sent({"first": "1"}, [b"x"])
    with pytest.raises(ConfigError, match="index"):
        sent({**SEGS, "fields": [{"name": "fn", "bits": 5}, {"name": "ft", "bits": 5, "tx": "n - 1"}]}, [b"a long message"])
    with pytest.raises(ConfigError, match="last"):
        sent({**PACKS, "last": "eof == 0"}, [b"a long message"])

# ---- in a profile: positions, a header after it, captures

def test_in_a_profile(tmp_path, config_layer):
    """Frames found by their word; the fragments joined; a header step reads each joined message; captured"""
    prof = {"comment": "t", "steps": [
        {"sync": "find_word", "id": "word", "word": "0x1acffc1d", "bits": 32, "length": 40, "insert": False},
        {"code": "uncoded"},
        {"link": "reassemble", "id": "join", "fields": FLAGS["fields"], "channel": "ch", "count": "n", "modulo": 16,
         "first": "f", "last": "l"},
        {"link": "header", "id": "inner", "name": "t_inner"}],
        "controls": {"word": {"drive": {"join": {"frame": "frame"}}},
                     "join": {"drive": {"inner": {"frame": "frame", "length": "message_bits"}}}},
        "capture": {"join": {"linktype": "raw", "include": ["payload"]}}}
    for where, obj in (("profile/t/join", prof), ("header/link/t_inner", {"type": "link", "comment": "t", "order": "msb",
                       "fields": [{"name": "kind", "bits": 8}], "payload": "length - 8", "framed": True})):
        f = tmp_path / f"{where}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(obj))
    config_layer(tmp_path)
    parts = [b"\x01abc", b"defg", b"\x02ijk", b"lmno"]
    frames = flagged(1, parts[:2]) + flagged(2, parts[2:])
    stream = np.concatenate([np.concatenate((bits(0x1ACFFC1D, 32), f, np.zeros(11, bool))) for f in frames])
    stream = np.concatenate((np.zeros(100, bool), stream, np.zeros(50, bool)))
    def receive(cuts):
        p = rp.profile.load("t/join")
        rx, st, i, msgs = p.rx(), None, 0, []
        for k, n in enumerate(cuts):
            d = rp.Data(stream[i:i + n], Fs=1e3, sps=1, stream=st, flush=k == len(cuts) - 1)
            st, i = d.stream, i + n
            rx(d.derive(stream[i - n:i], rp.Category.SYMBOL, rp.dtype.BITS, rep=Rep.CHANNEL))
            msgs += rx.take_messages()
        return p, msgs
    p, whole = receive([len(stream)])
    joined = [m for m in whole if m.kind == "join"]
    assert [m.payload for m in joined] == [parts[0] + parts[1], parts[2] + parts[3]]
    assert [m.sample for m in joined] == [132, 132 + 2*83]
    inner = [m for m in whole if m.kind == "inner"]
    assert [m.fields["kind"] for m in inner] == [1, 2] and [m.sample for m in inner] == [132, 132 + 2*83]
    assert [bytes(k.data) for k in p.capture.packets(joined)] == [m.payload for m in joined]
    for size in (1, 7, 50):
        cuts = [size]*(len(stream)//size) + [len(stream) % size]
        _, cut = receive(cuts)
        assert [(m.kind, m.sample, m.payload) for m in cut] == [(m.kind, m.sample, m.payload) for m in whole], size

def test_a_first_that_sees_what_is_held():
    """A numbering the last fragment leaves (its number says the bytes in it): it starts a message only when none is open"""
    spec = {"fields": [{"name": "eof", "bits": 1}, {"name": "n", "bits": 7}],
            "first": "eof == 0 and n == 0 or eof == 1 and held == 0", "last": "eof"}
    f = lambda eof, n, d: frag([(eof, 1), (n, 7)], d)
    stray = f(0, 5, b"zz") # (not a start: passed over)
    msgs, _, est = run(spec, [stray, f(0, 0, b"ab"), f(0, 1, b"cd"), f(1, 2, b"ef"), f(1, 2, b"gh")])
    assert datas(msgs) == [b"abcdef", b"gh"] and est["orphan"] == 1 and est["lost"] == 0

# ---- fragments that only say more follow

MORE = {"fields": [{"name": "more", "bits": 1}, {"name": "seq", "bits": 7}], "count": "seq", "modulo": 128, "last": "more == 0"}

def more(parts, n0):
    return [frag([(i < len(parts) - 1, 1), ((n0 + i) % 128, 7)], p) for i, p in enumerate(parts)]

@pytest.mark.parametrize("resync,got", [(False, [b"".join(A), A[2], b"".join(B)]), (True, [b"".join(A), b"".join(B)])])
def test_resync_passes_over_the_tail_of_a_lost_start(resync, got):
    frames = more(A, 125) + more(A, 0)[2:] + more(B, 3) # the second A's first two fragments are lost
    msgs, _, _ = run({**MORE, "resync": resync}, frames)
    assert datas(msgs) == got

def test_resync_needs_a_count_and_a_last():
    with pytest.raises(ConfigError, match="needs count and last"):
        Reassemble({"link": "reassemble", "first": "1", "resync": True}, "m")

def test_transmit_counts_on_merges_a_short_tail_and_frames_each_fragment():
    spec = {"link": "reassemble", "fields": [{"name": "more", "bits": 1, "tx": "i < n - 1"}, {"name": "seq", "bits": 7, "tx": "k % 128"}],
            "count": "seq", "modulo": 128, "last": "more == 0", "resync": True,
            "tx": {"split": 80, "tail": 32, "frames": True}}
    op = Reassemble(spec, "m")
    stream, ctx, frames = None, {}, []
    sent = [bytes(range(23)), bytes(range(100, 133)), b"short"] # 10+10+3 (the 3 joins the 10), 10+10+10+3, 5
    for k, m in enumerate(sent):
        op.control(frame=k)
        d = rp.Data(raw(m), Fs=1e3, sps=1, stream=stream, flush=k == len(sent) - 1)
        stream = d.stream
        d.ctx = {**ctx, **d.ctx}
        y = d * op
        ctx = {a: v for a, v in y.ctx.items() if not isinstance(a, str)}
        x = np.asarray(y.data).astype(bool)
        said = [] if stream.control is None else [p for p in stream.control.published if p[0] is op]
        if stream.control is not None:
            stream.control.published = []
        for _, f, _, out, _, _ in said:
            frames.append(x[out:out + f["fragment_bits"]])
    heads = [(int(f[0]), int(np.packbits(f[:8])[0] & 127), len(f)//8 - 1) for f in frames]
    assert heads == [(1, 0, 10), (0, 1, 13), (1, 2, 10), (1, 3, 10), (0, 4, 13), (0, 5, 5)]
    msgs, _, _ = run({key: v for key, v in spec.items() if key not in ("link", "tx")}, frames)
    assert datas(msgs) == sent
