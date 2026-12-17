"""Transmitting through a profile's branches (rpps.profile.branch_tx): against transmitters written apart from the
profiles, through the profiles' own receivers, and however the frames are split over the calls"""
import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError
from support.lmr import field_bits, fm4, lead_levels

def _bytes(bits):
    return np.packbits(np.asarray(bits).astype(np.uint8)).tobytes()

def _send(name, frames, fields, rate, calls=None, **params):
    """A profile's transmit samples of frames, sent in calls of these many frames (None: at once)"""
    tx, out, at = rp.profile.load(name, **params).tx(), [], 0
    for n in calls or [len(frames)]:
        out.append(tx(frames[at:at + n], fields=fields[at:at + n], rate=rate))
        at += n
    out.append(tx.flush())
    return np.concatenate([np.asarray(o.data) for o in out]).astype(np.complex64)

def _receive(name, x, block, Fs, per, **params):
    rx, msgs, out = rp.profile.load(name, **params).rx(), [], {}
    for blk in rp.source.Memory(x, Fs=Fs, sps=per)(block):
        for branch, d in rx(blk).items():
            out.setdefault(branch, []).append(np.asarray(d.data))
        msgs += rx.take_messages()
    return msgs, {k: np.concatenate(v) for k, v in out.items()}

def _on_air(rng, x, h):
    """A transmission between stretches of random levels, which a timing loop locks on"""
    return np.concatenate((fm4(lead_levels(rng), h, rng, 0), x, fm4(lead_levels(rng, 60), h, rng, 0))).astype(np.complex64)

# ---- P25: frames of any length, a marker and status symbols in the trunk, several headers a frame

def p25(rng, counts):
    """(frames, their fields, the TSBKs sent, the levels a transmitter written here sends)"""
    crc = rp.link.load("crc/crc16_gsm").encoder
    nid, trellis = rp.code.load("block/bch/p25_nid").encoder, rp.code.load("block/trellis/p25_1_2").encoder
    interleave, con = rp.code.load("interleave/block/p25_tsbk").encoder, rp.symbol.load("ask/4level")
    sync = np.asarray(rp.sequence.load("p25_fs").bits, bool)
    frames, fields, sent, levels = [], [], [], []
    for count in counts:
        body, headers = [sync, nid.encode(field_bits(0x293 << 4 | 7, 16))], []
        for b in range(count):
            m = rng.integers(0, 256, 10).astype(np.uint8)
            block = bytes(m) + crc.compute(bytes(m)).to_bytes(2, "big")
            sent.append(bytes(m))
            headers.append({"lb": int(m[0] >> 7), "p": int(m[0] >> 6 & 1), "opcode": int(m[0] & 63), "mfid": int(m[1]),
                            "args": bytes(m[2:])})
            body.append(interleave.encode(trellis.encode(np.unpackbits(np.frombuffer(block, np.uint8)).astype(bool))))
        symbols = np.asarray((rp.Data(np.concatenate(body)) * con).data).real
        levels.append(np.insert(symbols, np.arange(35, len(symbols) + 1, 35), -1/np.sqrt(5)))
        frames.append({"nid": b"", "tsbk": b""})
        fields.append({"nid": {"nac": 0x293, "duid": 7}, "tsbk": headers})
    return frames, fields, sent, np.concatenate(levels)

@pytest.mark.parametrize("calls", [[6], [1, 2, 3]])
def test_p25(rng, calls):
    frames, fields, sent, levels = p25(rng, (3, 1, 2, 3, 3, 2))
    x = _send("p25/tsdu", frames, fields, 4800, calls)
    want = fm4(levels, 0.25, rng, 0)*np.exp(-0.4j)
    assert len(x) >= len(want) - 10 and np.abs(x[:len(want) - 200] - want[:len(x)][:len(want) - 200]).max() < 1e-3
    msgs, _ = _receive("p25/tsdu", _on_air(rng, x, 0.25), 4096, 48000, 10)
    assert [m.fields["nac"] for m in msgs if m.kind == "nid"] == [0x293]*6
    tsbk = [m for m in msgs if m.kind == "tsbk"]
    assert all(m.crc_ok for m in tsbk)
    assert [bytes([m.fields["lb"] << 7 | m.fields["p"] << 6 | m.fields["opcode"], m.fields["mfid"]])
            + bytes(m.fields["args"]) for m in tsbk] == sent

def test_p25_other_data_units_give_their_nid_alone(rng):
    frames, fields, sent, _ = p25(rng, (3, 2, 1))
    fields[1] = {"nid": {"nac": 0x293, "duid": 15}} # (a terminator with link control: it sends no TSBKs)
    frames[1] = {"nid": rp.code.load("block/bch/p25_nid").encoder.encode(field_bits(0x293 << 4 | 15, 16))}
    with pytest.raises(ValueError, match="don't select"):
        _send("p25/tsdu", [{**frames[1], "tsbk": frames[0]["tsbk"]}], [fields[1]], 4800, [1])

# ---- DMR: fixed frames, a branch's `select`, a sync word no branch reads

def dmr(rng, n=16):
    """(frames, their fields, what each sends, the levels of the bursts a transmitter written here sends back to back)"""
    bptc, interleave = rp.code.load("block/product/dmr_bptc").encoder, rp.code.load("interleave/block/dmr_bptc").encoder
    golay, con = rp.code.load("block/golay/20_8").encoder, rp.symbol.load("ask/4level")
    frames, fields, sent, bursts = [], [], [], []
    for k in range(n):
        word, dt = ("bs_data", 3) if k % 3 else ("bs_voice", 1)
        info = rng.integers(0, 256, 12, dtype=np.uint8).tobytes() if word == "bs_data" else None
        frames.append({"slot": b"", **({"data": b""} if info else {})})
        fields.append({"fs": {"word": word}, "slot_type": {"cc": 5, "dt": dt}, **({"info": {"info": info}} if info else {})})
        sent.append((dt, info))
        slot = golay.encode(field_bits(5 << 4 | dt, 8))
        data = np.zeros(196, bool)
        if info:
            data = interleave.encode(bptc.encode(np.unpackbits(np.frombuffer(info, np.uint8)).astype(bool)))
        sync = np.asarray(rp.sequence.load(f"dmr_{word}").bits, bool)
        bursts.append((data, np.concatenate((slot[:10], sync, slot[10:]))))
    return frames, fields, sent, bursts

def test_dmr(rng):
    frames, fields, sent, bursts = dmr(rng)
    x = _send("dmr/burst", frames, fields, 4800)
    # A voice burst's payload has no branch here: whatever fills it (zero bits) is what was compared
    bits = np.concatenate([np.concatenate((data[:98], middle, data[98:])) for data, middle in bursts])
    levels = np.asarray((rp.Data(bits) * rp.symbol.load("ask/4level")).data).real
    want = fm4(levels, 0.27, rng, 0)*np.exp(-0.4j)
    assert np.abs(x[:len(want) - 200] - want[:len(x)][:len(want) - 200]).max() < 1e-3
    msgs, _ = _receive("dmr/burst", _on_air(rng, x, 0.27), 3000, 48000, 10)
    got = [(m.fields["cc"], m.fields["dt"]) for m in msgs if m.kind == "slot_type"]
    assert len(got) >= 15 and got == [(5, dt) for dt, _ in sent][-len(got):] # (the receiver may take the first to lock)
    info = [i for _, i in sent if i is not None]
    assert [bytes(m.fields["info"]) for m in msgs if m.kind == "info"] == info

def rs129_parity(data):
    """RS (12,9) over GF(256) (x^8 + x^4 + x^3 + x^2 + 1, roots alpha^1..alpha^3), written out: the parity octets as sent"""
    exp, log = [1], {1: 0}
    for i in range(1, 255):
        v = exp[-1] << 1
        v = v ^ 0x11D if v & 0x100 else v
        exp.append(v)
        log[v] = i
    mul = lambda a, b: exp[(log[a] + log[b]) % 255] if a and b else 0
    g = [1]
    for r in (1, 2, 3):
        g = [a ^ mul(b, exp[r]) for a, b in zip(g + [0], [0] + g)]
    reg = [0, 0, 0]
    for d in data:
        f = d ^ reg[0]
        reg = [reg[1] ^ mul(f, g[1]), reg[2] ^ mul(f, g[2]), mul(f, g[3])]
    return reg

@pytest.mark.parametrize("kind, mask", [(1, 0x96), (2, 0x99)])
def test_dmr_full_link_control(rng, kind, mask):
    """A voice LC header and a terminator with LC against bursts put together here"""
    bptc, interleave = rp.code.load("block/product/dmr_bptc").encoder, rp.code.load("interleave/block/dmr_bptc").encoder
    golay = rp.code.load("block/golay/20_8").encoder
    sync = np.asarray(rp.sequence.load("dmr_bs_data").bits, bool)
    slot = golay.encode(field_bits(5 << 4 | kind, 8))
    frames, fields, sent, bits = [], [], [], []
    for _ in range(16):
        lc = {"pf": 0, "reserved": 0, "flco": 0, "fid": 0, "options": int(rng.integers(256)),
              "dst": int(rng.integers(1 << 24)), "src": int(rng.integers(1 << 24))}
        msg = bytes([0, 0, lc["options"]]) + lc["dst"].to_bytes(3, "big") + lc["src"].to_bytes(3, "big")
        block = msg + bytes(p ^ mask for p in rs129_parity(msg))
        data = interleave.encode(bptc.encode(np.unpackbits(np.frombuffer(block, np.uint8)).astype(bool)))
        bits.append(np.concatenate((data[:98], slot[:10], sync, slot[10:], data[98:])))
        frames.append({"slot": b"", "lc": b""})
        fields.append({"fs": {"word": "bs_data"}, "slot_type": {"cc": 5, "dt": kind}, "lc": lc})
        sent.append(lc)
    x = _send("dmr/lc", frames, fields, 4800, kind=kind)
    levels = np.asarray((rp.Data(np.concatenate(bits)) * rp.symbol.load("ask/4level")).data).real
    want = fm4(levels, 0.27, rng, 0)*np.exp(-0.4j)
    assert np.abs(x[:len(want) - 200] - want[:len(x)][:len(want) - 200]).max() < 1e-3
    msgs, _ = _receive("dmr/lc", _on_air(rng, x, 0.27), 3000, 48000, 10, kind=kind)
    got = [{k: m.fields[k] for k in sent[0]} for m in msgs if m.kind == "lc" and m.crc_ok is not False]
    assert len(got) >= 15 and got == sent[-len(got):]

@pytest.mark.parametrize("lead", [3010, 3018, 3028])
def test_dmr_lc_after_a_quiet_longer_than_a_timing_window(lead):
    """The receiver timed itself on the noise before the signal, and lost up to a third of its messages by where it started"""
    from rpps.profile import _check
    from rpps.profile.catalogue import _definition
    spec = _definition("dmr/lc")["loopback"]
    x = np.concatenate([np.asarray(o.data) for o in _check.send("dmr/lc", {}, spec, 4800.0, [])]).astype(np.complex64)
    noise_rng = np.random.default_rng(3)
    noise = 1e-3*(noise_rng.standard_normal(len(x) + 20000) + 1j*noise_rng.standard_normal(len(x) + 20000))
    y = np.concatenate((np.zeros(lead), x, np.zeros(8000))).astype(np.complex64)
    y += noise[:len(y)].astype(np.complex64)
    msgs, _ = _receive("dmr/lc", y, 65536, 48000, 10)
    assert sum(m.crc_ok is not False for m in msgs) == 12

@pytest.mark.parametrize("lead", [2573, 5502, 1040])
def test_dmr_burst_wherever_the_carrier_comes_up(lead):
    """The discriminator's click as the carrier came up got past the squelch and mistimed the first two bursts"""
    from rpps.profile import _check
    from rpps.profile.catalogue import _definition
    spec = _definition("dmr/burst")["loopback"]
    x = np.concatenate([np.asarray(o.data) for o in _check.send("dmr/burst", {}, spec, 4800.0, [])]).astype(np.complex64)
    noise_rng = np.random.default_rng(3)
    y = np.concatenate((np.zeros(lead), x, np.zeros(8000))).astype(np.complex64)
    y += (1e-3*(noise_rng.standard_normal(len(y)) + 1j*noise_rng.standard_normal(len(y)))).astype(np.complex64)
    msgs, _ = _receive("dmr/burst", y, 65536, 48000, 10)
    assert sum(m.crc_ok is not False for m in msgs) == 12

def test_bits_for_a_branch_the_fields_leave_out(rng):
    frames, fields, _, _ = dmr(rng, 1)
    with pytest.raises(ValueError, match="don't select"):
        rp.profile.load("dmr/burst").tx()({**frames[0], "data": b""}, fields=fields[0], rate=4800)

def test_the_rate_is_needed(rng):
    frames, fields, _, _ = dmr(rng, 1)
    with pytest.raises(ValueError, match="rate="):
        rp.profile.load("dmr/burst").tx()(frames[0], fields=fields[0])

# ---- DVB-S2 multiple input streams: whole frames a branch each, the trunk set frame by frame

@pytest.mark.kernels
def test_dvbs2_mis(rng):
    frames, fields, sent = [], [], {"a": [], "b": []}
    for k in range(6):
        name = "ab"[k % 2]
        bits = rng.integers(0, 2, 32208 - 80).astype(bool) # (Kbch of rate 1/2 less the BBHEADER)
        sent[name].append(bits)
        frames.append({name: bits})
        fields.append({"pls": {"modcod": 4, "pilots": 1}})
    x = _send("dvbs2/mis", frames, fields, 1e6)
    x = np.concatenate((np.zeros(500), x, np.zeros(3000)))
    x += 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    _, got = _receive("dvbs2/mis", x.astype(np.complex64), len(x), 4e6, 4)
    for name, parts in sent.items():
        whole, out = np.concatenate(parts), got[name].astype(bool)
        assert len(out) == len(whole) and np.array_equal(out, whole)

# ---- DVB-SH TDM: signalling that drives the data's code, a signalled `take`, a time interleaver across frames

SIGNALLING = {"frame_width_cus": 24, "punct_pat_id": 10, "common_multiplier": 1, "late_taps": 48, "slices": 1}

@pytest.mark.kernels
def test_dvbsh_tdm(rng):
    from unit.standards.test_dvbsh import packets_in, tdm
    count, sps = 13, 2
    symbols, packets, signalling = tdm(rng, count, pattern=10, cm=1)
    payload = np.unpackbits(np.frombuffer(b"".join(packets), np.uint8))
    per = len(payload)//count
    frames = [{"signalling": signalling[112:], "data": payload[k*per:(k + 1)*per]} for k in range(count)]
    fields = [{"signalling": SIGNALLING}]*count
    x = _send("dvbsh/tdm", frames, fields, 1.0, sps=sps, frame_cus=24)
    # The start word and the signalling field (the first 3 capacity units, a pilot field before them), sample for sample
    shaped = np.asarray((rp.Data(symbols.astype(np.complex64), sps=1, flush=True)
                         + rp.wave.Shape(sps, rp.signal.filters.load("pulse/rrc/0p35"))).data)
    head = (80 + 1008 + 80 + 1008 + 80 + 800)*sps
    assert np.abs(x[:head] - shaped[:head]).max() < 1e-3
    # The padding of every frame (after 3 + 18 capacity units): the pseudo-random sequence, from its start
    slot = 2176*sps
    for k in range(count):
        a, b = k*12*slot + int(10.75*slot), (k + 1)*12*slot - 100
        assert np.abs(x[a:b] - shaped[a:b]).max() < 1e-3
    x = np.concatenate((np.zeros(777), x, np.zeros(2000)))
    x += 0.03*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    _, got = _receive("dvbsh/tdm", x.astype(np.complex64), len(x), 2.0, sps, sps=sps, frame_cus=24)
    assert packets_in(got["data"], packets)[1] == len(packets) # (all: it ends once its interleaver drains)
    assert np.array_equal(got["signalling"], np.tile(signalling[112:], len(got["signalling"])//1034))

# ---- DVB-SH OFDM: carriers and pilots from the resource map, a time interleaver after the branch

@pytest.mark.kernels
def test_dvbsh_ofdm(rng):
    from unit.standards.test_dvbsh import CONTINUAL_1K, TPS_1K, packets_in, ofdm
    reference, packets = ofdm(rng, 2, signalled=True)
    payload = np.unpackbits(np.frombuffer(b"".join(packets), np.uint8))
    frames = [{"data": part} for part in np.split(payload, 2)]
    x = _send("dvbsh/ofdm", frames, [{}, {}], 1.0, mode="1k", common_multiplier=1, cell_id=0x1234)
    assert len(x) == len(reference)
    # The pilots and the signalling carriers (TPS, its parity) of every symbol, against the transmitter written from the clauses
    ours, theirs = (np.fft.fft(v.reshape(-1, 1056)[:, 32:], axis=1) for v in (x, reference))
    for s in range(len(ours)):
        pilots = (np.union1d(np.arange(3*(s % 68 % 4), 853, 12), CONTINUAL_1K) - 426) % 1024
        known = np.concatenate((pilots, (np.array(TPS_1K) - 426) % 1024))
        assert np.abs(ours[s, known] - theirs[s, known]).max() < 1e-3
    y = np.concatenate((x, np.zeros(3000, np.complex64)))
    _, got = _receive("dvbsh/ofdm", y, len(y), 64e6/7/8, 1, mode="1k", common_multiplier=1)
    assert packets_in(got["data"], packets) == (0, 45*8)
    # And from inside a SH frame, found by the TPS it sent
    x = _send("dvbsh/ofdm", frames + frames, [{}]*4, 1.0, mode="1k", common_multiplier=1)
    y = np.concatenate((x[100*1056 + 321:], np.zeros(3000, np.complex64)))
    _, got = _receive("dvbsh/ofdm", y, len(y), 64e6/7/8, 1, mode="1k", common_multiplier=1, start="tps")
    assert packets_in(got["data"], packets + packets)[1] >= 45*8

@pytest.mark.kernels
def test_dvbsh_hierarchical(rng):
    """Two branches taking each cell's high and low priority bits, a take step's padding in each"""
    from unit.standards.test_dvbsh import packets_in, ofdm
    reference, (high, low) = ofdm(rng, 2, alpha=2)
    bits = {k: np.split(np.unpackbits(np.frombuffer(b"".join(v), np.uint8)), 2) for k, v in (("hp", high), ("lp", low))}
    params = {"mode": "1k", "common_multiplier": 1, "hierarchy": "2"}
    x = _send("dvbsh/ofdm", [{"hp": bits["hp"][k], "lp": bits["lp"][k]} for k in range(2)], [{}, {}], 1.0, **params)
    assert len(x) == len(reference)
    # The scattered pilots as the reference's, and the signal's power as its (within what the interleaver's start-up
    # differs: the reference's delay lines hold zeros, which are corner points, ours pseudo-random units)
    assert abs(np.mean(np.abs(x)**2)/np.mean(np.abs(reference)**2) - 1) < 0.03
    y = np.concatenate((x, np.zeros(3000, np.complex64)))
    _, got = _receive("dvbsh/ofdm", y, len(y), 64e6/7/8, 1, **params)
    # (the streams come out as their interleavers give them: past the first frame's words)
    assert all(first == 0 and count >= 45*8 for first, count in
               (packets_in(got["hp"], high), packets_in(got["lp"], low)))

# ---- the encoder, and what refuses

def test_encoder(rng):
    enc = rp.profile.Encoder("dvbs2/mis", 1e6, kind="bb_b", fields={"pls": {"modcod": 4}})
    out = [enc.bits(rng.integers(0, 2, 32208 - 80).astype(bool)) for _ in range(2)] + [enc.flush()]
    assert enc.Fs == 4e6 and sum(len(o) for o in out) > 2*4*32400//2

@pytest.mark.parametrize("name", ["isdbt/native", "drm/am"])
def test_receive_only(name):
    with pytest.raises(ConfigError, match="receives only: its .* not built to transmit"):
        rp.profile.load(name).tx()

# ---- a periodic plan

def test_a_periodic_plan_gives_each_frame_its_branches_and_fields():
    plan = rp.plan.init("t", {"base": "periodic", "counters": {"sf": "k % 4", "sfn": "k//4"}, "values": {"n": 3},
                              "rules": [{"branch": "a", "fields": {"h": {"x": {"calc": "sfn*10 + n"}}}},
                                        {"branch": "b", "only": "sf == 1", "data": "sib", "fields": {"h": {"y": 7}}}]})
    assert plan.branches == ("a", "b") and plan.data == ("sib",)
    e = plan.entry(5)
    assert e.branches == {"a": None, "b": "sib"} and e.fields == {"h": {"x": 13, "y": 7}}
    assert plan.entry(2).branches == {"a": None}
    with pytest.raises(ConfigError, match="rule"):
        rp.plan.init("t", {"base": "periodic", "rules": [{"data": "sib"}]})

@pytest.mark.parametrize("calls", [[9], [2, 3, 4]])
def test_a_plan_sends_what_the_frames_by_hand_do(calls):
    plan = {"counters": {"data": "k % 3 != 0"},
            "rules": [{"branch": "slot", "fields": {"fs": {"word": "bs_voice"}, "slot_type": {"cc": 5, "dt": 1}}},
                      {"branch": "data", "only": "data", "fields": {"fs": {"word": "bs_data"}, "slot_type": {"dt": 3}}}]}
    info = {"info": {"info": bytes(range(12))}} # (the same in every data burst: the caller's fields, over the plan's)
    voice = ({"slot": b""}, {"fs": {"word": "bs_voice"}, "slot_type": {"cc": 5, "dt": 1}})
    data = ({"slot": b"", "data": b""}, {"fs": {"word": "bs_data"}, "slot_type": {"cc": 5, "dt": 3}, **info})
    hand = [data if k % 3 else voice for k in range(9)]
    want = _send("dmr/burst", [h[0] for h in hand], [h[1] for h in hand], 4800)
    tx = rp.profile.load("dmr/burst").tx(plan=plan)
    out = [tx(frames=n, fields=info, rate=4800) for n in calls] + [tx.flush()]
    assert np.array_equal(np.concatenate([np.asarray(o.data) for o in out]).astype(np.complex64), want)

def test_a_plan_s_data_and_branches_are_checked():
    tx = rp.profile.load("dmr/burst").tx(plan={"rules": [{"branch": "slot", "data": "bits"}]})
    with pytest.raises(ValueError, match="carries"):
        tx(frames=1, rate=4800)
    with pytest.raises(ValueError, match="takes"):
        tx({"other": b""}, frames=1, rate=4800)
    with pytest.raises(ConfigError, match="branches"):
        rp.profile.load("dmr/burst").tx(plan={"rules": [{"branch": "nope"}]})

def test_a_branch_draws_on_a_list_kept_from_call_to_call():
    """A plan that leaves a branch to its `select`: the branch's list is drawn on when its frames want more (GSM's CCCH:
    a block every fourth frame of it), what is left kept for the next call"""
    tx = rp.profile.load("gsm/downlink").tx()
    with pytest.raises(ValueError, match="a branch's data is a list"):
        tx({"ccch": bytes(23)}, frames=1, rate=1625e3/6)
    tx({"ccch": [bytes(23)]*3}, frames=7, rate=1625e3/6) # (FCCH, SCH, then CCCH: blocks drawn at frames 2 and 6)
    assert len(tx.chains["ccch"].queue) == 1 and tx.chains["ccch"].claimed == 5*148
    tx(frames=5) # (frames 7 to 11: the second block's last bursts, FCCH, SCH)
    assert len(tx.chains["ccch"].queue) == 1
    tx(frames=1)
    assert len(tx.chains["ccch"].queue) == 0 # (frame 12 starts the third)

def test_overlapping_takes_keep_the_first_branch_s_items():
    """"combine": "overlay" where takes overlap: each item from the first branch to place it (802.11n's L-SIG, then
    HT-SIG's two symbols after it, both read with the training fields)"""
    p = rp.profile.Profile("t", {"steps": [{"branch": "b", "frame": 8, "tx": {"combine": "overlay"},
        "take": {"a": [[0, 6]], "b": [[0, 8]]},
        "branches": {"a": [{"code": "uncoded", "id": "ua"}], "b": [{"code": "uncoded", "id": "ub"}]}}]})
    y = p.tx()({"a": np.ones(6, bool), "b": np.array([0, 0, 0, 0, 0, 0, 1, 0], bool)}, rate=1)
    assert np.asarray(y.data).astype(int).tolist() == [1, 1, 1, 1, 1, 1, 1, 0]

def test_an_end_sends_no_padding_alone(caplog):
    """Held items no later frame takes (a branch of whole frames, given none): the frames tried for them go, warned"""
    p = rp.profile.Profile("t", {"steps": [{"branch": "b", "frame": 8, "tx": {"combine": "overlay"}, "take": {"a": [[0, 4]]},
        "branches": {"a": [{"code": "uncoded", "id": "ua"}], "b": [{"code": "uncoded", "id": "ub"}]}}]})
    tx = p.tx(plan={"rules": [{"branch": "a", "data": "x"}, {"branch": "b", "only": "k == 0", "data": "y"}]})
    y = tx({"x": np.ones(4, bool), "y": np.r_[np.zeros(8, bool), np.ones(4, bool)]}, frames=1, rate=1)
    assert len(y.data) == 8 and len(tx.chains["b"].held) == 4
    assert len(tx.flush().data) == 0 and tx.frames == 1 and "no frame" in caplog.text

def test_the_idle_drain_counts_the_delay_line_in_the_branch_s_items():
    """A Forney interleaver's delay is in its bits; the branch gives items after it: GSM's bursts, a training sequence and
    tail bits more"""
    from rpps.profile.branch_tx import BranchTxRunner
    c = rp.profile.load("gsm/tch_fs", timeslot=2, slots="integer").tx().chains["tch"]
    bits = sum(getattr(op, "held_bits", 0) for _, op in c.runner.ops)
    burst = c.runner.ops[-1][1].pos_rate(False)
    assert bits == 464 and burst > 1 and BranchTxRunner._held_items(c) == int(np.ceil(bits*burst))
