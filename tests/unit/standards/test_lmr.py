"""P25 phase 1 TSDUs and DMR bursts as profiles (profile/p25/tsdu, profile/dmr/burst): sync words among the
discriminator's levels, status symbols, codes split around a sync word, branches that read part of each frame. Their
receive sides end in branches (receive only), so the signals are built here from the same definitions"""
import numpy as np
import pytest

import rpps as rp
from support.lmr import dmr_bursts, field_bits, fm4, lead_levels


def _receive(name, x, block):
    rx, msgs = rp.profile.load(name).rx(), []
    for blk in rp.source.Memory(x, Fs=48000, sps=10)(block):
        blk + rx
        msgs += rx.take_messages()
    return msgs

def p25_tsdus(rng, counts=(3, 3, 3, 3, 3), nac=0x293, fill=False, duids=None):
    """TSDUs of `counts` TSBKs each; fill: null bits after the last up to the next status symbol; duids: what each NID says"""
    crc = rp.link.load("crc/crc16_gsm").encoder
    nid, tre = rp.code.load("block/bch/p25_nid").encoder, rp.code.load("block/trellis/p25_1_2").encoder
    itl, con = rp.code.load("interleave/block/p25_tsbk").encoder, rp.symbol.load("ask/4level")
    fs = np.asarray(rp.sequence.load("p25_fs").bits, bool)
    frames, sent = [], []
    for i, count in enumerate(counts):
        body = [fs, nid.encode(field_bits(nac << 4 | (7 if duids is None else duids[i]), 16))]
        for b in range(count):
            m = rng.integers(0, 256, 10).astype(np.uint8)
            m[0] = (m[0] & 0x3F) | (0x80 if b == count - 1 else 0) # the last block flag
            block = bytes(m) + crc.compute(bytes(m)).to_bytes(2, "big")
            sent.append(block)
            body.append(itl.encode(tre.encode(np.unpackbits(np.frombuffer(block, np.uint8)).astype(bool))))
        bits = np.concatenate(body)
        if fill:
            bits = np.concatenate((bits, np.zeros(-len(bits) % 70, bool)))
        sym = np.asarray((rp.Data(bits) * con).data).real
        frames.append(np.insert(sym, np.arange(35, len(sym) + 1, 35), -1/np.sqrt(5))) # a status symbol after every 35
    return np.concatenate([lead_levels(rng)] + frames + [lead_levels(rng, 60)]), sent

@pytest.mark.parametrize("block", [4096, 1777])
@pytest.mark.parametrize("counts, fill", [((3, 3, 3, 3, 3), False), ((1, 2, 3, 1, 1, 2), False), ((2, 1, 3, 2, 1), True)])
def test_p25_tsdu(rng, block, counts, fill):
    """TSDUs of one to three TSBKs, read to the next frame sync: each TSBK out once, its CRC good"""
    levels, sent = p25_tsdus(rng, counts, fill=fill)
    msgs = _receive("p25/tsdu", fm4(levels, 0.25, rng), block)
    nid = [m for m in msgs if m.kind == "nid"]
    tsbk = [m for m in msgs if m.kind == "tsbk"]
    assert [(m.fields["nac"], m.fields["duid.name"]) for m in nid] == [(0x293, "TSDU")]*len(counts)
    assert all(m.crc_ok for m in tsbk)
    got = [bytes([m.fields["lb"] << 7 | m.fields["p"] << 6 | m.fields["opcode"], m.fields["mfid"]]) + bytes(m.fields["args"])
           for m in tsbk]
    assert got == [s[:10] for s in sent]

def test_p25_tsbks_from_tsdus_alone(rng):
    """Another data unit's bits (here blocks that would pass) are not read as TSBKs: its NID alone comes out"""
    levels, sent = p25_tsdus(rng, (2, 3, 1), duids=(7, 15, 7))
    msgs = _receive("p25/tsdu", fm4(levels, 0.25, rng), 4096)
    assert [m.fields["duid"] for m in msgs if m.kind == "nid"] == [7, 15, 7]
    assert [m.crc_ok for m in msgs if m.kind == "tsbk"] == [True]*3

@pytest.mark.parametrize("name, outer", [("p25/tsdu", 1800.0), ("dmr/burst", 1944.0), ("dmr/voice", 1944.0)])
def test_transmitted_deviation(name, outer):
    """A held +3 level goes out at the standard's outer deviation"""
    p = rp.profile.load(name)
    step = next(s for s in p.steps if s.kind == "fm")
    tx = rp.wave.FM(step.spec["h"], step.spec["step"])
    x = np.asarray((rp.Data(np.full(200, 3/np.sqrt(5), np.float32), Fs=48000, sps=10) + tx).data)
    assert abs(np.angle(x[1:]*np.conj(x[:-1])).mean()*48000/(2*np.pi) - outer) < 1

@pytest.mark.parametrize("block", [3000, 1111])
def test_dmr_bursts(rng, block):
    """Every burst's slot type, across the sync word; only the data bursts' BPTC payloads (select by the sync word)"""
    levels, sent = dmr_bursts(rng)
    msgs = _receive("dmr/burst", fm4(levels, 0.27, rng), block)
    st = [m for m in msgs if m.kind == "slot_type"]
    info = [m for m in msgs if m.kind == "info"]
    assert [(m.fields["cc"], m.fields["dt"]) for m in st] == [(5, dt) for dt, _ in sent]
    want = [i for _, i in sent if i is not None]
    assert [np.unpackbits(np.frombuffer(bytes(m.fields["info"]), np.uint8)).astype(bool).tolist() for m in info] == \
           [w.tolist() for w in want]

# ---- P25 phase 2: H-DQPSK, slots found by the information ISCH, their burst types

def p25p2_thirds(rng, duids):
    """(samples at 8 a symbol, thirds' `slot` fields): 4 slots of 180 symbols a third, the information ISCH of slot
    0, 4, 8 before each (its second half in the slot), each slot's DUID codeword in its four dibits"""
    prof = rp.profile.load("p25/phase2")
    words = next(s for s in prof.obj["steps"] if s.get("sync") == "find_word")["words"]
    code = rp.code.load("block/linear/p25p2_duid").encoder
    bits, slots = [rng.integers(0, 2, 400).astype(bool)], []
    for n, four in enumerate(duids):
        slot = 4*(n % 3)
        third = rng.integers(0, 2, 1440).astype(bool) # 720 symbols from the ISCH's start
        word = int(words[f"slot{slot}_0"]["word"], 16)
        third[:40] = [(word >> (39 - i)) & 1 for i in range(40)]
        for k, duid in enumerate(four):
            sent = np.asarray(code.encode(np.array([(duid >> (3 - i)) & 1 for i in range(4)], bool)), bool)
            for d, s in enumerate((10, 47, 132, 169)):
                a = 2*(10 + 180*k + s)
                third[a:a + 2] = sent[2*d:2*d + 2]
        bits.append(third)
        slots.append(slot)
    bits = np.concatenate(bits + [rng.integers(0, 2, 400).astype(bool)])
    step = {(0, 0): 1, (0, 1): 3, (1, 0): -1, (1, 1): -3} # (the dibit as a phase change, in units of pi/4)
    phase = np.cumsum([step[(int(a), int(b))] for a, b in bits.reshape(-1, 2)])*np.pi/4
    x = rp.Data(np.exp(1j*phase).astype(np.complex64), Fs=6000, sps=1, flush=True) + \
        rp.wave.Shape(8, rp.signal.filters.load("pulse/rrc/0p35"))
    return np.asarray(x.data, np.complex64), slots

@pytest.mark.parametrize("block", [4096, 1777])
def test_p25_phase2_slots(rng, block):
    duids = [(0, 9, 0, 3), (6, 15, 12, 0), (9, 0, 3, 6), (0, 0, 9, 3)]
    x, slots = p25p2_thirds(rng, duids)
    x = x + 0.05*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x))).astype(np.complex64)
    rx, msgs = rp.profile.load("p25/phase2").rx(), []
    for blk in rp.source.Memory(x, Fs=48000, sps=8)(block):
        blk + rx
        msgs += rx.take_messages()
    assert [m.fields["duid"] for m in msgs if m.kind == "duid"] == [d for four in duids for d in four]

@pytest.mark.parametrize("block", [4096, 40000])
def test_p25_channel_follows_the_phase(rng, block):
    """Phase 1, then phase 2, then phase 1 on one channel: each is read, and each message once"""
    one, sent = p25_tsdus(rng, (3,)*30)
    duids = [(0, 9, 0, 3)]*19
    two, _ = p25p2_thirds(rng, duids)
    back, again = p25_tsdus(rng, (3,)*30)
    x = np.concatenate((fm4(one, 0.25, rng), two, fm4(back, 0.25, rng)))
    x = (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    msgs = _receive("p25/channel", x, block)
    bits = [] # (a Decoder that gives bits out too: the detect's windows are branches' dicts)
    dec = rp.profile.Decoder("p25/channel", 48000, data=bits.append)
    got = [m for i in range(0, len(x), block) for m in dec.feed(x[i:i + block])] + dec.close()
    assert [m.kind for m in got] == [m.kind for m in msgs]
    tsbk = [bytes([m.fields["lb"] << 7 | m.fields["p"] << 6 | m.fields["opcode"], m.fields["mfid"]]) + bytes(m.fields["args"])
            for m in msgs if m.kind == "tsbk" and m.crc_ok]
    assert tsbk == [s[:10] for s in sent + again]
    # (the last data unit of phase 1 is read on to the next sync, up to a voice unit's length: the first third after it goes with it)
    assert [m.fields["duid"] for m in msgs if m.kind == "duid"] == [d for four in duids[1:] for d in four]

def test_a_followed_param_is_not_written_into_the_demod():
    """identify found one phase: the receiver is left free to find the other"""
    from types import SimpleNamespace

    from rpps.analysis.identify.capture._result import SignalID
    q = SimpleNamespace(signal=SimpleNamespace(mid=1e3, width=12e3, Fs=1e6), profile_name="p25/channel",
                        profile_params={"phase": "4800"}, inverted=False, _inverted=False, fec=None, det=None)
    assert SignalID.demod.fget(q)["params"] == {}

def test_a_short_p25_signal_is_still_a_candidate():
    """identify skips a profile that needs more than there is: a data unit or a few are enough to try"""
    names = [n for n, _ in rp.profile.candidates(baud=4800, input="baseband", seconds=0.25)]
    assert "p25/channel" in names

def test_inline_sync_words_count():
    """identify names a profile by its sync words alone: words written in the step count as named ones do"""
    from rpps.analysis.identify.capture._framed import _sync_words
    assert _sync_words(rp.profile.load("p25/phase2").obj["steps"]) == ["fs"]


@pytest.mark.parametrize("off", [-1000.0, 1000.0])
def test_p25_off_frequency(rng, off):
    """A carrier off frequency is a constant on the discriminator's output: the sync word's fit takes it off"""
    levels, sent = p25_tsdus(rng)
    x = np.asarray(fm4(levels, 0.25, rng))
    msgs = _receive("p25/tsdu", (x*np.exp(2j*np.pi*off/48e3*np.arange(len(x)))).astype(np.complex64), 4096)
    assert [m.crc_ok for m in msgs if m.kind == "tsbk"] == [True]*len(sent)
