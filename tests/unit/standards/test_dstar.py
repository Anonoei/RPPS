"""D-STAR DV from its definitions (profile/dstar/dv), against a transmitter written here from the JARL standard's
coding as g4klx's MMDVM and MMDVMHost implement it"""
import numpy as np
import pytest

from support.radio_tx import conv, crc, fsk, receive


def lsb_bits(data):
    return np.unpackbits(np.frombuffer(bytes(data), np.uint8), bitorder="little")

def scrambler(n):
    """x^7 + x^4 + 1 from all ones; the first bytes sent are 0x70 0x4F 0x93, least significant bit first"""
    reg, out = [1]*7, []
    for _ in range(n):
        bit = reg[3] ^ reg[6]
        reg = [bit] + reg[:6]
        out.append(bit)
    return np.array(out, np.uint8)

def x25(data):
    """CRC-16/X-25 over bytes sent least significant bit first, as two bytes, the low one first"""
    r = crc(lsb_bits(data), 16, 0x1021, 0xFFFF) ^ 0xFFFF
    return np.packbits([r >> (15 - i) & 1 for i in range(16)], bitorder="little").tobytes()

def interleave(coded):
    """MMDVM's table: 24 columns, the first twelve of 28 bits, the rest of 27"""
    out = np.zeros(660, np.uint8)
    for i, b in enumerate(coded):
        row = i % 24
        out[i//24 + (28*row if row <= 12 else 336 + 27*(row - 12))] = b
    return out

def header_bits(flags, calls):
    head = flags + calls
    head += x25(head)
    coded = conv(lsb_bits(head), ((0, 1, 2), (0, 2)), 2)
    sync = np.array([int(c) for c in "010101010111011001010000"], np.uint8)
    return head, np.concatenate((sync, interleave(coded) ^ scrambler(660)))

PREAMBLE = np.tile([1, 0], 64)
END = lsb_bits(bytes([0x55, 0x55, 0x55, 0x55, 0xC8, 0x7A])) # (MMDVM's end pattern: 32 bits of 1010, then 0x135E)

def superframe(text, rng, voice=None):
    """21 frames of 72 voice bits and 24 slow data bits: the data sync in the first, the text's four blocks next, filler
    after them"""
    white = lsb_bits(bytes([0x70, 0x4F, 0x93]))
    slow = b"".join(bytes([0x40 | i]) + text[5*i:5*i + 5] for i in range(4))
    slow = slow.ljust(60, b"f")
    voice = rng.integers(0, 2, (21, 72)) if voice is None else voice
    frames = [np.concatenate((voice[0], [int(c) for c in "101010101011010001101000"]))]
    frames += [np.concatenate((voice[k + 1], lsb_bits(slow[3*k:3*k + 3]) ^ white)) for k in range(20)]
    return np.concatenate(frames).astype(np.uint8)

def gmsk(bits, esn0=None, seed=0, invert=False):
    sps, bt = 10, 0.5
    t = np.arange(-2*sps, 2*sps + 1)/sps
    g = np.exp(-2*(np.pi*bt*t)**2/np.log(2))
    pulse = np.convolve(g/g.sum(), np.ones(sps))
    levels = np.where(bits, -1.0, 1.0) if invert else np.where(bits, 1.0, -1.0)
    return fsk(levels, sps, 4800, 1200.0, pulse, esn0, seed)

def signal(seed, esn0=None, invert=False):
    rng = np.random.default_rng(seed)
    flags = bytes([0x40, 0, 0])
    calls = b"RPT2   GRPT1   BCQCQCQ  N0CALL  TEST"
    head, hbits = header_bits(flags, calls)
    texts = [b"THE QUICK BROWN FOX!", b"0123456789 ABCDEFGHI"]
    bits = np.concatenate((rng.integers(0, 2, 200), PREAMBLE, hbits, superframe(texts[0], rng),
                           superframe(texts[1], rng), superframe(texts[0], rng), END, rng.integers(0, 2, 200)))
    return gmsk(bits, esn0, seed, invert), head, texts

def check(msgs, head, texts):
    got = [m for m in msgs if m.kind == "header" and m.crc_ok]
    assert len(got) == 1
    f = got[0].fields
    assert (f["flag1"], f["rpt2"], f["rpt1"], f["ur"], f["my"], f["my2"]) == \
           (head[0], "RPT2   G", "RPT1   B", "CQCQCQ", "N0CALL", "TEST")
    assert [m.payload for m in msgs if m.kind == "text"][:2] == texts

@pytest.mark.parametrize("block, invert", [(None, False), (4096, True), (1777, False)])
def test_dstar(block, invert):
    x, head, texts = signal(1, invert=invert)
    check(receive("dstar/dv", x, 4800, 10, block), head, texts)

@pytest.mark.parametrize("seed", range(6))
def test_dstar_noise(seed):
    x, head, texts = signal(seed, esn0=16)
    check(receive("dstar/dv", x, 4800, 10, 3000), head, texts)

# ---- the transmitter

def test_the_transmitter_sends_the_standards_frames():
    """Preamble, header, superframes of voice and slow data (the text's blocks, then filler), the end pattern"""
    import rpps as rp
    rng = np.random.default_rng(5)
    flags = bytes([0x40, 0, 0])
    calls = b"RPT2   GRPT1   BCQCQCQ  N0CALL  TEST"
    head, hbits = header_bits(flags, calls)
    texts = [b"THE QUICK BROWN FOX!", b"0123456789 ABCDEFGHI"]
    voice = [rng.integers(0, 2, (21, 72)) for _ in texts]
    fields = {"flag1": 0x40, "flag2": 0, "flag3": 0, "rpt2": "RPT2   G", "rpt1": "RPT1   B", "ur": "CQCQCQ",
              "my": "N0CALL", "my2": "TEST"}
    frames = [{"header": np.zeros(0, bool)}] + [
        {"voice": v.reshape(-1).astype(bool), "slow": np.unpackbits(np.frombuffer(t, np.uint8)).astype(bool)}
        for v, t in zip(voice, texts)]
    each = [{"fs": {"word": "header"}, "header": fields}] + [{"fs": {"word": "data"}}]*len(texts)
    tx = rp.profile.load("dstar/dv").tx()
    outs = [tx(frames, fields=each, rate=4800), tx.flush()]
    x = np.concatenate([np.asarray(o.data) for o in outs if o is not None])
    want = np.concatenate([PREAMBLE, hbits] + [superframe(t, rng, v) for t, v in zip(texts, voice)] + [END])
    a, b = (np.angle(v[1:]*np.conj(v[:-1])) for v in (x, gmsk(want)))
    lag = int(np.argmax(np.correlate(a, b, "full"))) - (len(b) - 1) # (the pulse's delay)
    assert 0 <= lag <= 30 and len(a) - lag - len(b) <= 30
    assert np.abs(a[lag:lag + len(b)] - b).max() < 0.02
    msgs = receive("dstar/dv", np.concatenate((np.zeros(999, np.complex64), x)), 4800, 10)
    check(msgs, head, texts)
    assert [bytes(m.payload) for m in msgs if m.kind == "voice"] == [np.packbits(f).tobytes() for v in voice for f in v]
