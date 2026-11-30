"""M17 from its definitions (profile/m17/rf), against a transmitter written here from the M17 Protocol Specification"""
import numpy as np
import pytest

from support.radio_tx import field, octets, conv, puncture, crc, remainder, rrc, fsk, receive

RANDOMIZER = octets(bytes.fromhex(
    "D6B5E23082FF8462BA4E9690D898DD5D0CC85243911DF86E682F35DA14EACD76198DD580D133871357182D2978C3"))
SYNC = {"lsf": 0x55F7, "stream": 0xFF5D, "packet": 0x75FF}
LEVEL = {(0, 1): 3, (0, 0): 1, (1, 0): -1, (1, 1): -3}
G = ((0, 3, 4), (0, 1, 2, 4))
P1 = [1] + [1, 0, 1, 1]*15
P2 = [1]*11 + [0]
P3 = [1]*7 + [0]

def m17_crc(data):
    return crc(octets(data), 16, 0x5935, 0xFFFF).to_bytes(2, "big")

def golay(v):
    """(24,12): the (23,12) systematic code of g = 0xC75, then even parity"""
    w = v << 11 | remainder(v, 12, 0xC75)
    return field(w << 1 | bin(w).count("1") & 1, 24)

def frame(kind, payload368):
    x = np.arange(368)
    interleaved = payload368[(45*x + 92*x*x) % 368] ^ RANDOMIZER
    return np.concatenate((field(SYNC[kind], 16), interleaved))

def lsf_frame(lsf):
    return frame("lsf", puncture(conv(octets(lsf), G, 4), P1))

def stream_frames(lsf, payloads):
    out = []
    for k, data in enumerate(payloads):
        fn = k | (0x8000 if k == len(payloads) - 1 else 0)
        cnt = k % 6
        lich = octets(lsf[5*cnt:5*cnt + 5] + bytes([cnt << 5]))
        coded = np.concatenate([golay(int("".join(map(str, lich[i:i + 12])), 2)) for i in range(0, 48, 12)])
        contents = puncture(conv(np.concatenate((field(fn, 16), octets(data))), G, 4), P2)
        out.append(frame("stream", np.concatenate((coded, contents))))
    return out

def packet_frames(data):
    data = data + m17_crc(data)
    out = []
    for i in range(0, len(data), 25):
        chunk, last = data[i:i + 25], i + 25 >= len(data)
        meta = field(1 if last else 0, 1), field(len(chunk) if last else i//25, 5)
        bits = np.concatenate((octets(chunk.ljust(25, b"\0")),) + meta)
        out.append(frame("packet", puncture(conv(bits, G, 4), P3)))
    return out

def levels(frames):
    bits = np.concatenate(frames)
    return np.array([LEVEL[tuple(map(int, p))] for p in bits.reshape(-1, 2)], float)

def transmission(frames, rng):
    preamble = np.tile([3.0, -3.0], 96)
    eot = np.tile(levels([field(0x555D, 16)]), 24)
    quiet = rng.choice([-3.0, -1.0, 1.0, 3.0], 120)
    return np.concatenate((quiet, preamble, levels(frames), eot, quiet))

def signal(seed, esn0=None):
    rng = np.random.default_rng(seed)
    head = bytes(rng.integers(0, 256, 28, dtype=np.uint8))
    lsf = head + m17_crc(head)
    voice = [bytes(rng.integers(0, 256, 16, dtype=np.uint8)) for _ in range(14)]
    packet = bytes(rng.integers(0, 256, 61, dtype=np.uint8))
    x = np.concatenate((transmission([lsf_frame(lsf)] + stream_frames(lsf, voice), rng),
                        transmission([lsf_frame(lsf)] + packet_frames(packet), rng)))
    return fsk(x, 10, 4800, 800.0, rrc(0.5, 10), esn0=esn0, seed=seed), lsf, voice, packet

def check(msgs, lsf, voice, packet):
    of = lambda kind: [m for m in msgs if m.kind == kind and m.crc_ok is not False]
    got = of("lsf")
    assert len(got) == 2 and all(m.crc_ok for m in got)
    assert got[0].fields["dst"] == int.from_bytes(lsf[:6], "big") and bytes(got[0].fields["meta"]) == lsf[14:28]
    lsd = of("lsd")
    assert len(lsd) >= 2 and all(m.fields["src"] == int.from_bytes(lsf[6:12], "big") for m in lsd)
    stream = of("stream")
    assert [(m.fields["fn"], m.fields["eos"]) for m in stream] == [(k, int(k == 13)) for k in range(14)]
    assert [bytes(m.fields["stream"]) for m in stream] == voice
    joined = of("packet")
    assert [(m.crc_ok, m.payload) for m in joined] == [(True, packet)]

def test_crc_vectors():
    """The specification's test vectors, for this file's CRC and the definition's"""
    import rpps as rp
    ours = rp.link.load("crc/crc16_m17").encoder
    for msg, want in ((b"A", 0x206E), (b"123456789", 0x772B), (bytes(range(256)), 0x1C31)):
        assert int.from_bytes(m17_crc(msg), "big") == want == ours.compute(msg)

@pytest.mark.parametrize("block", [None, 4096, 1777])
def test_m17(block):
    x, *sent = signal(1)
    check(receive("m17/rf", x, 4800, 10, block), *sent)

@pytest.mark.parametrize("seed", range(6))
def test_m17_noise(seed):
    x, *sent = signal(seed, esn0=20)
    check(receive("m17/rf", x, 4800, 10, 3000), *sent)
