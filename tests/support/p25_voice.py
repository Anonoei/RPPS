"""P25 phase 1 voice units built from the shipped definitions (LDU1 and LDU2 of TIA-102.BAAA-A 8.2.2), as samples, for the tests of
profile/p25/tsdu's voice kinds and of projects/p25_dmr/p25_calls.py"""
import numpy as np

import rpps as rp
from support.lmr import field_bits, fm4, lead_levels

# Where the parts of an LDU are among its 1632 bits after the frame sync (TIA-102.BAAA-A 8.2.2)
VOICE = [(64, 208), (208, 352), (392, 536), (576, 720), (760, 904), (944, 1088), (1128, 1272), (1312, 1456), (1488, 1632)]
SIDE = [(352, 392), (536, 576), (720, 760), (904, 944), (1088, 1128), (1272, 1312)]

def side_bits(info, rs):
    """The 240 bits of the six groups of Hamming words that carry an RS-protected side information word"""
    cw = rp.code.load(f"block/rs/{rs}").encoder.encode(info)
    return np.asarray(rp.code.load("block/hamming/p25_10_6").encoder.encode(np.asarray(cw, bool)), bool)

def ldu(rng, duid, side, nac=0x293):
    """(bits after the frame sync, its voice frames): the NID, nine random frames, the side information's 240 bits in six groups, 32 bits of
    low speed data"""
    nid = rp.code.load("block/bch/p25_nid").encoder.encode(field_bits(nac << 4 | duid, 16))
    bits = np.zeros(1632, bool)
    bits[:64] = nid
    frames = [rng.integers(0, 2, 144).astype(bool) for _ in VOICE]
    for (a, b), f in zip(VOICE, frames):
        bits[a:b] = f
    for k, (a, b) in enumerate(SIDE):
        bits[a:b] = side[40*k:40*(k + 1)]
    bits[1456:1488] = rng.integers(0, 2, 32).astype(bool)
    return bits, frames

def link_control(lcf=0, mfid=0, tg=0x1234, src=0xABCDEF):
    info = field_bits(lcf, 8).tolist() + field_bits(mfid, 8).tolist() + field_bits(0x04, 8).tolist() + field_bits(0, 8).tolist() \
        + field_bits(tg, 16).tolist() + field_bits(src, 24).tolist()
    return side_bits(np.asarray(info, bool), "p25_24_12")

def encryption_sync(mi, algid, kid):
    info = field_bits(mi, 72).tolist() + field_bits(algid, 8).tolist() + field_bits(kid, 16).tolist()
    return side_bits(np.asarray(info, bool), "p25_24_16")

def signal(rng, units):
    """Samples of the units [(duid, side bits)] one after another, each after its frame sync, a status symbol after every 35 symbols"""
    con = rp.symbol.load("ask/4level")
    fs = np.asarray(rp.sequence.load("p25_fs").bits, bool)
    frames, sent = [], []
    for duid, side in units:
        bits, voice = ldu(rng, duid, side)
        sent.append(voice)
        sym = np.asarray((rp.Data(np.concatenate([fs, bits])) * con).data).real
        frames.append(np.insert(sym, np.arange(35, len(sym) + 1, 35), -1/np.sqrt(5)))
    return np.concatenate([lead_levels(rng)] + frames + [lead_levels(rng, 60)]), sent

def receive(x, block=4096, kinds=None):
    rx, msgs = rp.profile.load("p25/tsdu").rx(kinds=kinds), []
    for blk in rp.source.Memory(x, Fs=48000, sps=10)(block):
        blk + rx
        msgs += rx.take_messages()
    return msgs
