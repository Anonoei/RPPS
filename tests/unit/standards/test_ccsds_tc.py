"""CCSDS telecommand through its profiles (ccsds/tc, ccsds/tc_clear, ccsds/tc_pm)"""
import numpy as np
import pytest

import rpps as rp
from support.ccsds import impair, receive

TAIL = np.unpackbits(np.frombuffer(bytes.fromhex("C5C5C5C5C5C5C579"), np.uint8)).astype(bool)

def cut_by_chance(cltu):
    """Whether the start sequence, either way up, turns up again inside a CLTU: the receiver without `length` ends it there"""
    word = cltu[:16].astype(int)
    return any(np.count_nonzero(cltu[i:i + 16] != word) in (0, 16) for i in range(1, len(cltu) - 15))

def uplink(name, header, seed, count=12, gap=128, longest=150):
    """(channel bits, data fields): idle alternating bits, then each CLTU (the profile's) and the tail sequence; the data
    fields are those of the CLTUs no chance start sequence cuts"""
    rng = np.random.default_rng(seed)
    p = rp.profile.load(name, header=header)
    sent = [rng.integers(0, 256, int(rng.integers(1, longest))).astype(np.uint8).tobytes() for _ in range(count)]
    idle = np.arange(gap) % 2 == 1
    bits, whole = [], []
    for payload in sent:
        d = rp.Data(np.frombuffer(payload, np.uint8), flush=True)
        for how, op in p.tx():
            if how == "*" and "bpsk" not in str(op):
                d = d*op
        bits += [idle, d.bits(), TAIL]
        if not cut_by_chance(d.bits()):
            whole.append(payload)
    return np.concatenate((*bits, idle)), whole

def bpsk(bits, sps=4):
    ops = rp.profile.load("ccsds/tc").tx()
    mapper = next(op for _, op in ops if "bpsk" in str(op))
    shape = list(ops)[-1][1]
    return rp.Data(bits, Fs=4e3, sps=1, flush=True)*mapper + shape

@pytest.mark.parametrize("name", ["ccsds/tc", "ccsds/tc_clear"])
@pytest.mark.parametrize("header", ["ccsds_tc", "ccsds_tc_fecf"])
def test_round_trip(name, header):
    for seed in range(3):
        bits, sent = uplink(name, header, seed)
        w = bpsk(bits)
        x = impair(w.data, w.sps, 11.0, cfo=0.002, phase=0.4 + 2*seed, tau=1.3, seed=seed)
        got = receive(rp.profile.load(name, header=header), x, w.Fs, w.sps)
        good = [m.payload for m in got if m.crc_ok is not False]
        assert good == sent, (seed, len(good))
        assert [m.fields["length"] for m in got if m.crc_ok is not False] == [
            len(s) + (6 if header.endswith("fecf") else 4) for s in sent]

def test_fixed_length_cltus():
    """With `length`, a start sequence inside a CLTU is not looked for, and one error in it may be allowed"""
    rng = np.random.default_rng(5)
    p = rp.profile.load("ccsds/tc_clear")
    sent = [rng.integers(0, 256, 23).astype(np.uint8).tobytes() for _ in range(8)] # 28 octets: 4 codewords
    sent[3] = sent[3][:5] + b"\xeb\x90" + sent[3][7:]
    bits = []
    for payload in sent:
        d = rp.Data(np.frombuffer(payload, np.uint8), flush=True)
        for how, op in p.tx():
            if how == "*" and "bpsk" not in str(op):
                d = d*op
        assert len(d.bits()) == 16 + 4*64
        start = d.bits().copy()
        start[3] ^= True
        bits += [np.arange(128) % 2 == 1, start, TAIL]
    w = bpsk(np.concatenate((*bits, np.arange(128) % 2 == 1)))
    rx = rp.profile.load("ccsds/tc_clear", length=4*64, errors=1)
    got = receive(rx, impair(w.data, w.sps, None, phase=3.0), w.Fs, w.sps)
    assert [m.payload for m in got] == sent

def test_bch():
    """One error a codeword corrected, two detected; the tail sequence is no codeword"""
    rng = np.random.default_rng(6)
    code = rp.code.load("block/bch/ccsds_tc")
    msg = rng.integers(0, 2, 56).astype(bool)
    word = (rp.Data(msg, flush=True) * code).bits()
    assert len(word) == 64 and not word[63]
    for i in range(64):
        y = word.copy()
        y[i] ^= True
        d, status = code.decoder.decode(y, status=True)
        assert status[0] >= 0 and np.array_equal(d, msg)
    for _ in range(200):
        y = word.copy()
        y[rng.choice(63, 2, replace=False)] ^= True
        assert code.decoder.decode(y, status=True)[1][0] < 0
    assert code.decoder.decode(TAIL, status=True)[1][0] < 0

def subcarrier_pm(bits, sps, baud, fsc, index, esn0, cfo_hz, seed, lead=512):
    """PCM/PSK/PM: NRZ on a sine subcarrier, phase modulating a carrier; noise at esn0 over the two data sidebands"""
    Fs = baud*sps
    d = np.concatenate((np.zeros(lead), np.repeat(1.0 - 2*bits, sps), np.zeros(512)))
    t = np.arange(len(d))/Fs
    x = np.exp(1j*(index*d*np.sin(2*np.pi*fsc*t + 0.3) + 2*np.pi*cfo_hz*t + 1.0))
    j1 = np.mean(np.sin(index*np.sin(np.linspace(0, 2*np.pi, 4096, endpoint=False)))
                 * np.sin(np.linspace(0, 2*np.pi, 4096, endpoint=False)))
    rng = np.random.default_rng(seed)
    n0 = 2*j1**2*sps/10**(esn0/10)
    x = x + np.sqrt(n0/2)*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    return x.astype(np.complex64), Fs

@pytest.mark.parametrize("fsc, baud, sps", [(16000, 2000, 64), (8000, 1000, 64), (16000, 4000, 32)])
def test_residual_carrier(fsc, baud, sps):
    total = offered = 0
    for seed in range(3):
        bits, sent = uplink("ccsds/tc", "ccsds_tc_fecf", seed, count=10, longest=100)
        x, Fs = subcarrier_pm(bits, sps, baud, fsc, 1.1, 14.0, 40.0 - 70*seed, seed)
        p = rp.profile.load("ccsds/tc_pm", subcarrier=fsc, baud=baud, sps=sps, header="ccsds_tc_fecf")
        got = [m.payload for m in receive(p, x, Fs, sps) if m.crc_ok]
        assert all(g in sent for g in got)
        total, offered = total + len(got), offered + len(sent)
    assert total >= offered - 3 # a frame lost while the estimators start
