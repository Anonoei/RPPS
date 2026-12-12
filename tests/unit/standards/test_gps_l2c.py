"""GPS L2C (sequence/gold/gps_l2cm, pattern/gps_l2c, profile/gps/cnav, gps/l2c) against codes and messages written here from
IS-GPS-200N: the CM and CL codes' states, the CNAV message with its CRC-24Q and the rate 1/2 code with G2 inverted"""
import re
import pathlib

import numpy as np
import pytest

import rpps as rp

MASK = int("1112225171", 8) >> 1

def chips_of(state, n):
    out = []
    for _ in range(n):
        o = state & 1
        out.append(o)
        state >>= 1
        if o:
            state ^= MASK
    return np.array(out, np.uint8)

INIT_CM = {1: "742417664", 2: "756014035", 17: "540264026", 37: "435506112"}
INIT_CL = {1: "624145772", 2: "506610362", 17: "605402220", 37: "240713073"}
END_CM = {1: "552566002", 2: "034445034", 17: "043056734", 37: "133501670"}
END_CL = {1: "267724236", 2: "167516066", 17: "030367366", 37: "703702423"}

def end_state(state, n):
    for _ in range(n):
        o = state & 1
        state >>= 1
        if o:
            state ^= MASK
    return state

@pytest.mark.parametrize("prn", sorted(INIT_CM))
def test_the_codes_run_from_and_to_the_states_of_the_table(prn):
    assert end_state(int(INIT_CM[prn], 8), 10229) == int(END_CM[prn], 8)
    assert end_state(int(INIT_CL[prn], 8), 767249) == int(END_CL[prn], 8)
    cm = rp.sequence.load("gold/gps_l2cm", prn=prn)
    assert cm.chips.shape == (1, 10230) and cm.rate == 511500.0
    assert np.array_equal(cm.bits()[0], chips_of(int(INIT_CM[prn], 8), 10230))
    cl = rp.sequence.load("gold/gps_l2cl", prn=prn)
    assert cl.chips.shape == (1, 767250)
    assert np.array_equal(cl.bits()[0][:5000], chips_of(int(INIT_CL[prn], 8), 5000))

# ---- the CNAV message

def bits_of(v, n):
    return [(v >> (n - 1 - i)) & 1 for i in range(n)]

def crc24q(bits):
    reg = 0
    for b in bits:
        top = ((reg >> 23) & 1) ^ b
        reg = (reg << 1) & 0xFFFFFF
        if top:
            reg ^= 0x864CFB
    return bits_of(reg, 24)

def message(prn, mtype, tow, rng, alert=0):
    body = bits_of(0x8B, 8) + bits_of(prn, 6) + bits_of(mtype, 6) + bits_of(tow, 17) + [alert] + [int(b) for b in rng.integers(0, 2, 238)]
    return body + crc24q(body)

def encode(bits, state=0):
    """Rate 1/2, K=7: G1 = 1 + X + X^2 + X^3 + X^6 (171 octal) then G2 = 1 + X^2 + X^3 + X^5 + X^6 (133), G2's symbol inverted"""
    out = []
    for b in bits:
        state = ((state << 1) | b) & 0x7F
        g1 = bin(state & 0b1001111).count("1") & 1
        g2 = (bin(state & 0b1101101).count("1") & 1) ^ 1
        out += [g1, g2]
    return out

def symbols(bits, lead, rng, cfo=0.0, phase=0.4, noise=0.4, invert=False):
    sym = np.array([int(b) for b in rng.integers(0, 2, lead)] + encode(bits), dtype=float)
    x = (1.0 - 2.0*(sym if not invert else 1 - sym)).astype(complex)
    x = x*np.exp(1j*(phase + 2*np.pi*cfo*np.arange(len(x))/50))
    return (x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def receive(x, block=1 << 20, profile="gps/cnav", **kw):
    rx, st, msgs = rp.profile.load(profile, **kw).rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=50.0, sps=1, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        msgs += rx.take_messages()
    return msgs

def test_the_check_is_the_specs():
    rng = np.random.default_rng(0)
    m = message(5, 10, 1234, rng)
    assert len(m) == 300 and crc24q(m[:276]) == m[276:]
    c = rp.link.load("header/gps_cnav")
    assert c is not None

@pytest.mark.parametrize("lead,invert", [(0, False), (7, False), (10, True), (31, True)])
@pytest.mark.parametrize("block", [1 << 20, 301])
def test_messages(lead, invert, block):
    rng = np.random.default_rng(lead)
    sent = [message(12, 10 + k, 100 + k, rng) for k in range(4)]
    x = symbols(sum(sent, []), lead, rng, cfo=0.01, invert=invert)
    got = [m for m in receive(x, block) if m.crc_ok]
    assert len(got) >= 2
    assert got[0].fields["prn"] == 12 and got[0].fields["preamble"] == 0x8B
    for m in got:
        k = m.fields["tow"] - 100
        assert m.fields["msg_type"] == 10 + k
        assert np.array_equal(np.unpackbits(np.frombuffer(m.payload, np.uint8))[:238], sent[k][38:276])

def test_a_message_with_a_wrong_crc_is_flagged():
    rng = np.random.default_rng(3)
    sent = [message(1, 11, k, rng) for k in range(5)]
    sent[2][100] ^= 1
    got = receive(symbols(sum(sent, []), 0, rng, noise=0.1))
    assert [(m.fields["tow"], m.crc_ok) for m in got] == [(0, True), (1, True), (2, False), (3, True), (4, True)]

# ---- from samples: profile gps/l2c

def l2c_samples(syms, prn, cn0, doppler, delay, seed, block=1 << 18):
    """Blocks of an L2C signal at 2.046 MS/s: CM chips carrying `syms` (one a code period) and CL chips, a slot of two
    samples each, the code rate following the Doppler"""
    rng = np.random.default_rng(seed)
    Fs = 2.046e6
    cm = rp.sequence.load("gold/gps_l2cm", prn=prn).chips[0]
    cl = rp.sequence.load("gold/gps_l2cl", prn=prn).chips[0]
    sigma = np.sqrt(Fs/10**(cn0/10)/2)
    total = int(len(syms)*0.02*Fs + delay)
    for a in range(0, total, block):
        n = np.arange(a, min(a + block, total))
        slot = np.floor((n - delay)*(1 + doppler/1227.6e6)/Fs*1.023e6).astype(np.int64)
        chip = slot//2
        sym = np.where((chip >= 0) & (chip//10230 < len(syms)), (1.0 - 2.0*syms)[np.clip(chip//10230, 0, len(syms) - 1)], 1.0)
        x = np.where(slot % 2 == 0, cm[chip % 10230]*sym, cl[chip % 767250])*np.exp(1j*(2*np.pi*doppler*n/Fs + 0.4))
        x = x + sigma*(rng.standard_normal(len(n)) + 1j*rng.standard_normal(len(n)))
        yield x.astype(np.complex64), a + len(n) >= total

@pytest.mark.slow
def test_gps_l2c_from_samples():
    """C/N0 44 dB-Hz (the CL-code's half of the power is not used): messages from samples"""
    rng = np.random.default_rng(1)
    sent = [message(9, 10 + k, 100 + k, rng) for k in range(3)]
    syms = np.concatenate((rng.integers(0, 2, 11), encode(sum(sent, [])), [0, 1]*4)).astype(np.int64)
    doppler, delay = 2300.0, 1234.5
    rx, st, got = rp.profile.load("gps/l2c", prn=9).rx(), None, []
    for x, last in l2c_samples(syms, 9, 44.0, doppler, delay, 1):
        d = rp.Data(x, Fs=2.046e6, sps=4, stream=st, flush=last)
        st = d.stream
        rx(d)
        got += [m for m in rx.take_messages() if m.crc_ok]
    assert len(got) >= 1
    for m in got:
        assert m.fields["prn"] == 9 and m.fields["tow"] in (100, 101, 102)
    assert st.est["follow"]["locked"] and abs(st.est["follow"]["freq"] - doppler) < 3

# ---- L5 (IS-GPS-705)

L5_XB = {1: ("0101011100100", "1001011001100"), 17: ("0100110001111", "1110011001000"), 37: ("0011010010000", "0010011010001"),
         50: ("1000111110001", "0100101011100")}

def lfsr(first, taps, n):
    """Outputs of a register whose stages are the next outputs: the new one is the XOR of the stages at `taps` (1 the newest)"""
    s = list(first) # s[0] is stage 13 (the output now) ... s[12] stage 1
    out = []
    for _ in range(n):
        out.append(s[0])
        new = 0
        for k in taps:
            new ^= s[13 - k]
        s = s[1:] + [new]
    return np.array(out, np.uint8)

@pytest.mark.parametrize("prn", sorted(L5_XB))
@pytest.mark.parametrize("q", [False, True])
def test_the_l5_codes(prn, q):
    xa = lfsr([1]*13, (9, 10, 12, 13), 8190)
    xb = lfsr([int(c) for c in L5_XB[prn][int(q)]][::-1], (1, 3, 4, 6, 7, 8, 12, 13), 10230)
    want = np.resize(xa, 10230) ^ xb
    got = rp.sequence.load("gold/gps_l5q" if q else "gold/gps_l5i", prn=prn)
    assert got.chips.shape == (1, 10230) and got.rate == 10230000.0
    assert np.array_equal(got.bits()[0], want)
    assert np.array_equal(want[:13], 1 - np.array([int(c) for c in L5_XB[prn][int(q)]][::-1]))

def test_the_neuman_hofman_codes():
    assert [int(v) for v in rp.sequence.load("chips/gps_nh10").chips[0]] == [1 if c == "0" else -1 for c in "0000110101"]
    assert [int(v) for v in rp.sequence.load("chips/gps_nh20").chips[0]] == [1 if c == "0" else -1 for c in "00000100110101001110"]

@pytest.mark.parametrize("lead", [0, 7, 23])
def test_l5_messages_from_prompts(lead):
    rng = np.random.default_rng(lead)
    sent = [message(7, 10 + k, 50 + k, rng) for k in range(4)]
    sym = np.concatenate((rng.integers(0, 2, 3), encode(sum(sent, []))))
    nh = np.array([int(c) for c in "0000110101"])
    chips = (sym[:, None] ^ nh[None, :]).reshape(-1)
    chips = np.concatenate((rng.integers(0, 2, lead), chips))
    x = (1.0 - 2.0*chips)*np.exp(1j*(0.7 + 2*np.pi*1.2*np.arange(len(chips))/1000))
    x = (x + 0.9*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)
    rx, st, got = rp.profile.load("gps/cnav_l5").rx(), None, []
    for i in range(0, len(x), 4001):
        d = rp.Data(x[i:i + 4001], Fs=1000.0, sps=1, stream=st, flush=i + 4001 >= len(x))
        st = d.stream
        rx(d)
        got += [m for m in rx.take_messages() if m.crc_ok]
    assert len(got) >= 2 and all(m.fields["prn"] == 7 and 50 <= m.fields["tow"] < 54 for m in got)

# ---- transmitting: the component with no data (rpps.sync.Pilot)

def _follow_tx(name, **params):
    """The profile's own follow step's transmitter, and its output for these prompts from the stream's start"""
    op = rp.profile.load(name, **params).steps[0].tx[0][1]
    return lambda prompts, Fs: np.asarray((rp.Data(prompts.astype(np.complex64), Fs=Fs, sps=1, flush=True) + op).data)

def test_l5_sends_the_q5_pilot():
    """IS-GPS-705 3.3.1.5: I5 carries the prompts (the data and NH10), Q5 the Q5-code times NH20 a millisecond, its
    carrier lagging I5's by 90 degrees (I - jQ), at one sample a chip"""
    rng = np.random.default_rng(5)
    prompts = 1.0 - 2*rng.integers(0, 2, 45)
    y = _follow_tx("gps/l5", prn=17, sps=1)(prompts, 1000.0)
    i5 = rp.sequence.load("gold/gps_l5i", prn=17).chips[0]
    q5 = rp.sequence.load("gold/gps_l5q", prn=17).chips[0]
    nh20 = rp.sequence.load("chips/gps_nh20").chips[0]
    want = np.concatenate([p*i5 - 1j*nh20[k % 20]*q5 for k, p in enumerate(prompts)])
    assert np.allclose(y, want)

def test_l2c_sends_the_cl_code_between_the_cm_chips():
    """IS-GPS-200 3.2.3: CM chips (with the data) and CL chips alternate at 1.023 Mchip/s, CM's first at the epoch;
    the CL-code runs on across the CM periods (75 of them a period of it), at a sample a slot"""
    prompts = 1.0 - 2*np.random.default_rng(6).integers(0, 2, 3)
    y = _follow_tx("gps/l2c", prn=9, sps=2)(prompts, 50.0)
    cm = rp.sequence.load("gold/gps_l2cm", prn=9).chips[0]
    cl = rp.sequence.load("gold/gps_l2cl", prn=9).chips[0]
    slots = np.empty(2*10230*len(prompts))
    slots[0::2] = np.concatenate([p*cm for p in prompts])
    slots[1::2] = cl[:10230*len(prompts)]
    assert np.allclose(y, slots)

@pytest.mark.slow
def test_gps_l2c_receives_its_transmitter():
    """The profile's own transmission (CM and CL, five messages' data), with noise and Doppler, read back: a message at a
    time and a block of it at a time, as a long transmission is (a message is 12 s: 25 M samples)"""
    rng = np.random.default_rng(2)
    sent = rng.integers(0, 2, 238*5).astype(bool)
    tx, rx = rp.profile.load("gps/l2c", prn=9).tx(), rp.profile.load("gps/l2c", prn=9).rx()
    sigma, block, sent_at, tx_stream, st, got = np.sqrt(2.046e6/10**(44/10)/2), 1 << 20, 0, None, None, []
    for k in range(5):
        d = rp.Data(sent[238*k:238*(k + 1)], Fs=50.0, sps=1, flush=k == 4, **({"stream": tx_stream} if k else {}))
        x = np.asarray(tx(d).data)
        tx_stream = d.stream
        for a in range(0, len(x), block):
            y = x[a:a + block]
            y = y*np.exp(1j*(2*np.pi*1500.0*(sent_at + a + np.arange(len(y)))/2.046e6 + 0.3))
            y = (y + sigma*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))).astype(np.complex64)
            last = k == 4 and a + block >= len(x)
            r = rp.Data(y, Fs=2.046e6, sps=4, stream=st, flush=last)
            st = r.stream
            rx(r)
            got += [m for m in rx.take_messages() if m.crc_ok]
        sent_at += len(x)
        del x
    payloads = [sent[238*k:238*(k + 1)].tolist() for k in range(5)]
    assert got and all(np.unpackbits(np.frombuffer(m.payload, np.uint8))[:238].astype(bool).tolist() in payloads for m in got)
