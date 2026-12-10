"""DECT-2020 NR packets' Physical Control Channel (dect2020/type1, type2), against a transmitter written here from
ETSI TS 103 636-3 V1.5.1 (the numerology of 4.3, the packet of 5.1, the STF of 5.2.2 and 6.3.6-6.3.7, the DRS of 5.2.3, the PCC
of 5.2.4 and 7.5, the turbo code of 6.1.4 and its rate matching of 6.1.5, the Gold sequence of 6.2) and TS 103 636-4 6.2.

Not checked against a real DECT-2020 signal: only against the specification's text as read here (the sequences of the STF
and DRS were read from page images)."""
import numpy as np
import pytest

import rpps as rp

FS = 1.728e6
N, CP = 64, 8
STF = [1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1, -1, -1, -1]
COVER = [1, -1, 1, 1, -1, -1, -1]
DRS = [1, 1, 1, 1, -1, 1, 1, -1, -1, 1, 1, 1, 1, -1, 1, -1, 1, 1, -1, 1, -1, 1, -1, 1, 1, 1, 1, 1, -1, 1,
       -1, -1, 1, 1, -1, -1, -1, -1, 1, -1, -1, -1, -1, -1, 1, 1, 1, -1, 1, 1, -1, -1, 1, -1, -1, -1]
OCC = list(range(-28, 0)) + list(range(1, 29)) # k_OCC
QPP = {56: (19, 42), 96: (11, 24)}

def crc16(bits):
    r = 0
    for b in bits:
        top = (r >> 15) & 1
        r = (r << 1) & 0xFFFF
        if top ^ int(b):
            r ^= 0x1021
    return [int(c) for c in format(r, "016b")]

def rsc(u):
    """One 8-state constituent encoder (g0 = 1 + D^2 + D^3 feedback, g1 = 1 + D + D^3): parity out, then the termination's
    (input, parity) of three clocks"""
    s = [0, 0, 0]
    def clock(x):
        fb = x ^ s[1] ^ s[2]
        out = fb ^ s[0] ^ s[2]
        s[:] = [fb, s[0], s[1]]
        return out
    par = [clock(x) for x in u]
    tail = []
    for _ in range(3):
        x = s[1] ^ s[2]
        tail.append((x, clock(x)))
    assert s == [0, 0, 0]
    return par, tail

def turbo(c):
    """d0, d1, d2 of K + 4 bits (36.212 5.1.3.2.2)"""
    K = len(c)
    f1, f2 = QPP[K]
    cp = [c[(f1*i + f2*i*i) % K] for i in range(K)]
    p1, t1 = rsc(c)
    p2, t2 = rsc(cp)
    # 36.212: d_k^(0) tail = x_K, z_{K+1}, x'_K, z'_{K+1}; d^(1) = z_K, x_{K+2}, z'_K, x'_{K+2}; d^(2) = x_{K+1}, z_{K+2}, x'_{K+1}, z'_{K+2}
    d0 = list(c) + [t1[0][0], t1[1][1], t2[0][0], t2[1][1]]
    d1 = p1 + [t1[0][1], t1[2][0], t2[0][1], t2[2][0]]
    d2 = p2 + [t1[1][0], t1[2][1], t2[1][0], t2[2][1]]
    return d0, d1, d2

PERM = [0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30, 1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31]

def sub_block(d, shift=0):
    D = len(d)
    R = -(-D//32)
    y = [None]*(R*32 - D) + list(d)
    m = [[y[r*32 + c] for c in range(32)] for r in range(R)]
    cols = [[m[r][PERM[j]] for r in range(R)] for j in range(32)]
    return [cols[j][r] for j in range(32) for r in range(R)]

def rate_match(d0, d1, d2, E):
    v0, v1 = sub_block(d0), sub_block(d1)
    # d2's buffer is read one place on (the permutation's shift): pi(k) = (P(k // R) + 32 (k mod R) + 1) mod K_pi
    D = len(d2)
    R = -(-D//32)
    y = [None]*(R*32 - D) + list(d2)
    m = [[y[r*32 + c] for c in range(32)] for r in range(R)]
    v2 = [None]*(R*32)
    for k in range(R*32):
        v2[k] = y[(PERM[k//R] + 32*(k % R) + 1) % (R*32)]
    w = v0 + [x for pair in zip(v1, v2) for x in pair]
    out, k, j = [], 0, 0
    k0 = 2*R # (redundancy version 0: R (2 ceil(Ncb / 8R) 0 + 2))
    while len(out) < E:
        b = w[(k0 + j) % len(w)]
        if b is not None:
            out.append(b)
        j += 1
    return out

def gold(c_init, n):
    x1 = [1] + [0]*30
    x2 = [(c_init >> i) & 1 for i in range(31)]
    out = []
    for i in range(1600 + n):
        if i >= 1600:
            out.append(x1[0] ^ x2[0])
        x1 = x1[1:] + [x1[0] ^ x1[3]]
        x2 = x2[1:] + [x2[0] ^ x2[1] ^ x2[2] ^ x2[3]]
    return out

def pcc_symbols(field):
    bits = list(field) + crc16(field)
    d0, d1, d2 = turbo(bits)
    e = rate_match(d0, d1, d2, 196)
    s = [a ^ b for a, b in zip(e, gold(0x44454354, 196))]
    return np.array([((1 - 2*s[2*i]) + 1j*(1 - 2*s[2*i + 1]))/np.sqrt(2) for i in range(98)])

def packet(field, nsym, rng):
    """The packet's samples: STF, nsym data field symbols (the PDC random), the guard interval"""
    pcc = list(pcc_symbols(field))
    out = []
    grids = []
    for l in range(nsym + 1):
        X = np.zeros(N, complex)
        if l == 0:
            for i in range(14):
                k = OCC[4*i] if i < 7 else OCC[31 + 4*(i - 7)]
                X[k % N] = np.exp(1j*np.pi/4)*STF[i]*2
        else:
            used = {}
            if (l - 1) % 5 == 0:
                n = (l - 1)//5
                for i in range(14):
                    used[OCC[4*i + 2*(n % 2)]] = DRS[4*i]
            free = [k for k in OCC if k not in used]
            for k, v in used.items():
                X[k % N] = v
            for k in free:
                if l <= 2 and pcc:
                    X[k % N] = pcc.pop(0)
                else:
                    X[k % N] = (rng.choice([-1, 1]) + 1j*rng.choice([-1, 1]))/np.sqrt(2)
        grids.append(X)
    assert not pcc
    for l, X in enumerate(grids):
        t = np.fft.ifft(X)*np.sqrt(N)
        if l == 0:
            x = t[(np.arange(N + 48) - 48) % N]
            x = x*np.repeat(COVER, 16)
        else:
            x = t[(np.arange(N + CP) - CP) % N]
        out.append(x)
    out.append(np.zeros(32, complex)) # the guard interval
    return np.concatenate(out)

def make_field(kind, rng):
    b = [int(x) for x in rng.integers(0, 2, 40 if kind == 1 else 80)]
    b[:3] = [0, 0, 0] # header format 000
    return b

def capture(kind, fields, rng, nsym=8, esn0=None, cfo=0.0, gap=40e-6):
    parts = [np.zeros(int(0.003*FS), complex)]
    for f in fields:
        parts += [packet(f, nsym, rng), np.zeros(int(gap*FS*rng.uniform(1, 2)), complex)]
    x = np.concatenate(parts)
    x = x*np.exp(1j*(2*np.pi*cfo/FS*np.arange(len(x)) + rng.uniform(0, 2*np.pi)))
    sigma = 1e-3 if esn0 is None else np.sqrt(N/56/10**(esn0/10)/2)
    x = x + sigma*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))
    return x.astype(np.complex64)

def receive(kind, x):
    rx = rp.profile.load(f"dect2020/type{kind}").rx()
    rx(rp.Data(x, Fs=FS, flush=True))
    return rx.take_messages()

def test_listed():
    assert "dect2020" in rp.profile.ls()

def test_the_stf_is_what_the_map_makes():
    m = rp.symbol.load_map("dect2020/pcc")
    ref = packet(make_field(1, np.random.default_rng(0)), 3, np.random.default_rng(0))[:112]
    got = m.waveform(0)
    ref = ref/np.sqrt(np.mean(np.abs(ref)**2))*np.sqrt(np.mean(np.abs(got)**2))
    assert np.allclose(got, ref, atol=1e-5)

@pytest.mark.parametrize("kind", [1, 2])
def test_packets(kind):
    rng = np.random.default_rng(kind)
    fields = [make_field(kind, rng) for _ in range(3)]
    x = capture(kind, fields, rng, cfo=2000.0)
    got = receive(kind, x)
    good = [m for m in got if m.crc_ok]
    assert len(good) == 3

def fields_of(msgs):
    return [m.fields for m in msgs if m.crc_ok]

@pytest.mark.parametrize("nsym", [3, 5, 11])
def test_packets_of_any_length_and_in_noise(nsym):
    rng = np.random.default_rng(10 + nsym)
    fields = [make_field(1, rng) for _ in range(4)]
    x = capture(1, fields, rng, nsym=nsym, esn0=14.0, cfo=-1500.0)
    got = receive(1, x)
    assert len([m for m in got if m.crc_ok]) == 4

def test_the_fields_are_the_headers():
    rng = np.random.default_rng(3)
    f = make_field(2, rng)
    got = receive(2, capture(2, [f], rng))
    assert len(got) == 1 and got[0].crc_ok
    names = ["header_format", "length_type", "packet_length", "short_network_id", "transmitter_id", "tx_power", "df_mcs",
             "receiver_id", "spatial_streams", "df_redundancy_version", "df_new_data", "df_harq_process", "feedback_format",
             "feedback_info"]
    widths = [3, 1, 4, 8, 16, 4, 4, 16, 2, 2, 1, 3, 4, 12]
    at, want = 0, {}
    for n, w in zip(names, widths):
        want[n] = int("".join(map(str, f[at:at + w])), 2)
        at += w
    assert {k: v for k, v in got[0].fields.items() if k in want} == want

def test_type_1_is_not_read_as_type_2():
    rng = np.random.default_rng(4)
    x = capture(1, [make_field(1, rng)], rng)
    assert [m for m in receive(2, x) if m.crc_ok] == []

def test_noise_alone_gives_no_packet():
    rng = np.random.default_rng(6)
    z = (0.3*(rng.standard_normal(100000) + 1j*rng.standard_normal(100000))).astype(np.complex64)
    assert [m for m in receive(1, z) if m.crc_ok] == []

@pytest.mark.parametrize("block", [64, 997, 4096])
def test_in_blocks(block):
    rng = np.random.default_rng(7)
    fields = [make_field(1, rng) for _ in range(3)]
    x = capture(1, fields, rng, esn0=20.0, cfo=800.0)
    rx = rp.profile.load("dect2020/type1").rx()
    stream = None
    for a in range(0, len(x), block):
        d = rp.Data(x[a:a + block], Fs=FS, flush=a + block >= len(x), stream=stream)
        stream = d.stream
        rx(d)
    assert len([m for m in rx.take_messages() if m.crc_ok]) == 3
