"""GPS L1C (IS-GPS-800J): the message chain from prompts, against encoders written from the standard's text and tables"""
import numpy as np
import pytest

import rpps as rp
from support.gps_l1c import RANGING  # noqa: F401  (the code tables: tests/unit/sequence/test_gps_l1c.py)

K2, K3 = 600, 274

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

def toi_symbols(toi):
    """3.2.3.2, Figure 3.2-4 as drawn: 8 stages, generator 763 octal (taps 1, 4, 5, 6, 7, 8), the 8 LSBs loaded most
    significant first, shifted 51 times; the top bit XORed on all and put first"""
    stage = [(toi >> (7 - i)) & 1 for i in range(8)]
    out = []
    for _ in range(51):
        out.append(stage[0])
        stage = stage[1:] + [stage[7] ^ stage[4] ^ stage[3] ^ stage[2] ^ stage[1] ^ stage[0]]
    top = (toi >> 8) & 1
    return [top] + [b ^ top for b in out]

def ldpc_parity(checks, k, s):
    """The parity (p1; p2) that makes H (s; p) = 0 over GF(2), by elimination on the standard's own check lists: no
    structure of H assumed"""
    n = len(checks[0])  # (unused: the lists are of ones)
    del n
    rows = len(checks)
    H = np.zeros((rows, 2*k), np.uint8)
    for r, ones in enumerate(checks):
        H[r, ones] = 1
    rhs = (H[:, :k].astype(int) @ np.array(s, int)) % 2
    A = np.concatenate((H[:, k:], rhs[:, None].astype(np.uint8)), axis=1)
    m = A.shape[1] - 1
    for c in range(m):
        p = next(i for i in range(c, rows) if A[i, c])
        A[[c, p]] = A[[p, c]]
        for i in range(rows):
            if i != c and A[i, c]:
                A[i] ^= A[c]
    return [int(v) for v in A[:m, m]]

def frame_symbols(toi, sf2, sf3):
    """1800 channel symbols of a frame: TOI, LDPC subframes 2 and 3, the last 1748 interleaved (written by rows of 46,
    read by columns)"""
    from rpps.code import load
    out = []
    for sf, k, name in ((sf2, K2, "gps_l1c_sf2"), (sf3, K3, "gps_l1c_sf3")):
        checks = load(f"block/ldpc/{name}").encoder.checks
        out += sf + ldpc_parity([list(c) for c in checks], k, sf)
    body = np.array(out).reshape(38, 46).T.reshape(-1)
    return toi_symbols(toi) + [int(v) for v in body]

def subframes(rng, prn, page):
    sf2 = [int(b) for b in rng.integers(0, 2, 576)]
    sf3 = bits_of(prn, 8) + bits_of(page, 6) + [int(b) for b in rng.integers(0, 2, 236)]
    return sf2 + crc24q(sf2), sf3 + crc24q(sf3)

def receive(x, block=1 << 20, **kw):
    rx, st, got = rp.profile.load("gps/cnav2", **kw).rx(), None, []
    for i in range(0, len(x), block):
        d = rp.Data(x[i:i + block], Fs=100.0, sps=1, stream=st, flush=i + block >= len(x))
        st = d.stream
        rx(d)
        got += rx.take_messages()
    return got

def prompts(syms, rng, lead, invert=False, cfo=0.02, noise=0.35, phase=0.6):
    sym = np.concatenate((rng.integers(0, 2, lead), syms)).astype(float)
    x = (1.0 - 2.0*(1 - sym if invert else sym)).astype(complex)
    x = x*np.exp(1j*(phase + 2*np.pi*cfo*np.arange(len(x))/100))
    return (x + noise*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

def test_the_standards_code_checks():
    rng = np.random.default_rng(0)
    sf2, sf3 = subframes(rng, 5, 2)
    assert len(sf2) == K2 and len(sf3) == K3 and crc24q(sf2[:576]) == sf2[576:]
    syms = frame_symbols(399, sf2, sf3)
    assert len(syms) == 1800

@pytest.mark.kernels
@pytest.mark.parametrize("lead,invert", [(0, False), (301, False), (777, True), (1799, True)])
@pytest.mark.parametrize("block", [1 << 20, 601])
def test_messages(lead, invert, block):
    rng = np.random.default_rng(lead)
    frames = []
    for k in range(3):
        sf2, sf3 = subframes(rng, 17, 1 + k)
        frames.append((300 + k, sf2, sf3))
    x = prompts(np.concatenate([frame_symbols(*f) for f in frames]), rng, lead, invert)
    got = receive(x, block)
    toi = [m for m in got if "toi" in m.fields]
    s2 = [m for m in got if "wn" in m.fields]
    s3 = [m for m in got if "page" in m.fields]
    assert len(toi) >= 2 and len(s2) >= 2 and len(s3) >= 2
    assert all(m.crc_ok for m in s2 + s3)
    for m in toi:
        assert m.fields["toi"] in (300, 301, 302)
    sent2 = {tuple(f[1][49:576]) for f in frames}
    for m in s2:
        assert tuple(np.unpackbits(np.frombuffer(m.payload, np.uint8))[:527]) in sent2
        assert m.fields["wn"] in {int("".join(map(str, f[1][:13])), 2) for f in frames}
    sent3 = {tuple(f[2][14:250]) for f in frames}
    for m in s3:
        assert m.fields["prn"] == 17 and m.fields["page"] in (1, 2, 3)
        assert tuple(np.unpackbits(np.frombuffer(m.payload, np.uint8))[:236]) in sent3

@pytest.mark.kernels
def test_a_wrong_crc_is_flagged():
    rng = np.random.default_rng(4)
    sf2, sf3 = subframes(rng, 3, 4)
    sf2[100] ^= 1  # a data bit changed after the CRC: the LDPC code is still the code's, the CRC fails
    x = prompts(np.concatenate([frame_symbols(7, sf2, sf3)]*2), rng, 0, noise=0.1)
    got = receive(x)
    assert any("wn" in m.fields and not m.crc_ok for m in got)
    assert any("page" in m.fields and m.crc_ok for m in got)

# ---- from samples: profile gps/l1c

def l1c_samples(syms, prn, cn0, doppler, delay, seed, sps=4, block=1 << 19):
    """Blocks of the L1CD signal: BOC(1,1) on the data component's code, one message symbol a 10 ms code period, the code
    rate following the Doppler (the pilot component's quarter of the power is left out)"""
    rng = np.random.default_rng(seed)
    code = rp.sequence.load("weil/gps_l1cd", prn=prn).chips[0]
    Fs = 1.023e6*sps
    sigma = np.sqrt(Fs/10**(cn0/10)/2)
    total = int(len(syms)*0.01*Fs + delay)
    for a in range(0, total, block):
        n = np.arange(a, min(a + block, total))
        half = np.floor((n - delay)*(1 + doppler/1575.42e6)/Fs*1.023e6*2).astype(np.int64)  # half chips
        chip = half//2
        sym = np.where((chip >= 0) & (chip//10230 < len(syms)), (1.0 - 2.0*syms)[np.clip(chip//10230, 0, len(syms) - 1)], 1.0)
        x = code[chip % 10230]*np.where(half % 2 == 0, 1.0, -1.0)*sym*np.exp(1j*(2*np.pi*doppler*n/Fs + 0.4))
        x = x + sigma*(rng.standard_normal(len(n)) + 1j*rng.standard_normal(len(n)))
        yield x.astype(np.complex64), a + len(n) >= total

@pytest.mark.slow
def test_gps_l1c_from_samples():
    """C/N0 48 dB-Hz: a frame's messages from samples, the code and Doppler found and tracked"""
    rng = np.random.default_rng(2)
    frames = [(100 + k,) + subframes(rng, 11, 1 + k) for k in range(2)]
    syms = np.concatenate((rng.integers(0, 2, 23), *[frame_symbols(*f) for f in frames], rng.integers(0, 2, 40))).astype(np.int64)
    doppler, delay = 1800.0, 777.5
    rx, st, got = rp.profile.load("gps/l1c", prn=11, sps=4).rx(), None, []
    for x, last in l1c_samples(syms, 11, 48.0, doppler, delay, 1):
        d = rp.Data(x, Fs=4.092e6, sps=4, stream=st, flush=last)
        st = d.stream
        rx(d)
        got += rx.take_messages()
    assert any("page" in m.fields and m.crc_ok and m.fields["prn"] == 11 for m in got)
    assert any("wn" in m.fields and m.crc_ok for m in got) and any("toi" in m.fields for m in got)
    assert st.est["follow"]["locked"] and abs(st.est["follow"]["freq"] - doppler) < 3

def test_the_profile_transmits_the_standards_frame():
    """gps/cnav2's tx(): the TOI's BCH, subframes 2 and 3 with their CRC-24Q, LDPC and the interleaver, as written here"""
    rng = np.random.default_rng(4)
    sf2, sf3 = subframes(rng, 23, 4)
    h2 = rp.link.load("header/gps_l1c_sf2")
    fields2, ok = h2.parse(np.array(sf2[:49], bool))
    tx = rp.profile.load("gps/cnav2").tx()
    frame = {"toi": np.zeros(0, bool), "sf2": np.array(sf2[49:576], bool), "sf3": np.array(sf3[14:250], bool)}
    fields = {"toi": {"toi": 123}, "sf2": dict(fields2), "sf3": {"prn": 23, "page": 4}}
    parts = [tx(frame, fields=fields, rate=100), tx.flush()]
    x = np.concatenate([np.asarray(o.data) for o in parts if o is not None and len(o.data)])
    want = np.array(frame_symbols(123, sf2, sf3), bool)
    assert len(x) >= 1800 and np.array_equal(np.real(x[:1800]) < 0, want)

@pytest.mark.kernels
def test_a_capture_of_one_frame_is_read():
    """A frame alone, a few symbols either side: the frame search at the stream's end tries the offsets it holds whole
    frames at (no period more to wait for), so its messages come out"""
    rng = np.random.default_rng(6)
    syms = np.concatenate((rng.integers(0, 2, 30), frame_symbols(77, *subframes(rng, 9, 2)), rng.integers(0, 2, 20)))
    x = (1 - 2*syms.astype(np.float32))*np.exp(0.4j)
    rx, st, got = rp.profile.load("gps/cnav2").rx(), None, []
    for a in range(0, len(x), 256):
        d = rp.Data(x[a:a + 256].astype(np.complex64), Fs=100, sps=1, stream=st, flush=a + 256 >= len(x))
        st = d.stream
        rx(d)
        got += rx.take_messages()
    assert {m.kind for m in got if m.crc_ok} == {"sf2", "sf3"} and any(m.kind == "toi" and m.fields["toi"] == 77 for m in got)
