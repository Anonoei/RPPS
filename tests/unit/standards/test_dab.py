"""DAB and DAB+ (ETSI EN 300 401, TS 102 563): every transmission mode and protection, the sub-channel found through
the FIC by its SubChId or by a service, and DAB+ audio super frames down to their access units, however the samples are
cut. The transmitter is examples/ofdm_links.py's: its FIGs, audio super frames, Fire code, CRCs and Reed-Solomon
encoder are written there bit by bit, apart from the receiver's definitions"""
import runpy

import numpy as np
import pytest
from support.paths import ROOT

import rpps as rp

LINKS = runpy.run_path(str(ROOT/"examples"/"ofdm_links.py"), run_name="ofdm_links")
SID = 0xC221

def keys(messages):
    return sorted((m.kind, bytes(m.payload) if m.payload is not None else b"", bool(m.crc_ok), m.sample) for m in messages)

def cuts_of(n, rng, most):
    sizes, total = [], 0
    while total < n:
        sizes.append(int(rng.integers(0, most)))
        total += sizes[-1]
    return sizes

def of(messages, kind):
    return [bytes(m.payload) for m in messages if m.kind == kind and m.crc_ok is not False]

def signal(rng, frames, mode=1, **sub):
    x, fibs, logical = LINKS["dab"](rng, frames, mode=mode, **sub)
    spacing = {1: 1, 2: 4, 3: 8, 4: 2}[mode]
    y = LINKS["channel"](x, rng, 14, -7.4*spacing/2048, ((0, 1), (20, 0.6j), (45, -0.3)), lead=70000)
    return y, fibs, logical

def check(got, fibs, logical, cifs=0):
    """Every FIB, and the sub-channel's logical frames from the CIF it was found in (at most `cifs` late): the first 15
    out are the time deinterleaver's"""
    assert [bytes(m.payload) for m in got if m.kind == "fib" and m.crc_ok] == fibs
    msc = of(got, "msc")
    late = len(logical) - len(msc)
    assert 0 <= late <= cifs and msc[15:] == logical[late:late + len(msc) - 15] and len(msc) > 15


@pytest.mark.kernels
@pytest.mark.parametrize("sub", [dict(), dict(start=300, size=96, n=16, level="3-A"), dict(start=7, size=32, n=8, level="4-A")])
def test_a_sub_channel_by_its_id(sub):
    rng = np.random.default_rng(3)
    y, fibs, logical = signal(rng, 7, **sub)
    got = LINKS["receive"]("dab/mode1", y, 2.048e6, subch=5)
    check(got, fibs, logical)
    where = [m.fields for m in got if m.kind == "subchannel"]
    assert where and all(f["subchid"] == 5 and f["start"] == sub.get("start", 0) for f in where)
    if not sub:
        again = LINKS["receive"]("dab/mode1", y, 2.048e6, cuts_of(len(y), rng, 60000) + [len(y)], subch=5)
        assert keys(again) == keys(got)
        late = LINKS["receive"]("dab/mode1", y[250000:], 2.048e6, subch=5) # joined inside a frame: the next one on
        assert [bytes(m.payload) for m in late if m.kind == "fib" and m.crc_ok] == fibs[12:]
        assert of(late, "msc")[15:] == logical[4:len(of(late, "msc")) - 11]


@pytest.mark.kernels
@pytest.mark.parametrize("mode, frames, sub", [
    (2, 24, dict()), (3, 24, dict()), (4, 12, dict()),
    (1, 6, dict(audio="128_3", start=100)), (2, 24, dict(audio="32_1")), (1, 6, dict(audio="64_1", start=8)),
    (1, 6, dict(level="2-B", n=8, size=42)), (1, 6, dict(level="2-A", n=1, size=8)),
    (1, 6, dict(level="1-B", n=4, size=27)), (1, 6, dict(level="4-B", n=8, size=30)), (1, 6, dict(level="1-A", n=2, size=24))])
def test_modes_and_protection(mode, frames, sub):
    """Every transmission mode, unequal protection profiles (short form, one with padding bits), sets A and B (long form):
    all signalled, none a parameter"""
    rng = np.random.default_rng(3)
    y, fibs, logical = signal(rng, frames, mode=mode, **sub)
    got = LINKS["receive"](f"dab/mode{mode}", y, 2.048e6, subch=5)
    check(got, fibs, logical)


@pytest.mark.kernels
@pytest.mark.parametrize("mode, frames", [(1, 7), (2, 24), (3, 24), (4, 12)])
def test_a_sub_channel_by_its_service(mode, frames):
    """FIG 0/2 names the primary component's sub-channel (after another service's, and a secondary component); FIG 0/1
    then places it: in mode I within the first transmission frame, else from the second"""
    rng = np.random.default_rng(4)
    y, fibs, logical = signal(rng, frames, mode=mode, subch=22, audio="32_5")
    got = LINKS["receive"](f"dab/mode{mode}", y, 2.048e6, service=SID)
    check(got, fibs, logical, cifs=0 if mode == 1 else {2: 1, 3: 1, 4: 2}[mode])
    assert {(m.fields["subchid"], m.fields["primary"]) for m in got if m.kind == "component"} == {(22, 1)}
    assert {m.fields["sid"] for m in got if m.kind == "services"} == {SID, SID ^ 0x101}
    if mode == 2:
        again = LINKS["receive"](f"dab/mode{mode}", y, 2.048e6, cuts_of(len(y), rng, 30000) + [len(y)], service=SID)
        assert keys(again) == keys(got)


@pytest.mark.kernels
@pytest.mark.parametrize("mode, frames", [(1, 7), (2, 24), (3, 24), (4, 12)])
def test_the_transmission_mode_is_found(mode, frames):
    """dab/auto: the mode at acquisition, from the stream's first sample on"""
    rng = np.random.default_rng(3)
    y, fibs, logical = signal(rng, frames, mode=mode)
    run = rp.profile.load("dab/auto", subch=5).rx()
    run(rp.Data(y, Fs=2.048e6, flush=True))
    got = run.take_messages()
    assert {k: str(v) for k, v in run.found.items()} == {"mode": str(mode)}
    check(got, fibs, logical)
    if mode in (1, 2):
        again = LINKS["receive"]("dab/auto", y, 2.048e6, cuts_of(len(y), rng, 90000) + [len(y)], subch=5)
        assert keys(again) == keys(got)


@pytest.mark.kernels
@pytest.mark.parametrize("params", [dict(subch=63), dict(service=0x1111)])
def test_nothing_without_the_fics_word(params):
    """A sub-channel or service the FIC does not name: no MSC, and the frames reported"""
    rng = np.random.default_rng(3)
    y, fibs, _ = signal(rng, 4)
    run = rp.profile.load("dab/mode1", **params).rx()
    block = rp.Data(y, Fs=2.048e6, flush=True)
    run(block)
    got = run.take_messages()
    assert of(got, "fib") == fibs and not of(got, "msc") and not of(got, "au")
    assert [r["step"] for r in block.stream.control.reports if r["what"] == "take"] == ["msc"]*4


@pytest.mark.kernels
@pytest.mark.parametrize("n, dac_rate, sbr", [(8, 1, 1), (4, 0, 1), (12, 0, 0), (9, 1, 0)])
def test_dab_plus(n, dac_rate, sbr):
    """Audio super frames of 2, 3, 4 and 6 access units: found among the logical frames, Reed-Solomon decoded, cut"""
    rng = np.random.default_rng(5)
    audio, units = LINKS["superframes"](rng, 8, n, dac_rate, sbr)
    per = len(units)//8
    y, fibs, logical = signal(rng, 10, logical=audio, n=n, size=6*n, start=64)
    got = LINKS["receive"]("dab/mode1", y, 2.048e6, service=SID)
    check(got, fibs, logical)
    aus = [m for m in got if m.kind == "au"]
    # (the 25 logical frames after the deinterleaver's 15 are 5 super frames)
    assert [bytes(m.payload) for m in aus] == units[:5*per] and all(m.crc_ok for m in aus)
    assert [m.fields["index"] for m in aus] == list(range(per))*5
    assert all((m.fields["dac_rate"], m.fields["sbr"]) == (dac_rate, sbr) for m in aus)
    if n == 8:
        again = LINKS["receive"]("dab/mode1", y, 2.048e6, cuts_of(len(y), rng, 90000) + [len(y)], service=SID)
        assert keys(again) == keys(got)
        run = rp.profile.load("dab/mode1", service=SID).rx(kinds={"au"})
        run(rp.Data(y, Fs=2.048e6, flush=True))
        assert [bytes(m.payload) for m in run.take_messages()] == units[:5*per]


@pytest.mark.kernels
def test_dab_plus_joined_late():
    """Joined in the second transmission frame (CIF 4): from the first super frame the deinterleaver gives well enough
    (one whose first frames miss a few of their interleaved bits still decodes)"""
    rng = np.random.default_rng(6)
    audio, units = LINKS["superframes"](rng, 10, 8)
    y, _, _ = signal(rng, 12, logical=audio)
    got = LINKS["receive"]("dab/mode1", y[70000 + 100000:], 2.048e6, subch=5)
    aus = of(got, "au")
    first = units.index(aus[0])
    assert first in (0, 3) and aus == units[first:first + len(aus)] and len(aus) >= 12


def test_the_short_form_table():
    """Table 8: every row's capacity units and bit rate are those of its unequal protection profile"""
    table = rp.profile.table("dab/uep")
    assert len(table.rows) == 64
    for row in table.rows.values():
        code = rp.code.load(f"block/{row['uep']}")
        assert (code.encoder.num, code.encoder.den) == (24*row["rate"], 64*row["cus"])
    for key, (index, cus) in LINKS["DAB_UEP"].items(): # the transmitter's own rows
        row = table.row({"long": 0, "switch": 0, "index": index})
        assert (f"{row['rate']}_{row['prot']}", row["cus"]) == (key, cus)

def test_the_fire_code_is_the_standards_polynomial():
    """TS 102 563 5.2: (x^11 + 1)(x^5 + x^3 + x^2 + x + 1)"""
    product = 0
    for a in (11, 0):
        for b in (5, 3, 2, 1, 0):
            product ^= 1 << (a + b)
    crc = rp.link.load("crc/crc16_fire").encoder
    assert product == (1 << 16) | crc.poly
    word = bytes(range(9))
    assert crc.compute(word).to_bytes(2, "big") == LINKS["crc_bytes"](word, 0x782F, 0, 0)

def test_the_transmitters_reed_solomon_is_the_receivers_code():
    rng = np.random.default_rng(0)
    message = rng.bytes(110)
    word = message + LINKS["rs_parity"](message)
    spoilt = bytearray(word)
    for k in (0, 17, 63, 110, 119):
        spoilt[k] ^= 0x5A
    bits = np.unpackbits(np.frombuffer(bytes(spoilt), np.uint8)).astype(bool)
    out = rp.Data(bits) / rp.code.load("block/rs/dab_superframe")
    assert np.packbits(np.asarray(out.bits())).tobytes() == message
