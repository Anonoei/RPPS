"""rp.analysis.identify.signals: the checks' evidence, ranking and what a profile says it solved"""
import numpy as np

import rpps as rp
from rpps.analysis.identify import capture as SP
from rpps.analysis.identify.capture import _framed as F
from rpps.analysis.result import Hypothesis


def test_candidates_are_one_per_code_with_softmax_weights():
    h = lambda z, stream, g=((1, 0, 1), (1, 1, 1)): Hypothesis("conv", "rate 1/2 K=3", z, {"g": {0: g[0], 1: g[1]}, "stream": stream})
    c = SP.weights([h(4.0, ("abs", 0)), h(3.9, ("abs", 2)), h(2.0, ("abs", 1), ((1, 1, 1), (1, 1, 0)))])
    assert len(c) == 2 # The same generators on two bit maps are one candidate, at its best
    assert c[0][1] == 4.0 and abs(sum(w for _, _, w in c) - 1) < 1e-9 and c[0][2] > c[1][2]
    assert "generators 5 7" in c[0][0]

def test_a_checks_evidence():
    """A step is verified when its check passed twice and in a tenth of the frames or more (weak symbols: a CRC passing
    28 times in 149 is no chance); refuted when it kept failing"""
    from types import SimpleNamespace as M
    msgs = [M(kind="bb", crc_ok=True)]*3 + [M(kind="bb", crc_ok=False)] + [M(kind="sndu", crc_ok=False)]*5 + \
           [M(kind="pls", crc_ok=None)]*9 + [M(kind="once", crc_ok=True)] + \
           [M(kind="pdu", crc_ok=True)]*28 + [M(kind="pdu", crc_ok=False)]*121 + \
           [M(kind="few", crc_ok=True)]*2 + [M(kind="few", crc_ok=False)]*40
    chk = F.checks(msgs)
    assert chk == {"bb": (3, 1), "sndu": (0, 5), "once": (1, 0), "pdu": (28, 121), "few": (2, 40)}
    assert F.evidence(chk) == (["bb", "pdu"], ["few", "sndu"])

def test_lineage_follows_extends():
    assert rp.profile.lineage("dvbs2/ule") == ["dvbs2/ts", "dvbs2/normal"]
    assert rp.profile.lineage("dvbs2/normal") == [] and rp.profile.lineage("ccsds/tm_packets") == ["ccsds/tm_rs"]

def _row(name, verified=(), refuted=(), heads=("frame", "pls"), n=8):
    ids = [["pls"], ["bbheader"]]
    return (name, {h: ([], n) for h in heads}, n, False, {}, ids,
            {"verified": list(verified), "refuted": list(refuted), "checks": {}})

def test_rank_names_what_the_checks_verify_then_the_most_general():
    """DVB-S2's family shares the PL header: with nothing past it verified, the profile they all extend is named (not
    the first by name); a layer that verifies wins; one whose check keeps failing loses to the profile without it"""
    rows = [_row("dvbrcs2/forward"), _row("dvbs2/ule"), _row("dvbs2/normal"), _row("dvbs2/ts")]
    assert F.rank(rows)[0][0] == "dvbs2/normal"
    tied = [t[0] for t in F.ties(F.rank(rows))]
    assert tied[0] == "dvbs2/normal" and set(tied) == {r[0] for r in rows} and tied[-1] == "dvbs2/ule" # (2 levels down)
    rows = [_row("dvbs2/ule", ["bbheader", "ts"], ["sndu"]), _row("dvbs2/ts", ["bbheader", "ts"]),
            _row("dvbs2/normal", ["bbheader"])]
    assert F.rank(rows)[0][0] == "dvbs2/ts" and len(F.ties(F.rank(rows))) == 1

def test_guessed_convolutional_codes_go_into_a_profile():
    """A code no definition has (generators found, or a mother code's puncture) is a "fec" step with its guess"""
    from rpps.analysis.code.conv.mother import guess_conv
    h = Hypothesis("conv", "rate 1/2 K=6", 40.0, {"n": 2, "K": 6, "offset": 1, "streams": (0, 1), "stream": ("abs", 0),
                                                  "g": {0: (1, 1, 0, 1, 0, 1), 1: (1, 0, 1, 1, 1, 1)}})
    h.guess = guess_conv(h)
    p = SP.SignalID("t")
    SP._guess_steps(p, [h])
    assert p.steps[0].kind == "fec" and "generators" in p.steps[0].note and str(p)

def test_header_ids_group_a_branch_points_headers():
    """A framed profile's payload decoded when one of its last headers did: the branches' headers count together"""
    assert SP._header_ids(rp.profile.load("dvbs2/normal").obj["steps"]) == [["pls"], ["bbheader"]]
    assert SP._header_ids(rp.profile.load("dvbs2/mis").obj["steps"]) == [["pls"], ["bb_a", "bb_b"]]

def _tm_symbols(rng, frames):
    """BPSK symbols of TM transfer frames (bytes, 223 each) through ccsds/tm_rs at depth 1, a little noise on them"""
    import types
    bits = np.unpackbits(np.frombuffer(b"".join(frames), np.uint8)).astype(bool)
    d = rp.Data(bits, Fs=1e6, sps=1, flush=True)
    prof = rp.profile.load("ccsds/tm_rs", depth=1)
    for how, op in prof.tx():
        if how == "*" and op.CATEGORY == rp.Category.CODE:
            d = d*op
    z = np.asarray((rp.Data(np.asarray(d.data).astype(bool))*rp.symbol.load("bpsk")).data)
    z = z*np.exp(0.4j) + 0.15*(rng.normal(size=len(z)) + 1j*rng.normal(size=len(z)))
    return z.astype(np.complex64), types.SimpleNamespace(cfo=0.0, baud=1.0)

def test_a_profile_built_on_the_code_is_named_when_its_own_layer_verifies():
    """ccsds/tm_packets extends ccsds/tm_rs (the code names tm_rs): space packets whose lengths meet each frame's first
    header pointer name tm_packets; frames of random data don't"""
    import struct
    rng = np.random.default_rng(3)
    pkts = [struct.pack(">HHH", 100, (3 << 14) | i, k - 1) + rng.bytes(int(k)) for i, k in enumerate(rng.integers(20, 300, 80))]
    starts = np.cumsum([0] + [len(q) for q in pkts])[:-1]
    stream, dfl = b"".join(pkts), 223 - 6
    frames = []
    for k in range(len(stream)//dfl):
        first = starts[(starts >= k*dfl) & (starts < (k + 1)*dfl)]
        fhp = int(first[0] - k*dfl) if len(first) else 2047
        frames.append(struct.pack(">HBBH", (42 << 4) | 2, k, k, (3 << 11) | fhp) + stream[k*dfl:(k + 1)*dfl])
    z, det = _tm_symbols(rng, frames)
    got = F.deeper("ccsds/tm_rs", {"depth": 1}, z, det, skip=0)
    assert got is not None and got[0] == "ccsds/tm_packets" and got[1] == {"depth": 1}
    assert got[2]["checks"]["space"][0] >= 10 and not got[2]["refuted"]
    z, det = _tm_symbols(rng, [rng.bytes(223) for _ in range(len(frames))])
    assert F.deeper("ccsds/tm_rs", {"depth": 1}, z, det, skip=0) is None

def test_a_floor_and_a_bare_carrier_are_solved_but_carry_no_data():
    for what in ("nothing: unmodulated carrier", "nothing: a raised noise floor under the signals it holds"):
        p = SP.SignalID("t")
        p.add("channel", "x")
        p.add("demodulate", what)
        assert p.solved and not p.carries_data
    p = SP.SignalID("t")
    p.add("channel", "x")
    p.add("demodulate", "OFDM receiver", SP.UNSOLVED)
    assert p.carries_data

def test_a_searchs_misses_refute_nothing():
    """LTE's PDCCH search: no control message for this identity in most subframes"""
    chk = {"pbch": (20, 0), "pdcch": (0, 200)}
    assert F.evidence(chk) == (["pbch"], ["pdcch"])
    lte = rp.profile.load("lte/downlink")
    assert "pdcch" in F._searches(lte)
    assert F.evidence(chk, searches=F._searches(lte)) == (["pbch"], [])
