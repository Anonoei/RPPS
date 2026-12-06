"""What the blind tools find, saved: definitions and profiles in the user's directory, never the shipped one"""
import numpy as np
import pytest

import rpps as rp
from rpps import _config
from rpps.analysis import identify as F
from rpps.analysis.code.block import rs as blind_rs
from rpps.analysis.framing import frames
from rpps.analysis.sequence.scrambler import additive_search
from rpps.analysis.result import Guess, Hypothesis
from rpps.cli import main
from rpps.errors import ConfigError
from support.blind import rs_bits, scramble

POLY = {"base": "scramble", "type": "feedthrough", "register": "fibonacci", "comment": "found", "poly": [20, 3],
        "seed": [1]*20}


def guess():
    return Guess("scramble", POLY, {"z": np.float64(12.5), "at": np.arange(3), (1): np.int64(2)})


def test_a_guess_needs_a_directory_of_the_users(tmp_path, monkeypatch):
    monkeypatch.setattr(_config.current, "_EXTRA", [])
    with pytest.raises(ConfigError, match="no destination"):
        guess().save("found")
    f = guess().save("found", tmp_path)
    assert f == tmp_path / "scramble" / "feedthrough" / "guess" / "found.json"
    with pytest.raises(FileExistsError):
        guess().save("found", tmp_path)
    guess().save("found", tmp_path, overwrite=True)


def test_a_guess_goes_to_the_first_layer(tmp_path, config_layer):
    config_layer(tmp_path)
    assert guess().save("Found").is_relative_to(tmp_path)
    assert rp.code.scram.load("feedthrough/guess/found") is not None


def test_layers_that_run_as_found_make_a_profile(tmp_path, config_layer):
    layers = [(Hypothesis("scrambler", "x", 9.0, {"taps": [20, 3]}), guess()),
              (Hypothesis("rs", "rs/204_188", 9.0, {"bit_offset": 0, "byte_phase": 0, "polarity": 0, "interleaver": None},
                          ("block", "rs/204_188")), None)]
    files, why = F.save(layers, "mine", tmp_path)
    assert why is None and files[-1] == tmp_path / "profile" / "guess" / "mine.json"
    config_layer(tmp_path)
    p = rp.profile.load("guess/mine")
    assert [(s.category, s.kind) for s in p.steps] == [("code", "scramble"), ("code", "block")]


def test_a_layer_no_step_runs_gives_no_profile(tmp_path):
    layers = [(Hypothesis("rs-blind", "RS(219,201)", 9.0, {"bit_offset": 3, "phase": 0, "depth": 4}), None)]
    files, why = F.save(layers, "mine", tmp_path)
    assert files == [] and "no definition" in why
    layers = [(Hypothesis("scrambler-additive", "1 + x^14 + x^15", 9.0, {"taps": [14, 15]}), None)]
    assert "starts is not known" in F.save(layers, "mine", tmp_path)[1]
    assert F.save([], "mine", tmp_path) == ([], "nothing was found")


def run(files, bits):
    """The bits through the profile `save` wrote"""
    p = rp.profile.load("guess/mine")
    x = rp.Data(np.asarray(bits, bool), sps=1, Fs=1e6, flush=True)
    x = x.derive(x.data, x.CAT, x.DT, rep=rp.Rep.CHANNEL)
    return np.asarray(p.rx()(x).data).astype(np.uint8)


def rs_stream(interleaved, rng):
    """RS(204,188) codewords from a byte and a few bits in, behind the DVB Forney interleaver or inverted"""
    code = rp.code.load("block/rs/204_188").encoder
    msg = rng.integers(0, 256, 188*60).astype(np.uint8)
    sent = np.asarray(code.encode(msg.astype(np.int64), symbols=True)).astype(np.uint8)
    if interleaved:
        sent = np.asarray(rp.code.load("interleave/forney/12_17").encoder.encode(sent.astype(np.int64), symbols=True)).astype(np.uint8)
    bits = np.concatenate((rng.integers(0, 2, 5).astype(np.uint8), np.unpackbits(sent[19:])))
    return bits if interleaved else bits ^ 1, np.unpackbits(msg)


@pytest.mark.parametrize("interleaved", [False, True])
def test_a_configured_codes_alignment_is_in_the_profile(tmp_path, config_layer, interleaved):
    """Codewords partway into the bits (inverted; behind an interleaver): the profile's steps start where they do"""
    bits, msg = rs_stream(interleaved, np.random.default_rng(3))
    hyps, _, _ = F.scan_rs(bits, names=["rs/204_188"], interleavers=interleaved)
    files, why = F.save([(max(hyps, key=lambda h: h.z), None)], "mine", tmp_path)
    assert why is None, why
    config_layer(tmp_path)
    got = run(files, bits)
    assert len(got) > 40*8*188 and got[:4000].tobytes() in msg.tobytes()


@pytest.mark.parametrize("lsb", [False, True])
def test_a_blind_codes_alignment_and_bit_order(tmp_path, config_layer, lsb):
    bits = rs_bits(219, 201, 0x187, 120, 1, words=40, phase=37, offset=5)
    if lsb: # (each byte sent last bit first)
        body = bits[5:][:(len(bits) - 5)//8*8].reshape(-1, 8)[:, ::-1].reshape(-1)
        bits = np.concatenate((bits[:5], body))
    hyps, _, guessed = blind_rs.search(bits, lengths=(219,))
    h = next(h for h in hyps if h.params["lsb_first"] == lsb) # (either bit order reads as a code, of a field of its own)
    g = Guess("rs", {**guessed.definition, **{k: h.params[k] for k in ("poly", "fcr", "prim")}}, {})
    files, why = F.save([(h, g)], "mine", tmp_path)
    assert why is None, why
    config_layer(tmp_path)
    msg = np.unpackbits(np.random.default_rng(0).integers(0, 256, (40, 201)).astype(np.uint8))
    got = run(files, bits)
    assert len(got) > 20*8*201 and got[:4000].tobytes() in msg.tobytes()


@pytest.mark.parametrize("frame", [None, 1000])
@pytest.mark.parametrize("told", [False, True])
def test_an_additive_guess_loads_and_runs_where_it_can_be_placed(tmp_path, config_layer, frame, told):
    """The CCSDS randomizer over data with constant stretches, running on or restarting with each frame of 1000 bits"""
    if told and not frame:
        pytest.skip("no frames to tell")
    rng = np.random.default_rng(2)
    data = rng.integers(0, 2, 20000).astype(np.uint8)
    seq = rp.sequence.load("ccsds")
    if frame:
        for i in range(0, 20000, frame):
            a = int(rng.integers(0, 300))
            data[i + a:i + a + int(rng.integers(560, 690))] = 0
        tx = data ^ np.tile(seq.bits(frame), 20000//frame)
    else:
        for a in (100, 3000, 9000, 15000):
            data[a:a + 800] = 0
        tx = data ^ seq.bits(20000)
    hyps, _, g = additive_search(tx, frame=frame if told else None)
    files, why = F.save([(hyps[0], g)], "mine", tmp_path)
    assert files[0] == tmp_path / "scramble" / "additive" / "guess" / "mine.json"
    config_layer(tmp_path)
    assert rp.code.scram.load("additive/guess/mine") is not None
    if frame and not told: # (where each frame starts is not in the bits)
        assert "starts is not known" in why and len(files) == 1
        return
    assert why is None, why
    assert np.array_equal(run(files, tx), data)


@pytest.mark.parametrize("mod", ["bpsk", "qpsk", "8psk", "16qam"])
def test_cut_frames_sit_on_the_constellation(mod):
    c = rp.symbol.load_or_generate(mod)
    rng = np.random.default_rng(4)
    word = c.points[rng.integers(0, len(c.points), 32)]
    y = np.concatenate([np.concatenate((word, c.points[rng.integers(0, len(c.points), 300)])) for _ in range(20)])
    fr = frames.Frame(period=332, uw_start=0, uw_length=32)
    pay = frames.cut(y*np.exp(0.1j), fr, grid=mod)[:, 32:].ravel()
    pts = c.points/np.sqrt(np.mean(np.abs(c.points)**2))
    assert np.max(np.min(np.abs(pay[:, None] - pts[None]), axis=1)) < 0.15


@pytest.mark.kernels
def test_framed_symbols_save_a_profile_that_finds_the_frames(tmp_path, config_layer, capsys):
    rng = np.random.default_rng(1)
    hdlc = rp.link.load("frame/hdlc")
    packets = [bytes(rng.integers(0, 256, int(rng.integers(20, 60))).astype(np.uint8)) for _ in range(120)]
    bits = scramble(np.asarray(hdlc.encoder.encode(packets)).astype(np.uint8)[:32000], (20, 3))
    q = rp.symbol.load("qpsk")
    word = q.points[rng.integers(0, 4, 40)]
    y = np.concatenate([q.points[rng.integers(0, 4, 123)]] + [np.concatenate((word, q.modulate(b))) for b in bits.reshape(40, 800)])
    y = (y + 0.05*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))).astype(np.complex64)
    y = (y*np.exp(1.5j*np.pi)).astype(np.complex64) # (the payload comes out of the unique word turned)
    np.save(tmp_path / "y.npy", y)
    config_layer(tmp_path / "conf")
    assert main(["identify", str(tmp_path / "y.npy"), "--as", "bits", "--save", "framed", "--dest", str(tmp_path / "conf")]) == 0
    out = capsys.readouterr().out
    assert "profile guess/framed loads" in out and "payload turned" in out
    rx = rp.profile.load("guess/framed").rx()
    rx(rp.Data(y, sps=1, Fs=1e6, flush=True))
    got = [m for m in rx.take_messages() if m.crc_ok is not False]
    assert len(got) > 80 and all(bytes(m.payload) in packets for m in got)


def test_skip_whatever_the_cut():
    bits = np.random.default_rng(0).integers(0, 2, 500).astype(bool)
    for cuts in ([500], [3, 0, 40, 457]):
        stage, stream, out, at = rp.sync.Skip(37), None, [], 0
        for n in cuts:
            x = rp.Data(bits[at:at + n], sps=1, Fs=1e6, stream=stream)
            stream, at = x.stream, at + n
            x = x.derive(x.data, x.CAT, x.DT, rep=rp.Rep.DATA)
            out.append(np.asarray((x + stage).data))
        assert np.array_equal(np.concatenate(out), bits[37:])


@pytest.mark.kernels
def test_solve_saves_what_it_finds(tmp_path, config_layer, capsys, hdlc):
    bits = scramble(hdlc[:16000], (20, 3)) # (enough for the scrambler and its frames; the whole stream is minutes of scans)
    bits.astype(np.uint8).tofile(tmp_path / "bits")
    config_layer(tmp_path / "conf")
    assert main(["identify", str(tmp_path / "bits"), "--as", "bits", "--save", "found", "--dest", str(tmp_path / "conf")]) == 0
    out = capsys.readouterr().out
    assert "profile guess/found loads" in out
    got = np.asarray((rp.Data(bits.astype(bool), flush=True) / rp.code.scram.load("feedthrough/guess/found")).data)
    assert np.array_equal(got[20:].astype(np.uint8), hdlc[20:len(bits)])


def test_a_long_interleaver_is_scanned_with_the_code_a_profile_has_behind_it():
    """ATSC's 52 branches over RS(207,187), whose codewords they don't divide"""
    code = rp.code.load("block/rs/207_187").encoder
    msg = np.random.default_rng(5).integers(0, 256, 187*120)
    sent = np.asarray(code.encode(msg, symbols=True)).astype(np.int64)
    sent = rp.code.load("interleave/forney/52_4", trim=False).encoder.encode(sent, symbols=True)
    hyps, _, _ = F.scan_rs(np.unpackbits(np.asarray(sent).astype(np.uint8)), names=["rs/207_187"])
    best = max(hyps, key=lambda h: h.z)
    assert best.params["interleaver"] == "forney/52_4"
