"""What the blind tools find, saved: definitions and profiles in the user's directory, never the shipped one"""
import numpy as np
import pytest

import rpps as rp
from rpps import _config
from rpps.analysis import identify as F
from rpps.analysis.result import Guess, Hypothesis
from rpps.cli import main
from rpps.errors import ConfigError
from support.blind import scramble

POLY = {"base": "scramble", "type": "feedthrough", "register": "fibonacci", "comment": "found", "poly": [20, 3],
        "seed": [1]*20}


def guess():
    return Guess("scramble", POLY, {"z": np.float64(12.5), "at": np.arange(3), (1): np.int64(2)})


def test_a_guess_needs_a_directory_of_the_users(tmp_path, monkeypatch):
    monkeypatch.setattr(_config, "_EXTRA", [])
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


def test_a_layer_out_of_step_gives_no_profile(tmp_path):
    layers = [(Hypothesis("rs", "rs/204_188", 9.0, {"bit_offset": 3, "byte_phase": 0}, ("block", "rs/204_188")), None)]
    files, why = F.save(layers, "mine", tmp_path)
    assert files == [] and "bit offset 3" in why
    assert F.save([], "mine", tmp_path) == ([], "nothing was found")


@pytest.mark.kernels
def test_solve_saves_what_it_finds(tmp_path, config_layer, capsys, hdlc):
    bits = scramble(hdlc[:16000], (20, 3)) # (enough for the scrambler and its frames; the whole stream is minutes of scans)
    bits.astype(np.uint8).tofile(tmp_path / "bits")
    config_layer(tmp_path / "conf")
    assert main(["solve", str(tmp_path / "bits"), "--save", "found", "--dest", str(tmp_path / "conf")]) == 0
    out = capsys.readouterr().out
    assert "profile guess/found loads" in out
    got = np.asarray((rp.Data(bits.astype(bool), flush=True) / rp.code.scram.load("feedthrough/guess/found")).data)
    assert np.array_equal(got[20:].astype(np.uint8), hdlc[20:len(bits)])
