"""A step key that does nothing is said, with what to do: an old name left in a profile that extends another keeps the
parent's value, and the profile still loops back"""
import json
import warnings

import pytest

import rpps as rp
from rpps.cli import main


@pytest.fixture
def stale(tmp_path, config_layer):
    f = tmp_path/"profile"/"ert"/"stale.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"extends": "scm_plus", "steps": {"sync": {"sequence": "ert_idm_start"}}}))
    rp.add_config_path(tmp_path, "stale")
    return f


def test_loading_names_the_key_the_file_and_what_it_runs_with(stale):
    with pytest.warns(rp.errors.ConfigWarning) as got:
        rp.profile.load("ert/stale")
    text = "\n".join(str(w.message) for w in got)
    assert "'sequence' is not a key of this step, so it does nothing" in text
    assert "It is called 'word' now" in text and "runs with 'word': 'ert_scm_plus_start'" in text
    assert f"rename it to 'word' in {stale}" in text


def test_check_warns(stale, capsys):
    main(["check", str(stale)])
    assert "rename it to 'word'" in capsys.readouterr().out


def test_trace_warns_with_its_result(stale, capsys):
    main(["trace", "ert/stale", "--loopback"])
    out = capsys.readouterr().out
    assert "  warning: profile ert/stale: step 'sync'" in out


@pytest.mark.parametrize("name", ["ert/scm", "ert/idm", "ert/scm_plus"])
def test_the_shipped_ones_say_nothing(name):
    with warnings.catch_warnings():
        warnings.simplefilter("error", rp.errors.ConfigWarning)
        rp.profile.load(name)
