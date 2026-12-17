"""A step written with a name from an older release is told the new one, and does not run as something else: an old key
left in a profile that extends another would keep the parent's value, and the profile would still loop back. A key that
never was one is warned about"""
import json
import warnings

import pytest

import rpps as rp
from rpps.cli import main
from rpps.errors import ConfigError


@pytest.fixture
def written(tmp_path, config_layer):
    def write(obj):
        f = tmp_path/"profile"/"ert"/"stale.json"
        f.parent.mkdir(parents=True)
        f.write_text(json.dumps(obj))
        rp.add_config_path(tmp_path, "stale")
        return f
    return write


@pytest.fixture
def stale(written):
    return written({"extends": "scm_plus", "steps": {"sync": {"sequence": "ert_idm_start"}}})


def test_loading_names_the_key_the_new_name_and_the_file(stale):
    with pytest.raises(ConfigError) as got:
        rp.profile.load("ert/stale").rx()
    assert """'sequence' was renamed: it is "word" now""" in str(got.value) and f"rename it in {stale}" in str(got.value)


def test_check_says_so(stale, capsys):
    main(["check", str(stale)])
    out = capsys.readouterr()
    assert "'sequence' was renamed" in out.out + out.err


def test_a_key_that_never_was_one_is_a_warning(written):
    written({"extends": "scm_plus", "steps": {"sync": {"sequenze": "ert_idm_start"}}})
    with pytest.warns(rp.errors.ConfigWarning, match="'sequenze' is not a key of this step, so it does nothing"):
        rp.profile.load("ert/stale")


@pytest.mark.parametrize("window", [{}, {"window_s": 1e-3}], ids=["alone", "beside the new key"])
def test_a_renamed_key_with_several_new_names(written, window):
    written({"steps": [{"sync": "timing", "window": 128, **window}]})
    with pytest.raises(ConfigError, match="'window' was renamed: it is .*window_s"):
        rp.profile.load("ert/stale").rx()


@pytest.mark.parametrize("step,now", [
    ({"sync": "frame", "word": "0x1cd0", "length": 100}, "sync find_word"),
    ({"sync": "align", "period": 100}, "sync find_period"),
    ({"code": "marker", "word": "0x1cd0", "length": 100}, "code insert"),
    ({"symbol": "take", "first": 3}, "code take"),
    ({"link": "frame", "name": "hdlc"}, "link framing"),
])
def test_a_renamed_kind(written, step, now):
    written({"steps": [step]})
    with pytest.raises(ConfigError, match=f"renamed: it is `{now}` now"):
        rp.profile.load("ert/stale").rx()


@pytest.mark.parametrize("name", ["ert/scm", "ert/idm", "ert/scm_plus"])
def test_the_shipped_ones_say_nothing(name):
    with warnings.catch_warnings():
        warnings.simplefilter("error", rp.errors.ConfigWarning)
        rp.profile.load(name)
