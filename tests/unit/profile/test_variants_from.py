"""A "from" param that could never pick is a ConfigError wherever it is asked about"""
import json

import pytest

import rpps as rp
from rpps.errors import ConfigError


def test_choices_that_give_no_number(tmp_path, config_layer):
    d = tmp_path/"profile"
    d.mkdir()
    (d/"no_number.json").write_text(json.dumps({
        "params": {"p": {"from": "rolloff", "choices": ["a", "b"], "default": "a"}},
        "steps": [{"wave": "shape", "pulse": "rrc/0p35", "sps": 4}, {"sync": "timing"}]}))
    config_layer(tmp_path)
    with pytest.raises(ConfigError):
        rp.profile.variants("no_number", measured={"rolloff": 0.2})
