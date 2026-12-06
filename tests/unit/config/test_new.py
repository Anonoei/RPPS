"""A starting file for a definition of your own: `rpps new`"""
import json

import pytest

import rpps as rp
from rpps.cli import main
from rpps.errors import ConfigError

def read(root, ref):
    return json.loads((root / f"{ref}.json").read_text())

def test_a_child_of_a_shipped_definition_loads(tmp_path, config_layer, capsys):
    assert main(["new", "profile/mine/qpsk", "--from", "dvbs/qpsk", "--dir", str(tmp_path)]) == 0
    assert read(tmp_path, "profile/mine/qpsk")["extends"] == "dvbs/qpsk"
    config_layer(tmp_path)
    assert rp.profile.load("mine/qpsk").rx() is not None
    assert "ok" in capsys.readouterr().out

def test_the_parent_may_be_written_with_its_resource_and_folder(tmp_path):
    assert main(["new", "fec/block/mine", "--from", "fec/block/rs/204_188", "--dir", str(tmp_path)]) == 0
    assert read(tmp_path, "fec/block/mine")["extends"] == "rs/204_188"

def test_without_a_parent_the_required_keys_are_left_to_fill(tmp_path, capsys):
    assert main(["new", "fec/block/mine", "--type", "rs", "--dir", str(tmp_path)]) == 0
    got = read(tmp_path, "fec/block/mine")
    assert got["type"] == "rs" and got["n"] is None and got["k"] is None
    said = capsys.readouterr().out
    assert "codeword bits" in said and "rpps check" in said

def test_a_resource_with_one_kind_needs_no_type(tmp_path):
    assert main(["new", "crc/mine", "--dir", str(tmp_path)]) == 0
    assert set(read(tmp_path, "crc/mine")) == {"comment", "width", "poly"}

@pytest.mark.parametrize("args, said", [
    (["fec/block/mine"], "--type"),
    (["fec/block/mine", "--type", "rss"], "did you mean 'rs'"),
    (["crcs/mine"], "no resource 'crcs'"),
    (["crc/mine", "--from", "crc32_mpg2"], "did you mean 'crc32_mpeg2'"),
    (["crc/crc32_mpeg2", "--from", "crc32_mpeg2"], "its own parent"),
])
def test_mistakes_are_said_and_nothing_is_written(tmp_path, capsys, args, said):
    assert main(["new", *args, "--dir", str(tmp_path)]) == 1
    assert said in capsys.readouterr().err
    assert not list(tmp_path.rglob("*.json"))

def test_a_file_there_is_not_replaced(tmp_path, capsys):
    assert main(["new", "crc/mine", "--dir", str(tmp_path)]) == 0
    assert main(["new", "crc/mine", "--dir", str(tmp_path)]) == 1
    assert "exists" in capsys.readouterr().err
