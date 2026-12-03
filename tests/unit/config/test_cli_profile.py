"""rpps profile on files that say less or more about themselves, its own definitions, and what it writes"""
import json

import numpy as np

import rpps as rp
from rpps import cli

from support.signals import shaped

def capture(path):
    x, _ = shaped(np.random.default_rng(0), [1, 1j, -1, -1j], 2**14, 4, snr_db=20.0)
    np.save(path, x)
    return str(path)

def test_npy_summary_out_and_a_rerun(tmp_path, capsys, config_layer):
    f = capture(tmp_path/"c.npy")
    args = ["profile", f, "--fs", "1e6", "--no-blind", "--quiet", "--timing", "--out", str(tmp_path/"out")]
    assert cli.main(args) == 0
    got = capsys.readouterr().out
    assert "(--fs)" in got and "profiles, " in got
    assert all(len(line) < 80 for line in got[got.index("  n         MHz"):].split("\n")) # (the summary)
    assert (tmp_path/"out"/"signal_0.txt").is_file() and json.loads((tmp_path/"out"/"signal_0.json").read_text())["profile"]
    assert cli.main(args) == 0
    assert "already in" in capsys.readouterr().out

def test_only_needs_config_and_fs_is_needed(tmp_path, capsys):
    f = capture(tmp_path/"c.npy")
    assert cli.main(["profile", f, "--fs", "1e6", "--only"]) == 1
    assert cli.main(["profile", f]) == 1
    assert "give --fs" in capsys.readouterr().err

def test_check_takes_a_folder(tmp_path, capsys, config_layer):
    d = tmp_path/"cfg"/"profile"/"own"
    d.mkdir(parents=True)
    (d/"bad.json").write_text(json.dumps({"steps": [{"sync": "nothing"}]}))
    assert cli.main(["check", str(tmp_path/"cfg")]) == 1
    assert "1 with errors" in capsys.readouterr().out

def test_a_budget_leaves_a_signal_unfinished(tmp_path):
    x, _ = shaped(np.random.default_rng(1), [1, 1j, -1, -1j], 2**15, 4, snr_db=20.0)
    p = rp.analysis.profile(rp.source.Memory(x, Fs=1e6), blind=False, budget=1e-6)[0]
    assert not p.solved and p.steps[-1].kind == "budget"

def test_paths_may_name_a_directory(tmp_path, config_layer):
    (tmp_path/"mine"/"profile").mkdir(parents=True)
    x, _ = shaped(np.random.default_rng(2), [1, 1j, -1, -1j], 2**14, 4, snr_db=20.0)
    assert rp.analysis.profile(rp.source.Memory(x, Fs=1e6), blind=False, paths=[str(tmp_path/"mine")])
    assert "mine" in dict(rp.config_paths())
