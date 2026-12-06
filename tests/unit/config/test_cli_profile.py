"""rpps identify on files that say less or more about themselves, its own definitions, and what it writes"""
import json

import pytest
import numpy as np

import rpps as rp
from rpps import cli
from rpps._terminal import ProfileTable, columns

from support.signals import shaped

def capture(path):
    x, _ = shaped(np.random.default_rng(0), [1, 1j, -1, -1j], 2**14, 4, snr_db=20.0)
    np.save(path, x)
    return str(path)

def test_npy_summary_out_and_a_rerun(tmp_path, capsys, config_layer):
    f = capture(tmp_path/"c.npy")
    args = ["identify", f, "--fs", "1e6", "--no-blind", "--quiet", "--timing", "--out", str(tmp_path/"out")]
    assert cli.main(args) == 0
    got = capsys.readouterr().out
    assert "(--fs)" in got and "profiles, " in got
    assert all(len(line) < 80 for line in got[got.index("  n         MHz"):].split("\n")) # (the summary)
    assert (tmp_path/"out"/"signal_0.txt").is_file() and json.loads((tmp_path/"out"/"signal_0.json").read_text())["profile"]
    assert cli.main(args) == 0
    assert "already in" in capsys.readouterr().out

def test_table_is_a_row_a_signal_and_no_steps(tmp_path, capsys):
    f = capture(tmp_path/"c.npy")
    assert cli.main(["identify", f, "--fs", "1e6", "--no-blind", "--table", "--jobs", "1"]) == 0
    got = capsys.readouterr().out
    table = got[got.index("   #"):got.index("\n\n", got.index("   #"))].split("\n")
    assert len(table) >= 2 and "qpsk" in table[1] and "waiting" not in got and "channel" not in got

def test_many_signals_go_in_columns_that_fit_the_terminal():
    sigs = [type("S", (), {"mid": 1e3*i, "width": 1e5})() for i in range(45)]
    t = ProfileTable(sigs, range(45), cf=12e9)
    assert len(t.lines()) == 47
    lines = t.lines(29, 119) # (two columns)
    assert len(lines) <= 29 and all(len(x) <= 119 for x in lines) and "more" not in lines[-1]
    text = "\n".join(lines[2:])
    assert text.count("waiting") == 45 and "+12000.0440" in text
    short = t.lines(12, 79) # (too few lines for them all, even in columns)
    assert len(short) <= 12 and "more" in short[-1]

def test_columns_keep_the_order_and_count_what_is_left_out():
    rows = list(range(10))
    got = columns("n", rows, lambda r: -r, str, room=3, width=20, least=8) # (two columns of three, one line for "more")
    assert "more" in got[-1] and "6 more" in got[-1] and [line.split() for line in got[1:-1]] == [["6", "8"], ["7", "9"]]
    assert columns("n", rows[:2], lambda r: r, str, room=3, width=20, least=8) == ["n", "0", "1"]

def test_only_needs_config_and_fs_is_needed(tmp_path, capsys):
    f = capture(tmp_path/"c.npy")
    assert cli.main(["identify", f, "--fs", "1e6", "--only"]) == 1
    assert cli.main(["identify", f, "--as", "signals"]) == 1
    assert "give --fs" in capsys.readouterr().err
    assert cli.main(["identify", f, "--quiet"]) == 0 # (a complex .npy with nothing saying capture: symbols, and said)
    assert "read as symbols" in capsys.readouterr().err

def test_check_takes_a_folder(tmp_path, capsys, config_layer):
    d = tmp_path/"cfg"/"profile"/"own"
    d.mkdir(parents=True)
    (d/"bad.json").write_text(json.dumps({"steps": [{"sync": "nothing"}]}))
    assert cli.main(["check", str(tmp_path/"cfg")]) == 1
    assert "1 with errors" in capsys.readouterr().out

def test_a_budget_leaves_a_signal_unfinished(tmp_path):
    x, _ = shaped(np.random.default_rng(1), [1, 1j, -1, -1j], 2**15, 4, snr_db=20.0)
    p = rp.analysis.identify.signals(rp.source.Memory(x, Fs=1e6), blind=False, budget=1e-6)[0]
    assert not p.solved and p.steps[-1].kind == "budget"

def test_paths_may_name_a_directory(tmp_path, config_layer):
    (tmp_path/"mine"/"profile").mkdir(parents=True)
    x, _ = shaped(np.random.default_rng(2), [1, 1j, -1, -1j], 2**14, 4, snr_db=20.0)
    assert rp.analysis.identify.signals(rp.source.Memory(x, Fs=1e6), blind=False, paths=[str(tmp_path/"mine")])
    assert "mine" in dict(rp.config_paths())

@pytest.mark.parametrize("argv,again", ((["identify", "x"], True), (["identify", "x", "--jobs", "1"], False), (["ls"], False)))
def test_profile_restarts_with_one_blas_thread(monkeypatch, argv, again):
    """From the command line only, and once: the process started again has the variables"""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(v, "")
        monkeypatch.delenv(v)
    ran = []
    monkeypatch.setattr(cli.os, "execv", lambda *a: ran.append(a))
    monkeypatch.setattr(cli.sys, "platform", "linux")
    args = cli.parser().parse_args(argv)
    cli._one_blas_thread(args)
    cli._one_blas_thread(args)
    assert len(ran) == (1 if again else 0)
