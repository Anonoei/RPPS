"""`rpps monitor` of a file too short to hold a spectrum says so, rather than ending with no signals and no reason"""
import numpy as np

from rpps.cli import main


def test_a_file_shorter_than_one_look_is_said_to_be_too_short(tmp_path, capsys):
    path = tmp_path / "short.cf32"
    np.zeros(100, np.complex64).tofile(path)
    main(["monitor", str(path), "--fs=1M", f"--out={tmp_path / 'out'}"])
    err = capsys.readouterr()
    assert "100 samples" in err.out + err.err # (the count and the least a look needs)
    assert "4,096" in err.out + err.err
