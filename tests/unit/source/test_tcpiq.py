"""Raw I/Q over TCP as a radio (pysdrlib's tcpiq): connected to and listened for, from Python and the command line"""
import socket
import threading

import numpy as np
import pytest

import rpps as rp
from rpps import cli

from support.signals import shaped

pytest.importorskip("pysdrlib")


def _serve(payload):
    """A sender: its port, after which it sends `payload` to the one that connects and closes"""
    server = socket.create_server(("127.0.0.1", 0))

    def run():
        conn, _ = server.accept()
        with conn, server:
            try:
                conn.sendall(payload)
            except OSError: # (the reader left first)
                pass
    threading.Thread(target=run, daemon=True).start()
    return server.getsockname()[1]


@pytest.mark.parametrize("fmt", ["cf32", "ci16t"])
def test_a_sender_is_connected_to(fmt):
    x = (np.arange(4000) % 100/200 + 0.25j).astype(np.complex64)
    raw = x if fmt == "cf32" else np.stack((x.real, x.imag), axis=1)
    raw = raw if fmt == "cf32" else np.round(raw*32768).astype(np.int16)
    src = rp.source.Device(f"tcpiq://127.0.0.1:{_serve(raw.tobytes())}", Fs=1e6, sample_format=fmt)
    got = np.concatenate([np.asarray(b.data) for b in src(1000)])
    np.testing.assert_allclose(got, x, atol=1e-4)
    src.close()


def test_an_address_without_a_port_is_refused():
    with pytest.raises(ValueError, match="tcpiq://host:port"):
        rp.source.Device("tcpiq://somewhere", Fs=1e6)


def test_survey_reads_a_sender(capsys):
    x, _ = shaped(np.random.default_rng(0), [1, 1j, -1, -1j], 2**16, 4, snr_db=20.0)
    port = _serve(np.asarray(x, np.complex64).tobytes())
    assert cli.main(["survey", "--device", f"tcpiq://127.0.0.1:{port}", "--fs", "1e6", "--no-baud"]) == 0
    assert "1 signals" in capsys.readouterr().out


def test_what_cannot_be_opened_is_one_line(capsys):
    with socket.create_server(("127.0.0.1", 0)) as s:
        port = s.getsockname()[1]
    assert cli.main(["survey", "--device", f"tcpiq://127.0.0.1:{port}", "--fs", "1e6"]) == 1
    assert str(port) in capsys.readouterr().err
    assert cli.main(["survey", "--device", "hackrf", "--fs", "1e6", "--fmt", "ci8t"]) == 1
    assert "--fmt is not for hackrf" in capsys.readouterr().err
