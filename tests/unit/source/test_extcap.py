"""rpps extcap: what Wireshark asks of it (interfaces, link types, options), a capture into a FIFO, and the program it installs"""
import os
import shutil
import sys
import threading

import pytest

import rpps as rp
from rpps import cli
from rpps.cli import extcap
from rpps.source.pcap import DISSECTOR


def ask(capsys, *argv):
    assert cli.main(["extcap", *argv]) == 0
    return capsys.readouterr().out.splitlines()

def test_it_names_its_interface_and_link_type(capsys):
    out = ask(capsys, "--extcap-interfaces")
    assert out[0].startswith("extcap {version=") and "interface {value=rpps}" in out[1] and "interface {value=rpps-monitor}" in out[2]
    assert not any(l.startswith("control ") for l in out) # (no toolbar: the packets and the graphs are the interface)
    assert ask(capsys, "--extcap-dlts", "--extcap-interface", "rpps") == ["dlt {number=147}{name=USER0}{display=RPPS packets}"]

def test_its_dialog_offers_every_profile(capsys):
    out = ask(capsys, "--extcap-config", "--extcap-interface", "rpps")
    args = [l for l in out if l.startswith("arg ")]
    assert [l.split("{call=--")[1].split("}")[0] for l in args] == [a[0] for a in extcap.dialog("rpps")]
    assert "{required=true}" in args[0]
    offered = [l.split("{value=")[1].split("}")[0] for l in out if l.startswith("value {arg=0}")]
    import rpps as rp
    assert "ble/adv" in offered and len(offered) == sum(len(v) for v in rp._config.ls("profile").values())

def test_the_monitor_has_a_dialog_of_its_own(capsys):
    out = ask(capsys, "--extcap-config", "--extcap-interface", "rpps-monitor")
    calls = [l.split("{call=--")[1].split("}")[0] for l in out if l.startswith("arg ")]
    assert calls == ["file", "server", "radio", "device", "fs", "cf", "gain", "spectrum"] and not any(l.startswith("value ") and "{arg=2}" not in l for l in out)
    a = extcap.parser().parse_args(["--capture", "--extcap-interface", "rpps-monitor", "--fifo", "f", "--device", "hackrf",
                                    "--fs", "20M", "--cf", "852M"])
    argv = extcap.capture_argv(a)
    assert argv[:3] == ["monitor", "--device", "hackrf"] and "--out" in argv
    assert argv[-8:] == ["--fs", "20M", "--cf", "852M", "--pcap-clock", "wall", "--pcap", "f"]

def test_what_the_dialog_asks_is_an_rx_command_line():
    a = extcap.parser().parse_args(["--capture", "--fifo", "f", "--profile", "ble/adv", "--device", "hackrf", "--fs", "4M",
                                    "--cf", "2.402G", "--params", "a=1,b=2"])
    assert extcap.capture_argv(a) == ["rx", "ble/adv", "--device", "hackrf", "--fs", "4M", "--cf", "2.402G",
                                      "--param", "a=1", "--param", "b=2", "--pcap-clock", "wall", "--pcap", "f"]
    for bad in (["--profile", "ble/adv"], ["--profile", "ble/adv", "--file", "x", "--device", "y"], ["--file", "x"]):
        with pytest.raises(ValueError):
            extcap.capture_argv(extcap.parser().parse_args(["--fifo", "f", *bad]))

def test_the_capture_file_is_chosen_with_a_file_dialog(capsys):
    out = ask(capsys, "--extcap-config", "--extcap-interface", "rpps-monitor")
    assert "{call=--file}{display=Capture file}{type=fileselect}" in out[0] and "{mustexist=true}" in out[0]

def test_the_radios_are_listed_and_a_server_address_is_not_a_radio(capsys, monkeypatch):
    monkeypatch.setattr(extcap, "radios", lambda servers="": [("192.168.1.10/b210@1", "B210 [attached]")] if servers else [])
    out = ask(capsys, "--extcap-config", "--extcap-interface", "rpps-monitor", "--extcap-reload-option", "radio", "--server", "192.168.1.10")
    assert out[0].startswith("value {arg=2}{value=}") and "{value=192.168.1.10/b210@1}{display=B210 [attached]}" in out[1]
    cfg = ask(capsys, "--extcap-config", "--extcap-interface", "rpps-monitor")
    assert any("{call=--radio}" in l and "{type=selector}" in l and "{reload=true}" in l for l in cfg)
    parse = lambda *x: extcap.parser().parse_args(["--capture", "--extcap-interface", "rpps-monitor", "--fifo", "f", *x])
    assert "192.168.1.10/b210@1" in extcap.capture_argv(parse("--radio", "192.168.1.10/b210@1"))
    with pytest.raises(ValueError, match="pysdrlib server, not a radio"):
        extcap.capture_argv(parse("--device", "tcp://192.168.1.10:5555"))
    with pytest.raises(ValueError, match="one of them"):
        extcap.capture_argv(parse())

@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs are POSIX; Windows has a named pipe")
def test_a_capture_goes_into_the_fifo(tmp_path):
    call = lambda c, ssid, last: bytes(ord(ch) << 1 for ch in c.ljust(6)) + bytes([0x60 | ssid << 1 | last])
    frame = call("APRS", 0, 0) + call("N0CALL", 7, 1) + b"\x03\xf0" + b"!4903.50N/07201.75W-"
    (tmp_path/"in.bin").write_bytes(frame)
    prm = ["--param", "center=0", "--param", "sps=10"]
    assert cli.main(["tx", "ax25/afsk1200", str(tmp_path/"a.cf32"), "--rate", "1200", "--in", str(tmp_path/"in.bin")] + prm) == 0
    fifo = tmp_path/"wireshark.fifo"
    os.mkfifo(fifo)
    got = []
    reader = threading.Thread(target=lambda: got.extend(r.data for r in rp.source.Pcap(fifo) if r.data[:4] not in (b"RPSW", b"RPST")))
    reader.start()
    assert cli.main(["extcap", "--capture", "--extcap-interface", "rpps", "--fifo", str(fifo), "--profile", "ax25/afsk1200",
                     "--file", str(tmp_path/"a.cf32"), "--fs", "12000", "--params", "center=0,sps=10"]) == 0
    reader.join(30)
    assert got == [frame]

def test_a_capture_that_asks_for_nothing_says_so(capsys):
    assert cli.main(["extcap", "--capture", "--fifo", "f"]) == 1
    assert "choose a profile" in capsys.readouterr().err
    assert cli.main(["extcap", "--capture"]) == 1
    assert cli.main(["extcap"]) == 1

def test_it_installs_the_program_wireshark_runs(tmp_path, capsys):
    assert cli.main(["extcap", "--install", str(tmp_path/"extcap")]) == 0
    name, text = extcap.shim()
    f = tmp_path/"extcap"/name
    assert f.read_bytes() == text.encode() and sys.executable in text and "-m rpps extcap" in text
    if sys.platform != "win32":
        assert os.access(f, os.X_OK)

class Block:
    """What the capture's loop hands the spectrum: samples and where they are"""
    def __init__(self, data, pos, fs=1e6, cf=100e6):
        self.data = data
        self.meta = type("Meta", (), {"pos": pos, "Fs": fs, "cf": cf})()

def tone_blocks(n=8, size=65536, fs=1e6, cf=100e6, offset=140e3):
    import numpy as np
    t = np.arange(size * n) / fs
    x = (0.5 * np.exp(2j * np.pi * offset * t) + 1e-3 * (np.random.default_rng(1).normal(size=t.size) + 0j)).astype(np.complex64)
    return [Block(x[i*size:(i + 1)*size], i * size, fs, cf) for i in range(n)]

def test_the_spectrum_sees_a_tone_where_it_is():
    import numpy as np

    from rpps.cli.extcap_spectrum import Spectrum
    bins = Spectrum().row(tone_blocks(1)[0].data)
    assert len(bins) == 4096 and bins.argmax() in (2048 + 573, 2048 + 574) # 140 kHz of 1 MHz over 4096 bins, from the middle
    assert bins.max() - np.median(bins) > 40 and -10 < bins.max() < 0 # (amplitude 0.5: about -6 dB of full scale)

def test_a_sweep_is_one_packet_with_the_signals_found():
    import io
    import struct

    from rpps.cli.extcap_spectrum import SWEEP, Spectrum
    buf = io.BytesIO()
    sink = rp.source.PcapSink(buf)
    s = Spectrum(every=0.0)
    signals = [{"id": 3, "offset": 140e3, "width": 20e3, "profile": "ax25/afsk1200", "receiving": True},
               {"id": 4, "offset": -300e3, "width": 10e3, "profile": None, "receiving": False}]
    for b in tone_blocks(4):
        s(b, sink, signals)
    got = list(rp.source.Pcap(io.BytesIO(buf.getvalue())))
    assert len(got) == 4 and all(r.data[:4] == b"RPSW" for r in got)
    magic, ver, flags, n, cf, fs, count = struct.unpack_from(SWEEP, got[0].data)
    assert (n, cf, fs, count) == (4096, 100e6, 1e6, 2)
    assert len(got[0].data) == struct.calcsize(SWEEP) + 4096 + (19 + len("ax25/afsk1200")) + 19

@pytest.mark.skipif(shutil.which("tshark") is None, reason="tshark is not installed")
def test_the_live_spectrum_window_draws_the_latest_sweep_and_the_signals_found(tmp_path):
    import subprocess

    from rpps.cli.extcap_spectrum import Spectrum
    signals = [{"id": 3, "offset": 140e3, "width": 80e3, "profile": "ax25/afsk1200", "receiving": True},
               {"id": 4, "offset": -300e3, "width": 10e3, "profile": None, "receiving": False}]
    with rp.source.PcapSink(tmp_path/"s.pcapng") as sink:
        s = Spectrum(every=0.0)
        for b in tone_blocks(4):
            s(b, sink, signals)
    (tmp_path/"view.lua").write_text(f'''dofile([[{DISSECTOR}]])
local p, made = Proto("rpps_test_view", "test view"), false
function p.init() if not made then made = true; RPPS_SPECTRUM.new(function(t) print(t) end) end end
''')
    home = tmp_path/"home" # (no installed copy of the dissector to clash with)
    home.mkdir()
    env = {**os.environ, "HOME": str(home), "APPDATA": str(home), "XDG_CONFIG_HOME": str(home)}
    out = subprocess.run(["tshark", "-X", f"lua_script:{tmp_path/'view.lua'}", "-r", str(tmp_path/"s.pcapng"), "-q"], check=True,
                         capture_output=True, text=True, encoding="utf-8", env=env).stdout.splitlines()
    bars, axis, marks = out[:12], out[13], out[14:]
    assert "99.500 MHz" in axis and "100.000 MHz" in axis # (1 MHz, around 100 MHz)
    column = lambda line: next((i for i, ch in enumerate(line[9:]) if ch not in " \u2800"), None) # (braille cells: a blank one is U+2800)
    top = [column(l) + 9 for l in bars if column(l) is not None]
    assert top and abs(top[0] - 9 - 76.8) <= 2 # the tone, 140 kHz up of 120 columns over 1 MHz
    text = "\n".join(marks)
    assert "ax25/afsk1200" in text and "?" in text # the one found and identified, the one found and not
    named = next(l for l in marks if "ax25/afsk1200" in l)
    assert abs(named.index("ax25") - 9 - 76.8) <= 10 # (marked where the signal is)

def test_the_monitors_log_lines_are_packets_in_the_capture_and_read_in_the_info_column(tmp_path):
    import subprocess

    from rpps.cli.extcap_spectrum import Spectrum
    lines = ["signal 3 99.9400 MHz: appeared at 99.9400 MHz, 8.2 kHz wide", "signal 3 99.9400 MHz: not identified (fec: no definition fits)"]
    s = Spectrum(every=1e9)
    with rp.source.PcapSink(tmp_path/"s.pcapng") as sink:
        for b in tone_blocks(2):
            for line in lines:
                s.log(line)
            s(b, sink)
            lines = []
    got = list(rp.source.Pcap(tmp_path/"s.pcapng"))
    assert [r.data[6:].decode() for r in got if r.data[:4] == b"RPST"] == ["signal 3 99.9400 MHz: appeared at 99.9400 MHz, 8.2 kHz wide",
                                                                           "signal 3 99.9400 MHz: not identified (fec: no definition fits)"]
    if shutil.which("tshark"):
        out = subprocess.run(["tshark", "-X", f"lua_script:{DISSECTOR}", "-r", str(tmp_path/"s.pcapng"), "-Y", 'frame.interface_name == "rpps:status"',
                              "-T", "fields", "-e", "_ws.col.Info"], check=True, capture_output=True, text=True, encoding="utf-8",
                             env={**os.environ, "HOME": str(tmp_path), "APPDATA": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path)}).stdout.splitlines()
        assert out == ["signal 3 99.9400 MHz: appeared at 99.9400 MHz, 8.2 kHz wide", "signal 3 99.9400 MHz: not identified (fec: no definition fits)"]

@pytest.mark.skipif(sys.platform != "win32", reason="named pipes are Windows'")
def test_a_capture_goes_into_a_windows_named_pipe(tmp_path):
    """What Wireshark does on Windows: it makes the pipe, the program opens it and writes"""
    import ctypes
    import msvcrt
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateNamedPipeW.restype = wintypes.HANDLE
    k32.CreateNamedPipeW.argtypes = [wintypes.LPCWSTR] + [wintypes.DWORD] * 6 + [wintypes.LPVOID]
    k32.ConnectNamedPipe.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
    name = r"\\.\pipe\wireshark_extcap_rpps_test"
    h = k32.CreateNamedPipeW(name, 0x1, 0x0, 1, 1 << 16, 1 << 16, 0, None) # (PIPE_ACCESS_INBOUND)
    assert h not in (None, wintypes.HANDLE(-1).value)
    call = lambda c, ssid, last: bytes(ord(ch) << 1 for ch in c.ljust(6)) + bytes([0x60 | ssid << 1 | last])
    frame = call("APRS", 0, 0) + call("N0CALL", 7, 1) + b"\x03\xf0" + b"!4903.50N/07201.75W-"
    (tmp_path/"in.bin").write_bytes(frame)
    prm = ["--param", "center=0", "--param", "sps=10"]
    assert cli.main(["tx", "ax25/afsk1200", str(tmp_path/"a.cf32"), "--rate", "1200", "--in", str(tmp_path/"in.bin")] + prm) == 0
    got = []
    def read():
        k32.ConnectNamedPipe(h, None)
        got.extend(r.data for r in rp.source.Pcap(open(msvcrt.open_osfhandle(h, 0), "rb")) if r.data[:4] not in (b"RPSW", b"RPST"))
    reader = threading.Thread(target=read)
    reader.start()
    assert cli.main(["extcap", "--capture", "--extcap-interface", "rpps", "--fifo", name, "--profile", "ax25/afsk1200",
                     "--file", str(tmp_path/"a.cf32"), "--fs", "12000", "--params", "center=0,sps=10"]) == 0
    reader.join(30)
    assert got == [frame]

def test_wireshark_install_writes_a_profile_that_dims_and_hides_the_spectrum(tmp_path, monkeypatch):
    import csv
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setattr("pathlib.Path.home", classmethod(lambda cls: tmp_path))
    assert cli.main(["wireshark", "--install"]) == 0
    profile = cli.streams._wireshark_profile()
    assert profile.is_dir() and tmp_path in profile.parents and not (profile/"io_graphs").exists()
    rows = list(csv.reader(l for l in (profile/"dfilter_buttons").read_text().splitlines() if not l.startswith("#")))
    # (a UAT writes a quote as \\x22)
    assert [r[1] for r in rows] == ["Hide Spectrum", "Signal log"] and rows[0][2] == "!(frame.interface_name == \\x22rpps:sweep\\x22)"
    assert rows[1][2] == "frame.interface_name == \\x22rpps:status\\x22"
    assert 'frame.interface_name == "rpps:sweep"' in (profile/"colorfilters").read_text()
