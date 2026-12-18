"""`rpps serve --settings` and `--install-service` (rpps.cli.service): a server's options in a file, and as a systemd unit"""
import shlex
import sys

import pytest

from rpps.cli import main, service


@pytest.fixture
def systemd(tmp_path, monkeypatch):
    """A machine with systemctl, whose user units go in tmp_path and which a user may write (no sudo)"""
    monkeypatch.setattr(service.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path/"cfg"))
    return tmp_path/"cfg"/"systemd"/"user"/"rpps.service"

def test_a_config_file_is_options_in_front_of_those_typed(tmp_path):
    f = tmp_path/"s.toml"
    f.write_text('path = "/srv/runs"\nhost = "0.0.0.0"\nport = 9000\nallow_tx = false\nwork = "w"\n')
    assert service.config_args(f) == ["/srv/runs", "--host", "0.0.0.0", "--port", "9000", "--work", "w"]
    assert service.config_args(f, positional=False)[0] == "--host"
    typed = ["serve", "--settings", str(f), "--port", "8000"]
    assert service.expand(typed) == ["serve", "/srv/runs", "--host", "0.0.0.0", "--port", "9000", "--work", "w", *typed[1:]]
    assert service.expand(["info"]) == ["info"] and service.expand(["serve", "--port", "1"]) == ["serve", "--port", "1"]

@pytest.mark.parametrize("text, why", [("host =", "TOML|Invalid|Expected"), ("user = true", "doesn't go in the file"),
                                       ("port = [1]", "takes one value")])
def test_a_config_file_that_is_wrong_says_so(tmp_path, text, why):
    f = tmp_path/"s.toml"
    f.write_text(text)
    with pytest.raises(ValueError, match=why):
        service.config_args(f)
    with pytest.raises(ValueError, match="no-such"):
        service.config_args(tmp_path/"no-such.toml")

def test_the_command_line_wins_over_the_file(tmp_path, monkeypatch):
    import rpps.ui.server as server
    f = tmp_path/"s.toml"
    f.write_text('port = 9000\nhost = "localhost"\npath = "from_file"\n')
    seen = []
    monkeypatch.setattr(server, "serve", lambda path, **kw: seen.append((path, kw["host"], kw["port"])))
    assert main(["serve", "--settings", str(f), "--port", "8000"]) == 0
    assert main(["serve", "typed", "--settings", str(f)]) == 0
    assert seen == [("from_file", "localhost", 8000), ("typed", "localhost", 9000)]

def test_a_config_file_with_an_option_serve_has_not_is_refused(tmp_path):
    f = tmp_path/"s.toml"
    f.write_text("workx = 1\n")
    with pytest.raises(SystemExit):
        main(["serve", "--settings", str(f)])

def test_a_config_file_that_cannot_be_read_is_said(tmp_path, capsys):
    assert main(["serve", "--settings", str(tmp_path/"none.toml")]) == 2
    assert "none.toml" in capsys.readouterr().err

def test_paths_are_made_full_and_the_install_options_left_out(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    got = service.options(["runs", "--work", "w", "--dest=d", "--host", "0.0.0.0", "--user", "--memory-max", "2G",
                           "--install-service", "--settings", "c.toml"], "runs")
    assert got == [str(tmp_path/"runs"), "--work", str(tmp_path/"w"), f"--dest={tmp_path/'d'}", "--host", "0.0.0.0",
                   "--settings", str(tmp_path/"c.toml")]

def test_the_unit_runs_the_server_from_home_with_a_memory_limit():
    text = service.unit(["/srv/runs", "--port", "9"], "ana", False, "/home/ana", "2G")
    lines = dict(l.split("=", 1) for l in text.splitlines() if "=" in l)
    assert shlex.split(lines["ExecStart"]) == [sys.executable, "-m", "rpps", "serve", "/srv/runs", "--port", "9"]
    assert (lines["WorkingDirectory"], lines["MemoryMax"], lines["User"], lines["WantedBy"]) == ("/home/ana", "2G", "ana", "multi-user.target")
    own = service.unit([], None, True, "/home/ana")
    assert "User=" not in own and "WantedBy=default.target" in own and "MemoryMax=" in own

def test_memory_limit_is_half_of_the_machines(tmp_path, monkeypatch):
    info = tmp_path/"meminfo"
    info.write_text("MemTotal:       8388608 kB\nMemFree: 1 kB\n")
    monkeypatch.setattr(service, "MEMINFO", info)
    assert service.memory_max() == "4096M"
    monkeypatch.setattr(service, "MEMINFO", tmp_path/"none")
    assert service.memory_max() == "50%"

def test_installing_a_user_service_writes_the_unit(systemd, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["serve", "runs", "--work", "w", "--install-service", "--user", "--memory-max", "3G"]) == 0
    text = systemd.read_text()
    assert shlex.join(["serve", str(tmp_path/"runs"), "--work", str(tmp_path/"w")]) in text and "--install-service" not in text and "MemoryMax=3G" in text
    said = capsys.readouterr().out
    assert "systemctl --user daemon-reload && systemctl --user enable --now rpps" in said and "enable-linger" in said

def test_a_service_told_to_transmit_on_the_network_does(systemd):
    assert main(["serve", "--host", "0.0.0.0", "--allow-tx", "--install-service", "--user"]) == 0
    assert "--host 0.0.0.0 --allow-tx" in systemd.read_text()

def test_install_options_alone_are_refused(capsys):
    assert main(["serve", "--user"]) == 1 and "--install-service" in capsys.readouterr().err

def test_without_systemd_it_says_so(monkeypatch, capsys):
    monkeypatch.setattr(service.shutil, "which", lambda name: None)
    assert main(["serve", "--install-service", "--user"]) == 1 and "no systemd" in capsys.readouterr().err

def test_the_unit_keeps_the_config_file_by_its_path_so_a_change_reaches_a_restart(systemd, tmp_path):
    f = tmp_path/"s.toml"
    f.write_text("port = 9000\n")
    assert main(["serve", "--settings", str(f), "--install-service", "--user"]) == 0
    assert shlex.join(["serve", "--settings", str(f)]) + "\n" in systemd.read_text() and "9000" not in systemd.read_text()

def test_a_server_can_use_only_the_directories_it_is_given(tmp_path, monkeypatch):
    """--config adds a directory, --no-shipped leaves the shipped ones out: for the page, and for the programs it starts"""
    import os

    import rpps.ui.server as server
    from rpps import _config
    from rpps._config import current
    (tmp_path/"mine").mkdir()
    monkeypatch.setattr(current, "_EXTRA", list(current._EXTRA))
    monkeypatch.setattr(current, "_SHIPPED", current._SHIPPED)
    monkeypatch.setenv("RPPS_CONFIG", "")
    monkeypatch.setenv("RPPS_CONFIG_SHIPPED", "1")
    seen = []
    monkeypatch.setattr(server, "serve", lambda path, **kw: seen.append(kw["dest"]))
    assert main(["serve", "--config", str(tmp_path/"mine"), "--no-shipped"]) == 0
    assert [str(r) for r in _config.roots()] == [str(tmp_path/"mine")]
    assert os.environ["RPPS_CONFIG"] == str(tmp_path/"mine") and os.environ["RPPS_CONFIG_SHIPPED"] == "0"
    assert str(seen[0]) == str(tmp_path/"mine") # (where the workbench saves: the first of them)

def test_a_config_file_may_list_directories(tmp_path):
    f = tmp_path/"s.toml"
    f.write_text('config = ["a", "b"]\nno_shipped = true\n')
    assert service.config_args(f) == ["--config=a", "--config=b", "--no-shipped"]

@pytest.mark.parametrize("command", [["ls"], ["show", "crc/crc16_x25"], ["check", "crc/crc16_x25"], ["graph", "crc/crc16_x25"], ["trace", "ais/vhf"], ["monitor"], ["serve"]])
def test_every_command_that_loads_definitions_takes_config_and_no_shipped(command):
    from rpps.cli import parser
    args = parser().parse_args([*command, "--config", "mine", "--no-shipped"] + (["--out", "x"] if command == ["monitor"] else []))
    assert args.config == ["mine"] and args.no_shipped
