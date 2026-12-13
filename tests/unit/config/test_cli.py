"""The command line: listing, showing a definition, receiving a capture"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import rpps as rp
from rpps import cli
from support.signals import shaped


def test_ls_and_show(capsys):
    assert cli.main(["ls", "crc"]) == 0
    assert "crc32_mpeg2" in capsys.readouterr().out
    assert cli.main(["show", "fec/block/rs/204_188"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# ") and "(loader: block)" in out and '"base"' not in out
    assert cli.main(["show", "fec/block/bch/dvbs2_1_2"]) == 0
    assert capsys.readouterr().out.startswith("# a variant in ") # (a row of bch/dvbs2_normal, not a file)
    assert cli.main(["show", "nope/x"]) == 1

def test_trace_reads_a_capture_as_rx_does(tmp_path, capsys):
    """A rate with a suffix, a format by the file's name"""
    f = tmp_path / "noise.cs16"
    np.random.default_rng(2).integers(-1000, 1000, 2*4096).astype(np.int16).tofile(f)
    assert cli.main(["trace", "dvbs/qpsk_3_4", str(f), "--fs", "4M"]) == 0
    assert capsys.readouterr().out
    assert cli.main(["trace", "dvbs/qpsk_3_4", str(f)]) == 1
    assert "--fs" in capsys.readouterr().err

@pytest.mark.slow
def test_rx_decodes_a_capture(tmp_path, capsys):
    p = rp.profile.load("dvbs2/normal")
    t = rp.profile.table("dvbs2/modcod")
    frames = [{"modcod": 4, "pilots": 1}]*3
    data = np.random.default_rng(1).integers(0, 2, sum(t.row({**f, "short": 0})["kbch"] - 80 for f in frames)).astype(bool)
    o = p.tx()(rp.Data(data, Fs=1e6, sps=1, flush=True), fields=frames)
    pad = np.zeros(3000, np.complex64)
    (np.concatenate((pad, o.data, pad))*np.exp(0.7j)).astype(np.complex64).tofile(tmp_path/"cap.cf32")
    assert cli.main(["rx", "dvbs2/normal", str(tmp_path/"cap.cf32"), "--fs", str(o.Fs), "--out", str(tmp_path/"out.bin")]) == 0
    got = np.unpackbits(np.fromfile(tmp_path/"out.bin", np.uint8)).astype(bool)
    assert np.array_equal(got[:len(data)], data)

@pytest.mark.kernels
def test_solve_names_a_prbs_in_a_bit_file(tmp_path, capsys):
    from rpps.cli import main
    rng = np.random.default_rng(0)
    s = list(rng.integers(0, 2, 23))
    while len(s) < 30000:
        s.append(s[-23] ^ s[-18])
    path = tmp_path / "bits.npy"
    np.save(path, np.array(s, np.uint8))
    assert main(["identify", str(path)]) == 0
    got = capsys.readouterr()
    assert "PRBS23" in got.out and "scrambler-additive" in got.out and "additive scrambler" in got.err

def test_bits_are_written_as_they_come(tmp_path):
    from rpps.cli.streams import _BitFile
    bits = np.random.default_rng(3).integers(0, 2, 1000).astype(bool)
    f = _BitFile(tmp_path/"b.bin")
    for a, b in ((0, 3), (3, 3), (3, 502), (502, 1000)):
        f.add(bits[a:b])
    assert (tmp_path/"b.bin").stat().st_size == 125 and f.count == 1000 # (there before the end)
    f.close()
    assert (tmp_path/"b.bin").read_bytes() == np.packbits(bits).tobytes()

def ble(tmp_path):
    (tmp_path/"in.bin").write_bytes(bytes(range(60)))
    assert cli.main(["tx", "ble/adv", str(tmp_path/"ble.cf32"), "--rate", "1e6", "--in", str(tmp_path/"in.bin"),
                     "--packet", "20", "--field", "type=2"]) == 0
    np.save(tmp_path/"ble.npy", np.fromfile(tmp_path/"ble.cf32", np.complex64))
    return str(tmp_path/"ble.npy")

def test_rx_stopped_keeps_what_it_got(tmp_path, capsys, monkeypatch):
    f = ble(tmp_path)
    blocks = rp.source.Memory._samples
    def cut(self, count):
        yield from blocks(self, count)
        raise KeyboardInterrupt
    monkeypatch.setattr(rp.source.Memory, "_samples", cut)
    assert cli.main(["rx", "ble/adv", f, "--fs", "4e6", "--block", "4096", "--out", str(tmp_path/"out.bin")]) == 130
    got = capsys.readouterr()
    assert "stopped" in got.err and "wrote" in got.out and (tmp_path/"out.bin").stat().st_size > 0

def test_rx_status_and_npy(tmp_path, capsys):
    assert cli.main(["rx", "ble/adv", ble(tmp_path), "--fs", "4e6", "--status"]) == 0
    err = capsys.readouterr().err
    assert "s of samples" in err and "messages" in err and "failed checks" in err

def test_survey_reads_npy_and_needs_fs(tmp_path, capsys):
    f = ble(tmp_path)
    assert cli.main(["survey", f, "--fs", "4e6"]) == 0
    assert "signals" in capsys.readouterr().out
    assert cli.main(["survey", f]) == 1 and "give --fs" in capsys.readouterr().err

def test_tx_writes_what_rx_receives(tmp_path, capsys):
    """BLE advertising packets out of `rpps tx`, back through the profile"""
    payload = bytes(range(60))
    (tmp_path/"in.bin").write_bytes(payload)
    assert cli.main(["tx", "ble/adv", str(tmp_path/"ble.cf32"), "--rate", "1e6", "--in", str(tmp_path/"in.bin"),
                     "--packet", "20", "--field", "type=2"]) == 0
    assert "samples at 4 MHz" in capsys.readouterr().out
    x = np.fromfile(tmp_path/"ble.cf32", np.complex64)
    p = rp.profile.load("ble/adv")
    outs = p.rx()(rp.Data(x, Fs=4e6, sps=4, flush=True)) # one per packet (gap_s apart, the first after one too)
    bits = [np.asarray(o.data) < 0 if np.asarray(o.data).dtype.kind == "f" else np.asarray(o.data).astype(bool) for o in outs]
    got = np.packbits(np.concatenate(bits)).tobytes()
    assert got == payload

def test_rx_gives_the_branch_asked_for(tmp_path, capsys):
    """A profile that branches (lte/downlink): --branch picks whose bits go out"""
    from support.gridref import lte
    sib = np.random.default_rng(2).integers(0, 2, 224).astype(np.uint8)
    x = lte.tx.channel(lte.tx.downlink(pci=10, ports=1, n_rb=6, frames=4, sib=sib), delay=700, snr_db=20)
    x.tofile(tmp_path/"lte.cf32")
    assert cli.main(["rx", "lte/downlink", str(tmp_path/"lte.cf32"), "--fs", "1.92e6", "--param", "n_rb=6", "--branch", "pdsch",
                     "--out", str(tmp_path/"sib.bin")]) == 0
    assert (tmp_path/"sib.bin").read_bytes() == np.packbits(np.tile(sib, 2)).tobytes() # Frames 0 and 2
    with pytest.raises(SystemExit, match="no branch"):
        cli.main(["rx", "lte/downlink", str(tmp_path/"lte.cf32"), "--fs", "1.92e6", "--param", "n_rb=6", "--branch", "nope"])

def test_rx_prints_the_messages(tmp_path, capsys):
    """--messages: every frame decoded, a JSON line each (the MIB, the CFI, the DCI, SIB1 of an LTE cell)"""
    import json
    from support.gridref import lte
    sib = np.random.default_rng(2).integers(0, 2, 224).astype(np.uint8)
    x = lte.tx.channel(lte.tx.downlink(pci=10, ports=1, n_rb=6, frames=4, sib=sib), delay=700, snr_db=20)
    x.tofile(tmp_path/"lte.cf32")
    assert cli.main(["rx", "lte/downlink", str(tmp_path/"lte.cf32"), "--fs", "1.92e6", "--param", "n_rb=6", "--messages"]) == 0
    lines = [json.loads(ln) for ln in capsys.readouterr().out.splitlines()]
    kinds = {m["kind"] for m in lines}
    assert {"pbch", "cfi", "pdcch", "pdsch"} <= kinds
    sib1 = [m for m in lines if m["kind"] == "pdsch" and m["crc_ok"]]
    assert sib1 and all(m["payload"] == np.packbits(sib).tobytes().hex() for m in sib1)

def test_rx_only_the_kinds_asked_for(tmp_path, capsys):
    import json
    from support.gridref import lte
    x = lte.tx.channel(lte.tx.downlink(pci=10, ports=1, n_rb=6, frames=4), delay=700, snr_db=20)
    x.tofile(tmp_path/"lte.cf32")
    assert cli.main(["rx", "lte/downlink", str(tmp_path/"lte.cf32"), "--fs", "1.92e6", "--param", "n_rb=6", "--messages",
                     "--kinds", "pbch,cfi"]) == 0
    kinds = {json.loads(ln)["kind"] for ln in capsys.readouterr().out.splitlines()}
    assert kinds == {"pbch", "cfi"}

def test_fmt_takes_out_a_base_the_folder_says(tmp_path, capsys):
    d = tmp_path / "fec" / "block" / "rs"
    d.mkdir(parents=True)
    (d / "a.json").write_text(json.dumps({"base": "block", "type": "rs", "comment": "x", "n": 15, "k": 11, "m": 4}))
    (d / "b.json").write_text(json.dumps({"base": "conv", "comment": "in the wrong folder"}))
    assert cli.main(["fmt", str(tmp_path)]) == 1
    assert "base" not in json.loads((d / "a.json").read_text())
    assert "folder says 'block'" in capsys.readouterr().err and "base" in json.loads((d / "b.json").read_text())

def test_fmt_takes_one_file(tmp_path, capsys):
    d = tmp_path / "crc"
    d.mkdir()
    (d / "a.json").write_text('{"type":"crc","comment":"x","width":8,"poly":"0x07"}')
    (d / "b.json").write_text('{"type":"crc","comment":"y","width":8,"poly":"0x07"}')
    assert cli.main(["fmt", "--check", str(d / "a.json")]) == 1 and "a.json" in capsys.readouterr().out
    assert cli.main(["fmt", str(d / "a.json")]) == 0
    assert (d / "a.json").read_text().startswith('{\n  "type"') and (d / "b.json").read_text().startswith('{"type"') # (the other is left)

def test_ls_tags_and_abstract_parents_and_steps(capsys):
    assert cli.main(["ls", "--tags"]) == 0
    out = capsys.readouterr().out
    tag = next(iter(rp.tags()))
    assert tag in out
    assert cli.main(["ls", "--tag", "dvb-s2"]) == 0
    assert "dvbs2" in capsys.readouterr().out
    assert cli.main(["ls", "crc", "--all"]) == 0
    assert "crc32_mpeg2" in capsys.readouterr().out
    assert cli.main(["steps"]) == 0
    out = capsys.readouterr().out
    assert "Step kinds" in out and "timing" in out

def test_survey_and_profile_a_capture(tmp_path, capsys):
    """A carrier in noise: survey lists it, profile writes one JSON line for it"""
    rng = np.random.default_rng(0)
    x, _ = shaped(rng, [1, 1j, -1, -1j], 2**15, 4, snr_db=20.0)
    x.tofile(tmp_path/"cap.cf32")
    args = [str(tmp_path/"cap.cf32"), "--fs", "1e6"]
    assert cli.main(["survey", *args]) == 0
    out = capsys.readouterr().out
    assert "1 signals" in out and "MS/s" in out
    assert cli.main(["identify", *args, "--signals", "0", "--seconds", "0.065536", "--no-blind", "--json", str(tmp_path/"p.jsonl")]) == 0
    lines = (tmp_path/"p.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["file"].endswith("cap.cf32")
    got = capsys.readouterr()
    assert "signal 0:" in got.out and "read" in got.err and "done" not in got.err

def test_identify_out_takes_a_sigmf_stem_and_skips_what_it_wrote(tmp_path, capsys):
    """A SigMF recording named by its stem (cap.sigmf: no such file, its -data and -meta beside): --out keys its run on
    the data file read, and a rerun skips the signals written"""
    import rpps as rp
    rng = np.random.default_rng(0)
    x, _ = shaped(rng, [1, 1j, -1, -1j], 2**15, 4, snr_db=20.0)
    with rp.source.Sink("cf32", str(tmp_path/"cap.sigmf"), Fs=1e6, cf=915e6) as sink:
        rp.Data(x.astype(np.complex64), Fs=1e6) >> sink
    args = ["identify", str(tmp_path/"cap.sigmf"), "--signals", "0", "--seconds", "0.065536", "--no-blind", "--quiet",
            "--out", str(tmp_path/"out")]
    assert cli.main(args) == 0
    assert (tmp_path/"out"/"signal_0.json").exists()
    capsys.readouterr()
    assert cli.main(args) == 0
    assert "already in" in capsys.readouterr().out

@pytest.mark.parametrize("fmt", ["bytes", "bits"])
def test_solve_reads_packed_and_unpacked_bit_files(fmt, tmp_path, capsys):
    bits = np.random.default_rng(1).integers(0, 2, 8000).astype(np.uint8)
    path = tmp_path/"x.bin"
    path.write_bytes((np.packbits(bits) if fmt == "bytes" else bits).tobytes())
    assert cli.main(["identify", str(path), "--format", fmt]) == 0
    out = capsys.readouterr().out
    assert "8000 bits" in out and "nothing found" in out

def test_solve_takes_symbols(tmp_path, capsys):
    """Complex symbols with no frame structure are sliced to bits"""
    rng = np.random.default_rng(2)
    sym = rp.symbol.load("qpsk").points[rng.integers(0, 4, 4000)]
    np.save(tmp_path/"sym.npy", sym)
    assert cli.main(["identify", str(tmp_path/"sym.npy"), "--as", "bits"]) == 0
    out = capsys.readouterr().out
    assert "4000 symbols: no frame structure" in out and "8000 bits" in out

@pytest.fixture
def generated(tmp_path, capsys):
    """`tools/gen_ldpc.py` on a small address table: the config directory it wrote into"""
    (tmp_path/"tables.hh").write_text("""struct DVB_S2_TABLE_B5
{
\tstatic const int M = 2;
\tstatic const int N = 8;
\tstatic const int K = 4;
\tstatic constexpr int DEG[] = {3, 2, 0};
\tstatic constexpr int LEN[] = {1, 1};
\tstatic constexpr int POS[] = {0, 1, 2, 3, 1};
};
""")
    out = tmp_path/"cfg"/"fec"/"block"/"ldpc"
    spec = importlib.util.spec_from_file_location("gen_ldpc", Path(__file__).parents[3]/"tools"/"gen_ldpc.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    assert gen.main([str(tmp_path/"tables.hh"), "B5", "--out", str(out)]) == 0
    assert "dvbs2_64800_3_5 rows 2 k 4" in capsys.readouterr().out
    return tmp_path/"cfg"

def test_gen_ldpc_turns_address_tables_into_definitions(generated):
    obj = json.loads((generated/"fec"/"block"/"ldpc"/"dvbs2_64800_3_5.json").read_text())
    assert (obj["n"], obj["k"], obj["group"], obj["table"]) == (8, 4, 2, [[0, 1, 2], [3, 1]])

def test_a_generated_ldpc_definition_loads(generated, config_layer):
    config_layer(generated)
    code = rp.code.load("block/ldpc/dvbs2_64800_3_5")
    word = np.asarray(code.encoder.encode(np.array([1, 0, 1, 1], bool))).astype(bool)
    assert len(word) == 8 and word[:4].tolist() == [True, False, True, True]

def qpsk_capture(tmp_path):
    x, _ = shaped(np.random.default_rng(4), [1, 1j, -1, -1j], 2**14, 4, snr_db=20.0)
    np.save(tmp_path/"q.npy", x)
    return str(tmp_path/"q.npy")

def test_survey_writes_json_and_watches(tmp_path, capsys):
    f = qpsk_capture(tmp_path)
    assert cli.main(["survey", f, "--fs", "1e6", "--no-baud", "--pfa", "1e-4", "--json", str(tmp_path/"s.jsonl")]) == 0
    row = json.loads((tmp_path/"s.jsonl").read_text().splitlines()[0])
    assert row["width"] > 0 and row["baud"] is None
    capsys.readouterr()
    assert cli.main(["survey", f, "--fs", "1e6", "--watch"]) == 0
    got = capsys.readouterr().out.splitlines()
    assert len(got) >= 2 and " s " in got[1] # (not a terminal: each signal as it first appears)

def test_the_commands_take_their_definitions_options(tmp_path, capsys, config_layer):
    f = qpsk_capture(tmp_path)
    assert cli.main(["survey", f, "--fs", "1e6", "--only"]) == 1
    assert "--only takes" in capsys.readouterr().err
    (tmp_path/"mine"/"fec"/"conv").mkdir(parents=True)
    assert cli.main(["survey", f, "--fs", "1e6", "--config", str(tmp_path/"mine"), "--effort", "balanced"]) == 0

@pytest.mark.kernels
def test_identify_and_solve_write_tables_and_json(tmp_path, capsys):
    rng = np.random.default_rng(5)
    syms = np.exp(1j*(np.pi/4 + np.pi/2*rng.integers(0, 4, 8000))).astype(np.complex64)
    np.save(tmp_path/"s.npy", syms)
    assert cli.main(["identify", str(tmp_path/"s.npy"), "--quiet", "--json", str(tmp_path/"i.jsonl")]) == 0
    assert "no code found" in capsys.readouterr().out and not json.loads((tmp_path/"i.jsonl").read_text())["found"]
    s = list(rng.integers(0, 2, 23))
    while len(s) < 30000:
        s.append(s[-23] ^ s[-18])
    np.save(tmp_path/"b.npy", np.array(s, np.uint8))
    assert cli.main(["identify", str(tmp_path/"b.npy"), "--quiet", "--max-taps", "2", "--json", str(tmp_path/"v.jsonl")]) == 0
    out = capsys.readouterr()
    assert "layer kind" in " ".join(out.out.split()) and not out.err
    assert json.loads((tmp_path/"v.jsonl").read_text())["layers"][0]["name"].startswith("PRBS23")

def test_tx_status(tmp_path, capsys):
    (tmp_path/"in.bin").write_bytes(bytes(40))
    assert cli.main(["tx", "ble/adv", str(tmp_path/"b.cf32"), "--rate", "1e6", "--in", str(tmp_path/"in.bin"), "--packet", "20",
                     "--field", "type=2", "--status"]) == 0
    assert "40 bytes in" in capsys.readouterr().err

def test_profile_captures_from_a_radio(monkeypatch, capsys):
    x, _ = shaped(np.random.default_rng(6), [1, 1j, -1, -1j], 2**16, 4, snr_db=20.0)
    asked = []
    def device(driver, cf, Fs, rx_gain, lo_offset=None):
        asked.append((driver, cf, Fs, rx_gain))
        return rp.source.Memory(x, Fs=Fs, cf=cf)
    monkeypatch.setattr(rp.source, "Device", device)
    from rpps.cli import common
    monkeypatch.setattr(common, "_radio", lambda args, want=None: args.device) # (the radio as pysdrlib's options open it)
    assert cli.main(["identify", "--device", "hackrf", "--fs", "1e6", "--cf", "1e9", "--capture", "0.1", "--no-blind",
                     "--quiet", "--jobs", "1"]) == 0
    assert asked == [("hackrf", 1e9, 1e6, None)] and "0.1 s captured" in capsys.readouterr().out

@pytest.mark.parametrize("argv", [["survey", "--device", "host/hackrf", "--fs", "1M"],
                                  ["tx", "ax25/afsk1200", "--device", "host/hackrf", "--cf", "100M", "--rate", "1200", "--random", "16",
                                   "--packet", "8"]])
def test_a_radio_that_cannot_be_opened_is_said(argv, capsys, monkeypatch):
    pysdrlib = pytest.importorskip("pysdrlib")
    def refuse(self, **kw):
        raise pysdrlib.err.ProtocolError("update the server")
    monkeypatch.setattr(pysdrlib.options.Request, "open", refuse)
    assert cli.main(argv) == 1
    assert capsys.readouterr().err.strip() == "host/hackrf: update the server"

def test_servers_are_where_star_picks_its_radio(capsys, monkeypatch):
    pysdrlib = pytest.importorskip("pysdrlib")
    asked = []
    def refuse(self, **kw):
        asked.append(kw.get("servers"))
        raise pysdrlib.err.NoDevice("none there")
    monkeypatch.setattr(pysdrlib.options.Request, "open", refuse)
    run = ["survey", "--fs", "1M", "--servers", "a,b:5556", "--device"]
    assert cli.main(run + ["*/"]) == 1 and asked == ["a,b:5556"]
    assert capsys.readouterr().err.strip() == "*/: none there"
    assert cli.main(run + ["sim"]) == 1 and len(asked) == 1
    assert "--servers: with --device */" in capsys.readouterr().err

def test_identify_refuses_what_its_input_does_not_take(tmp_path, capsys):
    np.save(tmp_path/"b.npy", np.zeros(100, np.uint8))
    assert cli.main(["identify", str(tmp_path/"b.npy"), "--table"]) == 1
    assert "--table not for bits" in capsys.readouterr().err
    assert cli.main(["identify", "--as", "symbols"]) == 1

@pytest.mark.parametrize("fmt", ["cf32", "ci16"])
def test_identify_reads_symbols_in_any_sample_format(fmt, tmp_path, capsys):
    sym = rp.symbol.load("qpsk").points[np.random.default_rng(2).integers(0, 4, 4000)].astype(np.complex64)
    raw = sym if fmt == "cf32" else np.round(np.stack((sym.real, sym.imag), axis=1)*16384).astype(np.int16)
    raw.tofile(tmp_path/"sym.raw")
    assert cli.main(["identify", str(tmp_path/"sym.raw"), "--fmt", fmt, "--quiet"]) == 0
    got = capsys.readouterr()
    assert "4000 symbols: no code found" in got.out and "read as symbols" in got.err
    assert cli.main(["identify", str(tmp_path/"sym.raw"), "--fmt", fmt, "--as", "bits", "--quiet"]) == 0
    assert "4000 symbols: no frame structure" in capsys.readouterr().out

def test_record_is_pysdrlibs_record(tmp_path, capsys):
    pytest.importorskip("pysdrlib")
    assert cli.main(["record", "sim", "--freq", "100M", "--rate", "2M", "-n", "10k", "--gain", "20dB",
                     "--description", "a test", "-o", str(tmp_path/"r.sigmf")]) == 0
    src = rp.source.SigMF(tmp_path/"r.sigmf")
    assert (src.Fs, src.cf, len(src), src.meta.description) == (2e6, 100e6, 10000, "a test")
    src.close()

def test_bursts_lists_the_groups_of_a_capture(tmp_path, capsys):
    """rpps bursts: the inventory line, then each group and what the trial made of it"""
    import rpps as rp
    from support.bursts import scene
    x, Fs, _ = scene(np.random.default_rng(1), seconds=0.6, snr_db=0.0, lora=False)
    with rp.source.Sink("cf32", str(tmp_path/"cap.sigmf"), Fs=Fs, cf=915e6) as sink:
        rp.Data(x, Fs=Fs) >> sink
    assert cli.main(["bursts", str(tmp_path/"cap.sigmf"), "--json", str(tmp_path/"b.jsonl")]) == 0
    out = capsys.readouterr().out
    assert "bursts in" in out and "on-off keying" in out and "qpsk at 49." in out
    assert (tmp_path/"b.jsonl").read_text().count("\n") >= 2
    assert cli.main(["bursts", str(tmp_path/"cap.sigmf"), "--no-trial", "--list"]) == 0
    assert " ms  " in capsys.readouterr().out

def test_bursts_from_a_radio_needs_seconds(capsys):
    assert cli.main(["bursts", "--device", "tcpiq://:1", "--fs", "1M"]) == 1
