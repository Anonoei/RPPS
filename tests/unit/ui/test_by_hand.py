"""What the page gives to take a signal apart by hand: the slicer, spans erased, a table of bits with fields named, and
the generator (rpps.ui.plots, workbench, generator)"""
import asyncio
import json

import numpy as np
import pytest

import rpps as rp
from rpps.errors import ConfigError
from rpps.ui import settings
from rpps.ui.generator import Generator, payload
from rpps.ui.work import Work
from rpps.ui.workbench import Workbench

FS, SPS, N = 250e3, 25, 400

@pytest.fixture
def keyed(tmp_path):
    """2-FSK, 20 kHz either side, 10 kBd, in noise, with quiet before and after: its bits, and the file of it"""
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 2, N)
    ph = 2*np.pi*np.cumsum(np.repeat(np.where(bits, 1, -1)*20e3, SPS))/FS
    x = 0.5*np.exp(1j*ph) + 0.02*(rng.standard_normal(len(ph)) + 1j*rng.standard_normal(len(ph)))
    path = tmp_path/"fsk.cf32"
    x.astype(np.complex64).tofile(path)
    return bits, path

def agree(got, bits):
    m = min(len(got), len(bits)) - 3
    return max((got[j:j + m] == bits[:m]).mean() for j in range(4))

def test_the_slicer_of_a_complex_signal_reads_its_frequency(keyed):
    bits, path = keyed
    with Workbench(path, fs=FS, sps=SPS) as w:
        head, data = w.view(0, "slicer", 0, 4000, opts={})
        assert head["modes"] == ["amplitude", "frequency", "phase", "differential"] and head["mode"] == "frequency"
        n = head["count"]
        trace, read = np.frombuffer(data[:4*n], np.float32), np.frombuffer(data[4*n:], np.uint8)
        assert len(read) == head["bits"] and head["opening"] > 0.8
        assert abs(np.median(trace[trace > 0]) - 20e3) < 1e3
        assert agree(read, bits) == 1.0
        # the instants and the threshold said are the ones used
        head2, _ = w.view(0, "slicer", 0, 4000, opts={"mode": "frequency", "sps": 25, "offset": 12, "threshold": 5e3})
        assert (head2["offset"], head2["threshold"], head2["sps"]) == (12, 5e3, 25)
        head3, _ = w.view(0, "slicer", 0, 4000, opts={"mode": "amplitude"})
        assert head3["mode"] == "amplitude"

def test_the_grid_keeps_its_place_as_the_window_moves(keyed):
    _, path = keyed
    with Workbench(path, fs=FS, sps=SPS) as w:
        first, _ = w.view(0, "slicer", 0, 4000, opts={"mode": "frequency", "offset": 12.5})
        later, _ = w.view(0, "slicer", 1000, 4000, opts={"mode": "frequency", "offset": first["offset"]})
        assert (later["offset"] - first["offset"]) % SPS == 0 and later["offset"] >= 1000

def test_demodulate_then_slice_gives_the_bits_as_steps(keyed):
    bits, path = keyed
    with Workbench(path, fs=FS, sps=SPS) as w:
        with pytest.raises(ValueError, match="amplitude, frequency or differential"):
            w.slice(0, SPS, 12, 0)
        with pytest.raises(ValueError, match="amplitude or frequency"):
            w.demodulate(0, "phase")
        w.demodulate(0, "frequency")
        assert w.steps[0]["wave"] == "fm" and w.steps[0]["h"] == pytest.approx(40e3/(FS/SPS), rel=0.05)
        head, data = w.view(1, "slicer", 0, 10000, opts={})
        assert head["modes"] == ["real"]
        said = w.slice(1, head["sps"], head["offset"] % head["sps"], head["threshold"])
        assert "sliced" in said and w.steps[0]["wave"] == "fm" and w.steps[-2]["method"] == "fixed" and w.steps[-1]["symbol"] == "constellation"
        assert w.layers[-1]["rep"] == "bits" and agree(w.layers[-1]["data"], bits) == 1.0
        w.undo()
        assert [s.get("wave") for s in w.steps] == ["fm"]

def test_slicing_complex_samples_demodulates_first(keyed):
    bits, path = keyed
    with Workbench(path, fs=FS, sps=SPS) as w:
        head, _ = w.view(0, "slicer", 0, 10000, opts={"mode": "frequency"})
        said = w.slice(0, head["sps"], head["offset"] % head["sps"], head["threshold"], "frequency")
        assert "sliced" in said and [list(s)[0] for s in w.steps][:1] + [list(s)[0] for s in w.steps][-2:] == ["wave", "sync", "symbol"] and w.steps[0]["wave"] == "fm"
        assert w.layers[-1]["rep"] == "bits" and agree(w.layers[-1]["data"], bits) == 1.0
        w.undo()
        assert w.steps == []

def test_dpsk_is_sliced_as_the_change_of_phase_a_bit(tmp_path):
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, 300)
    x = np.repeat(np.exp(1j*np.cumsum(np.where(bits, np.pi, 0.0))), 8)*np.exp(2j*np.pi*0.013*np.arange(2400) + 1j)
    x = np.convolve(x, np.ones(3)/3, "same") + 0.03*(rng.standard_normal(2400) + 1j*rng.standard_normal(2400))
    x.astype(np.complex64).tofile(tmp_path/"d.cf32")
    with Workbench(tmp_path/"d.cf32", fs=80e3, sps=8) as w:
        head, _ = w.view(0, "slicer", 0, 2400, opts={"mode": "differential"})
        assert head["mode"] == "differential" and head["threshold"] == 0.0 and head["opening"] > 0.8
        said = w.slice(0, 8, head["offset"] % 8, 0.0, "differential")
        assert "against the one before" in said and [list(s)[0] for s in w.steps] == ["sync", "symbol", "symbol", "symbol"]
        got = w.layers[-1]["data"]
        assert w.layers[-1]["rep"] == "bits" and max(agree(got, bits), agree(1 - got, bits)) > 0.97 # (a held phase is a 1)
        w.undo()
        assert w.steps == []

def test_amplitude_demodulates_too(tmp_path):
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, 200)
    x = (np.repeat(np.where(bits, 1.0, 0.3), 20)*np.exp(2j*np.pi*0.01*np.arange(4000))).astype(np.complex64)
    x.tofile(tmp_path/"ook.cf32")
    with Workbench(tmp_path/"ook.cf32", fs=100e3, sps=20) as w:
        assert w.view(0, "slicer", 0, 4000, opts={})[0]["mode"] == "amplitude"
        w.demodulate(0, "amplitude")
        assert w.steps == [{"wave": "am"}]

def test_spans_erased_are_steps_that_join_and_undo(keyed):
    _, path = keyed
    with Workbench(path, fs=FS, sps=SPS) as w:
        n = len(w.layers[0]["data"])
        for bad in ([], [(5, 5)], [(-1, 4)]):
            with pytest.raises(ValueError):
                w.erase(0, bad)
        assert "muted 1 span" in w.erase(0, [(100, 200)])
        assert w.steps == [{"signal": "erase", "spans": [[100, 200]]}]
        assert not w.layers[1]["data"][100:200].any() and w.layers[1]["data"][200] != 0
        w.erase(0, [(150, 300), (1000, 1100)])                   # (those that touch are one span)
        assert w.steps[0]["spans"] == [[100, 300], [1000, 1100]]
        w.erase(0, [(0, 50)], delete=True)
        assert w.steps[1] == {"signal": "erase", "spans": [[0, 50]], "delete": True}   # (a delete after the mute there)
        assert len(w.layers[-1]["data"]) == n - 50
        w.erase(0, [(9000, None)], delete=True)
        assert w.steps[1]["spans"] == [[0, 50], [9000, None]] and len(w.layers[-1]["data"]) == 9000 - 50
        for _ in range(4):
            assert w.undo()
        assert w.steps == [] and not w.undo()

def test_erased_before_a_step_it_changes_what_the_step_reads(keyed):
    bits, path = keyed
    with Workbench(path, fs=FS, sps=SPS) as w:
        w.demodulate(0, "frequency")
        w.erase(0, [(0, 5*SPS)], delete=True)                    # (the first five bits, in front of the demodulator)
        assert [list(s)[0] for s in w.steps] == ["signal", "wave"]
        assert len(w.layers[1]["data"]) == len(w.layers[0]["data"]) - 5*SPS and w.layers[-1]["data"].dtype.kind == "f"

def test_erased_spans_stay_on_their_material_when_the_part_looked_at_moves(keyed):
    from rpps.analysis import Region
    bits, path = keyed
    with Workbench(path, fs=FS, sps=SPS) as w:
        w.erase(0, [(3000, 3500), (100, 200)])
        total = w.input.total
        t0 = 1000/FS
        w.cut(Region(None, None, t0, (total - 500)/FS)) # (the part now starts 1000 samples in)
        (step,) = w.steps
        assert step["spans"] == [[2000, 2500]] and w.input.start == 1000 # (the one at 100 is before the part: gone)
        w.cut(Region(None, None, 2600/FS, (total - 100)/FS))
        assert w.steps[0]["spans"] == [[400, 900]] and w.input.start == 2600
        w.undo()
        assert w.steps[0]["spans"] == [[2000, 2500]]

def test_the_table_is_the_bits_in_rows(tmp_path):
    bits = np.random.default_rng(1).integers(0, 2, 640).astype(np.uint8)
    bits.tofile(tmp_path/"b.bits")
    with Workbench(tmp_path/"b.bits", kind="bits", format="bits") as w:
        head, data = w.view(0, "table", 64, 128)
        assert (head["start"], head["count"]) == (64, 128)
        assert np.array_equal(np.unpackbits(np.frombuffer(data, np.uint8)), bits[64:192])

def frames(tmp_path, n=40):
    rng = np.random.default_rng(1)
    rows = [np.concatenate([[1, 0, 1, 0, 1, 0, 1, 0], np.unpackbits(np.array([i], np.uint8)), rng.integers(0, 2, 16)]) for i in range(n)]
    np.concatenate(rows).astype(np.uint8).tofile(tmp_path/"f.bits")
    return tmp_path/"f.bits"

def test_fields_named_become_a_header_step(tmp_path):
    with Workbench(frames(tmp_path), kind="bits", format="bits") as w:
        fields = [{"name": "sync", "start": 0, "bits": 8, "type": "constant"}, {"name": "seq", "start": 8, "bits": 8, "type": "counter"}]
        said = w.label(0, fields, 32)
        assert "sync (constant, bits 0 to 7)" in said and "seq (counter" in said
        step, = w.steps
        assert step["link"] == "header" and step["length"] == 32
        got = w.layers[-1]["messages"]
        assert [m["fields"] for m in got[:3]] == [{"sync": 170, "seq": i} for i in range(3)] and len(got) == 40
        w.undo()
        assert w.steps == []

@pytest.mark.parametrize("fields, why", [
    ([{"name": "a b", "start": 0, "bits": 8}], "not a name"),
    ([{"name": "a", "start": 0, "bits": 8}, {"name": "a", "start": 8, "bits": 8}], "two fields"),
    ([{"name": "a", "start": 0, "bits": 12}, {"name": "b", "start": 8, "bits": 8}], "overlap"),
    ([{"name": "a", "start": 30, "bits": 8}], "32 bits long"),
    ([{"name": "a", "start": 0, "bits": 8, "type": "nothing"}], "none of"),
    ([], "no field"),
])
def test_a_field_that_cannot_be_named_changes_nothing(tmp_path, fields, why):
    with Workbench(frames(tmp_path), kind="bits", format="bits") as w:
        with pytest.raises(ValueError, match=why):
            w.label(0, fields, 32)
        assert w.steps == []

def test_fields_are_named_on_frames_cut_out_in_place_of_the_step_that_cut_them(tmp_path):
    with Workbench(frames(tmp_path), kind="bits", format="bits") as w:
        w.add({"sync": "find_word", "word": "0xaa", "bits": 8, "length": 24, "keep": True, "message": {"kind": "frame", "bits": 32}})
        w.label(1, [{"name": "start", "start": 0, "bits": 8}, {"name": "n", "start": 8, "bits": 8}])
        assert "message" not in w.steps[0] and w.steps[1]["link"] == "header"
        assert w.layers[-1]["messages"][5]["fields"]["n"] == 5

def test_fields_are_suggested_from_what_changes_and_read_by_them(tmp_path):
    with Workbench(frames(tmp_path), kind="bits", format="bits") as w:
        got = w.suggest(0, 32)
        assert got["length"] == 32 and got["check"] is None
        # (the counter's top two bits never change in 40 frames: they read as constant, as `fields.map` says)
        assert [(f["type"], f["start"], f["bits"]) for f in got["fields"]] == [("constant", 0, 10), ("counter", 10, 6), ("data", 16, 16)]
        w.label(0, got["fields"], 32) # (what is suggested is what `label` takes)
        assert w.layers[-1]["messages"][3]["fields"]["counter_10"] == 3

def test_suggest_wants_frames(tmp_path):
    with Workbench(frames(tmp_path), kind="bits", format="bits") as w:
        with pytest.raises(ValueError, match="length of a frame"):
            w.suggest(0)

def test_picked_bits_are_a_check_or_not(tmp_path):
    rng = np.random.default_rng(2)
    rows = []
    for i in range(40):
        body = [0x21, 0xc4, 0x91, i, *rng.integers(0, 256, 2)]
        rows.append(np.unpackbits(np.array(body + [sum(body) & 255], np.uint8)))
    np.concatenate(rows).tofile(tmp_path/"c.bits")
    with Workbench(tmp_path/"c.bits", kind="bits", format="bits") as w:
        yes = w.check(0, 48, 8, 56)
        assert yes["found"] and "sum8" in yes["text"] and yes["covers"] == 0
        no = w.check(0, 16, 8, 56)
        assert not no["found"] and "not a CRC" in no["text"]

def test_fields_named_in_the_workbench_are_the_generators_to_set(tmp_path):
    rng = np.random.default_rng(3)
    rows = [np.concatenate([[1, 0, 1, 0, 1, 0, 1, 0], np.unpackbits(np.array([i], np.uint8)), rng.integers(0, 2, 16)]) for i in range(40)]
    ph = 2*np.pi*np.cumsum(np.repeat(np.where(np.concatenate(rows), 1, -1)*20e3, SPS))/FS
    (0.5*np.exp(1j*ph)).astype(np.complex64).tofile(tmp_path/"f.cf32")
    with Workbench(tmp_path/"f.cf32", fs=FS, sps=SPS, dest=tmp_path/"mine") as w:
        head, _ = w.view(0, "slicer", 0, 10000, opts={"mode": "frequency"})
        w.slice(0, head["sps"], head["offset"] % head["sps"], head["threshold"], "frequency")
        last = len(w.layers) - 1
        w.label(last, [{"name": "sync", "start": 0, "bits": 8, "type": "constant"}, {"name": "seq", "start": 8, "bits": 8, "type": "counter"}], 32)
        assert w.steps[-2] == {"code": "uncoded"} # (the demapped bits are channel bits: a link takes data bits)
        w.save("test/mine")
    rp.add_config_path(tmp_path/"mine")
    try:
        form = Generator(Work(tmp_path/"work")).form("test/mine")
    finally:
        rp._config.remove_config_path(tmp_path/"mine")
    assert [f["name"] for f in form["fields"]][:2] == ["sync", "seq"] and form["fields"][1]["bits"] == 8

# ---- the generator

@pytest.fixture
def made(tmp_path):
    work = Work(tmp_path/"work")
    return Generator(work), work

def test_payloads():
    assert payload("hex", "de ad:BE-ef") == bytes.fromhex("deadbeef") and payload("text", "hi") == b"hi"
    assert len(payload("random", "12")) == 12 and payload("random", "12", 1) == payload("random", "12", 1)
    for kind, text in (("hex", "abc"), ("hex", "zz"), ("what", "x"), ("random", "999999999")):
        with pytest.raises(ValueError):
            payload(kind, text)

def test_a_message_is_made_into_a_recording_the_workbench_opens(made):
    g, work = made
    form = g.form("zwave/r2")
    assert form["rate"] == 40000.0 and form["bursts"] and {"name": "src", "bits": 8} in form["fields"]
    name, said = g.make("zwave/r2", "40k", "text", "hello", {"src": "3", "dst": "0x2"}, repeat=2)
    assert name in work.captures() and "×2" in said and "5 bytes" in said
    with Workbench(work.capture(name)) as w:
        assert w.input.kind == "samples" and w.input.Fs == 320000.0
    x, Fs = g.made[name]
    a, _ = g.make("zwave/r2", "", "text", "hello", {"src": "3", "dst": "0x2"}, repeat=1)   # (the profile's rate, said nowhere)
    quiet = 2*int(round(settings.generator.GAP*Fs)) # (ahead of a recording's bursts and after them: once each)
    assert len(g.made[a][0])*2 - len(x) - quiet < len(x)//4
    # what the fields say is in the frame: a different source is a different signal
    b, _ = g.make("zwave/r2", "40k", "text", "hello", {"src": "4", "dst": "0x2"}, repeat=2)
    assert not np.array_equal(g.made[b][0], x)

def test_a_message_is_received_by_the_profile_that_made_it(made):
    g, _ = made
    name, _ = g.make("zwave/r2", "40k", "text", "hello there", {"src": 3})
    x, Fs = g.made[name]
    run = rp.profile.load("zwave/r2").rx()
    run(rp.Data(x, Fs=Fs, sps=8, flush=True))
    found = run.take_messages()
    assert found and found[0].fields["src"] == 3 and found[0].crc_ok is not False

def test_a_sweep_is_a_frame_for_each_value(made):
    g, work = made
    name, said = g.sweep("zwave/r2", "40k", "text", "hello", {"src": "edges"})
    assert "variants" in said and name in work.captures()
    with pytest.raises(ConfigError, match="no whole-number field 'nonsense'"):
        g.sweep("zwave/r2", "40k", "text", "hello", {"nonsense": "all"})

def test_a_recording_of_bursts_begins_and_ends_in_quiet(made):
    g, _ = made
    for name, _said in (g.make("zwave/r2", "40k", "text", "hello", repeat=2), g.sweep("zwave/r2", "40k", "text", "hello", {"src": "edges"})):
        x, Fs = g.made[name]
        quiet = int(round(settings.generator.GAP*Fs))
        assert not np.any(x[:quiet]) and not np.any(x[-quiet:]) and np.any(x)

def test_a_receive_front_end_takes_no_message(made, tmp_path):
    front = tmp_path/"mine"/"profile"/"test"/"front.json"
    front.parent.mkdir(parents=True)
    front.write_text(json.dumps({"params": {"sps": {"default": 4}}, "steps": [
        {"wave": "shape", "pulse": "rrc/0p35", "sps": 4}, {"sync": "timing"}]}))
    rp.add_config_path(tmp_path/"mine")
    try:
        for make in (lambda: made[0].form("test/front"), lambda: made[0].make("test/front", "10k", "text", "hello")):
            with pytest.raises(ValueError, match="no message to send"):
                make()
    finally:
        rp._config.remove_config_path(tmp_path/"mine")

def test_what_is_too_much_is_refused(made, monkeypatch):
    from rpps.ui import settings
    g, _ = made
    monkeypatch.setattr(settings.generator, "SECONDS", 0.001)
    with pytest.raises(ValueError, match="at most"):
        g.make("zwave/r2", "40k", "text", "hello")

def test_it_does_not_transmit_unless_told_to(made):
    g, _ = made
    name, _ = g.make("zwave/r2", "40k", "text", "hello")
    radio = {"device": "sim", "cf": 868e6, "gain": "0.1"}
    with pytest.raises(ValueError, match="--allow-tx"):
        g.send(name, radio)
    g.allow_tx = True
    with pytest.raises(ValueError, match="make it first"):
        g.send("never-made.sigmf", radio)
    with pytest.raises(ValueError, match="nothing is assumed"):
        g.send(name, {"device": "sim", "cf": None, "gain": None})

def test_what_is_made_goes_out_of_a_simulated_radio_where_it_may(made, tmp_path, monkeypatch):
    """Sent through pysdrlib's simulated transmitter, with what the page asked of the device"""
    pytest.importorskip("pysdrlib.air")
    from pysdrlib.air import Air
    from pysdrlib.sim import Sim
    g, _ = made
    g.allow_tx = True
    name, _ = g.make("zwave/r2", "40k", "text", "hello", {"src": 3})
    x, Fs = g.made[name]
    air = Air("rpps", directory=str(tmp_path))
    seen, real = {}, rp.source.DeviceSink
    def sink(device, **kw):
        seen.update(device=device, **kw)
        return real(Sim(transmit=True, air=air, realtime=False), **{k: v for k, v in kw.items() if k != "tx_gain"})
    monkeypatch.setattr(rp.source, "DeviceSink", sink)
    said = g.send(name, {"device": "sim", "cf": 868.3e6, "gain": "0.1"}, 2)
    assert said == f"sent {name} ×2 on sim at 868.3 MHz"
    assert (seen["device"], seen["cf"], seen["Fs"], seen["tx_gain"], seen["bursts"]) == ("sim", 868.3e6, Fs, "0.1", True)
    with pytest.raises(ValueError, match="at most"):
        g.send(name, {"device": "sim", "cf": 868.3e6, "gain": "0.1"}, 10**6)

def test_the_socket_makes_and_refuses(tmp_path):
    pytest.importorskip("websockets")
    from websockets.asyncio.client import connect
    from rpps.ui.server import Server

    async def run():
        async with Server(port=0, work=tmp_path/"work") as s, connect(f"ws://127.0.0.1:{s.port}/ws", max_size=None) as ws:
            async def read(view):
                async with asyncio.timeout(60):
                    while True:
                        got = await ws.recv()
                        if not isinstance(got, bytes) and json.loads(got)["view"] == view:
                            return json.loads(got)
            async def say(**msg):
                await ws.send(json.dumps(msg))
            state = await read("generator")
            assert state["type"] == "state" and state["tx"] is False and "zwave/r2" in state["profiles"]
            await say(type="gen_form", profile="zwave/r2")
            assert (await read("generator"))["rate"] == 40000.0
            await say(type="gen_make", profile="zwave/r2", rate="40k", kind="text", data="hi", fields={"src": "3"}, repeat=1)
            made = await read("generator")
            assert made["type"] == "made" and made["name"].endswith(".sigmf")
            await say(type="gen_send", name=made["name"], device="sim", cf="868M", gain="0.1")
            refused = await read("generator")
            assert refused["type"] == "error" and "--allow-tx" in refused["text"]
            await say(type="gen_make", profile="zwave/r2", kind="hex", data="xyz")
            assert (await read("generator"))["type"] == "error"
    asyncio.run(run())

def test_a_profile_of_several_kinds_of_frame_makes_its_test_data(made):
    """No one message fills DMR's branches: the transmission its "loopback" says, which its receiver reads"""
    g, work = made
    assert g.form("dmr/burst")["branches"]
    with pytest.raises(ValueError, match="test data"):
        g.make("dmr/burst", "", "text", "hello")
    name, said = g.make("dmr/burst", "", "test", "", repeat=2)
    x, Fs = g.made[name]
    assert "test data of dmr/burst" in said and "×2" in said
    decoder = rp.profile.Decoder("dmr/burst", Fs)
    got = decoder.feed(x, flush=True)
    assert any(m.kind == "slot_type" and m.crc_ok is not False for m in got)
    with pytest.raises(ValueError, match="vary a message"):
        g.sweep("dmr/burst", "", "test", "", {"cc": "all"})

def test_test_data_over_the_pages_samples_is_cut_and_said(made, monkeypatch):
    g, _ = made
    monkeypatch.setattr(settings.generator, "SAMPLES", 4000)
    name, said = g.make("dmr/burst", "", "test", "")
    assert len(g.made[name][0]) <= 4000 and "the start of it" in said
