"""The workbench (rpps.ui.workbench): a file of samples, symbols or bits taken apart into a profile, and its socket"""
import asyncio
import json
import time

import numpy as np
import pytest

import rpps as rp
from rpps.source import read_bits
from rpps.ui.source import read
from rpps.ui.workbench import Workbench, forms

DATA = np.random.default_rng(1).integers(0, 256, 188*30, dtype=np.uint8)

@pytest.fixture
def rs_file(tmp_path):
    coded = (rp.Data(DATA) * rp.load("fec/block/rs/204_188")).data
    bits = (rp.Data(coded) * rp.load("scramble/feedthrough/v35")).data
    np.packbits(bits).tofile(tmp_path/"rs.bin")
    return tmp_path/"rs.bin"

@pytest.mark.kernels
def test_search_apply_save_and_the_profile_receives(rs_file, tmp_path, config_layer):
    dest = tmp_path/"mine"
    with Workbench(rs_file, dest=dest) as w:
        _taken_apart(w, rs_file, dest, config_layer)

def _taken_apart(w, rs_file, dest, config_layer):
    found = w.search()
    assert [f["name"] for f in found] == ["feedthrough/v35", "rs/204_188"]
    w.apply(1)
    assert w.state()["layers"][-1]["words"] == {"words": 30, "failed": 0, "corrected": 0}
    assert np.array_equal(np.packbits(w.layers[-1]["data"]), DATA)
    files = w.save("mine/rs")
    assert files[-1] == dest/"profile"/"mine"/"rs.json"
    config_layer(dest)
    got = rp.profile.load("mine/rs").rx()(rp.Data(read_bits(rs_file).astype(bool), flush=True))
    assert np.array_equal(np.packbits(got.data), DATA)
    head, bits = w.view(2, "hex", 8, 16)
    assert head == {"layer": 2, "plot": "hex", "Fs": None, "start": 8, "count": 16, "total": len(DATA)*8} and bits == DATA[1:3].tobytes()
    w.remove(1)
    w.remove(0)
    assert len(w.layers) == 1 and w.found is None

def test_a_wrong_step_changes_nothing_and_code_of_its_own_is_refused(rs_file):
    with Workbench(rs_file) as w:
        _refused(w)

def _refused(w):
    for step in ({"code": "fec", "name": "rs/no_such"}, {"code": "class", "class": "os.system"},
                 {"code": "line", "name": "invert", "class": "x"}, {"sync": "timing"}, {"signal": "lowpass"}):
        with pytest.raises(Exception):
            w.add(step)
    assert w.steps == [] and len(w.layers) == 1
    with pytest.raises(ValueError, match="nowhere to save"):
        w.save("mine/x")

def test_bits_in_each_format(tmp_path):
    bits = np.array([1, 0, 1, 1, 0, 0, 0, 1], np.uint8)
    (tmp_path/"a.bits").write_bytes(bits.tobytes())
    (tmp_path/"a.bin").write_bytes(np.packbits(bits).tobytes())
    np.save(tmp_path/"a.npy", bits.astype(bool))
    for name in ("a.bits", "a.bin", "a.npy"):
        assert np.array_equal(read_bits(tmp_path/name), bits)
    np.save(tmp_path/"s.npy", np.ones(4, np.complex64))
    with pytest.raises(ValueError, match="symbols"):
        read_bits(tmp_path/"s.npy")

def test_forms_come_from_the_declared_keys():
    f = forms()
    assert not any("class" in kinds for kinds in f.values())
    assert f["sync"]["find_period"]["on"] == ["bits"] and f["wave"]["shape"]["on"] == ["samples"]
    assert f["wave"]["shape"]["pick"] == "pulse" and "rrc/0p35" in f["wave"]["shape"]["names"]
    assert "mat" in f["sync"]["timing"]["keys"]["method"]["choices"]
    assert "qpsk" in f["sync"]["carrier"]["keys"]["constellation"]["choices"]
    block = f["code"]["fec"]
    assert block["keys"]["name"]["required"] and "rs/204_188" in block["names"]
    for category, kinds in f.items(): # every key of every kind: there is nothing the page can't draw
        for kind, form in kinds.items():
            assert set(form["keys"]) - {"method", form["pick"]} == set(rp.profile.steps.step_keys(category, kind) or {}) - {"method", form["pick"]}
    json.dumps(f)

def test_steps_move_and_one_that_then_fails_says_so(rs_file, tmp_path):
    with Workbench(rs_file, dest=tmp_path/"mine") as w:
        w.add({"code": "scramble", "name": "feedthrough/v35"}, {"code": "fec", "name": "rs/204_188"})
        w.move(1, 0) # decoding before descrambling: every word fails
        assert [s["code"] for s in w.steps] == ["fec", "scramble"]
        assert w.state()["layers"][1]["words"]["failed"] == 30
        w.move(0, 1)
        assert w.state()["layers"][2]["words"]["failed"] == 0
        w.add({"link": "framing", "name": "hdlc"})
        w.move(2, 0) # bytes after packets: refused by the library, and the layer says so
        layers = w.state()["layers"]
        assert any(l["error"] for l in layers)
        with pytest.raises(ValueError, match="fails"):
            w.save("mine/x")
        w.remove(0)
        assert not any(l["error"] for l in w.state()["layers"])
        with pytest.raises(ValueError):
            w.move(0, 5)

@pytest.mark.kernels
def test_over_the_socket_a_file_is_sent_and_taken_apart(rs_file, tmp_path):
    pytest.importorskip("websockets")
    from websockets.asyncio.client import connect

    from rpps.ui.server import Server

    async def run():
        async with Server(port=0, dest=tmp_path/"mine") as s, connect(f"ws://127.0.0.1:{s.port}/ws", max_size=None) as ws:
            async def read():
                async with asyncio.timeout(60):
                    while True:
                        got = await ws.recv()
                        got = got if isinstance(got, bytes) else json.loads(got)
                        if isinstance(got, bytes) or got["view"] == "workbench" and got["type"] not in ("busy", "progress", "idle"):
                            return got
            async def say(**msg):
                await ws.send(json.dumps(msg))
            state = await read()
            assert state["view"] == "workbench" and state["file"] is None and "code" in state["forms"]
            await say(type="search")
            assert (await read())["text"] == "open a file first"
            await say(type="upload", name="../../rs.bin")
            await ws.send(rs_file.read_bytes())
            state = await read()
            assert state["file"] == "rs.bin" and state["layers"][0]["count"] == 204*30*8 # (the name alone)
            await say(type="upload", name="s.npy", format="npy")
            await ws.send(b"not an array")
            assert (await read())["type"] == "error" # (and the file there stays)
            await say(type="view", pane=3, layer=5, plot="raster") # (a layer that is gone: no answer, no error)
            await say(type="messages", pane=3, layer=5)
            await say(type="view", pane=3, layer=0, plot="raster", start=0, count=32)
            head = await read()
            assert head["pane"] == 3 and head["count"] == 32 and len(await read()) == 4
            await say(type="add", step={"code": "class", "class": "os.system"})
            assert (await read())["type"] == "error"
            await say(type="add", step={"code": "line", "name": "invert"})
            assert (await read())["layers"][1]["step"] == {"code": "line", "name": "invert"}
            await say(type="remove", step=0)
            await read()
            # several at once, as an address's Restore sends them: none of them when one is refused
            invert, nrzi = {"code": "line", "name": "invert"}, {"code": "line", "name": "nrzi"}
            await say(type="add", steps=[invert, {"code": "class", "class": "os.system"}])
            assert (await read())["type"] == "error"
            await say(type="add", steps=[invert, nrzi])
            assert [l["step"] for l in (await read())["layers"][1:]] == [invert, nrzi]
            await say(type="move", step=1, to=0)
            assert (await read())["layers"][1]["step"]["name"] == "nrzi"
            await say(type="search")
            while (msg := await read()).get("found") is None:
                pass
            assert not msg["searching"]
    asyncio.run(run())

@pytest.mark.kernels
def test_a_guessed_definition_is_saved_with_the_profile(tmp_path, config_layer):
    hdlc, scrambler = rp.link.load("frame/hdlc"), rp.load("scramble/feedthrough/v35")
    frames = [f"frame {i:04d}: the quick brown fox jumps over the lazy dog".encode() for i in range(100)]
    bits = (rp.Data(np.concatenate([(rp.Data(f) * hdlc).data for f in frames])) * scrambler).data
    np.save(tmp_path/"h.npy", bits)
    with Workbench(tmp_path/"h.npy", dest=tmp_path/"mine") as w:
        found = w.search()
        w.apply(len(found) - 1)
        assert w.state()["layers"][-1]["messages"] == 100
        files = w.save("mine/hdlc")
        guessed = [s["name"] for s in w.steps if "guess/" in s.get("name", "")]
    assert guessed and len(files) == 1 + len(guessed) # (what was guessed went along: the scratch folder is gone)
    config_layer(tmp_path/"mine")
    run = rp.profile.load("mine/hdlc").rx()
    run(rp.Data(bits, flush=True))
    assert [m.payload for m in run.take_messages()] == frames

def test_a_step_is_changed_in_place(rs_file):
    with Workbench(rs_file) as w:
        w.add({"code": "scramble", "name": "feedthrough/v35"}, {"code": "take", "first": 8})
        w.replace(1, {"code": "take", "first": 16})
        assert w.state()["layers"][2]["count"] == w.state()["layers"][1]["count"] - 16
        for k, step in ((1, {"code": "take", "first": "many"}), (0, {"code": "class", "class": "os.system"}), (5, w.steps[0])):
            with pytest.raises(Exception):
                w.replace(k, step)
        assert w.steps[1] == {"code": "take", "first": 16} and not any(l["error"] for l in w.state()["layers"])

def test_what_is_listed_to_pick_can_be_added(rs_file):
    """The picker adds a listed definition with a click: its name must be written as a step writes it"""
    f = forms()
    assert "qpsk" in f["symbol"]["constellation"]["names"]
    picks = [("code", "fec", "rs/204_188"), ("code", "line", "invert"), ("code", "scramble", "feedthrough/v35"),
             ("link", "framing", "hdlc"), ("link", "crc", "crc32_ieee")]
    with Workbench(rs_file) as w:
        for category, kind, name in picks:
            assert name in f[category][kind]["names"] and f[category][kind]["verb"]
            w.add({category: kind, "name": name})
            w.remove(0)

def qpsk(bits, rng, offset=800.0, Fs=4e6):
    """QPSK at Fs/4 with a root raised cosine, off center, with noise"""
    send = rp.profile.Profile("t", {"steps": [{"wave": "shape", "pulse": "rrc/0p35", "sps": 4},
                                              {"symbol": "constellation", "name": "qpsk"}]}).tx()
    x = np.asarray(send(rp.Data(bits, sps=1, flush=True)).data)
    x = 0.5*x/np.sqrt(np.mean(np.abs(x)**2))*np.exp(2j*np.pi*offset/Fs*np.arange(len(x)))
    return (x + 0.02*(rng.standard_normal(len(x)) + 1j*rng.standard_normal(len(x)))).astype(np.complex64)

@pytest.mark.kernels
def test_samples_are_taken_to_packets_and_the_profile_receives(tmp_path, config_layer):
    hdlc, scrambler = rp.link.load("frame/hdlc"), rp.load("scramble/feedthrough/v35")
    frames = [f"frame {i:04d}: the quick brown fox jumps over the lazy dog".encode() for i in range(400)]
    bits = (rp.Data(np.concatenate([(rp.Data(f) * hdlc).data for f in frames])) * scrambler).data
    x = qpsk(bits, np.random.default_rng(1))
    x.tofile(tmp_path/"a.cf32")
    with Workbench(tmp_path/"a.cf32", dest=tmp_path/"mine", sps=8) as w: # (a rate not known yet, and a wrong sps)
        assert w.input.kind == "samples"
        w.set_source(fs=4e6)
        found = w.search()
        assert found[0]["what"].startswith("QPSK at 1 MBd")
        w.apply(0)
        assert w.input.sps == 4 and w.state()["layers"][-1]["rep"] == "symbols"
        found = w.search() # no code: what each turn of the symbols demaps to
        assert "hdlc" in found[0]["what"]
        w.apply(0)
        found = w.search()
        w.apply(max(i for i, f in enumerate(found) if f["steps"]))
        n = w.state()["layers"][-1]["messages"]
        assert n >= len(frames) - 3
        for plot in ("spectrum", "waterfall", "iq", "constellation"):
            head, data = w.view(0, plot, 0, 100)
            assert head["count"] and data
            assert w.view(len(w.steps), plot, 0, 100)[1] == b"" # (messages: nothing of it to draw)
        w.save("mine/iq")
        assert w.use("mine/iq").startswith("rpps rx mine/iq a.cf32 --fs 4e+06 --sps 4 ")
    config_layer(tmp_path/"mine")
    run = rp.profile.load("mine/iq").rx()
    run(rp.Data(x, Fs=4e6, sps=4, flush=True))
    assert len(run.take_messages()) == n

@pytest.mark.parametrize("turn, mirrored", [(90, False), (0, True)])
def test_symbols_a_code_is_found_in_are_decoded(tmp_path, turn, mirrored, config_layer):
    rng = np.random.default_rng(2)
    data = rng.integers(0, 2, 20000).astype(bool)
    y = np.asarray((rp.Data(data) * rp.load("fec/conv/k7_171_133/1_2") * rp.symbol.load("qpsk")).data)*np.exp(1j*np.radians(turn))
    y = np.conj(y) if mirrored else y
    np.save(tmp_path/"s.npy", (y + 0.15*(rng.standard_normal(len(y)) + 1j*rng.standard_normal(len(y)))).astype(np.complex64))
    with Workbench(tmp_path/"s.npy", dest=tmp_path/"mine") as w:
        assert w.input.kind == "symbols"
        found = w.search()
        assert found[0]["name"] == "k7_171_133/1_2"
        w.apply(0)
        got = w.layers[-1]["data"]
        wrong = int((got != data[:len(got)]).sum())
        assert len(got) > 19000 and min(wrong, len(got) - wrong) < 10 # (this code can't tell inverted bits apart)
        w.save("mine/conv")
        assert " --as symbols " in w.use("mine/conv")
    config_layer(tmp_path/"mine")
    out = rp.profile.load("mine/conv").rx()(rp.Data(np.load(tmp_path/"s.npy"), Fs=1e6, sps=1, flush=True))
    assert len(out.data) == len(got)

def test_what_a_file_holds(tmp_path):
    x = np.ones(100, np.complex64)
    x.tofile(tmp_path/"a.cf32")
    x.tofile(tmp_path/"a.iq")
    np.save(tmp_path/"a.npy", x)
    kind = lambda name, **kw: read(tmp_path/name, **kw).kind
    assert kind("a.cf32") == "samples" and kind("a.iq", fs=1e6) == "samples" and kind("a.iq", fmt="cf32") == "samples"
    assert kind("a.npy") == "symbols" and kind("a.npy", fs=2e6) == "samples" and kind("a.cf32", kind="symbols") == "symbols"
    assert read(tmp_path/"a.cf32").sps == 4 and read(tmp_path/"a.npy").sps == 1
    for bad in ({"kind": "words"}, {"fs": -1.0}, {"fmt": "f32"}):
        with pytest.raises(ValueError):
            read(tmp_path/"a.cf32", **bad)

@pytest.mark.kernels
def test_the_whole_chain_is_searched_for(tmp_path):
    hdlc, scrambler = rp.link.load("frame/hdlc"), rp.load("scramble/feedthrough/v35")
    frames = [f"frame {i:04d}: the quick brown fox jumps over the lazy dog".encode() for i in range(400)]
    bits = (rp.Data(np.concatenate([(rp.Data(f) * hdlc).data for f in frames])) * scrambler).data
    qpsk(bits, np.random.default_rng(1)).tofile(tmp_path/"a.cf32")
    said = []
    with Workbench(tmp_path/"a.cf32", fs=4e6) as w:
        done = w.build(progress=said.append)
        assert "messages" in done and said and not w.searching and not w.building
        good = sum(m["crc_ok"] is True for m in w.messages(len(w.steps)))
        assert good >= 190
        assert w.state()["layers"][-1]["messages"] >= len(frames) - 3
        assert w.build().startswith("nothing more was found")

def test_symbols_are_turned_and_what_follows_goes_with_them(tmp_path):
    y = np.array([1, 1j, -1, -1j]*8, np.complex64)*np.exp(1j*np.pi/4)
    np.save(tmp_path/"s.npy", y)
    with Workbench(tmp_path/"s.npy") as w:
        w.add({"symbol": "constellation", "name": "qpsk"})
        first = w.layers[-1]["data"].copy()
        assert w.rotate(0, 90) == {"at": 0, "to": 1, "delta": 1} # (a step between them)
        assert np.allclose(w.layers[1]["data"], 1j*y, atol=1e-5) # (counterclockwise)
        assert not np.array_equal(w.layers[-1]["data"], first)
        assert w.rotate(1, 90) == {"at": 1, "to": 1, "delta": 0} # (the same step, further)
        assert np.allclose(w.layers[1]["data"], -y, atol=1e-5) and len(w.steps) == 2
        assert w.rotate(0, 90)["to"] == 1 and len(w.steps) == 2 # (seen from before it: still that step)
        assert w.rotate(1, 90) == {"at": 1, "to": 0, "delta": -1} # (a whole turn: no step)
        assert len(w.steps) == 1 and np.array_equal(w.layers[-1]["data"], first)
        w.rotate(0, invert=True)
        assert np.allclose(w.layers[1]["data"], np.conj(y), atol=1e-5)
        w.rotate(1, invert=True)
        assert len(w.steps) == 1
        with pytest.raises(ValueError, match="only symbols"):
            w.rotate(1, 90)

@pytest.mark.parametrize("mod", ["qpsk", "16qam"])
def test_each_point_is_marked_with_the_bits_the_chain_gives_it(tmp_path, mod):
    c = rp.symbol.load_or_generate(mod)
    bits = np.random.default_rng(3).integers(0, 2, c.bits_per_symbol*400).astype(bool)
    y = np.asarray((rp.Data(bits) * c).data, np.complex64)
    np.save(tmp_path/"s.npy", 2.5*y) # (at a level of its own)
    with Workbench(tmp_path/"s.npy") as w:
        w.add({"symbol": "constellation", "name": mod})
        def agrees(layer):
            """Each symbol of `layer`, read off the nearest marked point, gives the chain's bits"""
            head, _ = w.view(layer, "constellation", 0, 100)
            at = np.array([i + 1j*q for i, q, _ in head["labels"]])
            near = np.argmin(np.abs(w.layers[layer]["data"][:, None] - at[None]), axis=1)
            words = [head["labels"][k][2] for k in near]
            return head["mod"] == mod and "".join(words) == "".join("1" if b else "0" for b in w.layers[-1]["data"])
        assert agrees(0)
        w.rotate(0, 90)
        w.rotate(1, invert=True)
        assert agrees(0) and agrees(1) and agrees(2) # (a turn and an inversion ahead are counted in)
        assert "labels" not in w.view(0, "constellation", 0, 100, "-")[0]
        assert len(w.view(0, "constellation", 0, 100, "bpsk")[0]["labels"]) == 2

@pytest.mark.kernels
def test_an_inverted_spectrum_is_found(tmp_path):
    hdlc, scrambler = rp.link.load("frame/hdlc"), rp.load("scramble/feedthrough/v35")
    frames = [f"frame {i:04d}: the quick brown fox jumps over the lazy dog".encode() for i in range(150)]
    bits = (rp.Data(np.concatenate([(rp.Data(f) * hdlc).data for f in frames])) * scrambler).data
    np.conj(qpsk(bits, np.random.default_rng(1))).tofile(tmp_path/"a.cf32")
    with Workbench(tmp_path/"a.cf32", fs=4e6) as w:
        w.build()
        assert any(s.get("signal") == "conjugate" for s in w.steps)
        assert w.state()["layers"][-1]["messages"] >= len(frames) - 3
        assert sum(m["crc_ok"] is True for m in w.messages(len(w.steps))) >= 70

def test_forms_come_from_the_profile_schema():
    from rpps.ui.workbench import forms
    f = forms()
    delimit = f["sync"]["find_word"]["keys"]
    assert delimit["order"]["choices"] == ["msb", "lsb"] and delimit["errors"]["types"] == ["integer"]
    assert delimit["keep"]["types"] == ["boolean"] and delimit["errors"]["help"]
    assert f["signal"]["lowpass"]["keys"]["cutoff"]["required"] and f["link"]["crc"]["keys"]["name"]["title"] == "Definition"
    assert f["sync"]["timing"]["keys"]["sps"]["title"] == "Samples a symbol"
    for kinds in f.values(): # (every setting can be shown)
        for form in kinds.values():
            assert all(k["title"] and k["types"] for k in form["keys"].values()), form["verb"]

def test_undo_and_redo(tmp_path, rng):
    path = tmp_path/"bits.bin"
    path.write_bytes(rng.integers(0, 256, 512, np.uint8).tobytes())
    with Workbench(path) as w:
        assert not w.undo() and not w.redo()
        w.add({"code": "line", "name": "invert"})
        w.add({"code": "take", "first": 8})
        steps, count = list(w.steps), w.state()["layers"][-1]["count"]
        w.remove(0)
        assert w.undo() and w.steps == steps and w.state()["layers"][-1]["count"] == count
        assert w.undo() and w.steps == steps[:1] and w.state()["redo"]
        assert w.redo() and w.steps == steps
        with pytest.raises(Exception):
            w.add({"code": "fec", "name": "nothing/at_all"})
        assert w.steps == steps and w.state()["redo"] # (a change that failed is not one)
        w.add({"code": "line", "name": "invert"})
        assert not w.redo()

def test_a_search_a_browser_stops(rs_file, tmp_path, monkeypatch):
    """What is running is said, can be stopped from the page, and nothing else changes the chain meanwhile"""
    from rpps import events
    from rpps.ui.views import App

    def slow(self, mod=None):
        for i in range(10_000):
            time.sleep(0.01)
            events.emit("trying", "something", done=i + 1, total=10_000)
    monkeypatch.setattr(Workbench, "search", slow)

    class Server:
        def __init__(self):
            self.said = []
        async def send(self, ws, obj):
            self.said.append(obj)
        def push(self, ws, obj):
            self.said.append(obj)

    async def run():
        app, server, ws = App(rs_file), Server(), object()
        await app.start()
        await app.join(ws, server)
        say = lambda **msg: app.message(ws, msg, server)
        await say(type="search")
        await asyncio.sleep(0.3)
        await say(type="add", step={"code": "line", "name": "invert"})
        assert "wait for it, or stop it" in server.said[-1]["text"]
        await say(type="stop")
        async with asyncio.timeout(30):
            await asyncio.gather(*app.bench_of(ws)._busy)
        app.close()
        return server.said

    said = asyncio.run(run())
    kinds = [m["type"] for m in said]
    assert "busy" in kinds and "progress" in kinds and kinds[-1] == "idle"
    assert said[-2]["text"].startswith("stopped"), said[-2]

def test_a_survey_of_a_layer(tmp_path):
    rng = np.random.default_rng(0)
    n = 1 << 18
    x = np.zeros(n, complex)
    x[n//4:n//2] = np.exp(2j*np.pi*np.cumsum(np.repeat(rng.choice([-1, 1], n//64), 16)*10e3/1e6 + 0.2))
    x += 0.01*(rng.standard_normal(n) + 1j*rng.standard_normal(n))
    x.astype(np.complex64).tofile(tmp_path/"x.cf32")
    with Workbench(tmp_path/"x.cf32", fs=1e6) as w:
        best = w.survey(0)[0]
        assert best["low"] < 200e3 < best["high"] and best["snr"] > 20
        assert abs(best["from"] - 0.25) < 0.05 and abs(best["to"] - 0.5) < 0.05, best
        w.add({"signal": "resample", "up": 1, "down": 2})
        assert w.survey(1) and w.survey(0, start=n//2 + 4096) == []


def test_every_step_is_named_and_said():
    """The picker names each step and says what it does: a name of its own (no kind capitalized), told apart from every
    other, and a sentence"""
    from rpps.analysis import chain_steps
    f = forms()
    verbs = {}
    for category, kinds in f.items():
        for kind, form in kinds.items():
            if not rp.profile.steps.REGISTRY[category][kind].__module__.startswith("rpps."): # (one a test registered)
                continue
            assert (category, kind) in chain_steps.VERBS, f"{category} {kind} has no name"
            assert form["about"], f"{category} {kind} says nothing of what it does"
            assert form["about"].endswith("."), f"{category} {kind}: a sentence"
            assert verbs.setdefault(form["verb"], (category, kind)) == (category, kind), \
                f"{form['verb']!r} names {verbs[form['verb']]} and {(category, kind)}"


def test_what_usually_comes_next_is_counted_from_the_profiles():
    """The picker's "Usually next": every step it names is one the picker has, and FM demodulation is followed by
    what the shipped profiles follow it with"""
    from rpps.ui.workbench import usually
    usually.cache_clear() # (counted over the profiles of the config in force: another test's layer may have been counted)
    u, f = usually(), forms()
    usually.cache_clear()
    assert u[""], "no profile starts a chain"
    for before, follows in u.items():
        for key, n in [[before, 1]] * bool(before) + follows:
            category, kind = key.split(" ")
            assert kind in f[category], key
            assert n > 0
    assert {"sync preamble", "wave shape"} & {k for k, _ in u["wave fm"]}


@pytest.mark.kernels # (a blind Reed-Solomon search: 15 minutes without the kernels)
def test_steps_a_search_adds_say_so(rs_file, config_layer):
    """What a search adds carries a comment that it was found (saved with the profile); a step added by hand, or one with a
    comment of the user's own, is left as it is"""
    from rpps.ui.workbench import FOUND
    with Workbench(rs_file) as w:
        w.search()
        w.apply(0)
        assert w.steps[0]["comment"].startswith(FOUND)
        w.add({"code": "line", "name": "invert"}, {"code": "line", "name": "nrzi", "comment": "mine"})
        w._found_by_search(1)           # (what `apply` and `build` do after they add: a comment already there stays)
        assert w.steps[1]["comment"] == FOUND and w.steps[2]["comment"] == "mine"
        by_hand = Workbench(rs_file)
        by_hand.add({"code": "line", "name": "invert"})
        assert "comment" not in by_hand.steps[0]


def test_a_step_that_inserts_on_transmit_is_offered_to_a_receiver():
    f = forms()
    assert f["code"]["insert"]["receive"] is True
    assert f["code"]["fec"]["receive"] is True


def test_the_samples_a_symbol_are_assumed_until_something_says_them(tmp_path):
    """The default is shown as assumed; a value given (even one equal to it) or a step a search found takes that off"""
    from rpps.ui import settings
    rs_file = tmp_path/"x.cf32"
    (np.random.default_rng(1).normal(size=40000) + 0j).astype(np.complex64).tofile(rs_file)
    with Workbench(rs_file, fs=1e6) as w:
        assert w.state()["assumed_sps"]
        w.set_source(sps=8)
        assert not w.state()["assumed_sps"]
        w.set_source(sps=settings.workbench.SPS)
        assert not w.state()["assumed_sps"]
    with Workbench(rs_file, fs=1e6, sps=settings.workbench.SPS) as w:
        assert not w.state()["assumed_sps"]
