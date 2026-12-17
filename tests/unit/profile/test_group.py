"""Signals of one profile received together on a GPU (rp.profile.group, rp.profile.Receiver(gpu=True))"""
import json
from pathlib import Path

import numpy as np
import pytest

import rpps as rp
from rpps.cli import main
from rpps.profile.group import Group, explain, plan
from rpps.signal.sample.fractional import FractionalPolyphase
from support.gpu import GPU, needs_gpu

FS, BAUD = 16e6, 1e6
OFFSETS = (-5e6, -1.5e6, 2e6, 5.5e6)
NAMES = ("dvbs/qpsk_3_4", "ccsds/tm_concat")

def _demod(name, offset, baud=BAUD):
    return {"profile": name, "offset": offset, "baud": baud}

def _wide(name, seed):
    """One signal at FS, centered"""
    p, rng = rp.profile.load(name), np.random.default_rng(seed)
    if name.startswith("ccsds"):
        data = rng.integers(0, 256, 223*5*8, dtype=np.uint8)
    else:
        data = rng.integers(0, 256, (240, 188)).astype(np.uint8)
        data[:, 0] = 0x47
    y = np.asarray(p.tx()(rp.Data(data.tobytes(), Fs=BAUD, sps=1, flush=True))).astype(np.complex64).reshape(-1)
    y /= np.sqrt(np.mean(np.abs(y)**2))
    return np.asarray(rp.Data(y, Fs=4*BAUD, sps=4, flush=True) + FractionalPolyphase(FS/(4*BAUD)))

@pytest.fixture(scope="module", params=NAMES)
def scene(request):
    """(profile, samples of one signal at each of OFFSETS, what rp.profile.Decoder gets of each)"""
    name = request.param
    parts = [_wide(name, k) for k in range(len(OFFSETS))]
    n = min(map(len, parts))
    t = np.arange(n)/FS
    rng = np.random.default_rng(9)
    x = sum(y[:n]*np.exp(2j*np.pi*o*t) for y, o in zip(parts, OFFSETS))
    x = (x + 0.05*(rng.standard_normal(n) + 1j*rng.standard_normal(n))).astype(np.complex64)
    host = []
    for o in OFFSETS:
        dec = rp.profile.Decoder.from_demod(_demod(name, o), FS)
        said = [m for a in range(0, n, 65536) for m in dec.feed(x[a:a + 65536], start=a)] + dec.close()
        host.append({m.payload for m in said if m.crc_ok is not False})
        assert len(host[-1]) >= 5
    return name, x, host

def _feed(group, x, add=(), block=65536):
    """{row: good payloads}; add: [(sample, row, offset)] added once that many have been fed"""
    got, add = {}, list(add)

    def take(out):
        for r, (_, messages) in out.items():
            got.setdefault(r, set()).update(m.payload for m in messages if m.crc_ok is not False)
    for a in range(0, len(x), block):
        while add and add[0][0] <= a:
            _, row, offset = add.pop(0)
            group.add(row, offset)
        take(group.feed(x[a:a + block]))
    take(group.close())
    return got

@needs_gpu
def test_a_front_end_row_is_the_host_channel():
    from rpps.signal.channelize import channelize, channelize_rows
    Fs, width, out, mids = 20e6, 1.35e6, 4.00005e6, (-6e6, 0.3e6, 5e6)
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(260_000) + 1j*rng.standard_normal(260_000)).astype(np.complex64)
    rows, Fs_rows = channelize_rows(GPU, mids, width, Fs, out, oversample=out/width)
    assert Fs_rows == pytest.approx(out)
    got, a = [], 0
    for n in [1, 7, 65536, 3, 50_000, 30_000]*3:
        if len(block := x[a:a + n]) and (y := rows.push(block)) is not None:
            got.append(y.numpy())
        a += len(block)
    got = np.concatenate(got, axis=1)
    for r, mid in enumerate(mids):
        pipe, Fs_mid, _ = channelize(mid, width, Fs, oversample=out/width)
        d = rp.Data(x[:a], Fs=Fs, flush=True) + pipe
        want = np.asarray(rp.Data(np.asarray(d), Fs=Fs_mid, sps=1, flush=True) + FractionalPolyphase(out/Fs_mid))
        assert got.shape[1] == len(want)
        assert np.max(np.abs(got[r] - want)) < 3e-3*np.std(want), r

@needs_gpu
@pytest.mark.parametrize("gap", [21649, int(0.08*FS)]) # (filled with zeros; and past that, started over)
def test_samples_lost_while_a_row_is_acquiring(scene, gap):
    """A block missing early on: the row still decodes, as the Decoder does (settings.group.FILL)"""
    name, x, host = scene
    group = Group(plan(_demod(name, 0.0), FS), FS)
    group.add(0, OFFSETS[0])
    lost, got = 100_000, []
    # (a short gap: the samples go on that much later; a long one: here the whole signal again, far on)
    resume = (lost + gap, x[lost + gap:]) if gap <= 0.05*FS else (10**8, x)
    for start, part in ((0, x[:lost]), resume):
        for i in range(0, len(part), 65536):
            got += [m for _, said in group.feed(part[i:i + 65536], start=start + i).values() for m in said]
    got += [m for _, said in group.close().values() for m in said]
    good = {m.payload for m in got if m.crc_ok is not False}
    assert len(good & host[0]) >= 0.6*len(host[0])

@needs_gpu
@pytest.mark.parametrize("fed, first", [(0, 700_000), (1_500_000, 0), (1_500_000, 400_123), (100_000, 0)])
def test_a_row_added_late_starts_from_a_backlog(scene, fed, first):
    """Samples [first, fed or first) given with the row: it gives what a row there from `first` would. fed 0: the group
    is new, the backlog its first samples"""
    name, x, host = scene
    group = Group(plan(_demod(name, 0.0), FS), FS)
    got = {}
    def take(out):
        for r, (_, said) in out.items():
            got.setdefault(r, []).extend(m.payload for m in said if m.crc_ok is not False)
    group.add(0, OFFSETS[0])
    if fed:
        for i in range(0, fed, 65536):
            take(group.feed(x[i:min(i + 65536, fed)], start=i))
        take(group.add(1, OFFSETS[1], backlog=x[first:fed], start=first))
    else:
        group.remove(0)
        take(group.add(1, OFFSETS[1], backlog=x[:first], start=0))
    for i in range(fed or first, len(x), 65536):
        take(group.feed(x[i:i + 65536], start=i))
    take(group.close())
    assert set(got[1]) <= host[1]
    # (it starts where a pass of the group does: at most one after `first`)
    reached = first + group._take if first else 0
    assert len(set(got[1])) >= len(host[1])*(1 - reached/len(x)) - 2
    if fed:
        assert len(set(got[0]) & host[0]) >= len(host[0]) - 2

@needs_gpu
def test_two_rows_found_at_once_in_a_new_group(scene):
    """What a monitor does: both given the samples so far before the group has had any"""
    name, x, host = scene
    group = Group(plan(_demod(name, 0.0), FS), FS)
    got, at = {}, 900_000
    def take(out):
        for r, (_, said) in out.items():
            got.setdefault(r, set()).update(m.payload for m in said if m.crc_ok is not False)
    for r in (0, 1):
        take(group.add(r, OFFSETS[r], backlog=x[:at], start=0))
    for i in range(at, len(x), 65536):
        take(group.feed(x[i:i + 65536], start=i))
    take(group.close())
    for r in (0, 1):
        assert got[r] <= host[r] and len(got[r]) >= len(host[r]) - 2

@needs_gpu
def test_a_group_gives_the_decoders_frames(scene):
    name, x, host = scene
    group = Group(plan(_demod(name, 0.0), FS), FS)
    for row, offset in enumerate(OFFSETS):
        group.add(row, offset)
    got = _feed(group, x)
    assert got == dict(enumerate(host))

@needs_gpu
def test_a_row_added_later_receives_from_there(scene):
    name, x, host = scene
    group = Group(plan(_demod(name, 0.0), FS), FS, rows=2)
    got = _feed(group, x, add=[(0, 0, OFFSETS[0]), (len(x)//4, 1, OFFSETS[1])])
    assert got[0] == host[0]
    assert got[1] <= host[1] and len(got[1]) >= 0.6*len(host[1])

@needs_gpu
def test_a_row_is_free_again(scene):
    name, x, host = scene
    group = Group(plan(_demod(name, 0.0), FS), FS, rows=1)
    group.add(0, OFFSETS[0])
    half = len(x)//2
    group.feed(x[:half])
    group.remove(0)
    assert group.free() == 0 and not len(group)
    got = _feed(group, x[half:], add=[(0, 0, OFFSETS[2])])[0] # (the stream goes on)
    assert got <= host[2] and len(got) >= 0.6*len(host[2])/2 # (nothing of the row's earlier signal)

@needs_gpu
def test_what_can_be_grouped():
    a = plan(_demod("dvbs/qpsk_3_4", 1e6), FS)
    assert a.joins(plan(_demod("dvbs/qpsk_3_4", -3e6, BAUD*(1 + 5e-5)), FS))
    assert not a.joins(plan(_demod("dvbs/qpsk_3_4", 0.0, 2*BAUD), FS))
    assert not a.joins(plan(_demod("dvbs/qpsk_1_2", 0.0), FS))
    assert "measured" in plan({"profile": "dvbs/qpsk_3_4", "offset": 0.0}, FS)
    assert isinstance(plan({"profile": "dvbs2/normal", "offset": 0.0, "baud": BAUD}, FS), str)
    demods = {k: _demod("dvbs/qpsk_3_4", 0.0) for k in range(rp.profile.settings.group.ROWS + 1)}
    demods["p25"] = {"profile": "p25/channel", "offset": 0.0}
    where = explain(demods, FS)
    assert [where[k][0] for k in range(len(demods) - 1)] == [1]*rp.profile.settings.group.ROWS + [2]
    assert where["p25"][0] is None and where["p25"][1]

def test_without_a_gpu_nothing_is_grouped(monkeypatch):
    monkeypatch.setattr(rp._accel, "gpu", lambda: None)
    assert plan(_demod("dvbs/qpsk_3_4", 0.0), FS) == "no GPU"
    with rp.profile.Receiver(FS, gpu="require") as rx:
        with pytest.raises(ValueError, match="no GPU"):
            rx.add(1, _demod("dvbs/qpsk_3_4", 0.0))
    with pytest.raises(ValueError, match="gpu"):
        rp.profile.Receiver(FS, gpu="yes")

@needs_gpu
def test_receiver_groups_what_it_can(scene, tmp_path):
    name, x, host = scene
    with rp.profile.Receiver(FS, out=tmp_path, gpu=True) as rx:
        for k, offset in enumerate(OFFSETS[:3]):
            rx.add(k, _demod(name, offset))
        rx.add("other", {"profile": "adsb/mode_s", "offset": 0.0})
        for a in range(0, len(x), 65536):
            if a == 65536*(len(x)//65536//2):
                rx.remove(2)
            rx.feed(x[a:a + 65536])
    assert [rx.status[k].get("gpu") for k in range(3)] == [1, 1, 1]
    assert rx.status["other"]["host"] and "gpu" not in rx.status["other"]
    assert all(s["state"] == "done" for s in rx.status.values()), rx.status
    for k in (0, 1):
        said = [json.loads(line) for line in (Path(rx.status[k]["folder"])/"messages.jsonl").read_text().splitlines()]
        assert sum(m["crc_ok"] is not False for m in said) >= len(host[k]), k
        assert rx.status[k]["messages"] == len(said)
    assert 0 < rx.status[2]["messages"] < rx.status[0]["messages"]

def test_cli_explain_and_gpu_need_a_signals_file(tmp_path, capsys):
    path = tmp_path/"signals.json"
    signals = [{"id": 1, "offset": 1e6, "width": 1.35e6, "demod": {"profile": "p25/channel"}},
               {"id": 2, "offset": 2e6, "width": 1e4, "skip": True}]
    path.write_text(json.dumps({"rpps_signals": 1, "source": {"file": "x.cf32", "Fs": FS, "cf": 0.0},
                                "signals": signals}))
    assert main(["rx", str(path), "--explain"]) == 0
    out = capsys.readouterr().out
    assert "1 1.0000 MHz p25/channel: host:" in out and "2: not received (skipped)" in out
    assert main(["rx", "dvbs/qpsk_3_4", "x.cf32", "--explain"]) == 1
