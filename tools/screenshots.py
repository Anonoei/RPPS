"""Screenshots of `rpps serve` for the README, the UI guide and the gallery, on synthetic captures

    python tools/screenshots.py                   # every scene into media/
    python tools/screenshots.py --scene monitor   # scenes whose name holds this
    python tools/screenshots.py --list            # what it would take
    python tools/screenshots.py --keep DIR        # keep the captures (DIR) to look at them

The captures are made here (tests/support's transmitters and the profiles' own), so the pictures are the same every
time and show no recording of anyone's: a monitor run on an 8 MHz band (a CCSDS downlink, Bluetooth LE advertisements,
a keyed remote nothing names), a Workbench on QPSK carrying HDLC frames, the same remote taken apart by hand, and a 16-channel
hopper next to two other systems for the burst map. Each scene drives the page as the guide says to.

Needs: `pip install rpps[ui]`, playwright and a chromium (`RPPS_CHROMIUM` names the executable; the default is playwright's
own). The pictures say the version they were taken with (bottom right): retake them for each release (docs/contributing.md).
"""
import argparse
import contextlib
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import rpps as rp  # noqa: E402
from support import bursts as sb  # noqa: E402 (the tests' transmitters)

SIZE = (1920, 1080)


# --- captures --- #
def noise(rng, n, level):
    return level*(rng.standard_normal(n) + 1j*rng.standard_normal(n)).astype(np.complex64)


def shifted(y, f, Fs, start=0):
    return y*np.exp(2j*np.pi*f*(start + np.arange(len(y)))/Fs).astype(np.complex64)


def add(x, y, at):
    """y into x from sample `at` (cut off at the end)"""
    n = min(len(y), len(x) - at)
    if n > 0:
        x[at:at + n] += y[:n]


def remote_frames(rng, n):
    """What a keyed remote sends: a preamble, a sync word, a type and a counter byte, then random bytes (164 bits)"""
    head = np.concatenate((np.tile([1, 0], 16), (0xE9A5 >> np.arange(15, -1, -1)) & 1)).astype(np.uint8)
    return [np.concatenate((head, np.unpackbits(np.frombuffer(bytes([0x5A, i]) + rng.bytes(13), np.uint8)))) for i in range(n)]


def fsk(bits, Fs, baud, dev):
    f = np.repeat(2.0*bits - 1, int(Fs/baud))*dev
    return np.exp(2j*np.pi*np.cumsum(f)/Fs).astype(np.complex64)


def monitor_band(path):
    """8 MHz at 2402 MHz for 8 s: a CCSDS downlink at +2.2 MHz, advertisements at the center (channel 37), a remote at -2.4 MHz, a carrier"""
    rng, Fs, secs = np.random.default_rng(3), 8e6, 8
    x = noise(rng, int(Fs*secs), 0.01)
    enc = rp.profile.Encoder("ccsds/tm_rs", 1e6, sps=8)
    frames = int(secs*1e6/(8*255*5 + 32)) + 2 # (a frame is 5 codewords and a marker)
    data = rng.integers(0, 2, 223*5*8*frames, dtype=np.uint8)
    down = np.asarray(enc.bits(data).data)
    add(x, shifted(0.5*down, 2.198e6, Fs), 0)
    ble = rp.profile.Encoder("ble/adv", 1e6, channel=37, fields={"type": 0}, rate_out=Fs)
    at = int(0.05*Fs)
    for k in range(int(secs/0.11)):
        packet = np.asarray(ble.single(rng.bytes(int(rng.integers(15, 21)))).data)
        add(x, shifted(0.06*packet, 0.0, Fs, at), at)
        at += int(0.11*Fs)
    for press, bits in zip((1.5, 3.4, 5.9), remote_frames(rng, 3)): # a press sends its frame three times
        for t0 in press + np.arange(3)*0.03:
            a = int(t0*Fs)
            add(x, shifted(0.3*fsk(bits, Fs, 20e3, 25e3), -2.4e6, Fs, a), a)
    tone = int(7*Fs) # (a carrier that comes on late: the live view has it, the min hold has not)
    x[tone:] += 0.01*np.exp(2j*np.pi*-1.8e6*np.arange(len(x) - tone)/Fs).astype(np.complex64)
    x.astype(np.complex64).tofile(path)


def qpsk_hdlc(path):
    """4 MS/s: 400 HDLC frames of text, scrambled, QPSK at 1 MBd through a root-raised cosine, 800 Hz off"""
    rng, Fs = np.random.default_rng(1), 4e6
    hdlc, scr = rp.link.load("frame/hdlc"), rp.load("scramble/feedthrough/v35")
    frames = [f"frame {i:04d}: the quick brown fox jumps over the lazy dog".encode() for i in range(400)]
    bits = np.asarray((rp.Data(np.concatenate([(rp.Data(f)*hdlc).data for f in frames]))*scr).data).astype(bool) # (bool: bits; uint8 would be symbols)
    syms = rp.Data(bits, Fs=1e6, sps=1, flush=True)*rp.symbol.load("psk/qpsk")
    wave = syms + rp.wave.Shape(4, rp.signal.filters.load("pulse/rrc/0p35"))
    x = np.asarray(wave.data) # (no silence round it: the symbols read there would be a dot at the center of the constellation)
    x = shifted(x, 800.0, Fs)*0.5
    (x + noise(rng, len(x), 0.002)).astype(np.complex64).tofile(path)


def keyed_remote(path):
    """1 MS/s (a SigMF recording at 2399.6003 MHz), 3 bursts of 164 bits at 20 kBd, 2-FSK, 320 Hz off the center"""
    rng, Fs = np.random.default_rng(2), 1e6
    x = noise(rng, int(Fs), 0.01)
    for t0, bits in zip((0.15, 0.45, 0.75), remote_frames(rng, 3)):
        a = int(t0*Fs)
        add(x, shifted(0.5*fsk(bits, Fs, 20e3, 25e3), 320.0, Fs, a), a)
    x.astype(np.complex64).tofile(path.with_suffix(".sigmf-data"))
    meta = {"global": {"core:datatype": "cf32_le", "core:sample_rate": Fs, "core:version": "1.0.0"},
            "captures": [{"core:sample_start": 0, "core:frequency": 2399.6003e6}], "annotations": []}
    path.with_suffix(".sigmf-meta").write_text(json.dumps(meta), encoding="utf-8")


def net(path):
    """4 MS/s, 3 s: 16-channel hopper (a 120 ms frame of 16 slots, one burst a slot), a 3-channel system, a slow wide one"""
    rng, Fs, secs = np.random.default_rng(5), 4e6, 3
    x = noise(rng, int(Fs*secs), 0.01)
    order = [0, 7, 14, 5, 12, 3, 10, 1, 8, 15, 6, 13, 4, 11, 2, 9]
    for k in range(int(secs/0.12)*16):
        t0 = k*0.0075 + 0.003
        f = 0.4e6 + 50e3*order[k % 16]
        bits = rng.integers(0, 2, 40).astype(np.uint8)
        add(x, shifted(0.06*fsk(bits, Fs, 32e3, 8e3), f, Fs, int(t0*Fs)), int(t0*Fs))
    t = 0.01
    while t < secs - 0.02:
        f = (-1.2e6, -0.9e6, -0.6e6)[int(rng.integers(0, 3))] # three channels 300 kHz apart
        y, _ = sb.gfsk(rng, int(rng.choice((200, 400))), int(Fs/100e3))
        add(x, shifted(0.1*y, f, Fs, int(t*Fs)), int(t*Fs))
        t += len(y)/Fs + float(rng.uniform(0.002, 0.012))
    for t0 in np.sort(rng.uniform(0.1, secs - 0.1, 15)):
        y, _ = sb.chirps(rng, 9, 600e3, Fs, 1)
        add(x, shifted(0.1*y.astype(np.complex64), -0.337e6, Fs, int(t0*Fs)), int(t0*Fs))
    x.astype(np.complex64).tofile(path)


# --- the page --- #
@contextlib.contextmanager
def serve(*args, work):
    """`rpps serve` on a free port: yields its address once it answers"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    shutil.rmtree(work/"work", ignore_errors=True) # (what it remembers of an earlier capture of the same name)
    log = open(work/"serve.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "rpps", "serve", *args, "--port", str(port), "--work", str(work/"work")],
                            env=dict(os.environ, PYTHONPATH=str(ROOT/"src")), stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1)
                break
            except OSError:
                time.sleep(0.2)
        yield f"http://127.0.0.1:{port}/"
    finally:
        proc.terminate()
        proc.wait(timeout=20)


@contextlib.contextmanager
def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("RPPS_CHROMIUM"), args=["--no-sandbox"])
        page = b.new_page(viewport={"width": SIZE[0], "height": SIZE[1]}, device_scale_factor=1)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        yield page
        b.close()
        if errors:
            raise RuntimeError(f"page errors: {errors}")


def idle(page, limit=900):
    """Wait until the page stops saying it is busy"""
    page.wait_for_timeout(800)
    end = time.time() + limit
    while page.locator("#busy").is_visible() and time.time() < end:
        page.wait_for_timeout(300)
    page.wait_for_timeout(800)


def add_view(page, plot, step=None):
    """Another view in the Workbench: `plot` (its tile in the plot menu), of the chain's step number `step` if given"""
    page.evaluate("document.querySelectorAll('.pane').forEach(p => p.dataset.old = '1')")
    page.locator("#add-pane").click()
    page.wait_for_timeout(1000)
    new = page.locator(".pane:not([data-old])").first
    new.locator(".plot-choice").click()
    page.locator(f".plottile[data-plot='{plot}']").click()
    if step is not None: # (after the plot: a step is chosen among those that have it)
        new.locator("select.pin").select_option(str(step))
    page.wait_for_timeout(1500)


def shoot_monitor(cap, work, out):
    run = work/"monitor_run"
    shutil.rmtree(run, ignore_errors=True)
    subprocess.run([sys.executable, "-m", "rpps", "monitor", str(cap), "--fs", "8M", "--cf", "2402M", "--fmt", "cf32",
                    "--out", str(run), "--spectrum", "--keep"], check=True, env=dict(os.environ, PYTHONPATH=str(ROOT/"src")))
    with serve(str(run), work=work) as url, browser() as page:
        page.goto(url)
        page.wait_for_timeout(5000)
        page.locator("#hold-max").check()
        page.locator("#hold-min").check()
        page.locator("#signals tr", has_text="ble/adv").first.click()
        page.wait_for_timeout(2000)
        page.locator("#messages > *").nth(5).click() # (one message opened: all of it)
        page.wait_for_timeout(500)
        page.screenshot(path=str(out))


def shoot_workbench(cap, work, out):
    with serve(str(cap), "--fs", "4M", work=work) as url, browser() as page:
        page.goto(url)
        page.wait_for_timeout(4000)
        page.locator("#build").click() # Search all
        idle(page)
        add_view(page, "constellation", step=4) # (the symbols after Recover carrier)
        page.screenshot(path=str(out))


def shoot_unknown(cap, work, out):
    with serve(str(cap.with_suffix(".sigmf-meta")), work=work) as url, browser() as page:
        page.goto(url)
        page.wait_for_timeout(4000)
        page.locator("#build").click()
        idle(page)
        page.locator(".pane input[type=number]").last.fill("171") # the raster's row: one burst (514 bits in 3)
        page.locator(".pane input[type=number]").last.press("Enter")
        add_view(page, "hex", step=8)
        page.wait_for_timeout(1000)
        page.screenshot(path=str(out))


def shoot_bursts(cap, work, out):
    with serve(str(cap), "--fs", "4M", work=work) as url, browser() as page:
        page.goto(url)
        page.wait_for_timeout(4000)
        page.locator("#bursts-find").click()
        idle(page)
        page.locator("#systems li", has_text="16 channels").get_by_role("button", name="Time plan").click()
        idle(page)
        page.screenshot(path=str(out))


def shoot_profiles(cap, work, out):
    with serve(str(cap), "--fs", "4M", work=work) as url, browser() as page:
        page.goto(url + "?view=profiles&profile=dvbs2/normal")
        page.wait_for_timeout(4000)
        page.locator("#prof-tabs button", has_text="Chain").click()
        page.locator("svg.flow .node[data-id=pls]").click()
        for fold in page.locator(".prof-def > summary").all()[:1]:
            fold.click()
        page.wait_for_timeout(1500)
        page.screenshot(path=str(out))


@dataclass
class Scene:
    name: str       # media/ui_<name>.png
    make: object    # the capture
    shoot: object
    about: str


SCENES = [
    Scene("monitor", monitor_band, shoot_monitor, "the Monitor on a run of an 8 MHz band, one signal's message open"),
    Scene("workbench", qpsk_hdlc, shoot_workbench, "the Workbench after Search all on QPSK carrying HDLC frames"),
    Scene("unknown", keyed_remote, shoot_unknown, "a keyed remote nothing names, taken apart"),
    Scene("bursts", net, shoot_bursts, "the burst map of a hopper and two other systems"),
    Scene("profiles", qpsk_hdlc, shoot_profiles, "the Profiles view: DVB-S2's flow chart, its header step open, with the definition it reads"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(ROOT/"media"), help="directory the pictures go in")
    ap.add_argument("--scene", default="", help="only scenes whose name holds this")
    ap.add_argument("--list", action="store_true", help="list the scenes and exit")
    ap.add_argument("--keep", metavar="DIR", help="work in DIR and leave the captures there")
    a = ap.parse_args()
    scenes = [s for s in SCENES if a.scene in s.name]
    if a.list:
        for s in scenes:
            print(f"ui_{s.name}.png: {s.about}")
        return
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    with contextlib.ExitStack() as stack:
        work = pathlib.Path(a.keep) if a.keep else pathlib.Path(stack.enter_context(tempfile.TemporaryDirectory()))
        work.mkdir(parents=True, exist_ok=True)
        for s in scenes:
            t = time.monotonic()
            cap = work/f"{s.name}.cf32"
            try:
                s.make(cap)
                s.shoot(cap, work, out/f"ui_{s.name}.png")
                print(f"{out/f'ui_{s.name}.png'} ({time.monotonic() - t:.0f} s)")
            except Exception as e: # one scene failing does not stop the others
                failed.append(s.name)
                print(f"FAILED {s.name}: {e}", file=sys.stderr)
    if not failed and not a.scene: # (a whole set, taken now: tests/unit/policy/test_screenshots.py compares it with the release)
        (out/"VERSION").write_text(rp.__version__ + "\n", encoding="utf-8")
    if failed:
        sys.exit(f"{len(failed)} failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
