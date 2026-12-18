"""The page's side of taking a signal apart by hand (slicer, spans, table, generator), in a real browser

Skipped where there is none: playwright and a Chromium (`RPPS_BROWSER`, else chromium or google-chrome on the path)"""
import asyncio
import os
import shutil
import threading

import numpy as np
import pytest

sync_api = pytest.importorskip("playwright.sync_api")
pytest.importorskip("websockets")
BROWSER = os.environ.get("RPPS_BROWSER") or shutil.which("chromium") or shutil.which("google-chrome")
pytestmark = pytest.mark.skipif(BROWSER is None, reason="no Chromium")

from rpps.ui.server import Server

FS, SPS = 250e3, 25

def plot_is(page, pane, plot):
    """The plot a view shows, chosen as a person does: its name in the view's header opens the menu of plots"""
    pane.locator(".plot-choice").click()
    page.locator(f".plottile[data-plot='{plot}']").click()


@pytest.fixture
def served(tmp_path):
    """-> start(path, **source) -> the address of a server of that file, in a thread of its own; stopped afterwards"""
    loop, stop, ready, out = asyncio.new_event_loop(), [], threading.Event(), {}
    def run(path, source):
        asyncio.set_event_loop(loop)
        done = asyncio.Event()
        stop.append(done)
        async def main():
            async with Server(path, port=0, work=tmp_path/"work", dest=tmp_path/"mine", **source) as s:
                out["url"] = s.url
                ready.set()
                await done.wait()
        loop.run_until_complete(main())
    threads = []
    def start(path=None, **source):
        t = threading.Thread(target=run, args=(path, source), daemon=True)
        t.start()
        threads.append(t)
        assert ready.wait(30)
        return out["url"]
    yield start
    if stop:
        loop.call_soon_threadsafe(stop[0].set)
    for t in threads:
        t.join(10)

@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        b = p.chromium.launch(executable_path=BROWSER, args=["--no-sandbox"])
        yield b
        b.close()

@pytest.fixture
def page(browser):
    pg = browser.new_page(viewport={"width": 1500, "height": 900}, bypass_csp=True) # (so that the test can ask the page things)
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    yield pg
    pg.close()
    assert errors == []

def layers(pg):
    return [c.inner_text().replace("\n", " ") for c in pg.locator("#chain .layer").all()]

def waits(pg, count):
    pg.wait_for_function(f"document.querySelectorAll('#chain .layer').length >= {count}", timeout=30000)

@pytest.fixture
def fsk(tmp_path):
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 2, 400)
    ph = 2*np.pi*np.cumsum(np.repeat(np.where(bits, 1, -1)*20e3, SPS))/FS
    x = 0.5*np.exp(1j*ph) + 0.02*(rng.standard_normal(len(ph)) + 1j*rng.standard_normal(len(ph)))
    x.astype(np.complex64).tofile(tmp_path/"fsk.cf32")
    return tmp_path/"fsk.cf32"

def test_slicer_demodulates_and_slices(served, page, fsk):
    page.goto(served(fsk, fs=FS, sps=SPS) + "?view=workbench")
    pane = page.locator("#panes .pane").nth(1)
    plot_is(page, pane, "slicer")
    pane.get_by_role("button", name="Demodulate").wait_for()
    pane.get_by_role("button", name="Demodulate").click()
    waits(page, 2)
    assert "FM demodulate" in layers(page)[1]
    pane.get_by_role("button", name="Slice ▸").click()
    waits(page, 5)
    for layer, step in zip(layers(page)[1:], ("FM demodulate", "Offset and gain", "Recover timing", "Demap")):
        assert step in layer
    assert "bits" in layers(page)[-1] and "fixed" in layers(page)[-2]

def test_a_span_dragged_is_muted_and_the_threshold_dragged_moves(served, page, fsk):
    page.goto(served(fsk, fs=FS, sps=SPS) + "?view=workbench")
    pane = page.locator("#panes .pane").nth(1)
    plot_is(page, pane, "slicer")
    pane.get_by_role("button", name="Demodulate").wait_for()
    box = pane.locator("canvas").bounding_box()
    y = box["y"] + box["height"]*0.15 # (not on the dashed threshold, which sits about the middle: a drag there moves it)
    page.mouse.move(box["x"] + box["width"]*0.3, y)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"]*0.5, y, steps=5)
    page.mouse.up()
    assert pane.get_by_role("button", name="Mute").is_enabled()
    pane.get_by_role("button", name="Mute").click()
    waits(page, 2)
    assert "Erase" in layers(page)[1]
    pane.get_by_role("button", name="Delete").wait_for()
    assert pane.get_by_role("button", name="Mute").is_disabled()   # (the span was used)

def frames(path):
    rng = np.random.default_rng(1)
    rows = [np.concatenate([[1, 0, 1, 0, 1, 0, 1, 0], np.unpackbits(np.array([i], np.uint8)), rng.integers(0, 2, 16)]) for i in range(40)]
    np.concatenate(rows).astype(np.uint8).tofile(path)

def test_fields_are_named_on_the_table(served, page, tmp_path):
    frames(tmp_path/"f.bits")
    page.goto(served(tmp_path/"f.bits", kind="bits") + "?view=workbench")
    pane = page.locator("#panes .pane").nth(1)
    plot_is(page, pane, "table")
    width = pane.locator("input[type=number]").first
    width.fill("32")
    width.dispatch_event("change")
    for first, last, name, kind in ((0, 7, "sync", "constant"), (8, 15, "seq", "counter")):
        pane.locator(f'span.b[data-r="0"][data-c="{first}"]').click()
        pane.locator(f'span.b[data-r="0"][data-c="{last}"]').click(modifiers=["Shift"])
        pane.get_by_placeholder("field name").fill(name)
        pane.locator("select[title='what the field is']").select_option(kind)
        pane.get_by_role("button", name="Name bits").click()
    assert pane.locator(".chip").count() == 2
    pane.locator("td.number").nth(0).click()                       # row 0 as the reference
    assert pane.locator(".diff").count() > 0
    pane.get_by_text("only what differs").click()
    assert pane.locator(".b").count() < 32*30                      # (only the columns that differ)
    pane.get_by_role("button", name="Read by names").click()
    waits(page, 2)
    assert "Read header" in layers(page)[1] and "40 messages" in layers(page)[1]

def test_the_generator_makes_and_opens_a_recording(served, page):
    page.goto(served() + "?view=generator")
    page.locator("#gen-profile").fill("zwave/r2")
    page.locator("#gen-profile").dispatch_event("change")
    page.locator('#gen-fields input[name="src"]').wait_for(state="attached")
    page.locator("summary", has_text="Header fields").click() # (the fields are folded)
    page.locator('#gen-fields input[name="src"]').wait_for()
    page.locator("#gen-data").fill("hello")
    page.locator('#gen-fields input[name="src"]').fill("3")
    page.locator("#gen-make").click()
    page.wait_for_function("document.getElementById('gen-made').textContent.includes('samples')", timeout=60000)
    assert not page.locator("#gen-notx").is_hidden() and page.locator("#gen-tx").is_hidden()   # (no --allow-tx)
    page.locator("#gen-open").click()
    page.wait_for_function("document.getElementById('source').textContent.includes('samples')", timeout=30000)
    assert page.locator("#folder").inner_text().endswith(".sigmf")

def test_the_bursts_are_in_the_workbench_not_a_tab_of_their_own(served, page, tmp_path):
    from support.hopper import hopper
    served_at = served(hopper(tmp_path/"hop.cf32"), fs=1e6)
    page.goto(served_at + "?view=workbench")
    page.wait_for_selector("#bursts-find:not([disabled])", timeout=30000)
    assert page.locator('#tabs [data-tab="bursts"]').count() == 0
    assert page.locator("#bursts-top").is_hidden() # (no map before there is something to draw)
    page.click("#bursts-find")
    page.wait_for_selector("#bursts-top:not([hidden])", timeout=60000)
    page.wait_for_selector("#systems button", timeout=60000)
    assert "99 bursts" in page.locator("#systems li").first.inner_text()
    assert page.locator("#view-workbench").is_visible()

def test_a_selection_is_shown_across_layers_and_views_are_zoomed_and_downloaded(served, page, fsk):
    page.goto(served(fsk, fs=FS, sps=SPS) + "?view=workbench")
    page.wait_for_selector("#panes canvas")
    spectrum = page.locator("#panes .pane").nth(0)
    spectrum.locator(".content").hover()
    page.mouse.wheel(0, -100)
    whole = spectrum.locator("button", has_text="Whole")
    whole.wait_for(state="visible")
    page.wait_for_function("document.querySelector('#readout') && !document.querySelector('#readout').hidden")
    whole.click()
    whole.wait_for(state="hidden")

    page.evaluate("shell.send({type: 'add', step: {wave: 'fm', h: 4}})")
    waits(page, 2)
    trace = page.locator("#panes .pane").nth(1)
    plot_is(page, trace, "iq")
    trace.get_by_text("drag across the trace").wait_for()
    page.wait_for_function("document.querySelectorAll('#panes canvas')[1].getBoundingClientRect().width > 600") # (drawn at its size)
    box = trace.locator("canvas").bounding_box()
    page.mouse.move(box["x"] + box["width"]*0.25, box["y"] + box["height"]/2)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"]*0.75, box["y"] + box["height"]/2, steps=4)
    page.mouse.up()
    page.wait_for_selector("#selection:not([hidden])")
    page.wait_for_function("document.querySelector('#selection').textContent.includes('samples')")
    with page.expect_download() as got:
        page.locator("#chain .layer.chosen button.download", has_text="selection").click()
    assert got.value.suggested_filename.endswith(".zip")
    page.keyboard.press("Escape")
    page.wait_for_selector("#selection", state="hidden")
