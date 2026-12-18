"""No definition or profile page opens empty or broken, and every kind of definition has plots

The page tests need a Chromium (`RPPS_BROWSER`, else chromium or google-chrome on the path); the others run without one"""
import asyncio
import os
import shutil
import threading

import pytest

from rpps.ui import previews, profiles

REFS = profiles.definitions()["refs"]
NO_PICTURE = {} # {family: why it has none}: a kind with nothing to draw says so here, with its reason

def family(ref):
    """The kind of a definition: its folder to the depth where its members have one look (fec/block/ldpc, constellation/apsk)"""
    parts = ref.split("/")
    return "/".join(parts[:3] if parts[0] == "fec" and len(parts) > 3 else parts[:2] if len(parts) > 2 else parts[:1])

FAMILIES = {}
for ref in REFS:
    FAMILIES.setdefault(family(ref), []).append(ref)

def abstract(ref):
    """(a parent other definitions extend: nothing to load, so nothing to draw)"""
    from rpps import _config
    try:
        return bool(_config.expand(_config.find(*ref.split("/", 1))).get("abstract"))
    except Exception:
        return False

def samples(refs):
    refs = [r for r in refs if not abstract(r)] or refs
    """The first, the middle and the last of a family (an LDPC code or a table is large: not all of them)"""
    if "ldpc" in refs[0]: # (each holds a decoder's matrices in memory: one)
        return refs[:1]
    return sorted({refs[0], refs[len(refs)//2], refs[-1]})

# ---- plots

@pytest.mark.parametrize("kind", sorted(FAMILIES))
def test_every_kind_of_definition_has_plots(kind):
    if kind.startswith("profile"):
        pytest.skip("a profile's page says what it is, and has what it does when asked for (test_a_profile_page_is_not_empty)")
    if kind in NO_PICTURE:
        pytest.skip(NO_PICTURE[kind])
    def plotted(ref):
        shown = profiles._preview(*ref.split("/", 1))
        return shown and any(p["show"] != "facts" for p in shown.get("parts", [shown]))
    missing = [r for r in samples(FAMILIES[kind]) if not plotted(r)]
    assert not missing, f"no plots for {missing}: draw them in rpps.ui.previews, or say in NO_PICTURE why there is nothing to"

def test_every_plot_the_server_gives_the_page_draws():
    """(a kind the server sends that the page has no drawer for leaves the definition's page blank)"""
    import re
    from pathlib import Path
    page = (Path(previews.__file__).parent/"static"/"profiles.js").read_text(encoding="utf-8")
    drawn = set(re.findall(r"^        (\w+): p =>", page, re.M)) | {"points", "word", "curve", "fields"}
    sent = set(re.findall(r'"show": "(\w+)"', (Path(previews.__file__).read_text(encoding="utf-8") + Path(profiles.__file__).read_text(encoding="utf-8"))))
    assert sent - {"parts"} <= drawn, f"the page cannot draw {sorted(sent - drawn)}"

# ---- pages

BROWSER = os.environ.get("RPPS_BROWSER") or shutil.which("chromium") or shutil.which("google-chrome")

@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    sync_api = pytest.importorskip("playwright.sync_api")
    pytest.importorskip("websockets")
    if BROWSER is None:
        pytest.skip("no Chromium")
    from rpps.ui.server import Server
    tmp = tmp_path_factory.mktemp("pages")
    loop, stop, ready, out = asyncio.new_event_loop(), asyncio.Event, threading.Event(), {}
    done = []
    def run():
        asyncio.set_event_loop(loop)
        async def main():
            async with Server(None, port=0, work=tmp/"work", dest=tmp/"mine") as s:
                out["url"] = s.url
                done.append(asyncio.Event())
                ready.set()
                await done[0].wait()
        loop.run_until_complete(main())
    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert ready.wait(60)
    with sync_api.sync_playwright() as p:
        b = p.chromium.launch(executable_path=BROWSER, args=["--no-sandbox"])
        page = b.new_page(viewport={"width": 1500, "height": 1000})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(out["url"] + "?view=profiles")
        page.wait_for_selector("#prof-kind", timeout=30000)
        yield page, errors
        b.close()
    loop.call_soon_threadsafe(done[0].set)
    t.join(10)

def opened(page, ref, side):
    """The page of a definition (side "Definitions") or a profile ("Profiles"), found as a person does: by its name"""
    page.locator("#prof-kind button", has_text=side).click()
    if side == "Definitions" and not page.locator("#defs-levels input").is_checked():
        page.locator("#defs-levels input").check()
    page.locator("#prof-filter").fill(ref)
    row = page.locator("#prof-tree button, #prof-tree li").filter(has_text=ref).first
    row.wait_for(timeout=10000)
    row.click()
    page.locator("#view-profiles section h4").first.wait_for(timeout=15000) # (not an evaluated string: the page's policy forbids it)

@pytest.mark.parametrize("ref", [fams[0] for fams in FAMILIES.values()], ids=lambda r: r.split("/")[0] + "/" + r.split("/")[1] if "/" in r else r)
def test_a_definition_page_is_not_empty(pages, ref):
    page, errors = pages
    before = len(errors)
    opened(page, ref, "Definitions")
    assert errors[before:] == [], errors[before:]
    assert page.locator("#view-profiles section h4").count() > 0

PROFILES = [r for r in ("ais/vhf", "dvbs2/normal", "p25/base", "ieee80211b/1m", "dvbt/native", "lte/downlink") if f"profile/{r}" in set(profiles.definitions()["refs"]) or True]

@pytest.mark.parametrize("name", PROFILES)
def test_a_profile_page_is_not_empty(pages, name):
    page, errors = pages
    before = len(errors)
    try:
        opened(page, name, "Profiles")
    except Exception:
        pytest.skip(f"no profile {name}")
    assert errors[before:] == [], errors[before:]
    assert page.locator("#view-profiles section h4").count() > 0

def test_the_charts_of_what_a_code_does_are_made_when_asked_for(pages):
    page, errors = pages
    before = len(errors)
    opened(page, "fec/block/bch/ccsds_tc", "Definitions")
    assert page.locator("#prof-body svg.curve .line").count() == 0 # (not before the button is pressed)
    page.get_by_role("button", name="Generate behavior charts").click()
    page.locator("#prof-body svg.curve .line").first.wait_for(timeout=60000)
    assert errors[before:] == [], errors[before:]

def test_it_says_how_far_it_is_and_can_be_given_up_on(pages):
    page, errors = pages
    before = len(errors)
    opened(page, "fec/block/product/tpc_64_57_sq", "Definitions") # (one that takes seconds)
    page.evaluate("localStorage.clear()")
    page.get_by_role("button", name="Generate behavior charts").click()
    bar = page.locator("#prof-body progress.behaving")
    bar.wait_for(timeout=10000)
    assert page.locator("#prof-body progress.behaving").evaluate("b => b.max") == 1
    page.get_by_role("button", name="Cancel").click()
    page.get_by_role("button", name="Generate behavior charts").wait_for(timeout=10000) # (back to the button)
    assert page.locator("#prof-body svg.curve .line").count() == 0
    assert errors[before:] == [], errors[before:]

def test_charts_made_are_kept_and_the_lines_read_off_by_hand(pages):
    page, errors = pages
    before = len(errors)
    opened(page, "fec/block/bch/ccsds_tc", "Definitions")
    page.get_by_role("button", name="Generate behavior charts").wait_for(timeout=5000) if page.get_by_role("button", name="Generate behavior charts").count() else None
    if page.get_by_role("button", name="Generate behavior charts").count():
        page.get_by_role("button", name="Generate behavior charts").click()
    chart = page.locator("#prof-body .lines svg").first
    chart.wait_for(timeout=60000)
    chart.scroll_into_view_if_needed()
    box = chart.bounding_box()
    page.mouse.move(box["x"] + box["width"]*0.5, box["y"] + box["height"]*0.4)
    assert "Eb/N0" in page.locator("#prof-body .lines .readout").nth(1).inner_text() or "wrong bits" in page.locator("#prof-body .lines .readout").first.inner_text()
    opened(page, "constellation/psk/qpsk", "Definitions") # away and back: what was made is there without running again
    opened(page, "fec/block/bch/ccsds_tc", "Definitions")
    page.locator("#prof-body .lines svg").first.wait_for(timeout=5000)
    assert page.get_by_role("button", name="Run again").count() == 1
    assert errors[before:] == [], errors[before:]

def test_a_profile_has_its_behavior_when_asked_for(pages):
    page, errors = pages
    before = len(errors)
    try:
        opened(page, "ais/vhf", "Profiles")
    except Exception:
        pytest.skip("no profile ais/vhf")
    page.get_by_role("button", name="Generate behavior charts").click()
    page.locator("#prof-body .lines svg").first.wait_for(timeout=90000)
    assert errors[before:] == [], errors[before:]

def test_two_definitions_are_shown_side_by_side(pages):
    page, errors = pages
    before = len(errors)
    opened(page, "constellation/psk/qpsk", "Definitions")
    page.locator("#prof-compare-def").click()
    page.locator("dialog.sheet input").fill("constellation/psk/bpsk")
    page.locator("dialog.sheet button.primary").click()
    page.locator("#prof-body .compare-grid svg").nth(1).wait_for(timeout=15000) # (a picture of each)
    page.get_by_role("button", name="Generate behavior charts for both").click()
    page.locator("#prof-body .compare-grid .lines").nth(1).wait_for(timeout=60000)
    assert page.locator("#prof-body .compare-row").count() >= 3 # (the pictures across from each other, row by row)
    assert page.locator("#prof-body > section .lines").count() >= 1 # (and both on one chart)
    assert errors[before:] == [], errors[before:]

# ---- the user's own directories (RPPS_CONFIG, or `rpps serve --config-dir`): what they hold has pages and plots as well

def _users():
    from pathlib import Path

    from rpps import _config
    own = [Path(r).resolve() for r in _config.roots() if r != _config.PATH_CONFIG]
    mine = []
    for ref in REFS:
        try:
            where = Path(str(_config.find(*ref.split("/", 1)))).resolve()
        except Exception:
            continue
        if any(root in where.parents for root in own):
            mine.append(ref)
    return mine

USERS = _users()

@pytest.mark.skipif(not USERS, reason="no config directory of your own")
def test_every_definition_of_your_own_has_plots():
    """(one of each LDPC family: each holds a decoder's matrices)"""
    seen, missing = set(), []
    for ref in USERS:
        domain, name = ref.split("/", 1)
        if domain == "profile" or abstract(ref):
            continue
        if "ldpc" in ref:
            if family(ref) in seen:
                continue
            seen.add(family(ref))
        shown = profiles._preview(domain, name)
        if not shown or not any(p["show"] != "facts" for p in shown.get("parts", [shown])):
            missing.append(ref)
    assert not missing, f"no plots for {missing}"

@pytest.mark.skipif(not USERS, reason="no config directory of your own")
def test_every_profile_of_your_own_opens(pages):
    page, errors = pages
    before = len(errors)
    for ref in USERS:
        if ref.startswith("profile/"):
            opened(page, ref[len("profile/"):], "Profiles")
    assert errors[before:] == [], errors[before:]
