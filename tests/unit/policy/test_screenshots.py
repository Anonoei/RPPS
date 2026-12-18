"""The screenshots of rpps serve (media/) are of this release: `python tools/screenshots.py` takes them again and stamps them"""
import re

import pytest

import rpps
from support.paths import ROOT

MEDIA = ROOT / "media"
needs_source = pytest.mark.skipif(not (ROOT / "tools" / "screenshots.py").is_file(), reason="the source tree")


def minor(version):
    return ".".join(version.split(".")[:2])


@needs_source
def test_screenshots_are_of_this_minor_release():
    stamp = (MEDIA / "VERSION").read_text(encoding="utf-8").strip()
    assert minor(stamp) == minor(rpps.__version__), (
        f"media/ holds the screenshots of {stamp}, this is {rpps.__version__}: run `python tools/screenshots.py`, look at "
        "each picture, and commit media/ (docs/contributing.md, To release)")


@needs_source
def test_every_picture_a_page_shows_is_in_media():
    shown = set()
    for page in [ROOT / "README.md", *(ROOT / "docs").rglob("*.md")]:
        shown |= set(re.findall(r"/media/(ui_[a-z_]+\.png)", page.read_text(encoding="utf-8")))
    assert shown and all((MEDIA / name).is_file() for name in shown), shown - {p.name for p in MEDIA.glob("*.png")}
