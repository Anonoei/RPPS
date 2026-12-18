"""The page's colors are in one place: theme.css"""
import re
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[3]/"src"/"rpps"/"ui"/"static"
LITERAL = re.compile(r"(?<![\w&])#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})\b|\b(?:hsla?|rgba?)\(\s*\d")

@pytest.mark.parametrize("name", sorted(p.name for p in STATIC.iterdir() if p.suffix in (".css", ".js") and p.name != "theme.css"))
def test_no_color_is_written_outside_the_theme(name):
    found = [f"{name}:{n}: {line.strip()}" for n, line in enumerate((STATIC/name).read_text(encoding="utf-8").splitlines(), 1)
             if LITERAL.search(re.sub(r'\$\("[^"]*"\)', "", line))]
    assert not found, "name a color of theme.css instead:\n" + "\n".join(found)
