"""The page's scripts, read as text (there is no JavaScript engine here): no function declared twice in one scope"""
import re
from collections import Counter
from pathlib import Path

import pytest

from rpps.ui import previews

STATIC = Path(previews.__file__).parent/"static"

@pytest.mark.parametrize("script", sorted(p.name for p in STATIC.glob("*.js")))
def test_no_function_is_declared_twice_in_a_script(script):
    text = (STATIC/script).read_text(encoding="utf-8")
    # (the declarations of one indent: a block's own, so that two functions that each have an inner `done` are not one)
    for indent in {len(m.group(1)) for m in re.finditer(r"^( *)function \w+", text, re.M)}:
        names = Counter(re.findall(rf"^ {{{indent}}}(?:async )?function (\w+)", text, re.M))
        twice = [n for n, c in names.items() if c > 1 and indent <= 4]
        assert not twice, f"{script}: declared more than once: {twice}"

def test_charts_gives_each_chart_once():
    text = (STATIC/"charts.js").read_text(encoding="utf-8")
    given = re.search(r"return \{([^}]*)\};\n\}\)\(\);", text).group(1).replace(" ", "").split(",")
    assert len(given) == len(set(given))
    assert all(re.search(rf"^    (?:function {n}\b|const {n}\b)", text, re.M) for n in given)

def test_what_a_script_takes_from_charts_is_not_declared_again_in_it():
    for script in ("profiles.js",):
        text = (STATIC/script).read_text(encoding="utf-8")
        taken = re.search(r"const \{([^}]*)\} = charts;", text).group(1).replace(" ", "").split(",")
        again = [n for n in taken if re.search(rf"^\s+(?:function {n}\b|(?:const|let) {n}\b(?! *[,}}]))", text, re.M)]
        assert not again, f"{script} takes {again} from charts and declares them too"
