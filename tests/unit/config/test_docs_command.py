"""`rpps docs`: the guides and examples the package carries"""
from pathlib import Path

from rpps.cli import main

def out(capsys, *args):
    assert main(["docs", *args]) == 0
    return capsys.readouterr().out

def test_lists_the_guides_and_examples(capsys):
    said = out(capsys)
    assert "definitions" in said and "own_definitions.py" in said

def test_a_guide_is_printed_with_the_examples_it_embeds(capsys):
    said = out(capsys, "definitions")
    assert "# Definitions" in said and "--8<--" not in said and "import rpps" in said

def test_an_example_is_printed(capsys):
    assert "import rpps" in out(capsys, "own_definitions.py")

def test_a_name_it_does_not_have_is_said(capsys):
    assert main(["docs", "definitons"]) == 1
    assert "did you mean 'definitions'" in capsys.readouterr().err

def test_copies_them_where_asked(tmp_path, capsys):
    out(capsys, "--copy", str(tmp_path / "mine"))
    assert (tmp_path / "mine" / "guide" / "definitions.md").is_file()
    assert (tmp_path / "mine" / "examples" / "own_definitions.py").is_file()
    assert main(["docs", "--copy", str(tmp_path / "mine")]) == 1 # (not over what is there)
