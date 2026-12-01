"""Check an *installed* rpps wheel: the kernel tests and the examples (used by cibuildwheel's test-command).

What a wheel can break is its compiled module and what it carries (the definitions). The whole suite runs on every push
(.github/workflows/tests.yml). The tests and examples are copied away from the checkout so `import rpps` can only find
the installed wheel."""
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
TESTS = ("tests/unit/native", "tests/unit/policy/test_examples.py")

with tempfile.TemporaryDirectory() as tmp:
    run = pathlib.Path(tmp)
    for name in ("tests", "examples"): # test_examples.py runs examples/
        shutil.copytree(ROOT / name, run / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "pyproject.toml", run / "pyproject.toml") # pytest's settings
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", "-n", "auto", "-m", "not slow", *TESTS], cwd=run))
