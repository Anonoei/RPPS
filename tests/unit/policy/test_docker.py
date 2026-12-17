"""The release image (docker/Dockerfile) installs the version being worked on, the one the next release is: the
version in pyproject.toml, which the release workflow also passes (RPPS_VERSION), and the build can only succeed once
that release is on PyPI"""
import re

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib
from pathlib import Path

ROOT = Path(__file__).parents[3]


def test_the_release_image_installs_the_current_version():
    current = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    text = (ROOT / "docker" / "Dockerfile").read_text()
    assert re.findall(r"^ARG RPPS_VERSION=(\S+)$", text, re.M) == [current], \
        f"docker/Dockerfile's RPPS_VERSION is not the current version, {current}"
    assert "$RPPS_VERSION" in text and "${" not in text # (a plain variable, no template)
