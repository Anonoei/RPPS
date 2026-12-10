"""The release image (docker/Dockerfile) installs this release: bumpver does not write it"""
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[3]


def test_the_release_image_installs_this_release():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    pinned = re.findall(r'"rpps\[gpu\]==([^"]+)"', (ROOT / "docker" / "Dockerfile").read_text())
    assert pinned == [version], f"docker/Dockerfile installs {pinned}: change it to this release, {version}"
