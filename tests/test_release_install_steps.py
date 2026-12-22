"""The install steps MAINTAINING.md gives for the files of a GitHub Release, run as written.

pip and the virtual environment are stand-ins that record their calls; the Release
workflow runs the real ones. What is tested here is the order: nothing is installed
unless the environment is new and both files match the SHA-256 the host recorded.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WHEEL = "scgsim-9.9.9-py3-none-any.whl"
LOCKED = "scgsim-9.9.9-requirements.txt"
NEW_ENVIRONMENT = """#!/bin/bash
mkdir -p scgsim-env/bin
printf '#!/bin/bash\\necho "$*" >> installs\\n' > scgsim-env/bin/python
chmod +x scgsim-env/bin/python
"""


def _documented_steps() -> str:
    """The block for version 9.9.9, whose files each hold their own name."""
    section = (ROOT / "MAINTAINING.md").read_text(encoding="utf-8")
    section = section.split("### Install from the Release files", 1)[1]
    block = re.search(r"```bash\n(.*?)```", section, re.DOTALL)
    assert block is not None
    steps = block[1].replace("<version>", "9.9.9")
    for placeholder, name in (("wheel", WHEEL), ("list", LOCKED)):
        recorded = hashlib.sha256(name.encode()).hexdigest()
        steps = steps.replace(f"<recorded SHA-256 of the {placeholder}>", recorded)
    assert not re.search(r"<(recorded|version)", steps)
    return steps


@pytest.fixture
def host(tmp_path: Path) -> Path:
    """A folder with the two files and a stand-in python3 that makes the environment."""
    for name in (WHEEL, LOCKED):
        (tmp_path / name).write_text(name, encoding="utf-8")
    python3 = tmp_path / "bin" / "python3"
    python3.parent.mkdir()
    python3.write_text(NEW_ENVIRONMENT, encoding="utf-8")
    python3.chmod(0o755)
    return tmp_path


def _run(host: Path) -> tuple[int, list[str]]:
    """The exit status of the documented steps and the pip calls they made."""
    status = subprocess.run(
        ["bash", "-c", _documented_steps()],
        cwd=host,
        env={"PATH": f"{host / 'bin'}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        check=False,
    ).returncode
    installs = host / "installs"
    return status, installs.read_text().splitlines() if installs.exists() else []


def test_files_that_match_the_record_are_installed(host):
    """The locked dependencies first, by hash, then the wheel alone."""
    assert _run(host) == (
        0,
        [
            f"-m pip install --require-hashes -r {LOCKED}",
            f"-m pip install --no-deps {WHEEL}",
        ],
    )


@pytest.mark.parametrize("name", [WHEEL, LOCKED])
def test_a_file_that_differs_from_the_record_installs_nothing(host, name):
    """A replaced or missing wheel or list stops the steps before the first install."""
    (host / name).write_text("replaced", encoding="utf-8")
    status, installs = _run(host)
    assert (status != 0, installs) == (True, [])
    (host / name).unlink()
    status, installs = _run(host)
    assert (status != 0, installs) == (True, [])


def test_a_failed_new_environment_installs_nothing(host):
    """An environment left by an earlier install is not used in its place."""
    assert _run(host)[0] == 0
    (host / "installs").unlink()
    (host / "bin" / "python3").write_text("#!/bin/bash\nexit 1\n", encoding="utf-8")
    assert _run(host) == (1, [])
