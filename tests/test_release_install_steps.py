"""The install steps MAINTAINING.md gives for the files of a GitHub Release, run as written.

pip and the virtual environment are stand-ins that record their calls; the Release
workflow runs the real ones. What is tested here is the order: nothing is installed
unless the files match the host's own record.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = ("scgsim-9.9.9-py3-none-any.whl", "scgsim-9.9.9-requirements.txt")


def _documented_steps() -> str:
    section = (ROOT / "MAINTAINING.md").read_text(encoding="utf-8")
    section = section.split("### Install from the Release files", 1)[1]
    block = re.search(r"```bash\n(.*?)```", section, re.DOTALL)
    assert block is not None
    return block[1].replace("<version>", "9.9.9")


@pytest.fixture
def host(tmp_path: Path) -> Path:
    """A folder with the two files, the host's record of them and a stand-in python3."""
    for name in FILES:
        (tmp_path / name).write_text(name, encoding="utf-8")
    (tmp_path / "registered.sha256").write_text(
        "".join(
            f"{hashlib.sha256(name.encode()).hexdigest()}  {name}\n" for name in FILES
        ),
        encoding="utf-8",
    )
    python3 = tmp_path / "bin" / "python3"
    python3.parent.mkdir()
    python3.write_text(
        "#!/bin/bash\n"
        "mkdir -p scgsim-env/bin\n"
        "printf '#!/bin/bash\\necho \"$*\" >> installs\\n' > scgsim-env/bin/python\n"
        "chmod +x scgsim-env/bin/python\n",
        encoding="utf-8",
    )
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
            f"-m pip install --require-hashes -r {FILES[1]}",
            f"-m pip install --no-deps {FILES[0]}",
        ],
    )


@pytest.mark.parametrize("name", FILES)
def test_a_file_that_differs_from_the_record_installs_nothing(host, name):
    """A replaced wheel or list stops the steps before the first install."""
    (host / name).write_text("replaced", encoding="utf-8")
    status, installs = _run(host)
    assert status != 0
    assert installs == []
