"""The install steps MAINTAINING.md gives for the files of a GitHub Release, run as written.

Most tests use stand-ins for pip and the environment that record their calls, and look
at the order: nothing is installed unless both files match the SHA-256 the host
recorded and the environment is new, and an earlier install stays as it is. The last
ones run the real pip on two small wheels, with settings of the host that change what
it does.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WHEEL = "scgsim-9.9.9-py3-none-any.whl"
LOCKED = "scgsim-9.9.9-requirements.txt"
ENVIRONMENT = "scgsim-9.9.9"
NEW_ENVIRONMENT = """#!/bin/bash
[ "$1 $2 $3" = "-I -m venv" ] || exit 1
mkdir -p "$4/bin"
printf '#!/bin/bash\\necho "$*" >> installs\\n' > "$4/bin/python"
chmod +x "$4/bin/python"
"""


def _documented_steps(folder: Path | None = None) -> str:
    """The block for version 9.9.9 and the files in ``folder``, or files that each hold their own name."""
    section = (ROOT / "MAINTAINING.md").read_text(encoding="utf-8")
    section = section.split("### Install from the Release files", 1)[1]
    block = re.search(r"```bash\n(.*?)```", section, re.DOTALL)
    assert block is not None
    steps = block[1].replace("<version>", "9.9.9")
    for placeholder, name in (("wheel", WHEEL), ("list", LOCKED)):
        content = name.encode() if folder is None else (folder / name).read_bytes()
        recorded = hashlib.sha256(content).hexdigest()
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
            f"-I -m pip --isolated install --require-hashes -r {LOCKED}",
            f"-I -m pip --isolated install --no-deps {WHEEL}",
            "-I -c import scgsim",
        ],
    )


@pytest.mark.parametrize("name", [WHEEL, LOCKED])
def test_a_file_that_differs_from_the_record_changes_nothing(host, name):
    """A replaced or missing wheel or list stops the steps before the environment is made."""
    (host / name).write_text("replaced", encoding="utf-8")
    status, installs = _run(host)
    assert (status != 0, installs) == (True, [])
    (host / name).unlink()
    status, installs = _run(host)
    assert (status != 0, installs) == (True, [])
    assert not (host / ENVIRONMENT).exists()


@pytest.mark.parametrize("files_match", [True, False])
def test_an_earlier_install_stays_as_it_is(host, files_match):
    """A second run of the same version neither installs into the folder nor empties it."""
    assert _run(host)[0] == 0
    (host / "installs").unlink()
    kept = host / ENVIRONMENT / "kept"
    kept.write_text("in use", encoding="utf-8")
    if not files_match:
        (host / WHEEL).write_text("replaced", encoding="utf-8")
    status, installs = _run(host)
    assert (status != 0, installs) == (True, [])
    assert kept.read_text(encoding="utf-8") == "in use"


def test_a_failed_new_environment_installs_nothing(host):
    """Without its environment, nothing is installed, wherever else a Python is."""
    (host / "bin" / "python3").write_text("#!/bin/bash\nexit 1\n", encoding="utf-8")
    assert _run(host) == (1, [])


def _write_wheel(folder: Path, name: str) -> Path:
    """A wheel of ``name`` 9.9.9 that holds one empty module."""
    wheel = folder / f"{name}-9.9.9-py3-none-any.whl"
    info = f"{name}-9.9.9.dist-info"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(f"{name}.py", "")
        archive.writestr(
            f"{info}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: 9.9.9\n"
        )
        archive.writestr(
            f"{info}/WHEEL",
            "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        archive.writestr(f"{info}/RECORD", "")
    return wheel


def _run_real_steps(folder: Path, **settings: str) -> bool:
    """Whether the documented steps, with the real pip and ``settings`` of the host, succeed."""
    dependency = _write_wheel(folder, "dependency")
    digest = hashlib.sha256(dependency.read_bytes()).hexdigest()
    (folder / LOCKED).write_text(
        f"dependency @ {dependency.as_uri()} --hash=sha256:{digest}\n", encoding="utf-8"
    )
    _write_wheel(folder, "scgsim")
    python3 = folder / "bin" / "python3"
    python3.parent.mkdir()
    python3.write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    python3.chmod(0o755)
    path = f"{python3.parent}{os.pathsep}{os.environ['PATH']}"
    steps = subprocess.run(
        ["bash", "-c", _documented_steps(folder)],
        cwd=folder,
        env={"PATH": path, "HOME": str(folder), **settings},
        capture_output=True,
        check=False,
    )
    return steps.returncode == 0


def _earlier_install(folder: Path) -> Path:
    """The packages of an earlier environment, where SCGSim is in use, and a pip configuration that names them."""
    earlier = folder / "earlier"
    earlier.mkdir()
    (earlier / "scgsim.py").write_text("in use", encoding="utf-8")
    (folder / "pip.conf").write_text(
        f"[install]\ntarget = {earlier}\nupgrade = true\n", encoding="utf-8"
    )
    return earlier


@pytest.mark.parametrize("source", ["variables", "configuration file"])
def test_settings_of_the_host_do_not_send_the_install_elsewhere(tmp_path, source):
    """Told to install over an earlier environment, or nothing, pip still fills the new one and no other."""
    earlier = _earlier_install(tmp_path)
    settings = {
        "variables": {
            "PIP_TARGET": str(earlier),
            "PIP_UPGRADE": "1",
            "PIP_DRY_RUN": "1",
            "PYTHONPATH": str(earlier),
        },
        "configuration file": {"PIP_CONFIG_FILE": str(tmp_path / "pip.conf")},
    }[source]
    assert _run_real_steps(tmp_path, **settings)
    installed = (tmp_path / ENVIRONMENT).glob("lib/python*/site-packages/*.py")
    assert {path.stem for path in installed} >= {"dependency", "scgsim"}
    assert [path.name for path in earlier.iterdir()] == ["scgsim.py"]
    assert (earlier / "scgsim.py").read_text(encoding="utf-8") == "in use"
