"""The steps that publish the files of a GitHub Release and those that install them, run as written.

MAINTAINING.md gives the install steps. Most tests use stand-ins for pip and the
environment that record their calls, and look at the order: nothing is installed
unless both files match the SHA-256 the host recorded and the environment is new,
and an earlier install stays as it is. Others run the real pip on two small wheels, with settings of the host that change what it does.
The last ones run the publish step of the Release workflow with a stand-in for gh.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import textwrap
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


def _run(host: Path, umask: int = 0o022) -> tuple[int, list[str]]:
    """The exit status of the documented steps and the pip calls they made."""
    status = subprocess.run(
        ["bash", "-c", _documented_steps()],
        cwd=host,
        env={"PATH": f"{host / 'bin'}{os.pathsep}{os.environ['PATH']}"},
        umask=umask,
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
            f"-I -m pip --isolated install --require-hashes --only-binary :all: -r {ENVIRONMENT}/{LOCKED}",
            f"-I -m pip --isolated install --no-deps {ENVIRONMENT}/{WHEEL}",
            "-I -c import scgsim",
        ],
    )


@pytest.mark.parametrize("name", [WHEEL, LOCKED])
@pytest.mark.parametrize("missing", [False, True])
def test_a_file_that_differs_from_the_record_installs_nothing(host, name, missing):
    """A replaced or missing wheel or list stops the steps before the environment is made."""
    if missing:
        (host / name).unlink()
    else:
        (host / name).write_text("replaced", encoding="utf-8")
    status, installs = _run(host)
    assert (status != 0, installs) == (True, [])
    assert not (host / ENVIRONMENT / "bin").exists()


def test_a_download_replaced_after_the_comparison_is_not_installed(host):
    """The environment is made after the comparison; the downloads change just before it."""
    replace = f"echo replaced | tee {WHEEL} {LOCKED}\n"
    python3 = host / "bin" / "python3"
    python3.write_text(
        NEW_ENVIRONMENT.replace("mkdir -p", f"{replace}mkdir -p"), encoding="utf-8"
    )
    status, installs = _run(host)
    assert status == 0
    assert (host / WHEEL).read_text(encoding="utf-8") == "replaced\n"
    given = [host / call.split()[-1] for call in installs[:2]]
    assert [path.read_text(encoding="utf-8") for path in given] == [LOCKED, WHEEL]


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


def test_other_users_cannot_reach_the_copies(host):
    """Also where new files are open to the group, as the downloads are here."""
    for name in (WHEEL, LOCKED):
        (host / name).chmod(0o664)
    assert _run(host, umask=0o002)[0] == 0
    assert (host / ENVIRONMENT).stat().st_mode & 0o777 == 0o700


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


def _run_real_steps(
    folder: Path, digest: str | None = None, **settings: str
) -> subprocess.CompletedProcess[str]:
    """The documented steps, run with the real pip and ``settings`` of the host.

    ``digest`` is what the list states for the dependency, by default its SHA-256.
    """
    dependency = _write_wheel(folder, "dependency")
    digest = digest or hashlib.sha256(dependency.read_bytes()).hexdigest()
    (folder / LOCKED).write_text(
        f"dependency @ {dependency.as_uri()} --hash=sha256:{digest}\n", encoding="utf-8"
    )
    _write_wheel(folder, "scgsim")
    python3 = folder / "bin" / "python3"
    python3.parent.mkdir()
    python3.write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    python3.chmod(0o755)
    path = f"{python3.parent}{os.pathsep}{os.environ['PATH']}"
    return subprocess.run(
        ["bash", "-c", _documented_steps(folder)],
        cwd=folder,
        env={"PATH": path, "HOME": str(folder), **settings},
        capture_output=True,
        text=True,
        check=False,
    )


def _installed(folder: Path) -> set[str]:
    """The modules in the environment the documented steps made."""
    modules = (folder / ENVIRONMENT).glob("lib/python*/site-packages/*.py")
    return {path.stem for path in modules}


def test_a_dependency_with_another_hash_stops_the_install(tmp_path):
    """The list is the recorded one, but the dependency pip gets is not the one it locks."""
    steps = _run_real_steps(tmp_path, digest="0" * 64)
    assert steps.returncode != 0
    assert "DO NOT MATCH THE HASHES" in steps.stderr
    assert not _installed(tmp_path) & {"dependency", "scgsim"}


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
    steps = _run_real_steps(tmp_path, **settings)
    assert steps.returncode == 0, steps.stderr
    assert _installed(tmp_path) >= {"dependency", "scgsim"}
    assert [path.name for path in earlier.iterdir()] == ["scgsim.py"]
    assert (earlier / "scgsim.py").read_text(encoding="utf-8") == "in use"


def _published(folder: Path, sums: str, *names: str) -> list[str]:
    """The files the publish step gives to gh when the build left the files ``names`` and ``sums``."""
    workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    step = workflow.split("- name: Tag this commit and publish its Release", 1)[1]
    script = textwrap.dedent(step.split("run: |\n", 1)[1])
    files = folder / "dist"
    files.mkdir()
    for name in names:
        (files / name).write_text(name, encoding="utf-8")
    (files / "SHA256SUMS").write_text(sums, encoding="utf-8")
    commands = folder / "bin"
    commands.mkdir()
    for name, content in (("python", ""), ("gh", 'printf "%s\\n" "$@" > ../published')):
        (commands / name).write_text(f"#!/bin/bash\n{content}\n", encoding="utf-8")
        (commands / name).chmod(0o755)
    subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=folder,
        env={
            "PATH": f"{commands}{os.pathsep}{os.environ['PATH']}",
            "RUNNER_TEMP": str(folder),
            "VERSION": "9.9.9",
        },
        capture_output=True,
        check=False,
    )
    published = folder / "published"
    return published.read_text().splitlines()[-3:] if published.exists() else []


def _sums(*names: str) -> str:
    """The SHA256SUMS of the files ``names``, each of which holds its own name."""
    return "".join(
        f"{hashlib.sha256(name.encode()).hexdigest()}  {name}\n" for name in names
    )


def test_the_files_the_build_listed_are_published(tmp_path):
    """The wheel, the locked list and SHA256SUMS."""
    published = _published(tmp_path, _sums(WHEEL, LOCKED), WHEEL, LOCKED)
    assert published == [WHEEL, LOCKED, "SHA256SUMS"]


@pytest.mark.parametrize("missing", [WHEEL, LOCKED])
@pytest.mark.parametrize("missing_from", ["the list", "the folder", "both"])
def test_a_missing_file_stops_the_release(tmp_path, missing, missing_from):
    """Both files must be there and in SHA256SUMS; one that is in neither place is missed as well."""
    rest = [name for name in (WHEEL, LOCKED) if name != missing]
    listed = [WHEEL, LOCKED] if missing_from == "the folder" else rest
    there = [WHEEL, LOCKED] if missing_from == "the list" else rest
    assert _published(tmp_path, _sums(*listed), *there) == []


def test_a_file_that_changed_after_the_build_stops_the_release(tmp_path):
    """SHA256SUMS has the hash of another list."""
    sums = f"{_sums(WHEEL)}{'0' * 64}  {LOCKED}\n"
    assert _published(tmp_path, sums, WHEEL, LOCKED) == []
