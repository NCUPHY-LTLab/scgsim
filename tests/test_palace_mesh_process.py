"""The process that writes ``palace.msh``: what it gets from its caller, and what its failure says."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scgsim.diagnostics import preparation_diagnostics
from scgsim.palace.mesh.process import lower_mesh_in_worker

MISSING = "OSError: libGLU.so.1: cannot open shared object file"


def failure_of(run_dir: Path) -> str:
    """Start the process in ``run_dir``, where it fails, and return the error its caller gets."""
    run_dir.mkdir()
    with pytest.raises(RuntimeError) as failure:
        lower_mesh_in_worker(
            source_mesh=run_dir / "module.msh",
            mesh_path=run_dir / "palace.msh",
            groups={},
            run_dir=run_dir,
        )
    return str(failure.value)


@pytest.fixture
def started(monkeypatch) -> list[dict[str, str]]:
    """The environment of each process that would start; none does, and each counts as one without a library."""
    environments = []

    def record(arguments, *, env, stderr, **_options):
        environments.append(env)
        stderr.write(f"Traceback\n{MISSING}\n\n")
        return subprocess.CompletedProcess(arguments, returncode=1)

    monkeypatch.setattr(subprocess, "run", record)
    return environments


@pytest.mark.parametrize(
    "name", ["LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH"]
)
@pytest.mark.parametrize("folders", ["lib:$deps;/opt/my libs:", ""])
def test_the_process_gets_the_library_path_of_its_caller_as_it_is(
    tmp_path, monkeypatch, started, name, folders
):
    """Only the system knows how to read one, also an empty one, so it is passed on unread."""
    monkeypatch.setenv(name, folders)
    failure_of(tmp_path / "run")
    assert started[0][name] == folders


def test_the_process_gets_nothing_else_of_its_callers_environment(
    tmp_path, monkeypatch, started
):
    """Its language and its PATH are fixed, and a library path nobody set stays unset."""
    monkeypatch.setenv("PATH", "/opt/mine:/usr/bin:/bin")
    monkeypatch.setenv("SOME_TOKEN", "secret")
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    failure_of(tmp_path / "run")
    (environment,) = started
    assert environment["LC_ALL"] == "C.UTF-8"
    assert "/opt/mine" not in environment["PATH"]
    assert not {"SOME_TOKEN", "LD_LIBRARY_PATH"} & set(environment)


def test_a_failure_names_the_missing_library(tmp_path, started):
    """It is in the error, with the logs that have the rest, and nothing asks to report it."""
    error = failure_of(tmp_path / "run")
    assert "exited with status 1; its output is in logs/" in error
    assert error.endswith(f"which ends with:\nTraceback\n{MISSING}")
    assert "report it to SCGSim" not in error
    assert len(started) == 1


NOTE = "Preparation diagnostics failed: OSError, OSError."


@pytest.mark.parametrize(
    ("log", "end"),
    [
        ("x" * 3_000_000 + " the reason", "xxx the reason"),
        (f"Traceback\n{MISSING}\n{NOTE}\n", f"\n{MISSING}\n{NOTE}"),
        (f"Traceback\n{MISSING}\n" + " \n" * 5_000 + "\u00a0" * 5_000, MISSING),
        ("x" * 1_999 + MISSING + "\n" * 1_999, MISSING),
    ],
    ids=[
        "a long line without an end",
        "a note of the diagnostics after the error",
        "blank text after it",
        "the error across two pieces that are read",
    ],
)
def test_a_failure_repeats_the_end_of_the_log(tmp_path, monkeypatch, log, end):
    """However long the log or its last line is, the error stays short."""

    def fail(arguments, *, stderr, **_options):
        stderr.write(log)
        return subprocess.CompletedProcess(arguments, returncode=1)

    monkeypatch.setattr(subprocess, "run", fail)
    error = failure_of(tmp_path / "run")
    assert error.endswith(end)
    assert len(error) < 3000


@pytest.mark.skipif(sys.platform != "linux", reason="the names are those of Linux")
@pytest.mark.parametrize(
    ("study", "library_path", "folder"),
    [
        ("study", "./lib", "./lib"),
        ("study", "$deps", "$deps"),
        ("study:one", "/nowhere:lib", "lib"),
    ],
)
def test_gmsh_itself_is_loaded_with_the_library_path_of_the_caller(
    tmp_path, monkeypatch, study, library_path, folder
):
    """The real process: a broken ``libGLU.so.1`` in a folder named from where the caller is, is the one it finds."""
    libraries = tmp_path / study / folder
    libraries.mkdir(parents=True)
    (libraries / "libGLU.so.1").touch()
    monkeypatch.chdir(tmp_path / study)
    monkeypatch.setenv("LD_LIBRARY_PATH", library_path)
    error = failure_of(tmp_path / "run")
    reason = f"Gmsh does not load: OSError: {folder}/libGLU.so.1: file too short"
    assert error.endswith(f"which ends with:\n{reason}")


@pytest.mark.skipif(sys.platform != "linux", reason="the names are those of Linux")
def test_a_missing_library_is_named_when_the_diagnostics_cannot_be_written(
    tmp_path, monkeypatch
):
    """The real process, whose profile is larger than a file may be: Python has a long note on that to print too."""
    import resource  # noqa: PLC0415 -- Windows has no such module, and the other tests do not need it

    (tmp_path / "libGLU.so.1").touch()
    monkeypatch.setenv("LD_LIBRARY_PATH", str(tmp_path))
    times = tmp_path.joinpath(*["d" * 200] * 12)
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    try:
        with preparation_diagnostics(times, profile=True):
            resource.setrlimit(resource.RLIMIT_FSIZE, (4096, limits[1]))
            error = failure_of(tmp_path / "run")
            resource.setrlimit(resource.RLIMIT_FSIZE, limits)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limits)
    profiles = sorted(path.stat().st_size for path in times.glob("*.pstats"))
    assert profiles[0] <= 4096 < profiles[1]
    assert error.endswith(f"OSError: {tmp_path}/libGLU.so.1: file too short")


def test_loading_gmsh_is_a_stage_of_the_preparation_diagnostics(tmp_path):
    """The real process: the stage is there with its time, before the one that reads the mesh and fails here."""
    with preparation_diagnostics(tmp_path / "times"):
        failure_of(tmp_path / "run")
    stages = {
        (row["stage"], row["event"]): row["elapsed_wall_s"]
        for path in (tmp_path / "times").glob("*.jsonl")
        for row in map(json.loads, path.read_text().splitlines())
    }
    assert stages["palace.mesh.worker_load_gmsh", "end"] > 0
    assert ("palace.mesh.worker", "error") in stages


def test_the_process_loads_no_python_code_from_its_callers_folder(
    tmp_path, monkeypatch
):
    """The real process reaches the mesh, although the caller's folder has a ``gmsh.py`` and a ``json.py``."""
    for name in ("gmsh.py", "json.py"):
        (tmp_path / name).write_text("raise SystemExit('taken from the caller')")
    monkeypatch.chdir(tmp_path)
    error = failure_of(tmp_path / "run")
    assert "module.msh" in error
