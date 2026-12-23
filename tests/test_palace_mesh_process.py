"""The process that writes ``palace.msh``: what it gets from its caller, and what its failure says."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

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
    ("name", "folders"),
    [
        ("LD_LIBRARY_PATH", ("/opt/my libs:lib;./more", "/opt/my libs:{}/lib:{}/more")),
        ("LD_LIBRARY_PATH", ("$ORIGIN/lib:", "$ORIGIN/lib:{}")),
        ("DYLD_LIBRARY_PATH", ("lib:/opt/a;b", "{}/lib:/opt/a;b")),
        ("DYLD_FALLBACK_LIBRARY_PATH", ("/opt/lib", "/opt/lib")),
    ],
)
def test_the_process_gets_the_library_folders_of_its_caller(
    tmp_path, monkeypatch, started, name, folders
):
    """It starts in the run folder, so a folder named from where its caller is becomes absolute."""
    given, passed = folders
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(name, given)
    failure_of(tmp_path / "run")
    assert started[0][name] == passed.replace("{}", str(tmp_path))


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


def test_a_failure_names_the_last_error(tmp_path, started):
    """The missing library is in the error, with the log that has the rest."""
    error = failure_of(tmp_path / "run")
    assert f"exited with status 1 ({MISSING}); diagnostics are in logs/" in error
    assert len(started) == 1


def test_a_failure_repeats_only_the_end_of_a_long_error(tmp_path, monkeypatch):
    """A last line of any length, with no end of its own, does not become the length of the error."""

    def write_without_end(arguments, *, stderr, **_options):
        stderr.write("x" * 3_000_000 + " the reason")
        return subprocess.CompletedProcess(arguments, returncode=1)

    monkeypatch.setattr(subprocess, "run", write_without_end)
    error = failure_of(tmp_path / "run")
    assert "xxx the reason); diagnostics are in" in error
    assert len(error) < 3000


@pytest.mark.skipif(sys.platform != "linux", reason="the names are those of Linux")
def test_gmsh_itself_is_loaded_with_the_library_folders_of_the_caller(
    tmp_path, monkeypatch
):
    """The real process: a broken ``libGLU.so.1`` in a relative folder of the caller is the one it finds."""
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "libGLU.so.1").touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LD_LIBRARY_PATH", "lib")
    error = failure_of(tmp_path / "run")
    assert f"OSError: {tmp_path}/lib/libGLU.so.1: file too short" in error
