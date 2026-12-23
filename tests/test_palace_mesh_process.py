"""The process that writes ``palace.msh``: what it gets from its caller, and what its failure says."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from scgsim.palace.mesh.process import lower_mesh_in_worker

MISSING = "OSError: libGLU.so.1: cannot open shared object file"


@pytest.fixture
def failing_worker(tmp_path, monkeypatch):
    """A stand-in for Python that writes down its environment and fails as a Gmsh without a library does."""
    python = tmp_path / "python"
    python.write_text(
        f"#!/bin/sh\nenv > seen.txt\necho Traceback >&2\necho '{MISSING}' >&2\nexit 1\n"
    )
    python.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(python))
    return tmp_path


def lower(run_dir: Path) -> dict[str, str]:
    """Start the process in ``run_dir``, which fails, and return the environment it saw."""
    with pytest.raises(RuntimeError) as failure:
        lower_mesh_in_worker(
            source_mesh=run_dir / "module.msh",
            mesh_path=run_dir / "palace.msh",
            groups={},
            run_dir=run_dir,
        )
    assert f"exited with status 1 ({MISSING}); diagnostics are in" in str(failure.value)
    lines = (run_dir / "seen.txt").read_text().splitlines()
    return dict(line.split("=", 1) for line in lines)


@pytest.mark.parametrize(
    "name", ["LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH"]
)
def test_the_process_finds_the_libraries_its_caller_found(
    failing_worker, monkeypatch, name
):
    """The caller's library path reaches it, and its failure names the library that is missing."""
    monkeypatch.setenv(name, "/opt/my libraries")
    assert lower(failing_worker)[name] == "/opt/my libraries"


def test_the_process_gets_nothing_else_of_its_callers_environment(
    failing_worker, monkeypatch
):
    """Its language and its PATH are fixed, and a library path nobody set stays unset."""
    monkeypatch.setenv("PATH", "/opt/mine:/usr/bin:/bin")
    monkeypatch.setenv("SOME_TOKEN", "secret")
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    seen = lower(failing_worker)
    assert seen["LC_ALL"] == "C.UTF-8"
    assert "/opt/mine" not in seen["PATH"]
    assert not {"SOME_TOKEN", "LD_LIBRARY_PATH"} & set(seen)
