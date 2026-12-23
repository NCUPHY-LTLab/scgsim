"""Run Palace's Gmsh lowering in a fresh process, passing the request and result as JSON."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from scgsim.contracts.palace_run_folder import LOGS_DIR, json_text
from scgsim.diagnostics import diagnostic_stage, worker_config
from scgsim.refusal import found_text, internal

from .physical_groups import Groups

_LIBRARY_PATHS = {
    "LD_LIBRARY_PATH": "[:;]",
    "DYLD_LIBRARY_PATH": ":",
    "DYLD_FALLBACK_LIBRARY_PATH": ":",
}
"""Where the system looks for shared libraries, on Linux and on macOS, and what separates the folders in each."""

_MOST_ERROR_BYTES = 2000
"""The most of a worker's last error an exception repeats; the log has it whole."""


def lower_mesh_in_worker(
    *, source_mesh: Path, mesh_path: Path, groups: Groups, run_dir: Path
) -> dict[str, Any]:
    """Lower the module's mesh to solver attributes in one fresh Gmsh process and return its observations.

    The fresh boundary keeps Gmsh state out of the calling process.  The request carries the group dict (which
    already holds the attribute plan); the paths are relative to ``run_dir``.  Returns the worker's mapping
    with ``gmsh_version`` and ``statistics`` of the written ``palace.msh``.
    """
    request: dict[str, Any] = {
        "source_mesh": source_mesh.relative_to(run_dir).as_posix(),
        "mesh_path": mesh_path.relative_to(run_dir).as_posix(),
        "groups": groups,
    }
    diagnostic_config = worker_config()
    if diagnostic_config is not None:
        request["preparation_diagnostics"] = diagnostic_config
    result = _run_gmsh_worker(request=request, run_dir=run_dir)
    if not mesh_path.is_file():
        raise FileNotFoundError(
            internal(
                "fresh Gmsh mesh worker did not write the MSH file"
                + ": "
                + found_text(str(mesh_path))
            )
        )
    if not isinstance(result.get("statistics"), dict):
        raise TypeError(
            internal(
                "fresh Gmsh mesh worker result lacks mesh statistics"
                + ": "
                + found_text(sorted(result))
            )
        )
    return dict(result)


@diagnostic_stage("palace.mesh.worker_wait")
def _run_gmsh_worker(*, request: Mapping[str, Any], run_dir: Path) -> Mapping[str, Any]:
    """Run the attribute lowering in a fresh process."""
    with TemporaryDirectory(prefix="scgsim-gmsh-worker-", dir=run_dir) as temporary:
        temporary_path = Path(temporary)
        temporary_path.chmod(0o700)
        request_path = temporary_path / "request.json"
        result_path = temporary_path / "result.json"
        request_path.write_text(json.dumps(dict(request)), encoding="utf-8")
        _run_private_worker(
            arguments=(
                sys.executable,
                "-m",
                "scgsim.palace.mesh.worker",
                str(request_path),
                str(result_path),
            ),
            run_dir=run_dir,
            worker_name="gmsh_mesh_worker",
        )
        if not result_path.is_file():
            raise FileNotFoundError(
                internal(
                    "fresh Gmsh mesh worker did not write a result"
                    + ": "
                    + found_text(str(result_path))
                )
            )
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if not isinstance(result, Mapping):
            raise TypeError(
                internal(
                    "fresh Gmsh mesh worker result must be a mapping"
                    + ": "
                    + found_text(type(result).__name__)
                )
            )
        return result


def _run_private_worker(
    *, arguments: Sequence[str], run_dir: Path, worker_name: str
) -> None:
    """Execute one private IPC worker and retain only its diagnostic logs."""
    logs = run_dir / LOGS_DIR
    logs.mkdir(parents=True, exist_ok=True)
    stdout_path = logs / f"{worker_name}.stdout.log"
    stderr_path = logs / f"{worker_name}.stderr.log"
    worker_environment = _private_worker_environment()
    (logs / "private_worker_environment_keys.json").write_text(
        json_text(sorted(worker_environment)), encoding="utf-8"
    )
    with (
        stdout_path.open("w", encoding="utf-8") as stdout,
        stderr_path.open("w", encoding="utf-8") as stderr,
    ):
        completed = subprocess.run(
            list(arguments),
            check=False,
            env=worker_environment,
            shell=False,
            start_new_session=True,
            cwd=run_dir,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            text=True,
        )
    if completed.returncode == 0:
        return
    if completed.returncode < 0:
        detail = f"terminated by signal {-completed.returncode}"
    else:
        detail = f"exited with status {completed.returncode}"
    if error := _last_line(stderr_path):
        detail += f" ({error})"
    raise RuntimeError(
        internal(
            f"private {worker_name} {detail}; diagnostics are in {LOGS_DIR}/{stdout_path.name} and {LOGS_DIR}/{stderr_path.name}"
        )
    )


def _private_worker_environment() -> dict[str, str]:
    """A fixed environment, with the caller's library paths: a Gmsh that loads for the caller loads here too."""
    return {
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        **{
            name: _from_the_caller(os.environ[name], separator)
            for name, separator in _LIBRARY_PATHS.items()
            if name in os.environ
        },
    }


def _from_the_caller(library_path: str, separator: str) -> str:
    """``library_path`` with every folder absolute, since the worker does not start in its caller's folder.

    An empty entry is the current folder.  One that begins with ``$`` (``$ORIGIN``) is not relative to it.
    """
    return ":".join(
        folder if folder.startswith("$") else str(Path(folder).absolute())
        for folder in re.split(separator, library_path)
    )


def _last_line(log: Path) -> str:
    """The end of the last line of ``log`` that is not blank, empty when it has none."""
    with log.open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(max(size - _MOST_ERROR_BYTES, 0))
        lines = stream.read().decode("utf-8", errors="replace").split("\n")
    return next((line.strip() for line in reversed(lines) if line.strip()), "")
