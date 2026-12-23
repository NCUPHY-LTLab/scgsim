"""Bring a run back as the guide says: what the other computer added, laid over the folder that was prepared.

``set_aside`` keeps the prepared folder with its archive as they were before the run, as they stay on the computer
that prepared it.  ``brought_back`` puts the returned ``metadata/``, ``logs/`` and ``results/`` over a copy of it,
without the field files and without whatever a test says was left behind.
"""

from __future__ import annotations

import shutil
import tarfile
from collections.abc import Collection
from pathlib import Path

from scgsim.contracts.palace_field_manifest import PARAVIEW_DIR

BROUGHT_BACK = ("metadata", "logs", "results")
"""The folders of the run folder the guide says to bring back."""


def set_aside(run_dir: Path, folder: Path) -> Path:
    """Copy the prepared run folder and the archive beside it into the new ``folder``; return the copy."""
    folder.mkdir()
    archive = run_dir.with_name(f"{run_dir.name}.tar.gz")
    shutil.copy2(archive, folder / archive.name)
    return Path(shutil.copytree(run_dir, folder / run_dir.name, symlinks=True))


def from_archive(run_dir: Path, folder: Path) -> Path:
    """The prepared folder as the archive beside ``run_dir`` holds it, for a run no copy was set aside of."""
    folder.mkdir()
    archive = run_dir.with_name(f"{run_dir.name}.tar.gz")
    shutil.copy2(archive, folder / archive.name)
    with tarfile.open(archive) as packed:
        packed.extractall(folder, filter="data")
    return folder / run_dir.name


def brought_back(
    run_dir: Path, prepared: Path, folder: Path, *, left_behind: Collection[str] = ()
) -> Path:
    """The run in ``run_dir`` brought back over a copy of ``prepared`` in ``folder``; return that run folder."""
    returned = set_aside(prepared, folder)
    for path in returned_files(run_dir):
        relative = path.relative_to(run_dir)
        if relative.as_posix() in left_behind:
            continue
        target = returned / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    return returned


def returned_files(run_dir: Path) -> list[Path]:
    """The files the guide says to bring back: those of the three folders that are no field data."""
    return [
        path
        for name in BROUGHT_BACK
        for path in sorted((run_dir / name).rglob("*"))
        if path.is_file() and PARAVIEW_DIR not in path.relative_to(run_dir).parts
    ]
