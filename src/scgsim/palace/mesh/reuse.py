"""Start a run folder on a returned run's mesh: its mesh stage copied, one solved pass's mesh as the mesh input.

This is the mesh stage of ``reuse_mesh()``, in place of building and meshing the geometry.  The new
folder holds what ``mesh()`` would have written for the same plan, copied from the returned run: the
``geometry/`` and ``mesh/`` records, the mesh manifest and the route provenance, each with the bytes the
returned run was handed off with.  Its mesh input is the chosen pass's mesh under the name Palace gave it
(``palace.meshgz``, or ``palace.msh`` for pass 1), and ``REUSED_MESH_RECORD`` says where it comes from.  The
returned run folder is only read, and the new folder may not be inside it or hold it.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from scgsim.contracts.palace_run_folder import (
    GEOMETRY_DIR,
    MESH_DIR,
    MESH_MANIFEST,
    REUSED_MESH_RECORD,
    REUSED_MESH_SCHEMA,
    read_json,
    route_provenance,
    sha256,
    write_json,
)
from scgsim.contracts.sgb_sidecar import read_sidecar
from scgsim.refusal import Declared, found_text

from .build import MeshBuildResult, make_run_subfolders, require_empty_run_folder
from .physical_groups import groups_from_sidecar

_WHERE_OUTPUT_FOLDER = "the folder passed to set_output_dir"
_WHERE_RETURNED_RUN = "the returned run whose mesh is reused: fetch it again"


@dataclass(frozen=True)
class MeshSource:
    """A returned run folder and the mesh of it a new run folder solves on.

    ``archived`` maps each file the returned run was handed off with to its SHA-256 (its archive manifest), so
    every record copied from it is the one it was prepared with.  ``mesh`` is the path of the chosen mesh in
    that folder and ``mesh_sha256`` the bytes the run returned it with.  ``record`` is what the reused-mesh
    record says besides the copied mesh: the returned run, its pass and the lumped values that changed.
    """

    run_dir: Path
    archived: Mapping[str, str]
    mesh: str
    mesh_sha256: str
    record: Mapping[str, Any]


def reuse_mesh_stage(source: MeshSource, output_dir: Path) -> MeshBuildResult:
    """Start the empty run folder ``output_dir`` on ``source``: copy its mesh stage and mesh, write the record.

    The records are checked before anything is written; ``pass_mesh`` has checked the mesh.  Each copy is checked too.
    When anything fails, ``output_dir`` is again absent, or empty, but for what another call wrote there meanwhile.

    Raises:
        ValueError: ``output_dir`` is the returned run folder, lies inside it or holds it, or is not empty, at the
            start or once the copies are made; or a file to copy is missing or changed since the returned run was
            handed off.
    """
    run_dir = _apart_from(output_dir, source.run_dir)
    records = _mesh_stage_records(source.archived)
    for relative in records:
        _require_unchanged(source, relative)
    manifest = read_json(source.run_dir / MESH_MANIFEST)
    sidecar = _pinned_sidecar(source, manifest)
    require_empty_run_folder(run_dir)
    with _folder_of_this_call(run_dir) as stage:
        make_run_subfolders(stage)
        for relative in records:
            _copy(source, relative, stage / relative, source.archived[relative])
        _write_mesh_and_record(source, stage)
        result = _mesh_build_result(source, stage, run_dir, manifest, sidecar)
        _move_up(stage)
    return result


@contextmanager
def _folder_of_this_call(run_dir: Path) -> Iterator[Path]:
    """A new folder in ``run_dir`` for the block, which moves out what it keeps; ``run_dir`` is created when absent.

    It is inside ``run_dir`` so that a folder prepared on another disk, or in one the user cannot write, works too.
    At the end it is removed with what is left in it, and after a failure so is a ``run_dir`` created here.
    """
    try:
        run_dir.mkdir(parents=True)
        created = True
    except FileExistsError:
        created = False
    stage = run_dir / f".reuse-{uuid4().hex}"
    try:
        stage.mkdir()
        try:
            yield stage
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    except BaseException:
        if created:
            # One that another call has written into is not empty, and stays.
            with suppress(OSError):
                run_dir.rmdir()
        raise


def _move_up(stage: Path) -> None:
    """Move what ``stage`` holds into the run folder around it, which must hold nothing else: all of it or nothing.

    The folders go first: a folder does not take the place of one that holds files, but a file does of a file.
    """
    run_dir = stage.parent
    others = sorted(path.name for path in run_dir.iterdir() if path != stage)
    if others:
        raise ValueError(
            Declared("output_dir", _WHERE_OUTPUT_FOLDER).refusal(
                f"must stay empty while reuse_mesh() writes into it, and {run_dir} now holds {', '.join(others)}, "
                "which this call did not write and leaves there; choose a folder nothing else writes into"
            )
        )
    moved: list[Path] = []
    try:
        for path in sorted(stage.iterdir(), key=Path.is_file):
            path.rename(run_dir / path.name)
            moved.append(path)
    except BaseException:
        for path in moved:
            (run_dir / path.name).rename(path)
        raise


def _write_mesh_and_record(source: MeshSource, folder: Path) -> None:
    """Copy the mesh into ``folder`` under the name Palace gave it, and write the record of where it comes from."""
    mesh = folder / PurePosixPath(source.mesh).name
    _copy(source, source.mesh, mesh, source.mesh_sha256)
    write_json(
        folder / REUSED_MESH_RECORD,
        {
            "schema": REUSED_MESH_SCHEMA,
            "mesh": {
                "path": mesh.name,
                "bytes": mesh.stat().st_size,
                "sha256": source.mesh_sha256,
            },
            **source.record,
        },
    )


def _mesh_build_result(
    source: MeshSource,
    stage: Path,
    run_dir: Path,
    manifest: Mapping[str, Any],
    sidecar: str,
) -> MeshBuildResult:
    """The result of the mesh stage as it will be in ``run_dir``, read while its files are still in ``stage``."""
    provenance_path = route_provenance(manifest["route"])
    provenance = read_json(stage / provenance_path)
    return MeshBuildResult(
        output_dir=run_dir,
        mesh_path=run_dir / PurePosixPath(source.mesh).name,
        groups=groups_from_sidecar(read_sidecar(stage / sidecar)),
        mesh_manifest_path=run_dir / MESH_MANIFEST,
        provenance_path=run_dir / provenance_path,
        stack_path=run_dir / provenance["stack_path"],
        xao_path=run_dir / provenance["xao_path"],
        sidecar_path=run_dir / sidecar,
        quality_report_path=run_dir / manifest["meshing"]["quality_report"]["path"],
        reused_mesh_record=read_json(stage / REUSED_MESH_RECORD),
    )


def _apart_from(output_dir: Path, returned: Path) -> Path:
    """The folder to create, refused when it and the returned run folder overlap.

    Both paths are compared resolved, so a link or a relative path that leads into the returned run is refused
    too: preparing a handoff in the new folder empties its ``results/palace``, which must never be the returned
    run's.
    """
    target = Path(output_dir).expanduser().resolve()
    source = returned.resolve()
    if (
        target == source
        or target.is_relative_to(source)
        or source.is_relative_to(target)
    ):
        raise ValueError(
            Declared("output_dir", _WHERE_OUTPUT_FOLDER).refusal(
                f"{target} overlaps the returned run folder {source} whose mesh is reused; choose a folder "
                "outside it"
            )
        )
    return target


def _mesh_stage_records(archived: Mapping[str, str]) -> list[str]:
    """The files ``mesh()`` wrote that the returned run was handed off with, in path order.

    They are the ``geometry/`` and ``mesh/`` records, the mesh manifest and the route provenance; the mesh
    input itself is copied apart, under its own name.
    """
    records = {MESH_MANIFEST, route_provenance("A"), route_provenance("B")}
    return sorted(
        relative
        for relative in archived
        if relative in records
        or relative.startswith((f"{GEOMETRY_DIR}/", f"{MESH_DIR}/"))
    )


def _require_unchanged(source: MeshSource, relative: str) -> None:
    """Refuse a record of the returned run that is not the one it was handed off with."""
    path, expected = source.run_dir / relative, source.archived[relative]
    found = sha256(path) if path.is_file() else None
    if found != expected:
        raise ValueError(_changed(source, relative, found, expected))


def _copy(source: MeshSource, relative: str, target: Path, expected: str) -> None:
    """Copy ``relative`` of the returned run to ``target``; refuse a copy whose SHA-256 is not ``expected``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source.run_dir / relative, target)
    if (found := sha256(target)) != expected:
        raise ValueError(_changed(source, relative, found, expected))


def _changed(
    source: MeshSource, relative: str, found: str | None, expected: str
) -> str:
    return Declared(f"{relative} of {source.run_dir}", _WHERE_RETURNED_RUN).refusal(
        f"is missing or changed since the run was handed off: {found_text(found, expected)}"
    )


def _pinned_sidecar(source: MeshSource, manifest: Mapping[str, Any]) -> str:
    """The path of the sidecar the mesh manifest pins; the physical groups are read from it."""
    pinned = manifest["source"]["sidecar"]
    if source.archived.get(pinned["path"]) != pinned["sha256"]:
        raise ValueError(
            Declared(f"the sidecar {pinned['path']}", _WHERE_RETURNED_RUN).refusal(
                "is not the one the mesh manifest pins"
            )
        )
    return pinned["path"]


__all__ = ["MeshSource", "reuse_mesh_stage"]
