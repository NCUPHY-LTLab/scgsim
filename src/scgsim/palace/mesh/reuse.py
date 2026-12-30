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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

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

from .build import MeshBuildResult, new_run_folder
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

    The records are checked before the folder is made; ``pass_mesh`` has checked the mesh.  Each copy is checked too.
    When one fails, for whatever reason, the folder is again as it was before the call: absent, or empty.

    Raises:
        ValueError: ``output_dir`` is the returned run folder, lies inside it or holds it, or is not empty; or a
            file to copy is missing or changed since the returned run was handed off.
    """
    target = _apart_from(output_dir, source.run_dir)
    records = _mesh_stage_records(source.archived)
    for relative in records:
        _require_unchanged(source, relative)
    manifest = read_json(source.run_dir / MESH_MANIFEST)
    sidecar = _pinned_sidecar(source, manifest)
    existed = target.exists()
    run_dir = new_run_folder(target)
    try:
        return _started(source, run_dir, records, manifest, sidecar)
    except BaseException:
        # The folder was new or empty, so everything in it is from this call.
        for path in run_dir.iterdir():
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        if not existed:
            run_dir.rmdir()
        raise


def _started(
    source: MeshSource,
    run_dir: Path,
    records: Sequence[str],
    manifest: Mapping[str, Any],
    sidecar: str,
) -> MeshBuildResult:
    """The mesh stage in the empty run folder ``run_dir``: the copies of ``records`` and the mesh, and the record."""
    for relative in records:
        _copy(source, relative, run_dir / relative, source.archived[relative])
    mesh_path = run_dir / PurePosixPath(source.mesh).name
    _copy(source, source.mesh, mesh_path, source.mesh_sha256)
    sidecar_path = run_dir / sidecar
    record_path = run_dir / REUSED_MESH_RECORD
    write_json(
        record_path,
        {
            "schema": REUSED_MESH_SCHEMA,
            "mesh": {
                "path": mesh_path.name,
                "bytes": mesh_path.stat().st_size,
                "sha256": source.mesh_sha256,
            },
            **source.record,
        },
    )
    provenance_path = run_dir / route_provenance(manifest["route"])
    provenance = read_json(provenance_path)
    return MeshBuildResult(
        output_dir=run_dir,
        mesh_path=mesh_path,
        groups=groups_from_sidecar(read_sidecar(sidecar_path)),
        mesh_manifest_path=run_dir / MESH_MANIFEST,
        provenance_path=provenance_path,
        stack_path=run_dir / provenance["stack_path"],
        xao_path=run_dir / provenance["xao_path"],
        sidecar_path=sidecar_path,
        quality_report_path=run_dir / manifest["meshing"]["quality_report"]["path"],
        reused_mesh_record=record_path,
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
