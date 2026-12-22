"""Whether the records of the geometry in an input package follow from its geometry sidecar.

``mesh()`` writes the mesh manifest from the sidecar, and the provenance names the files of the geometry.  Here both
are written again and compared whole, so no field of theirs can be left out.  ``config_records`` does the same with
what ``write_config()`` writes from the physical groups of the sidecar.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_run_folder import (
    BUILD_INPUT_SCHEMA,
    MESH,
    MESH_DIR,
    MESH_MANIFEST,
    SOURCE_STACK,
    geometry_sidecar,
    route_provenance,
)
from scgsim.contracts.sgb_sidecar import Sidecar, check_sidecar
from scgsim.palace.mesh.manifest import SGB_RUNTIME_AUTHORITY, build_mesh_manifest
from scgsim.palace.mesh.physical_groups import Groups, groups_from_sidecar
from scgsim.refusal import found_text

from .contents import is_sha256
from .problems import Problems, differences, require_equal


def note_geometry_records(
    records: Mapping[str, dict[str, Any]],
    route: str,
    sidecar_sha256: str,
    problems: Problems,
) -> Groups | None:
    """The physical groups the geometry sidecar gives, or None when it is no sidecar.

    Notes where the provenance or the mesh manifest is not the one written with it.
    """
    with problems.noted(route_provenance(route)):
        _require_source_files(records[route_provenance(route)], route)
    path, groups = geometry_sidecar(route), None
    with problems.noted(path):
        sidecar = check_sidecar(records[path])
        groups = groups_from_sidecar(sidecar)
        with problems.noted(MESH_MANIFEST):
            sidecar_file = {"path": path, "sha256": sidecar_sha256}
            _require_manifest(records[MESH_MANIFEST], sidecar, sidecar_file, groups)
    return groups


def _require_source_files(provenance: Mapping[str, Any], route: str) -> None:
    """The provenance names the files of the geometry as ``mesh()`` does; ``reuse_mesh`` makes paths of the names."""
    sidecar = geometry_sidecar(route)
    for field, name in (
        ("geometry_authority", SGB_RUNTIME_AUTHORITY),
        ("run_dir", "."),
        ("stack_path", SOURCE_STACK),
        ("xao_path", sidecar.replace(".sidecar.json", ".xao")),
        ("sidecar_path", sidecar),
    ):
        require_equal(field, provenance[field], name)


def _require_manifest(
    manifest: Mapping[str, Any],
    sidecar: Sidecar,
    sidecar_file: Mapping[str, str],
    groups: Groups,
) -> None:
    """The manifest is the one ``mesh()`` writes with this sidecar.

    The sidecar does not tell three things.  The thin film is in the provenance too, which ``mesh_route`` compares.
    How the mesh was made is compared with the mesh as far as that tells it (``mesh_records``).  Of the input of the
    build, which manifests from before 4.1.0 do not have, the two SHA-256 are stated here alone: only ``reuse_mesh``
    reads them, and compares them with a new plan.
    """
    if (build_input := manifest.get("build_input")) is not None:
        _require_build_input(build_input, manifest["route"])
    report = Path(sidecar_file["path"]).name.replace(".sidecar.json", ".quality.json")
    require_equal(
        "meshing.quality_report.path",
        manifest["meshing"]["quality_report"]["path"],
        f"{MESH_DIR}/{report}",
    )
    expected = build_mesh_manifest(
        groups=groups,
        sidecar=sidecar,
        sidecar_file=sidecar_file,
        mesh_name=MESH,
        route=manifest["route"],
        route_a_thin_film=manifest.get("route_a_thin_film"),
        build_input={},
        meshing={},
    )
    del expected["build_input"], expected["meshing"]
    for name, here, there in differences(manifest, expected):
        raise ValueError(
            f"the geometry sidecar does not give its {name}: {found_text(here, there)}"
        )


def _require_build_input(build_input: Mapping[str, Any], route: str) -> None:
    """The input of the build has the form ``GeometryBuildRequest.identity`` gives it, for this ``route``."""
    stack, films = "stack_sha256", "surface_epr_specs_sha256"
    require_equal("build_input", sorted(build_input), ["route", "schema", stack, films])
    require_equal("build_input.schema", build_input["schema"], BUILD_INPUT_SCHEMA)
    require_equal("build_input.route", build_input["route"], route)
    for field in (stack, films):
        value = build_input[field]
        if not (is_sha256(value) or (field == films and value is None)):
            raise ValueError(f"build_input.{field}: {found_text(value, 'a SHA-256')}")


__all__ = ["note_geometry_records"]
