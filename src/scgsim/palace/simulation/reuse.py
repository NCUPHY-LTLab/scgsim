"""Reuse the mesh a returned Eigenmode run solved at one pass, for a plan that differs only in lumped R, L and C.

``EigenmodeSim.reuse_mesh`` calls ``reused_pass_mesh`` in place of building and meshing the geometry.  It runs
four checks, then starts the run folder on the chosen mesh:

1. the source is a completed Eigenmode result (``resolve_palace_result``);
2. the pass is one the run solved, and its mesh is the one Palace solved it on (``results.pass_mesh``);
3. the new plan builds what the returned run built: the same route, prepared stack and Surface-EPR specs as its
   mesh manifest records (``build_input``), so only the lumped elements' R, L and C can differ, an open element
   having none;
4. the new config reads the mesh in the unit the returned run wrote it in (``Model.L0``).

The run folder then holds the returned run's mesh stage and the chosen mesh (``mesh.reuse``), with a record of
the returned run, its pass, the mesh's SHA-256, the Palace that wrote it and each lumped value that changed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_run_folder import EIGENMODE, MESH_MANIFEST
from scgsim.refusal import Declared, found_text

from ..config.config_records import MODEL_L0_M
from ..mesh.build import MeshBuildResult
from ..mesh.reuse import MeshSource, reuse_mesh_stage
from ..results.pass_mesh import PassMesh, pass_mesh
from ..results.resolved_records import ResolvedRunData
from ..source.layout_ports import GeometryBuildRequest, LayoutGeometryRequest
from ..source.lumped_elements import CIRCUIT_UNITS
from ..source.ports import LayoutPortBinding

_WHERE_SOURCE = "the source given to reuse_mesh: pass resolve_palace_result(...) of a completed Eigenmode run"
_WHERE_PLAN = (
    "the plan bound with set_plan: change only the R, L and C of its lumped elements, or make one open "
    "(GeometryPlan.set_lumped_elements), or mesh() the new plan"
)
_WHERE_RETURNED_MESH = (
    "the returned run whose mesh is reused: mesh it again with this SCGSim"
)

# What each entry of the build identity covers, as a refusal names it.
_IDENTITY_PARTS = {
    "schema": "the record of what the geometry was built from",
    "route": "the route (set_route)",
    "stack_sha256": (
        "the layout (its GDS, cell names included), the layer stack and its materials, the Nets, the vacuum "
        "region, the sheets of the lumped elements or the approximation profile"
    ),
    "surface_epr_specs_sha256": "the Surface-EPR specs (their films or inset margins)",
}


def reused_pass_mesh(
    source: object,
    pass_number: int,
    *,
    request: LayoutGeometryRequest,
    output_dir: Path,
) -> MeshBuildResult:
    """Start ``output_dir`` on the mesh ``source`` solved at pass ``pass_number``, for the plan of ``request``.

    ``request`` is the new plan's geometry request (``layout_geometry_request``): its ports carry the new R, L
    and C, and its build request is compared with what the returned run's mesh was built from.

    Raises:
        TypeError: ``source`` is not a resolved result, or ``pass_number`` not an integer.
        ValueError: a check above refuses, or ``output_dir`` overlaps the returned run or is not empty.
    """
    run = _completed_eigenmode(source)
    mesh = pass_mesh(run, pass_number)
    _require_same_build_input(run, request.source)
    _require_same_length_unit(run)
    record = {
        "source": _source_record(run, mesh),
        "changed_values": _changed_values(run, request.ports),
    }
    return reuse_mesh_stage(
        MeshSource(
            run_dir=run.run_dir,
            archived=_archived_files(run),
            mesh=mesh.relative,
            mesh_sha256=mesh.sha256,
            record=record,
        ),
        output_dir,
    )


def _completed_eigenmode(source: object) -> ResolvedRunData:
    """``source`` as the checked record of a completed Eigenmode run."""
    if not isinstance(source, ResolvedRunData):
        raise TypeError(
            Declared("reuse_mesh", _WHERE_SOURCE).expected(
                "source",
                "the result resolve_palace_result returned",
                type(source).__name__,
            )
        )
    if source.problem != EIGENMODE.name or source.status != "completed":
        raise ValueError(
            Declared(f"the run {source.run_dir}", _WHERE_SOURCE).refusal(
                f"is a {source.status} {source.problem} run; reuse_mesh reuses the mesh of a completed "
                "Eigenmode run"
            )
        )
    return source


def _require_same_build_input(
    run: ResolvedRunData, request: GeometryBuildRequest
) -> None:
    """Refuse a plan whose geometry build differs from the one the returned run's mesh was built from."""
    recorded = run.provenance.mesh_manifest.get("build_input")
    if not isinstance(recorded, Mapping):
        raise ValueError(
            Declared(
                f"the {MESH_MANIFEST} of {run.run_dir}", _WHERE_RETURNED_MESH
            ).refusal(
                "does not record what its geometry was built from (build_input), so a new plan cannot be "
                "compared with it"
            )
        )
    current = request.identity()
    differing = [
        part for part in _IDENTITY_PARTS if recorded.get(part) != current[part]
    ]
    if differing:
        raise ValueError(
            Declared("the plan", _WHERE_PLAN).refusal(
                "builds other geometry than the mesh it reuses: "
                + "; ".join(_IDENTITY_PARTS[part] for part in differing)
                + " differ from the returned run's ("
                + found_text(
                    {part: current[part] for part in differing},
                    {part: recorded.get(part) for part in differing},
                )
                + ")"
            )
        )


def _require_same_length_unit(run: ResolvedRunData) -> None:
    """Refuse a returned run whose mesh is in another length unit than the new config reads.

    Palace writes an adapted mesh in the input mesh's unit, ``Model.L0`` metres; the new config writes
    ``MODEL_L0_M``, so the two must be equal or every coordinate would be read in the wrong unit.
    """
    returned = run.provenance.config.get("Model", {}).get("L0")
    if returned != MODEL_L0_M:
        raise ValueError(
            Declared(f"the config of {run.run_dir}", _WHERE_RETURNED_MESH).refusal(
                f"writes its mesh in Model.L0 = {returned!r} m, and this SCGSim reads a mesh in "
                f"{MODEL_L0_M!r} m"
            )
        )


def _source_record(run: ResolvedRunData, mesh: PassMesh) -> dict[str, Any]:
    """The returned run and pass the mesh comes from, as the reused-mesh record states them.

    The Palace is the revision the pass's ``palace.json`` records and the release its dry run reported, None
    where the run recorded none.
    """
    compatibility = run.provenance.returned_receipt.get("runtime_compatibility")
    observed = (
        compatibility.get("observed_identity")
        if isinstance(compatibility, Mapping)
        else None
    )
    return {
        "handoff_id": run.returned_receipt.handoff_id,
        "problem": run.problem,
        "pass": mesh.number,
        "mesh": {"path": mesh.relative, "bytes": mesh.bytes, "sha256": mesh.sha256},
        "mesh_elements": mesh.mesh_elements,
        "palace": {
            "git_tag": mesh.palace_git_tag,
            "release": observed.get("supported_upstream_release")
            if isinstance(observed, Mapping)
            else None,
        },
    }


def _changed_values(
    run: ResolvedRunData, ports: Sequence[LayoutPortBinding]
) -> list[dict[str, Any]]:
    """Each R, L and C of the new ports that differs from the returned run's config, by element.

    A value the element does not give is null, and an open element gives none.  The ports are those of the same
    sheets in the same order, which the build identity has checked.
    """
    returned = {
        row["Index"]: row
        for row in run.provenance.config.get("Boundaries", {}).get("LumpedPort", ())
    }
    return [
        {
            "element": port.name,
            "index": port.index,
            "key": key,
            "unit": unit,
            "from": returned.get(port.index, {}).get(key),
            "to": port.circuit.get(key),
        }
        for port in ports
        for key, unit in CIRCUIT_UNITS.items()
        if returned.get(port.index, {}).get(key) != port.circuit.get(key)
    ]


def _archived_files(run: ResolvedRunData) -> dict[str, str]:
    """Each file the returned run was handed off with, by path, with its SHA-256 (its archive manifest)."""
    return {
        member["path"]: member["sha256"]
        for member in run.provenance.handoff_archive_manifest.get("members", ())
        if isinstance(member, Mapping) and member.get("type") == "file"
    }


__all__ = ["reused_pass_mesh"]
