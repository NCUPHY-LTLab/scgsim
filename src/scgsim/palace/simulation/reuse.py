"""Reuse the mesh a returned run solved at one pass, for a plan that builds the same model.

``EigenmodeSim.reuse_mesh`` and ``ElectrostaticSim.reuse_mesh`` call ``reused_pass_mesh`` in place of building and
meshing the geometry.  It runs four checks, then starts the run folder on the chosen mesh:

1. the source is a completed result (``resolve_palace_result``) of a problem whose mesh this one can solve on
   (``REUSED_MESH_SOURCES``);
2. the pass is one the run solved, and its mesh is the one Palace solved it on (``results.pass_mesh``);
3. the new plan builds what the returned run built: the same route, prepared stack and Surface-EPR specs as its
   mesh manifest records (``build_input``), so only the lumped elements' R, L and C can differ, an open element
   having none;
4. the new config reads the mesh in the unit the returned run wrote it in (``Model.L0``).

A fifth needs the roles of the conductors, which ``write_config()`` knows: ``require_same_cells`` refuses a new ground
on a mesh that Palace would add cells to for it.

The run folder then holds the returned run's mesh stage and the chosen mesh (``mesh.reuse``), with a record of
the returned run, its pass, the mesh's SHA-256, the Palace that wrote it and each lumped value that changed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_reused_mesh import REUSED_MESH_SOURCES
from scgsim.contracts.palace_run_folder import (
    EIGENMODE,
    ELECTROSTATIC,
    MESH_MANIFEST,
    ProblemName,
    read_json,
    route_provenance,
)
from scgsim.refusal import Declared, found_text

from ..config.config_records import MODEL_L0_M
from ..input_package.mesh_file import refined_conformingly
from ..mesh.build import MeshBuildResult
from ..mesh.reuse import MeshSource, reuse_mesh_stage
from ..results.pass_mesh import PassMesh, pass_mesh
from ..results.resolved_records import ResolvedRunData
from ..source.layout_ports import GeometryBuildRequest, LayoutGeometryRequest
from ..source.ports import CIRCUIT_UNITS, LayoutPortBinding

_WHERE_SOURCE = "the source given to reuse_mesh: pass resolve_palace_result(...) of a completed {} run"
_WHERE_PLAN = (
    "the plan bound with set_plan: change only the R, L and C of its lumped elements, or make one open "
    "(GeometryPlan.set_lumped_elements), or mesh() the new plan"
)
_WHERE_ELEMENTS = (
    "the call to GeometryPlan.set_lumped_elements, in the plans of both runs"
)
_WHERE_RETURNED_MESH = (
    "the returned run whose mesh is reused: mesh it again with this SCGSim"
)
_WHERE_RETURNED_RUN = (
    "the returned run whose mesh is reused: prepare and run it again with this SCGSim"
)

_WHERE_NEW_GROUND = (
    "the calls to add_terminal and add_ground, and set_electrostatic(unassigned_conductor_policy=...): keep it a "
    "terminal; or run the source with set_numerical(amr_nonconformal=True) and reuse that mesh; or mesh() the new plan"
)

# What each entry of the build identity covers, as a refusal names it.
_IDENTITY_PARTS = {
    "schema": "the record of what the geometry was built from",
    "route": "the route (set_route)",
    "stack_sha256": (
        "the layout (its GDS, cell names included), the layer stack and its materials, the Nets, the vacuum "
        "region, the sheets of the lumped elements or their order, or the approximation profile"
    ),
    "surface_epr_specs_sha256": "the Surface-EPR specs (their films or inset margins)",
}
_COMPARABLE_ELECTROSTATIC = (5, 2)
"""The first SCGSim whose Electrostatic runs record the prepared stack as Eigenmode does (#458).

Before, a layout with element sheets had another ``stack_sha256`` in the two problems, though the mesh was the same."""


def reused_pass_mesh(
    source: object,
    pass_number: int,
    *,
    problem: ProblemName,
    request: LayoutGeometryRequest,
    output_dir: Path,
) -> MeshBuildResult:
    """Start ``output_dir`` on the mesh ``source`` solved at pass ``pass_number``, for a run of ``problem``.

    ``request`` is the new plan's geometry request (``layout_geometry_request``): its ports carry the new R, L
    and C, none for a problem without lumped ports, and its build request is compared with what the returned run's
    mesh was built from.

    Raises:
        TypeError: ``source`` is not a resolved result, or ``pass_number`` not an integer.
        ValueError: a check above refuses, or ``output_dir`` overlaps the returned run or is not empty.
    """
    run = _completed_source(source, REUSED_MESH_SOURCES[problem])
    mesh = pass_mesh(run, pass_number)
    _require_elements_on_sheets(run, request.source)
    _require_same_build_input(run, request.source)
    _require_same_length_unit(run)
    record = {
        "source": _source_record(run, mesh),
        "changed_values": _changed_values(run, request.ports),
    }
    started = reuse_mesh_stage(
        MeshSource(
            run_dir=run.run_dir,
            archived=_archived_files(run),
            mesh=mesh.relative,
            mesh_sha256=mesh.sha256,
            record=record,
        ),
        output_dir,
    )
    return replace(started, only_grounds=_only_grounds(run, mesh))


def _only_grounds(run: ResolvedRunData, mesh: PassMesh) -> frozenset[int] | None:
    """The attributes that were grounds of ``run``, when Palace could add cells to ``mesh`` for another one; else None.

    Palace prepares a mesh of conforming refinement again as it reads it: it cuts the mesh open at the conductor
    sheets that are grounds and not open yet, and first halves cells where such a sheet is about one cell wide.  The
    file is open at the grounds of the run that solved on it.  An Eigenmode run has every conductor as one, and
    without sheets (Route B) nothing is cut.  ``palace.msh`` is no such mesh: every run prepares it for itself.

    The file tells which mesh it is, not the settings of ``run``, which can have reused it as its pass 1.  Then the
    run it came from may have had more grounds, and one of those is refused here though it would add no cell.
    """
    if (
        run.route != "A"
        or run.problem != ELECTROSTATIC.name
        or not refined_conformingly(mesh.path)
    ):
        return None
    return frozenset(
        run.provenance.config["Boundaries"].get("Ground", {}).get("Attributes", ())
    )


def require_same_cells(mesh: MeshBuildResult, ground_attributes: Sequence[int]) -> None:
    """Refuse a conductor among ``ground_attributes`` that Palace would add cells to the reused ``mesh`` for.

    ``ground_attributes`` are those of the conductors alone: Palace cuts no outer face of the model.
    """
    if mesh.only_grounds is None:
        return
    new = set(ground_attributes) - mesh.only_grounds
    conductors = sorted(
        {
            f"{group['entity']!r} (Net {group['net']!r})"
            for group in mesh.groups.get("pec_surfaces", {}).values()
            if new.intersection(group["attributes"])
        }
    )
    if conductors:
        raise ValueError(
            Declared(
                "the conductors " + ", ".join(conductors), _WHERE_NEW_GROUND
            ).refusal(
                "are grounds here and were not in the run whose mesh is reused. Its refinement was conforming, and "
                "Palace cuts such a mesh again at a new ground and can add cells there, so the run would not solve "
                "on the cells of that pass"
            )
        )


def _completed_source(
    source: object, problems: Sequence[ProblemName]
) -> ResolvedRunData:
    """``source`` as the checked record of a completed run of one of ``problems``."""
    accepted = " or ".join(problems)
    where = _WHERE_SOURCE.format(accepted)
    if not isinstance(source, ResolvedRunData):
        raise TypeError(
            Declared("reuse_mesh", where).expected(
                "source",
                "the result resolve_palace_result returned",
                type(source).__name__,
            )
        )
    if source.problem not in problems or source.status != "completed":
        raise ValueError(
            Declared(f"the run {source.run_dir}", where).refusal(
                f"is a {source.status} {source.problem} run; reuse_mesh reuses the mesh of a completed "
                f"{accepted} run"
            )
        )
    return source


def _require_elements_on_sheets(
    run: ResolvedRunData, request: GeometryBuildRequest
) -> None:
    """Refuse an Eigenmode run's mesh for a model that cuts a sheet without an element, which Eigenmode leaves out."""
    bare = request.sheets_without_element()
    if bare and run.problem == EIGENMODE.name:
        raise ValueError(
            Declared("the plan", _WHERE_ELEMENTS).refusal(
                f"declares no lumped element on the port sheets {bare}: Electrostatic cuts such a "
                "sheet into its mesh and Eigenmode leaves it out, so the mesh of an Eigenmode run does not fit. "
                "Declare an element on each; Electrostatic does not use its R, L and C"
            )
        )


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
    if "stack_sha256" in differing:
        _require_comparable_stack(run)
    if differing:
        bare = request.sheets_without_element()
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
                + (
                    f"; the plan has no lumped element on the sheets {bare}"
                    if bare
                    else ""
                )
            )
        )


def _require_comparable_stack(run: ResolvedRunData) -> None:
    """Refuse an Electrostatic run whose own mesh is from before its prepared stack was recorded as Eigenmode's.

    The route provenance names the SCGSim that built the mesh.  The record differs only for a layout with element
    sheets, and a run on a reused mesh has the record of the run that was compared with it.
    """
    if run.problem != ELECTROSTATIC.name or run.provenance.reused_mesh is not None:
        return
    manifest = run.provenance.mesh_manifest
    if not any(group["section"] == "port_surfaces" for group in manifest["groups"]):
        return
    version = read_json(run.run_dir / route_provenance(run.route))["scgsim_version"]
    if tuple(map(int, version.split(".")[:2])) < _COMPARABLE_ELECTROSTATIC:
        first = ".".join(map(str, _COMPARABLE_ELECTROSTATIC))
        raise ValueError(
            Declared(f"the run {run.run_dir}", _WHERE_RETURNED_RUN).refusal(
                f"was prepared with SCGSim {version}. Before {first}, an Electrostatic run of a layout with port "
                "sheets recorded what its mesh was built from in another form, so whether the plan builds the "
                "same model cannot be checked"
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


__all__ = ["require_same_cells", "reused_pass_mesh"]
