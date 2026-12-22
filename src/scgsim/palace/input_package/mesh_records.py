"""Whether the mesh of an input package is the one its records describe.

The mesh manifest states the physical groups Gmsh read back from the ``palace.msh`` it was made with: the name, the
elements and the geometry entities of each.  Gmsh numbers the entities in an order made from the geometry, so two
layouts of one study that share every name still differ here.  It also states the numbers a report shows of the mesh,
which are counted again (``mesh_statistics``).  A mesh Palace refined from that ``palace.msh`` has
its attributes and, before the refinement the file states, as many elements in each.  Both have elements of the order
``mesh()`` was asked for.  The reused-mesh record names the file that was reused and the values that were changed for
this run.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    EIGENMODE,
    MESH,
    MESH_MANIFEST,
    REUSED_MESH_RECORD,
    mesh_input,
)
from scgsim.palace.mesh.summary import mesh_summary
from scgsim.palace.reports.plotting import card_html, mesh_summary_html
from scgsim.refusal import found_text

from .contents import PackagedFile
from .mesh_file import MeshContents, MeshGroup
from .problems import Problems, differences, require_equal

_ROUNDING = 1e-9
"""Lengths are compared but for this part of them: a mean depends on the order in which its terms are added."""


def note_mesh_records(
    records: Mapping[str, dict[str, Any]],
    file: PackagedFile,
    contents: MeshContents,
    problems: Problems,
) -> None:
    """Note where the mesh manifest or the reused-mesh record is not of the mesh ``file`` with ``contents``."""
    mesh, manifest = file["path"], records[MESH_MANIFEST]
    with problems.noted(MESH_MANIFEST):
        stated_order = manifest["meshing"]["mesher"]["geometry_order"]
        require_equal("meshing.mesher.geometry_order", stated_order, contents.order)
        _require_linear_mesh(manifest["meshing"])
        if mesh == MESH:
            _require_built_mesh(manifest, contents)
            _require_report_of_mesh(manifest)
        else:
            _require_refined_mesh(manifest, contents)
    reused = records.get(REUSED_MESH_RECORD)
    with problems.noted(REUSED_MESH_RECORD if reused is not None else mesh):
        require_equal("the mesh to solve", mesh, mesh_input(reused))
        if reused is not None:
            require_equal("mesh", reused["mesh"], dict(file))
            stated = reused["source"]["mesh_elements"]
            # It is None when the returned run kept no record of the pass.  For palace.msh it is what Palace
            # solved on, more than the file holds when Palace refined it at a conductor sheet as it read it.
            if stated is not None and mesh != MESH:
                require_equal("source.mesh_elements", stated, contents.tetrahedra)
            _require_changed_values(reused["changed_values"], records[CONFIG])


def _require_built_mesh(manifest: Mapping[str, Any], contents: MeshContents) -> None:
    """Every physical group of ``palace.msh`` and every number a report shows of it are those the manifest states."""
    entities = {
        (group["dimension"], attribute): frozenset(group["tags"])
        for group in manifest["groups"]
        for attribute in group["attributes"]
    }
    stated = {
        key: MeshGroup(
            region["element_count"], region["name"], entities.get(key, frozenset())
        )
        for key, region in _regions(manifest).items()
    }
    for key in sorted({*stated, *contents.groups}):
        found, expected = contents.groups.get(key), stated.get(key)
        if found != expected:
            raise ValueError(
                f"does not describe {MESH}: its physical group {key[1]} of dimension {key[0]} is "
                f"{_shown(expected)}, and in the mesh it is {_shown(found)}"
            )
    meshing = manifest["meshing"]
    found, stated = contents.statistics, meshing["statistics"]
    for name, there, here in differences(stated, found, rounding=_ROUNDING):
        raise ValueError(
            f"does not describe {MESH}: statistics.{name}: {found_text(there, here)}"
        )


def _require_linear_mesh(meshing: Mapping[str, Any]) -> None:
    """What the manifest states of the mesh before its order was raised: the same corners and tetrahedra."""
    stated, counted = (
        meshing["linear_mesh"],
        meshing["statistics"]["tetrahedral_topology"],
    )
    for field, expected in (
        ("nodes", counted["vertices"]),
        ("tetrahedra", counted["tetrahedra"]),
        ("geometry_order", meshing["mesher"]["geometry_order"]),
    ):
        require_equal(f"meshing.linear_mesh.{field}", stated[field], expected)


def _require_report_of_mesh(manifest: Mapping[str, Any]) -> None:
    """The report of a result can show the mesh: it finds each field of how the mesh was made, too."""
    summary = mesh_summary(
        manifest,
        problem=EIGENMODE.name,
        fem_order=1,
        mesh=MESH,
        mesh_sha256=None,
        manifest_sha256=None,
    )
    mesh_summary_html(summary, card_html=card_html)


def _require_refined_mesh(manifest: Mapping[str, Any], contents: MeshContents) -> None:
    """The mesh has the attributes the manifest states, and was refined from as many elements of each.

    Before it refines, Palace opens the mesh at a conductor sheet, an inner face with metal on both sides, and
    splits some elements there.  So on Route A a sheet has twice its triangles, and a group may have had more.
    """
    regions = _regions(manifest)
    require_equal(
        "the physical groups, by dimension and attribute, of the mesh Palace refined",
        sorted(contents.groups),
        sorted(regions),
    )
    sheets = manifest["route_policy"]["conductor_sheets"]
    for (dimension, attribute), region in sorted(regions.items()):
        found, stated = (
            contents.groups[dimension, attribute].elements,
            region["element_count"],
        )
        if not (found == stated or (sheets and found > stated)):
            raise ValueError(
                f"does not describe the mesh Palace refined: its physical group {attribute} of dimension "
                f"{dimension} had {stated} elements before, and the mesh was refined from {found}"
            )


def _require_changed_values(
    changed: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> None:
    """The values the record says the elements were changed to, which the result shows, are the config's."""
    rows = config["Boundaries"].get("LumpedPort", [])  # A model may have none.
    ports = {row["Index"]: row for row in rows}
    for value in changed:
        key = value["key"]
        require_equal(
            f"changed_values: the {key} of {value['element']!r}",
            value["to"],
            ports[value["index"]].get(key),
        )


def _regions(manifest: Mapping[str, Any]) -> dict[tuple[int, int], Mapping[str, Any]]:
    """The physical groups the manifest states, by dimension and attribute."""
    return {
        (region["dimension"], region["attribute"]): region
        for region in manifest["meshing"]["statistics"]["physical_regions"]
    }


def _shown(group: MeshGroup | None) -> str:
    if group is None:
        return "absent"
    return f"{group.name!r} with {group.elements} elements on the entities {sorted(group.entities)}"


__all__ = ["note_mesh_records"]
