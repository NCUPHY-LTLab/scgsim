"""Whether the mesh of an input package is the one its records describe.

The mesh manifest states the physical groups Gmsh read back from the ``palace.msh`` it was made with: the name, the
elements and the geometry entities of each.  Gmsh numbers the entities in an order made from the geometry, so two
layouts of one study that share every name still differ here.  It also states the numbers a report shows of the mesh,
which are counted again (``mesh_statistics``).  A mesh Palace refined from that ``palace.msh`` has
its attributes and, before the refinement the file states, as many elements in each, with edges as long.  Both have elements of the order
``mesh()`` was asked for.  The reused-mesh record names this file, and the one it was copied from.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any

import numpy as np

from scgsim.contracts.palace_run_folder import (
    ADAPTED_MESH_SUFFIXES,
    EIGENMODE,
    MESH,
    MESH_MANIFEST,
    OUTPUT_DIR,
    REUSED_MESH_RECORD,
    geometry_sidecar,
    iteration_number,
    mesh_input,
)
from scgsim.palace.mesh.summary import mesh_summary
from scgsim.palace.reports.plotting import card_html, mesh_summary_html
from scgsim.refusal import found_text

from .contents import PackagedFile, is_sha256
from .mesh_file import MeshContents, MeshGroup
from .meshing_record import require_fields, require_meshing_record
from .problems import Problems, differences, require_equal

_REUSED_MESH = ("changed_values", "mesh", "schema", "source")
_RETURNED_RUN = ("handoff_id", "mesh", "mesh_elements", "palace", "pass", "problem")
_RETURNED_PALACE = ("git_tag", "release")
_ROUNDING = 1e-9
"""Lengths are compared but for this part of them: a mean depends on the order in which its terms are added."""
_SAVED_ROUNDING = 1e-6
"""The same for a mesh Palace saved: it divides the coordinates by a length and multiplies them again, which changes
their last digits, and an edge can be a small part of a coordinate."""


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
        geometry = records[geometry_sidecar(manifest["route"])]
        require_meshing_record(manifest["meshing"], len(geometry["edge"]))
        if mesh == MESH:
            _require_built_mesh(manifest, contents)
            _require_report_of_mesh(manifest)
        else:
            _require_refined_mesh(manifest, contents)
            if manifest["route_policy"]["conductor_sheets"]:
                _require_box_of_geometry(geometry, contents)
    reused = records.get(REUSED_MESH_RECORD)
    with problems.noted(REUSED_MESH_RECORD if reused is not None else mesh):
        require_equal("the mesh to solve", mesh, mesh_input(reused))
        if reused is not None:
            require_fields("the record", reused, _REUSED_MESH)
            require_equal("mesh", reused["mesh"], dict(file))
            _require_returned_run(reused["source"])
            _require_copied_mesh(reused["source"], file)
            _require_pass_of_mesh(reused["source"], contents.tetrahedra)


def _require_returned_run(source: Mapping[str, Any]) -> None:
    """The returned run and its Palace have the form ``reuse_mesh`` states them in; None is a Palace it did not record."""
    require_fields("source", source, _RETURNED_RUN)
    require_fields("source.palace", source["palace"], _RETURNED_PALACE)
    if not is_sha256(source["handoff_id"]):
        found = found_text(source["handoff_id"], "a SHA-256")
        raise ValueError(f"source.handoff_id: {found}")
    for field in _RETURNED_PALACE:
        stated = source["palace"][field]
        if not (stated is None or isinstance(stated, str)):
            found = found_text(stated, "a text or null")
            raise ValueError(f"source.palace.{field}: {found}")


def _require_copied_mesh(source: Mapping[str, Any], file: PackagedFile) -> None:
    """The mesh of the returned Eigenmode run is the one here: ``reuse_mesh`` copies it under its own name."""
    require_equal("source.problem", source["problem"], EIGENMODE.name)
    copied = source["mesh"]
    require_equal(
        "source.mesh",
        {**copied, "path": PurePosixPath(copied["path"]).name},
        dict(file),
    )


def _require_pass_of_mesh(source: Mapping[str, Any], tetrahedra: int) -> None:
    """The returned run solved a mesh at that path, of so many elements, at the pass the record states.

    Pass 1 solves the run's own mesh input, at the top of its folder.  Palace saves the mesh of a later pass beside
    the tables of that pass: in ``iteration<pass>/``, or at the top of the results when it was the last.
    """
    number, path = source["pass"], PurePosixPath(source["mesh"]["path"])
    folder, results = path.parent, PurePosixPath(OUTPUT_DIR)
    first = type(number) is int and number == 1 and folder == PurePosixPath()
    later = (
        type(number) is int
        and number > 1
        and path.suffix in ADAPTED_MESH_SUFFIXES
        and (
            folder == results
            or (folder.parent == results and iteration_number(folder.name) == number)
        )
    )
    if not (first or later):
        raise ValueError(
            f"source.pass and source.mesh.path: no run solves the mesh {str(path)!r} at pass {number!r}"
        )
    solved = source["mesh_elements"]
    if first and solved is None:  # The run kept no record of its first pass.
        return
    if path.name == MESH:  # Palace may refine it as it reads it, at a conductor sheet.
        if type(solved) is not int or solved < tetrahedra:
            raise ValueError(
                f"source.mesh_elements: {found_text(solved, f'at least {tetrahedra}')}"
            )
    else:
        require_equal("source.mesh_elements", solved, tetrahedra)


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
    kinds = [dict(kind) for kind in meshing["statistics"]["element_types"]]
    for kind in kinds:
        del kind["reference_coordinates"]  # Of Gmsh, not of the mesh.
    found, stated = (
        contents.statistics,
        {**meshing["statistics"], "element_types": kinds},
    )
    for name, there, here in differences(stated, found, rounding=_ROUNDING):
        raise ValueError(
            f"does not describe {MESH}: statistics.{name}: {found_text(there, here)}"
        )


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

    These have the edge lengths the manifest states, so the mesh is no other one with as many elements, such as the
    same layout at another scale.

    Before it refines, Palace opens the mesh at a conductor sheet, an inner face with metal on both sides, and
    splits some elements there.  So on Route A a sheet has twice its triangles, and a group may have had more.  An
    edge at the opening is there twice, which changes how many there are and their mean; and a split makes shorter
    ones, so of a group that had more the longest edge can only be shorter.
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
        edges = dict(contents.groups[dimension, attribute].edge_lengths)
        expected = dict(region["corner_chord_edge_lengths"])
        if sheets:
            for of_all_edges in ("count", "mean"):
                del edges[of_all_edges], expected[of_all_edges]
        if found != stated:
            del edges["minimum"], expected["minimum"]
            edges["maximum"] = max(edges["maximum"], expected["maximum"])
        for name, there, here in differences(expected, edges, rounding=_SAVED_ROUNDING):
            raise ValueError(
                f"does not describe the mesh Palace refined: {name} of the edge lengths of its physical group "
                f"{attribute} of dimension {dimension}, in {expected['unit']}: {found_text(here, there)}"
            )


def _require_box_of_geometry(
    geometry: Mapping[str, Any], contents: MeshContents
) -> None:
    """The mesh reaches as far as the geometry on every side.

    Splitting elements at a conductor sheet moves no corner of the model, so this holds also where no group kept its
    elements and its edge lengths.
    """
    corners = np.array(
        [vertex["position_um"] for vertex in geometry["vertex"].values()]
    )
    box = np.array([corners.min(axis=0), corners.max(axis=0)])
    if np.abs(np.array(contents.box) - box).max() > _SAVED_ROUNDING * np.ptp(box):
        found = found_text(contents.box, tuple(map(tuple, box.tolist())))
        raise ValueError(
            f"does not describe the mesh Palace refined: its least and greatest coordinates in um: {found}"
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
