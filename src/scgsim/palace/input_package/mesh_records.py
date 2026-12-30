"""Whether the mesh of an input package is the one its records describe.

The mesh manifest states the physical groups Gmsh read back from the ``palace.msh`` it was made with: the name, the
elements and the geometry entities of each.  Gmsh numbers the entities in an order made from the geometry, so two
layouts of one study that share every name still differ here.  It also states the numbers a report shows of the mesh,
which are counted again (``mesh_statistics``).  A mesh Palace refined from that ``palace.msh`` has its attributes and,
before the refinement the file states, as many elements in each.  In both, each surface has a node at every vertex the
geometry sidecar gives it, no node lies outside the geometry, and the elements are of the order ``mesh()`` was asked
for.  The reused-mesh record names this file, and the one it was copied from, and the grounds of the run it is from.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any

import numpy as np

from scgsim.contracts.palace_reused_mesh import REUSED_MESH_SOURCES
from scgsim.contracts.palace_run_folder import (
    ADAPTED_MESH_SUFFIXES,
    CONFIG,
    EIGENMODE,
    ELECTROSTATIC,
    MESH,
    MESH_MANIFEST,
    OUTPUT_DIR,
    REUSED_MESH_RECORD,
    geometry_sidecar,
    iteration_number,
    mesh_input,
)
from scgsim.palace.config.reused_mesh import conductor_attributes, require_same_cells
from scgsim.palace.mesh.physical_groups import Groups
from scgsim.palace.mesh.summary import mesh_summary
from scgsim.palace.reports.plotting import card_html, mesh_summary_html
from scgsim.refusal import found_text

from .contents import PackagedFile, is_sha256
from .mesh_file import Box, MeshContents, MeshGroup, MeshSurfaces
from .meshing_record import require_fields, require_meshing_record
from .problems import Problems, differences, require_equal

_REUSED_MESH = ("changed_values", "mesh", "schema", "source")
_RETURNED_RUN = ("handoff_id", "mesh", "mesh_elements", "palace", "pass", "problem")
_RETURNED_PALACE = ("git_tag", "release")
_ROUNDING = 1e-9
"""Lengths are compared but for this part of them: a mean depends on the order in which its terms are added.  Places
are but for this part of the size of the geometry: Palace divides the coordinates by a length and multiplies them again
before it saves a mesh, which changes their last digits."""


def note_mesh_records(
    records: Mapping[str, dict[str, Any]],
    file: PackagedFile,
    contents: MeshContents,
    groups: Groups | None,
    problems: Problems,
) -> None:
    """Note where the mesh manifest or the reused-mesh record is not of the mesh ``file`` with ``contents``.

    ``groups`` are the physical groups the geometry sidecar gives, None when it is no sidecar.
    """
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
        _require_surfaces_of_geometry(manifest, geometry, contents.surfaces)
        _require_box_of_geometry(geometry, contents.box)
    reused = records.get(REUSED_MESH_RECORD)
    with problems.noted(REUSED_MESH_RECORD if reused is not None else mesh):
        require_equal("the mesh to solve", mesh, mesh_input(reused))
        if reused is not None:
            require_fields("the record", reused, _REUSED_MESH)
            require_equal("mesh", reused["mesh"], dict(file))
            source, config = reused["source"], records[CONFIG]
            _require_problem_of_source(source, config)
            _require_returned_run(source)
            _require_copied_mesh(source, file)
            _require_pass_of_mesh(source, contents)
            if groups is not None:
                _require_grounds_of_source(source, groups)
                require_same_cells(
                    config,
                    source,
                    route=manifest["route"],
                    conforming=contents.cut,
                    groups=groups,
                )


def _require_returned_run(source: Mapping[str, Any]) -> None:
    """The returned run and its Palace have the form ``reuse_mesh`` states them in; None is a Palace it did not record."""
    of_problem = (
        ("ground_attributes",) if source["problem"] == ELECTROSTATIC.name else ()
    )
    require_fields("source", source, (*_RETURNED_RUN, *of_problem))
    require_fields("source.palace", source["palace"], _RETURNED_PALACE)
    if not is_sha256(source["handoff_id"]):
        found = found_text(source["handoff_id"], "a SHA-256")
        raise ValueError(f"source.handoff_id: {found}")
    for field in _RETURNED_PALACE:
        stated = source["palace"][field]
        if not (stated is None or isinstance(stated, str)):
            found = found_text(stated, "a text or null")
            raise ValueError(f"source.palace.{field}: {found}")


def _require_problem_of_source(
    source: Mapping[str, Any], config: Mapping[str, Any]
) -> None:
    """The returned run is of a problem whose mesh ``reuse_mesh`` takes for the problem of this ``config``."""
    problems = REUSED_MESH_SOURCES[config["Problem"]["Type"]]
    if source["problem"] not in problems:
        found = found_text(source["problem"], " or ".join(problems))
        raise ValueError(f"source.problem: {found}")


def _require_grounds_of_source(source: Mapping[str, Any], groups: Groups) -> None:
    """The grounds of an Electrostatic run are conductors of the mesh, each once and in order."""
    if source["problem"] != ELECTROSTATIC.name:
        return
    stated = source["ground_attributes"]
    if (
        not isinstance(stated, list)
        or any(type(attribute) is not int for attribute in stated)
        or stated != sorted(conductor_attributes(groups).intersection(stated))
    ):
        found = found_text(stated, "a sorted list of attributes of conductors")
        raise ValueError(f"source.ground_attributes: {found}")


def _require_copied_mesh(source: Mapping[str, Any], file: PackagedFile) -> None:
    """The mesh of the returned run is the one here: ``reuse_mesh`` copies it under its own name."""
    copied = source["mesh"]
    require_equal(
        "source.mesh",
        {**copied, "path": PurePosixPath(copied["path"]).name},
        dict(file),
    )


def _require_pass_of_mesh(source: Mapping[str, Any], contents: MeshContents) -> None:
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
    tetrahedra = contents.tetrahedra
    # Palace prepares palace.msh and a mesh of conforming refinement as it reads them, and may cut single elements
    # at a conductor sheet then, so the first pass can solve on more elements than its file has.
    if path.name == MESH or (first and contents.cut):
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

    Before it refines, Palace opens the mesh at a conductor sheet, an inner face with metal on both sides, and
    splits some elements there.  So on Route A a sheet has twice its triangles, and a group may have had more.
    A mesh of conforming refinement holds only the parts it cut the elements into, at least one of each.
    """
    regions = _regions(manifest)
    require_equal(
        "the physical groups, by dimension and attribute, of the mesh Palace refined",
        sorted(contents.groups),
        sorted(regions),
    )
    may_have_more = contents.cut or manifest["route_policy"]["conductor_sheets"]
    for (dimension, attribute), region in sorted(regions.items()):
        found, stated = (
            contents.groups[dimension, attribute].elements,
            region["element_count"],
        )
        if not (found == stated or (may_have_more and found > stated)):
            raise ValueError(
                f"does not describe the mesh Palace refined: its physical group {attribute} of dimension "
                f"{dimension} had {stated} elements before, and the mesh "
                f"{'has' if contents.cut else 'was refined from'} {found}"
            )


def _require_box_of_geometry(geometry: Mapping[str, Any], box: Box) -> None:
    """No node lies outside the geometry, whose outer faces are those of a box; ``box`` is around every node.

    The corners of a face say nothing of the nodes inside it, and one moved outward would add to what is solved.
    """
    corners = np.array(
        [vertex["position_um"] for vertex in geometry["vertex"].values()], dtype=float
    )
    least, greatest = corners.min(axis=0), corners.max(axis=0)
    outside = np.maximum(least - box.least, box.greatest - greatest)
    if outside.max() > _ROUNDING * (greatest - least).max():
        raise ValueError(
            f"does not describe the mesh: the geometry goes from {least.tolist()} to {greatest.tolist()} um, and "
            f"the mesh from {box.least.tolist()} to {box.greatest.tolist()} um"
        )


def _require_surfaces_of_geometry(
    manifest: Mapping[str, Any], geometry: Mapping[str, Any], surfaces: MeshSurfaces
) -> None:
    """The triangles of each surface group have a corner at every vertex its faces have in the geometry.

    Gmsh puts a node on every vertex, and what Palace does to the mesh moves none.  So the mesh is not one of the
    same layout that was scaled, moved or turned, whose elements and groups are the same: the config takes the
    direction of a port from the geometry, and the port is in the mesh.
    """
    corners = _vertices_of_groups(geometry)
    names = list(corners)
    rows = {name: row for row, name in enumerate(geometry["vertex"])}
    vertices = np.array(
        [vertex["position_um"] for vertex in geometry["vertex"].values()], dtype=float
    )
    at_vertex, at_node = _same_places(vertices, surfaces.places)
    places = at_node[surfaces.triangles[:, 1:]]
    of_triangle = _surface_numbers(manifest, names, surfaces.triangles[:, 0])
    # A surface and a vertex of it are compared as one number, over all surfaces at once.
    found = np.unique((of_triangle[:, None] * len(rows) + places)[places >= 0])
    surface = np.repeat(np.arange(len(names)), [len(corners[name]) for name in names])
    vertex = np.array([rows[corner] for name in names for corner in corners[name]])
    missing = ~np.isin(surface * len(rows) + at_vertex[vertex], found)
    if missing.any():
        first = np.argmax(missing)
        name, count = names[surface[first]], missing[surface == surface[first]].sum()
        raise ValueError(
            f"does not describe the mesh: the surface {name} has {len(corners[name])} vertices in the geometry, and "
            f"its triangles in the mesh have no corner at {count} of them, such as "
            f"{vertices[vertex[first]].tolist()} um"
        )


def _surface_numbers(
    manifest: Mapping[str, Any], names: list[str], attributes: np.ndarray
) -> np.ndarray:
    """The place in ``names``, the surface groups of the geometry, for each of the ``attributes`` of the mesh.

    One surface of the geometry can be several groups of the mesh, with other volumes beside each.
    """
    numbers = {name: number for number, name in enumerate(names)}
    of_attribute = {
        attribute: numbers[group["group"]]
        for group in manifest["groups"]
        if group["dimension"] == 2
        for attribute in group["attributes"]
    }
    distinct, places = np.unique(attributes, return_inverse=True)
    return np.array([of_attribute[found] for found in distinct.tolist()])[places]


def _vertices_of_groups(geometry: Mapping[str, Any]) -> dict[str, set[str]]:
    """The names of the vertices on the faces of each surface group."""
    edges, found = geometry["edge"], defaultdict(set)
    for face in geometry["face"].values():
        for loop in face["loops"]:
            for edge in loop["edges"]:
                found[face["group"]].update(edges[edge]["vertices"])
    return found


def _same_places(
    vertices: np.ndarray, nodes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """A number for the place of each of the ``vertices``, and for each of the ``nodes`` the one of the vertex it is
    at, -1 for none."""
    reach = _ROUNDING * np.ptp(vertices, axis=0).max()
    of_vertices = np.zeros(len(vertices), dtype=np.int64)
    of_nodes = np.zeros(len(nodes), dtype=np.int64)
    at_none = np.zeros(len(nodes), dtype=bool)
    for axis in range(3):
        levels = np.unique(vertices[:, axis])
        level = _level_numbers(levels, nodes[:, axis], reach)
        at_none |= level < 0
        # Numbered anew after each axis, so no number is larger than a pair of them needs.
        pairs = of_vertices * len(levels) + _level_numbers(
            levels, vertices[:, axis], reach
        )
        distinct, of_vertices = np.unique(pairs, return_inverse=True)
        pairs = of_nodes * len(levels) + level
        of_nodes = np.searchsorted(distinct, pairs).clip(max=len(distinct) - 1)
        at_none |= distinct[of_nodes] != pairs
    of_nodes[at_none] = -1
    return of_vertices, of_nodes


def _level_numbers(levels: np.ndarray, values: np.ndarray, reach: float) -> np.ndarray:
    """Which of the sorted ``levels`` each value is at, -1 for none; levels no further apart than ``reach`` are one."""
    apart = np.diff(levels) > reach
    lowest = levels[np.append(True, apart)] - reach
    highest = levels[np.append(apart, True)] + reach
    numbers = np.searchsorted(lowest, values, side="right") - 1
    numbers[values > highest[numbers]] = -1
    return numbers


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
