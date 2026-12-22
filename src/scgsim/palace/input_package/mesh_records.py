"""Whether the mesh of an input package is the one its records describe.

The mesh manifest states the physical groups Gmsh read back from the ``palace.msh`` it was made with: the name, the
elements and the geometry entities of each.  Gmsh numbers the entities in an order made from the geometry, so two
layouts of one study that share every name still differ here.  It also states the numbers a report shows of the mesh,
which are counted again (``mesh_statistics``).  A mesh Palace refined from that ``palace.msh`` has
its attributes and, before the refinement the file states, as many elements in each.  Both have elements of the order
``mesh()`` was asked for.  The reused-mesh record names this file, and the one it was copied from.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any

from scgsim.contracts.palace_run_folder import (
    ADAPTED_MESH_SUFFIXES,
    EIGENMODE,
    MESH,
    MESH_MANIFEST,
    OUTPUT_DIR,
    REUSED_MESH_RECORD,
    iteration_number,
    mesh_input,
)
from scgsim.meshing.findings import QUALITY_MEASURE
from scgsim.meshing.repair import STOP_CLEAN, STOP_REPORT_ONLY
from scgsim.meshing.report import MEASURED_ON
from scgsim.palace.mesh.summary import mesh_summary
from scgsim.palace.reports.plotting import card_html, mesh_summary_html
from scgsim.refusal import found_text

from .contents import PackagedFile, is_sha256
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
        _require_delivered_mesh(manifest["meshing"])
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
            _require_returned_run(reused["source"])
            _require_copied_mesh(reused["source"], file)
            _require_pass_of_mesh(reused["source"], contents.tetrahedra)


def _require_returned_run(source: Mapping[str, Any]) -> None:
    """The returned run and its Palace have the form ``reuse_mesh`` states them in; None is a Palace it did not record."""
    if not is_sha256(source["handoff_id"]):
        found = found_text(source["handoff_id"], "a SHA-256")
        raise ValueError(f"source.handoff_id: {found}")
    for field in ("git_tag", "release"):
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


def _require_delivered_mesh(meshing: Mapping[str, Any]) -> None:
    """What the manifest states of the meshing is what ``mesh()`` records of a mesh it delivers.

    It delivers a mesh within the budgets whose elements all reach the threshold; only a recipe that reports the
    quality without requiring it (``GmshDefaultRecipe``) has one with elements below.
    """
    stated, budgets = meshing["linear_mesh"], meshing["budgets"]
    clean = stated["min_quality"] >= meshing["threshold"]
    same_algorithm = stated["algorithm_3d"] == meshing["mesher"]["algorithm_3d"]
    for field, found, expected in (
        ("quality_measure", meshing["quality_measure"], QUALITY_MEASURE),
        ("linear_mesh.measured_on", stated["measured_on"], MEASURED_ON),
        ("stop", meshing["stop"], STOP_CLEAN if clean else STOP_REPORT_ONLY),
        ("whether linear_mesh.bad_count is 0", stated["bad_count"] == 0, clean),
        (
            "whether linear_mesh.fallback is None",
            stated["fallback"] is None,
            same_algorithm,
        ),
    ):
        require_equal(f"meshing.{field}", found, expected)
    for field, found, most in (
        ("rounds", meshing["rounds"], budgets["max_rounds"]),
        ("linear_mesh.tetrahedra", stated["tetrahedra"], budgets["max_tetrahedra"]),
    ):
        if not 0 <= found <= most:
            raise ValueError(f"meshing.{field}: {found_text(found, f'at most {most}')}")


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
