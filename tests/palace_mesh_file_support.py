"""``palace.msh`` files that stand for the ones ``mesh()`` writes, small and true to their records.

A test that replaces Gmsh writes ``built_mesh(groups)`` as ``palace.msh`` and ``meshing_record(groups)`` in the
mesh manifest, so the two describe each other as after ``mesh()``.  The mesh is one that MFEM reads: tetrahedra in
pairs with a face in common, and every other face is a triangle of a surface.  It has the groups and the geometry
entities of the model and not its shape, so nothing could solve the model on it; no test here starts Palace.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict
from typing import Any, NamedTuple

from palace_sgb_support import physical_groups_of

from scgsim.contracts.palace_run_folder import MESH
from scgsim.meshing import Budgets, FeatureRecipe, MesherOptions
from scgsim.meshing.repair import RepairPolicy
from scgsim.meshing.report import MEASURED_ON, recipe_record
from scgsim.palace.input_package.mesh_file import mesh_contents

MESHER = asdict(MesherOptions())
"""What the mesh manifest states of the mesher: ``built_mesh`` has straight elements."""
PER_VOLUME = 8
"""The tetrahedra of each geometry volume, so that together they have a face for every geometry face."""

Groups = Mapping[str, Mapping[str, Mapping[str, Any]]]


class Tetrahedra(NamedTuple):
    """Elements in pairs: the ``places`` of their nodes, the ``corners`` of each by node from 0 on, and the outer
    ``faces``, each an element and which of its corners is not on it."""

    places: list[tuple[float, float, float]]
    corners: list[tuple[int, ...]]
    faces: list[tuple[int, int]]


def pairs(count: int) -> Tetrahedra:
    """``count`` tetrahedra: the second of a pair lies behind the face across from corner 0 of the first."""
    mesh = Tetrahedra([], [], [])
    for element in range(count):
        first = element % 2 == 0
        if first:
            node, x = len(mesh.places), 3.0 * element
            mesh.places.extend([(x, 0, 0), (x + 1, 0, 0), (x, 1, 0), (x, 0, 1)])
            mesh.corners.append((node, node + 1, node + 2, node + 3))
        else:
            _, *shared = mesh.corners[-1]
            x, _, _ = mesh.places[-4]
            mesh.corners.append((len(mesh.places), *reversed(shared)))
            mesh.places.append((x + 1, 1, 1))
        alone = first and element == count - 1
        mesh.faces.extend((element, corner) for corner in range(0 if alone else 1, 4))
    return mesh


def built_mesh(groups: Groups) -> str:
    """``palace.msh`` of ``groups`` as ``mesh()`` writes it."""
    names = [
        f'{dimension} {attribute} "{name}"'
        for dimension, attribute, name, _ in physical_groups_of(groups)
    ]
    return mesh_text(names, *_elements(groups))


def mesh_text(
    names: list[str], volumes: list[tuple[int, int]], surfaces: list[tuple[int, int]]
) -> str:
    """``palace.msh`` with the group ``names``, a tetrahedron for each of ``volumes``, and a triangle on each of the
    ``surfaces``: the attribute and the geometry entity of each."""
    places, corners, faces = pairs(len(volumes))
    triangles = [
        [node for corner, node in enumerate(corners[element]) if corner != across]
        for element, across in faces
    ]
    rows = [_row(2, *found) for found in zip(surfaces, triangles, strict=True)]
    rows += [_row(4, *found) for found in zip(volumes, corners, strict=True)]
    return (
        "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n"
        + _section("PhysicalNames", names)
        + _section(
            "Nodes", [f"{n} {x:g} {y:g} {z:g}" for n, (x, y, z) in enumerate(places, 1)]
        )
        + _section("Elements", [f"{n} {row}" for n, row in enumerate(rows, 1)])
    )


def _elements(groups: Groups) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """The attribute and the geometry entity of each tetrahedron, and of each of the outer faces.

    Every geometry face has one triangle, and the last one also the faces that are left.  They are in the order of
    their attributes, as the statistics list the groups, so ``refined_mesh`` puts each group on the same faces.
    """
    entities: dict[int, list[tuple[int, int]]] = {3: [], 2: []}
    for dimension, attribute, _, tags in physical_groups_of(groups):
        entities[dimension] += [(attribute, tag) for tag in tags]
    for of_dimension in entities.values():
        of_dimension.sort()
    volumes = [entity for entity in entities[3] for _ in range(PER_VOLUME)]
    faces = len(pairs(len(volumes)).faces)
    if len(entities[2]) > faces:
        raise ValueError(f"{faces} outer faces are not enough for {len(entities[2])}")
    return volumes, entities[2] + entities[2][-1:] * (faces - len(entities[2]))


def _row(code: int, entity: tuple[int, int], nodes: Iterable[int]) -> str:
    return " ".join(map(str, (code, 2, *entity, *(node + 1 for node in nodes))))


def _section(name: str, rows: list[str]) -> str:
    return "\n".join([f"${name}", str(len(rows)), *rows, f"$End{name}\n"])


def mesh_statistics(groups: Groups) -> dict[str, Any]:
    """What the mesh manifest states of ``built_mesh(groups)``.

    The package check counts them, for want of Gmsh; ``test_palace_input_package_pairing.py`` and
    ``test_palace_input_package_variants.py`` have it count meshes of which Gmsh did.
    """
    text = built_mesh(groups).encode("utf-8")
    statistics = dict(mesh_contents(MESH, iter([text])).statistics)
    for kind in statistics["element_types"]:
        dimension = kind["dimension"]
        kind["reference_coordinates"] = [
            float(corner == axis + 1)
            for corner in range(dimension + 1)
            for axis in range(dimension)
        ]
    return statistics


def meshing_record(groups: Groups) -> dict[str, Any]:
    """The whole ``meshing`` section of the manifest for ``built_mesh(groups)``, as after a first round without a
    bad element."""
    statistics = mesh_statistics(groups)
    return {
        "recipe": recipe_record(FeatureRecipe()),
        "repair": asdict(RepairPolicy()),
        "mesher": MESHER,
        "budgets": asdict(Budgets()),
        "threshold": 0.01,
        "quality_measure": "minSICN",
        "stop": "clean",
        "rounds": 0,
        "linear_mesh": {
            "tetrahedra": statistics["tetrahedral_topology"]["tetrahedra"],
            "nodes": statistics["tetrahedral_topology"]["vertices"],
            "min_quality": 0.5,
            "min_gamma": 0.5,
            "bad_count": 0,
            "bad_before_moves": 0,
            "moved_nodes": 0,
            "measured_on": MEASURED_ON,
            "geometry_order": 1,
            "algorithm_3d": 1,
            "fallback": None,
            "sized_curves": 0,
            "local_sizes": 0,
            "smallest_local_size_um": None,
        },
        "quality_report": {
            "path": "mesh/semantic_geometry_route_b.quality.json",
            "sha256": "0" * 64,
        },
        "gmsh_version": "4.15.0",
        "statistics": statistics,
    }


__all__ = [
    "MESHER",
    "PER_VOLUME",
    "built_mesh",
    "mesh_statistics",
    "mesh_text",
    "meshing_record",
    "pairs",
]
