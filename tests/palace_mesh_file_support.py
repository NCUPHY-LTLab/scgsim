"""``palace.msh`` files that stand for the ones ``mesh()`` writes, small and true to their records.

A test that replaces Gmsh writes ``built_mesh(groups)`` as ``palace.msh`` and ``meshing_record(groups)`` in the
mesh manifest, so the two describe each other as after ``mesh()``.  The mesh is one that MFEM reads: tetrahedra in
pairs with a face in common, and every other face is a triangle of a surface.  It has the groups, the geometry
entities and the vertices of the model and not its shape, so nothing could solve the model on it; no test here starts
Palace.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from itertools import cycle, islice
from math import ceil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pytest
from palace_sgb_support import physical_groups_of

from scgsim.contracts.palace_run_folder import MESH, geometry_sidecar, read_json
from scgsim.contracts.sgb_sidecar import read_sidecar
from scgsim.meshing import Budgets, FeatureRecipe, MesherOptions
from scgsim.meshing.repair import RepairPolicy
from scgsim.meshing.report import MEASURED_ON, recipe_record
from scgsim.palace.input_package.mesh_file import mesh_contents
from scgsim.palace.mesh import build as build_module
from scgsim.palace.mesh.physical_groups import groups_from_sidecar

MESHER = asdict(MesherOptions())
"""What the mesh manifest states of the mesher: ``built_mesh`` has straight elements."""
PER_VOLUME = 210
"""The tetrahedra of each geometry volume, so that together they have a face for every geometry face and a node for
every vertex."""

Groups = Mapping[str, Mapping[str, Mapping[str, Any]]]


class Tetrahedra(NamedTuple):
    """Elements in pairs: the ``places`` of their nodes, the ``corners`` of each by node from 0 on, and the outer
    ``faces``, each an element and which of its corners is not on it."""

    places: list[tuple[float, float, float]]
    corners: list[tuple[int, ...]]
    faces: list[tuple[int, int]]


Place = tuple[float, float, float]
Vertices = Mapping[str, Sequence[Place]]
"""The places of the vertices on each surface, by its name; an even number, with one twice when there is an odd one."""
NO_VERTICES: Vertices = {}


def vertices_of(run_dir: Path) -> Vertices:
    """The vertices of each surface in the geometry sidecar of the run folder ``run_dir``, of either route."""
    (path,) = (
        path for route in "AB" if (path := run_dir / geometry_sidecar(route)).is_file()
    )
    sidecar = read_json(path)
    of_surface: dict[str, dict[str, Place]] = {}
    for face in sidecar["face"].values():
        for edge in (edge for loop in face["loops"] for edge in loop["edges"]):
            for name in sidecar["edge"][edge]["vertices"]:
                place = tuple(sidecar["vertex"][name]["position_um"])
                of_surface.setdefault(face["group"], {})[name] = place
    places = {name: list(found.values()) for name, found in of_surface.items()}
    return {
        name: found + found[: len(found) % 2] for name, found in sorted(places.items())
    }


def pairs(count: int, tips: Sequence[Place] = ()) -> Tetrahedra:
    """``count`` tetrahedra: the second of a pair lies behind the face across from corner 0 of the first.

    With ``tips``, the corner of element ``n`` that is off that face, and on its three outer ones, is at tip ``n``.
    """
    if tips:
        return _pairs_at(count, tips)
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


def _pairs_at(count: int, tips: Sequence[Place]) -> Tetrahedra:
    """``pairs(count)`` with these ``tips``; the elements that are left have the last two again.

    No node lies outside the box around the tips, as none of a mesh lies outside its model.
    """
    if count < len(tips):
        raise ValueError(f"{count} tetrahedra are not enough for {len(tips)} tips")
    _, corners, faces = pairs(count)
    tips = [*tips, *islice(cycle(tips[-2:]), count % 2 + count - len(tips))]
    centre = (np.min(tips, axis=0) + np.max(tips, axis=0)) / 2
    places: list[Place] = []
    for pair in range(ceil(count / 2)):
        ends = np.array(tips[2 * pair : 2 * pair + 2])
        middle, along = ends.mean(axis=0), ends[1] - ends[0]
        # The shared face lies across the line between the ends and reaches from its middle into the box.
        inward = centre - middle
        inward -= along * (inward @ along) / (along @ along)
        if not np.linalg.norm(inward) > 1e-3 * np.linalg.norm(centre - middle):
            inward = np.cross(along, np.eye(3)[np.argmin(np.abs(along))])
        aside = 0.01 * np.cross(along, inward) / np.linalg.norm(along)
        shared = [
            middle,
            middle + 0.1 * (inward - aside),
            middle + 0.1 * (inward + aside),
        ]
        single = pair == count // 2
        of_pair = [ends[0], *shared, *([] if single else ends[1:])]
        places += [tuple(place.tolist()) for place in of_pair]
    return Tetrahedra(places, corners, faces)


def built_mesh(groups: Groups, vertices: Vertices = NO_VERTICES) -> str:
    """``palace.msh`` of ``groups`` as ``mesh()`` writes it, each surface with a node at each of its ``vertices``."""
    names = [
        f'{dimension} {attribute} "{name}"'
        for dimension, attribute, name, _ in physical_groups_of(groups)
    ]
    return mesh_text(names, *_elements(groups, vertices))


def mesh_text(
    names: list[str],
    volumes: list[tuple[int, int]],
    surfaces: list[tuple[int, int]],
    tips: Sequence[Place] = (),
) -> str:
    """``palace.msh`` with the group ``names``, a tetrahedron for each of ``volumes``, and a triangle on each of the
    ``surfaces``: the attribute and the geometry entity of each.  ``tips`` are those of ``pairs``."""
    places, corners, faces = pairs(len(volumes), tips)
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
            "Nodes",
            [
                f"{n} {x:.16g} {y:.16g} {z:.16g}"
                for n, (x, y, z) in enumerate(places, 1)
            ],
        )
        + _section("Elements", [f"{n} {row}" for n, row in enumerate(rows, 1)])
    )


def _elements(
    groups: Groups, vertices: Vertices
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[Place]]:
    """The attribute and the geometry entity of each tetrahedron, and of each of the outer faces, and the tips.

    Every geometry face has one triangle, a surface has the three at the tip of each of its ``vertices``, and the
    last one also the faces that are left.  They are in the order of their attributes, as the statistics list the
    groups, so ``refined_mesh`` puts each group on the same faces.
    """
    found = sorted(physical_groups_of(groups))
    volumes = [
        (attribute, tag)
        for dimension, attribute, _, tags in found
        for tag in tags * PER_VOLUME
        if dimension == 3
    ]
    surfaces: list[tuple[int, int]] = []
    for _, attribute, name, tags in (group for group in found if group[0] == 2):
        more = max(0, 3 * len(vertices.get(name, ())) - len(tags))
        surfaces += [(attribute, tag) for tag in tags + tags[-1:] * more]
    faces = len(pairs(len(volumes)).faces)
    if len(surfaces) > faces:
        raise ValueError(f"{faces} outer faces are not enough for {len(surfaces)}")
    surfaces += surfaces[-1:] * (faces - len(surfaces))
    return volumes, surfaces, tips_of([name for _, _, name, _ in found], vertices)


def tips_of(names: Iterable[str], vertices: Vertices) -> list[Place]:
    """The tips for ``pairs`` of the groups ``names``, in the order of their attributes."""
    return [place for name in names for place in vertices.get(name, ())]


def _row(code: int, entity: tuple[int, int], nodes: Iterable[int]) -> str:
    return " ".join(map(str, (code, 2, *entity, *(node + 1 for node in nodes))))


def _section(name: str, rows: list[str]) -> str:
    return "\n".join([f"${name}", str(len(rows)), *rows, f"$End{name}\n"])


def mesh_statistics(groups: Groups, vertices: Vertices = NO_VERTICES) -> dict[str, Any]:
    """What the mesh manifest states of ``built_mesh(groups, vertices)``.

    The package check counts them, for want of Gmsh; ``test_palace_input_package_pairing.py`` and
    ``test_palace_input_package_variants.py`` have it count meshes of which Gmsh did.
    """
    text = built_mesh(groups, vertices).encode("utf-8")
    statistics = dict(mesh_contents(MESH, iter([text])).statistics)
    for kind in statistics["element_types"]:
        dimension = kind["dimension"]
        kind["reference_coordinates"] = [
            float(corner == axis + 1)
            for corner in range(dimension + 1)
            for axis in range(dimension)
        ]
    return statistics


def meshing_record(groups: Groups, vertices: Vertices = NO_VERTICES) -> dict[str, Any]:
    """The whole ``meshing`` section of the manifest for ``built_mesh(groups, vertices)``, as after a first round
    without a bad element."""
    statistics = mesh_statistics(groups, vertices)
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


def without_gmsh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace Gmsh's mesh and its lowering to ``palace.msh`` with stand-in files; everything else of mesh() runs."""

    def mesh_geometry(artifacts, paths, _controls):
        groups = groups_from_sidecar(read_sidecar(artifacts.sidecar))
        record = meshing_record(groups, vertices_of(paths.run_dir))
        name = artifacts.sidecar.name.replace(".sidecar.json", ".quality.json")
        record["quality_report"]["path"] = f"mesh/{name}"  # Of the route.
        report = {**record, "mesh": record["linear_mesh"]}
        report_path = paths.run_dir / record["quality_report"]["path"]
        report_path.write_text(json.dumps(report), encoding="utf-8")
        source = paths.mesh_dir / "stand_in.msh"
        source.write_text("stand-in: Gmsh did not run\n", encoding="utf-8")
        return SimpleNamespace(mesh=source, report=report, report_path=report_path)

    def lower(*, source_mesh, mesh_path, groups, run_dir):  # noqa: ARG001 -- the worker's keywords
        model = groups, vertices_of(run_dir)
        mesh_path.write_text(built_mesh(*model), encoding="utf-8")
        # The physical groups the lowered mesh has, which write_config() checks the config against.
        return {
            "gmsh_version": "4.15.2",
            "statistics": mesh_statistics(*model),
        }

    monkeypatch.setattr(build_module, "_mesh_geometry", mesh_geometry)
    monkeypatch.setattr(build_module, "lower_mesh_in_worker", lower)


__all__ = [
    "MESHER",
    "PER_VOLUME",
    "built_mesh",
    "mesh_statistics",
    "mesh_text",
    "meshing_record",
    "pairs",
    "tips_of",
    "vertices_of",
    "without_gmsh",
]
