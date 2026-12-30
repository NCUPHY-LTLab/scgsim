"""The mesh Palace saved of a model with conductor sheets is compared with the records of the model.

Palace opens such a mesh at each sheet before it refines, and splits some elements there.  So the saved mesh has more
triangles and sometimes elements than ``palace.msh`` had.  Each surface still has a node at every vertex of the geometry.
The mesh is one of Gmsh, opened as ``opened_mesh`` says; no test here starts Palace.  One model has a round pad and
elements of the second order, whose nodes on the edges are in the file too.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable

import numpy as np
import pytest
from palace_input_package_support import files_of, packed
from palace_saved_mesh_support import opened_mesh
from palace_sgb_support import MATERIALS
from test_palace_input_package_results import meshed_by_gmsh
from test_simulation_drc import CIRCLE_PAD, LAYER_STACK, two_pads

from scgsim.contracts.palace_run_folder import MESH, MESH_MANIFEST
from scgsim.geometry import GeometryPlan
from scgsim.meshing import MesherOptions
from scgsim.palace import EigenmodeSim, InputPackageError
from scgsim.palace.input_package.mesh_file import mesh_contents
from scgsim.palace.input_package.mesh_records import note_mesh_records
from scgsim.palace.input_package.problems import Problems

SAVED = "palace.mesh"


@pytest.fixture(scope="module")
def files(tmp_path_factory) -> dict[str, bytes]:
    """The files of the package of a model on Route A."""
    root = tmp_path_factory.mktemp("sheets")
    with pytest.MonkeyPatch.context() as patch:
        sim = meshed_by_gmsh("Eigenmode", root / "model", patch, route="A")
        sim.set_numerical(amr_max_passes=0)
        sim.write_config()
        return files_of(packed(sim, root / "input.tar.gz"))


def problems_of_mesh(
    files: dict[str, bytes], saved: bytes, name: str = SAVED, size: int = 1 << 30
) -> list[str]:
    """What the mesh manifest states otherwise than the mesh ``saved``, read as ``name`` in blocks of ``size`` bytes."""
    records = {
        name: json.loads(text) for name, text in files.items() if name.endswith(".json")
    }
    problems = Problems(20)
    file = {"path": name, "bytes": len(saved), "sha256": "0" * 64}
    blocks = (saved[start : start + size] for start in range(0, len(saved), size))
    groups = None  # They are for the record of a reused mesh.
    note_mesh_records(records, file, mesh_contents(name, blocks), groups, problems)
    try:
        problems.refuse_any()
    except InputPackageError as error:
        refusal = error
    else:
        return []
    # A model on a saved mesh has no record of it here, which is one more problem and not of these tests.
    return [
        found["message"] for found in refusal.problems if found["path"] == MESH_MANIFEST
    ]


@pytest.mark.parametrize("split", [False, True])
def test_a_mesh_opened_at_its_sheets_is_the_one_of_its_records(files, split):
    """With a triangle on both sides of each sheet, and also with elements split in every group."""
    assert problems_of_mesh(files, opened_mesh(files[MESH], split=split)) == []


@pytest.mark.parametrize("scale", [0.5, 1.001, 2.0])
def test_the_same_model_at_another_scale_is_refused(files, scale):
    """Every group has as many elements, or more where Palace split some, so only the places tell."""
    for split in (False, True):
        saved = opened_mesh(files[MESH], scale=scale, split=split)
        (problem,) = problems_of_mesh(files, saved)
        assert "its triangles in the mesh have no corner at" in problem


def with_places(mesh: bytes, moved: Callable[[np.ndarray], np.ndarray]) -> bytes:
    """``palace.msh`` with the coordinates of its nodes, a row each, as ``moved`` gives them."""
    head, start, rest = mesh.partition(b"$Nodes\n")
    end = rest.index(b"$EndNodes")
    count, *rows = rest[:end].decode().splitlines()
    places = moved(np.array([row.split()[1:] for row in rows], dtype=float))
    nodes = [f"{n} {x!r} {y!r} {z!r}" for n, (x, y, z) in enumerate(places.tolist(), 1)]
    return head + start + "\n".join([count, *nodes, ""]).encode() + rest[end:]


@pytest.mark.parametrize("split", [False, True])
def test_a_turned_model_is_refused(files, split):
    """Every group has the same elements with the same edges, and its port points another way than the config says."""
    turned = with_places(
        files[MESH], lambda places: places[:, [1, 0, 2]] * [-1.0, 1.0, 1.0]
    )
    (problem,) = problems_of_mesh(files, opened_mesh(turned, split=split))
    assert "its triangles in the mesh have no corner at" in problem


@pytest.mark.parametrize("side", [-1.0, 1.0])
@pytest.mark.parametrize("axis", range(3))
def test_a_node_outside_the_model_is_refused(files, axis, side):
    """A node inside an outer face is no vertex of the geometry; moved outward it would add to what is solved."""

    def pull(places: np.ndarray) -> np.ndarray:
        outward = side * places[:, axis]
        middle = (places.min(axis=0) + places.max(axis=0)) / 2
        away = np.abs(places - middle).sum(axis=1)
        away[outward < outward.max()] = np.inf
        places[np.argmin(away), axis] += side * 1e-3
        return places

    saved = opened_mesh(with_places(files[MESH], pull))
    (problem,) = problems_of_mesh(files, saved)
    assert "the geometry goes from" in problem


# ---- Elements of the second order --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def curved(tmp_path_factory) -> dict[str, bytes]:
    """The files of the package of a model on Route A with a round pad and elements of the second order."""
    root = tmp_path_factory.mktemp("curved")
    with pytest.MonkeyPatch.context() as patch:
        component = two_pads(patch, gap_um=10.0, pad=CIRCLE_PAD)
    plan = GeometryPlan(
        component,
        root_id="chip",
        layer_stack=LAYER_STACK,
        material_records={**MATERIALS, "PEC": {"kind": "conductor"}},
        coupon_padding_um=5.0,
    )
    plan.set_nets({"pad": ("chip/pad",), "plane": ("chip/electrode",)})
    halves = [[(20, 10), (10, 20), (0, 10)], [(0, 10), (10, 0), (20, 10)]]
    plan.set_boundary_curves(
        [
            {
                "boundary_id": "PAD_OUTER",
                "entity_id": "chip/pad_0000",
                "selector_point_um": (10.0, 10.0),
                "role": "outer",
                "curves": [
                    {"kind": "circular_arc", "points_um": points} for points in halves
                ],
            }
        ]
    )
    sim = EigenmodeSim()
    sim.set_plan(plan.prepare())
    sim.set_output_dir(root / "model")
    sim.set_route("A")
    sim.set_eigenmode(target=5e9)
    sim.set_numerical(amr_max_passes=0)
    sim.set_mesh(mesher=MesherOptions(geometry_order=2))
    sim.mesh()
    sim.write_config()
    return files_of(packed(sim, root / "input.tar.gz"))


FORMATS: dict[str, tuple[str, Callable[[bytes], bytes]]] = {
    "built": (MESH, bytes),
    "nonconforming": (SAVED, opened_mesh),
    "conforming": (SAVED, lambda built: opened_mesh(built, conforming=True)),
}
"""The name of a mesh in each format it can have, and the mesh made of a ``palace.msh``."""


def edge_nodes(mesh: bytes) -> dict[int, tuple[int, int]]:
    """The nodes in ``palace.msh`` that are no corner, by row, with the rows of the ends of their edge."""
    rows = mesh.split(b"$Elements\n")[1].split(b"$EndElements")[0].splitlines()[1:]
    of_edges = {}
    for row in rows:
        _, kind, _, _, _, *nodes = map(int, row.split())
        if kind == 11:  # noqa: PLR2004 -- Gmsh's code of a tetrahedron of the second order
            edges = [(0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)]
            for node, (one, other) in zip(nodes[4:], edges, strict=True):
                of_edges[node - 1] = (nodes[one] - 1, nodes[other] - 1)
    return of_edges


@pytest.mark.parametrize("size", [1 << 14, 1 << 30])
@pytest.mark.parametrize("name", FORMATS)
def test_a_curved_mesh_is_the_one_of_its_records(curved, name, size):
    """The elements at the round pad have nodes on the circle, off the middle between the corners."""
    path, saved = FORMATS[name]
    assert problems_of_mesh(curved, saved(curved[MESH]), path, size) == []

    def on_circle(places: np.ndarray) -> np.ndarray:
        off = [
            node
            for node, ends in edge_nodes(curved[MESH]).items()
            if np.abs(places[node] - places[list(ends)].mean(axis=0)).max() > 1e-3
        ]
        radii = [math.dist(places[node][:2], (10.0, 10.0)) for node in off]
        assert len(off) > 10
        assert radii == pytest.approx([10.0] * len(off), abs=1e-6)
        return places

    with_places(curved[MESH], on_circle)


@pytest.mark.parametrize("size", [1 << 14, 1 << 30])
@pytest.mark.parametrize("name", FORMATS)
def test_a_node_of_an_edge_outside_the_model_is_refused(curved, name, size):
    """No corner is outside, and the refusal does not depend on the blocks the file is read in."""
    nodes = edge_nodes(curved[MESH])

    def pull(places: np.ndarray) -> np.ndarray:
        highest = places[:, 2].max()
        node = max(node for node in nodes if places[node, 2] == highest)
        places[node, 2] += 1e-3
        return places

    path, saved = FORMATS[name]
    moved = saved(with_places(curved[MESH], pull))
    (problem,) = problems_of_mesh(curved, moved, path, size)
    assert "the geometry goes from" in problem
