"""The mesh Palace saved of a model with conductor sheets is compared with the records of the model.

Palace opens such a mesh at each sheet before it refines, and splits some elements there.  So the saved mesh has more
triangles and sometimes elements than ``palace.msh`` had.  Each surface still has a node at every vertex of the geometry.
The mesh is one of Gmsh, opened as ``opened_mesh`` says; no test here starts Palace.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np
import pytest
from palace_input_package_support import files_of, packed
from palace_saved_mesh_support import opened_mesh
from test_palace_input_package_results import meshed_by_gmsh

from scgsim.contracts.palace_run_folder import MESH, MESH_MANIFEST
from scgsim.palace import InputPackageError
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


def problems_of_mesh(files: dict[str, bytes], saved: bytes) -> list[str]:
    """What the mesh manifest states otherwise than the mesh ``saved``."""
    records = {
        name: json.loads(text) for name, text in files.items() if name.endswith(".json")
    }
    problems = Problems(20)
    file = {"path": SAVED, "bytes": len(saved), "sha256": "0" * 64}
    note_mesh_records(records, file, mesh_contents(SAVED, iter([saved])), problems)
    with pytest.raises(InputPackageError) as refusal:
        problems.refuse_any()
    # The model has no record of a reused mesh, which is one more problem and not of this test.
    return [
        found["message"]
        for found in refusal.value.problems
        if found["path"] == MESH_MANIFEST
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
