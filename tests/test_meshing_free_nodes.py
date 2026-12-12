"""Free-node moves on hand-built tetrahedra: a sliver is raised, a needle and a clean mesh are left as they are.

Each mesh is a fan of eight tetrahedra from one free node, classified on the volume, over the faces of an
octahedron whose six corners lie on a face of the model; only the free node may move.  A free node close to the
plane of one face makes that face's tetrahedron a sliver, as the vacuum node above a 0.1 um film wall does
(issue #352); a face with an edge of a thousandth of the others makes a needle that no node move can raise.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import numpy as np
import pytest

gmsh = pytest.importorskip(
    "gmsh", reason="the meshing module needs Gmsh (extra: palace)"
)

from scgsim.meshing.audit import qualities, tetrahedra  # noqa: E402
from scgsim.meshing.findings import NodeMoves  # noqa: E402
from scgsim.meshing.free_nodes import raise_bad_tetrahedra  # noqa: E402

THRESHOLD = 0.01
FREE = 100  # tag of the free node
# The octahedron's corners: +x, -x, +y, -y, +z, -z.
CORNERS = (
    (1.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, -1.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.0, 0.0, -1.0),
)
# Its eight faces, as indices into CORNERS: one corner of each axis.
FACES = tuple((x, y, z) for x in (0, 1) for y in (2, 3) for z in (4, 5))
# 0.2 % short of the face x + y + z = 1: the free node is 0.002 / sqrt(3) from that face's plane, with the
# corners 1 from the centre.
NEAR_THE_FIRST_FACE = (0.998 / 3,) * 3
CENTRE = (0.0, 0.0, 0.0)


@contextmanager
def fan(
    free_at: Sequence[float],
    corners: Sequence[Sequence[float]] = CORNERS,
    faces: Sequence[tuple[int, int, int]] = FACES,
) -> Iterator[None]:
    """A Gmsh session holding the fan from a free node at ``free_at`` over ``faces`` of ``corners``."""
    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("fan")
        surface = gmsh.model.addDiscreteEntity(2)
        volume = gmsh.model.addDiscreteEntity(3, -1, [surface])
        corner_tags = list(range(1, len(corners) + 1))
        gmsh.model.mesh.addNodes(2, surface, corner_tags, np.ravel(corners).tolist())
        gmsh.model.mesh.addNodes(3, volume, [FREE], list(free_at))
        points = {
            tag: np.asarray(p) for tag, p in zip(corner_tags, corners, strict=True)
        }
        points[FREE] = np.asarray(free_at)
        tetrahedra_nodes = [
            positive(points, (FREE, a + 1, b + 1, c + 1)) for a, b, c in faces
        ]
        gmsh.model.mesh.addElementsByType(
            volume, 4, [], np.ravel(tetrahedra_nodes).tolist()
        )
        yield
    finally:
        gmsh.finalize()


def positive(
    points: dict[int, np.ndarray], nodes: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    """The four nodes in an order of positive volume, which Gmsh measures as an element that is not inverted."""
    a, b, c, d = (points[n] for n in nodes)
    if np.linalg.det(np.array([b - a, c - a, d - a])) > 0:
        return nodes
    first, second, third, fourth = nodes
    return (first, third, second, fourth)


def all_qualities() -> np.ndarray:
    """minSICN of every tetrahedron of the session, in tag order."""
    return qualities(tetrahedra()[0])


def position(node: int) -> list[float]:
    """Where ``node`` is now."""
    return list(gmsh.model.mesh.getNode(node)[0])


def test_a_sliver_on_a_free_node_is_raised_and_the_fixed_corners_stay():
    """The free node near one face's plane goes inward: no tetrahedron is left below the threshold."""
    with fan(NEAR_THE_FIRST_FACE):
        before = all_qualities()
        assert (before < THRESHOLD).sum() == 1

        moves = raise_bad_tetrahedra(THRESHOLD)

        after = all_qualities()
        assert moves == NodeMoves(bad_before=1, moved_nodes=1)
        assert after.min() >= THRESHOLD
        assert after.min() > before.min()
        assert [position(tag) for tag in range(1, 7)] == [list(c) for c in CORNERS]
        assert position(FREE) != list(NEAR_THE_FIRST_FACE)


def test_a_needle_no_move_can_raise_keeps_its_free_node_where_it_was():
    """A face with an edge of a thousandth makes two needles; the free node goes back where Gmsh put it."""
    near_corner = 0.001
    # The face +x, +y, +z split at a point Q a thousandth of the way from the +x corner to its centre.
    q = tuple(
        corner + near_corner * (centre - corner)
        for corner, centre in zip(CORNERS[0], (1 / 3, 1 / 3, 1 / 3), strict=True)
    )
    corners = (*CORNERS, q)
    split = ((0, 2, 6), (2, 4, 6), (4, 0, 6))
    faces = (*split, *FACES[1:])
    with fan(CENTRE, corners, faces):
        before = all_qualities()
        assert (before < THRESHOLD).sum() == 2

        moves = raise_bad_tetrahedra(THRESHOLD)

        assert moves == NodeMoves(bad_before=2, moved_nodes=0)
        assert position(FREE) == list(CENTRE)
        assert all_qualities().tolist() == before.tolist()


def test_a_mesh_with_nothing_below_the_threshold_is_not_touched():
    """The centred fan is clean: nothing is searched and nothing moves."""
    with fan(CENTRE):
        before = all_qualities()
        assert before.min() >= THRESHOLD

        assert raise_bad_tetrahedra(THRESHOLD) == NodeMoves(bad_before=0, moved_nodes=0)
        assert position(FREE) == list(CENTRE)
