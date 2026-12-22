"""Whether the numbers of a mesh Palace refined and saved fit together.

Such a file states the elements that are solved together with the ones they came from: each refined element names
the eight that replace it.  This fixes nearly everything else in the file: which nodes lie between which two, which
triangles a surface can have, and how many nodes there are.  MFEM, which reads the file for Palace, compares little
of it.  It leaves out a surface triangle that is no face of an element, and where a node is not said to lie between
the right two it cuts the mesh open.  Palace would then solve another model without a word, so everything the
elements fix is compared with them here.

The elements there were before the refinement have to be a mesh themselves (``closed_mesh``), each with a positive
volume.  Straight ones are refined at the middle of their edges, so then the solved elements are a mesh of the same
shape.  Where the middle of a curved edge is, the file does not say, so of a higher order only the first part is
compared.

A file can number its nodes as it likes, so they are counted here from 0 on, in the order of their numbers in the
file: nothing is as long as the largest number.  A triangle or a pair of nodes is compared as one number made of its
nodes, which are below 2^31.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from .closed_mesh import ClosedMesh, require_different_nodes
from .mesh_statistics import CornerEdges

_CORNERS = 4
# How MFEM refines a tetrahedron (``NCMesh::RefineElement``).  Its points are its corners 0 to 3 and then the
# middle of each of these edges, 4 to 9; a row of _CHILDREN is the points that are the corners of a child.
_EDGES = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
_CHILDREN = np.array(
    [
        (0, 4, 5, 6),
        (4, 1, 7, 8),
        (5, 7, 2, 9),
        (6, 8, 9, 3),
        (4, 9, 5, 6),
        (4, 9, 6, 8),
        (4, 9, 8, 7),
        (4, 9, 7, 5),
    ]
)
# Face k of a tetrahedron is the one across from its corner k.  A row of _CHILD_FACES is the face of the refined
# element each face of a child is a quarter of, and _INSIDE when it lies inside that element.
_FACES = np.array([(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)])
_INSIDE = 4
_CHILD_FACES = np.array(
    [
        (4, 1, 2, 3),
        (0, 4, 2, 3),
        (0, 1, 4, 3),
        (0, 1, 2, 4),
        (1, 4, 4, 4),
        (4, 2, 4, 4),
        (0, 4, 4, 4),
        (4, 3, 4, 4),
    ]
)
_MOST_LEVELS = 64
"""An edge halved more often is shorter than coordinates can tell; elements that are each other's children would
go on without an end."""
_BLOCK = 1 << 18
"""As many elements are taken at a time where each needs far more memory than its corners."""
_NO_FACE = "has a triangle in a surface that is no face of an element that is solved"
_ROUNDING = 1e-12
"""Two coordinates that differ by less, as a part of the largest one, are equal: the file has 16 digits of each."""


class ElementRows(NamedTuple):
    """The elements of a saved mesh by number, from 0 on: the ``attribute`` of each, the four ``corners`` of one that
    is solved, and the numbers of the ``refined`` ones, each with its eight ``children``."""

    attributes: np.ndarray
    corners: np.ndarray
    refined: np.ndarray
    children: np.ndarray


class RefinedMesh:
    """The elements of a saved mesh, once each is found to be solved, or refined into eight that fit into it.

    Raises:
        ValueError: they are not.
    """

    def __init__(self, elements: ElementRows) -> None:
        self._attributes, self._corners, self._refined, self._children = elements
        count = len(self._attributes)
        if self._children.size and self._children.max() >= count:
            raise ValueError("names an element it does not have")
        self._roots = np.ones(count, dtype=bool)
        self._roots[self._children] = False
        if count - np.count_nonzero(self._roots) != self._children.size:
            raise ValueError("refines two elements into the same one")
        parts = self._attributes[self._children]
        if (parts != self._attributes[self._refined][:, None]).any():
            raise ValueError("refines an element into one of another attribute")
        self._solved = np.ones(count, dtype=bool)
        self._solved[self._refined] = False
        self._levels = self._refined_levels()
        self._numbers = np.unique(self._corners[self._solved])
        self._corners[self._solved] = _places(
            self._numbers, self._corners[self._solved]
        )
        self._between = self._nodes_between()
        require_different_nodes(self._corners)
        self._first_nodes = np.unique(self._corners[self._roots])
        self._first_triangles = np.empty((0, 4), dtype=np.int64)
        if np.isin(self._between[:, 0], self._first_nodes).any():
            raise ValueError(
                "has a node of the mesh before refinement that refinement made"
            )

    @property
    def hanging_nodes(self) -> np.ndarray:
        """Each node refinement made and the two it lies between, by their numbers in the file."""
        return self._numbers[self._between]

    @property
    def tetrahedra(self) -> int:
        """How many elements are solved."""
        return int(np.count_nonzero(self._solved))

    @property
    def corner_nodes(self) -> int:
        """How many nodes are a corner of an element; MFEM writes the coordinates of these first."""
        return len(self._first_nodes) + len(self._between)

    def volumes(self) -> dict[int, int]:
        """How many elements of each attribute the mesh had before Palace refined it."""
        return _counted(self._attributes[self._roots])

    def surfaces(self, rows: np.ndarray) -> dict[int, int]:
        """How many triangles of each attribute the mesh had before Palace refined it.

        ``rows`` are the triangles in the file: an attribute and three nodes.  A surface between two elements that
        are solved has a row for each of them.

        Raises:
            ValueError: a triangle is no face of an element that is solved, or has two attributes; or a surface
                covers a part of a face that was refined and not all of it, or lies inside a refined element.
        """
        nodes = _places(self._numbers, rows[:, 1:])
        if (nodes < 0).any():
            raise ValueError(_NO_FACE)
        triangles = _Triangles(rows[:, 0], nodes, len(self._numbers))
        attributes = np.zeros((len(self._solved), _CORNERS), dtype=np.int32)
        places = triangles.places(self._corners[self._solved])
        if len(np.unique(places[places >= 0])) != triangles.count:
            raise ValueError(_NO_FACE)
        attributes[self._solved] = triangles.attributes[places]
        for level in reversed(self._levels):
            parts = attributes[self._children[level]]
            faces = np.zeros((len(level), _INSIDE + 1), dtype=np.int32)
            # Child 0 has a quarter of the faces 1, 2 and 3, and child 1 one of face 0.
            faces[:, 1:_INSIDE] = parts[:, 0, 1:]
            faces[:, 0] = parts[:, 1, 0]
            # A larger element beside this one has the whole face, of which MFEM takes the parts only.
            refined = self._refined[level]
            whole = triangles.attributes[triangles.places(self._corners[refined])]
            if (faces[:, _CHILD_FACES] != parts).any() or (
                (whole != faces[:, :_INSIDE]) & (whole > 0)
            ).any():
                raise ValueError(
                    "has a surface with a part missing or in another one: Palace refines a triangle into four "
                    "that all belong to it"
                )
            attributes[refined] = faces[:, :_INSIDE]
        element, face = np.nonzero((attributes > 0) & self._roots[:, None])
        nodes = np.sort(self._corners[element[:, None], _FACES[face]], axis=1)
        before = ClosedMesh()
        before.add_triangles(nodes)
        before.add_tetrahedra(self._corners[self._roots])
        before.require_closed()
        first = np.column_stack([attributes[element, face], nodes])
        self._first_triangles = np.unique(first, axis=0)
        return _counted(self._first_triangles[:, 0])

    def first_edge_lengths(
        self, places: np.ndarray
    ) -> dict[tuple[int, int], dict[str, Any]]:
        """The lengths of the edges in each group of the mesh Palace refined, by dimension and attribute.

        ``places`` are the coordinates in the file, which start with the nodes there were before refinement.  The
        ``surfaces`` have to be found before.
        """
        lengths = {}
        for dimension, attributes, corners in (
            (3, self._attributes[self._roots], self._corners[self._roots]),
            (2, self._first_triangles[:, 0], self._first_triangles[:, 1:]),
        ):
            edges = CornerEdges()
            for start in range(0, len(corners), _BLOCK):
                block = slice(start, start + _BLOCK)
                nodes = _places(self._first_nodes, corners[block]) + 1
                edges.add(attributes[block], nodes)
            for attribute, record in edges.lengths(places).items():
                lengths[dimension, attribute] = record
        return lengths

    def first_box(self, places: np.ndarray) -> tuple[tuple[float, ...], ...]:
        """The least and the greatest coordinates of the mesh Palace refined."""
        first = places[: len(self._first_nodes)]
        return tuple(first.min(axis=0).tolist()), tuple(first.max(axis=0).tolist())

    def require_places(self, places: np.ndarray, *, straight: bool) -> None:
        """The elements have a positive volume, and a node refinement made is in the middle of the two it is between.

        ``places`` are the coordinates in the file, of which the first ``corner_nodes`` are used here.  Elements that
        are not ``straight`` can have the middle of an edge elsewhere.

        Raises:
            ValueError: an element was flat or turned inside out before the refinement, which MFEM would put right in
                ``palace.msh`` but not here, where it subtracts the energy in it; or a node is elsewhere, also
                because two elements have changed places in the file, which gives their nodes other coordinates.
        """
        roots = np.searchsorted(self._first_nodes, self._corners[self._roots])
        corners = places[roots]
        # Coordinates too large to compute with give no number, which is no volume either.
        if not (np.linalg.det(corners[:, 1:] - corners[:, :1]) > 0).all():
            raise ValueError(
                "has an element without a volume, or one turned inside out"
            )
        if not straight or not len(self._between):
            return
        order = np.concatenate([self._first_nodes, self._made_nodes()])
        row = np.zeros(len(self._numbers), dtype=np.int64)
        row[order] = np.arange(len(order))
        middle, one, other = (places[row[nodes]] for nodes in self._between.T)
        away = np.abs(one + other - 2 * middle).max()
        if not away <= _ROUNDING * np.abs(places).max():
            raise ValueError(
                "has a node refinement made that is not in the middle of the two it lies between"
            )

    def _made_nodes(self) -> np.ndarray:
        """The nodes refinement made in the order of their coordinates in the file.

        MFEM goes through the solved elements, each element of the first mesh with its parts one after another, and
        takes a node where it is first named (``NCMesh::CollectLeafElements``, ``NCMesh::UpdateVertices``).
        """
        solved = self._solved.astype(np.int64)
        for level in reversed(self._levels):
            solved[self._refined[level]] = solved[self._children[level]].sum(axis=1)
        # How many solved elements come before the first one of each element.
        before = np.zeros_like(solved)
        before[self._roots] = np.cumsum(solved[self._roots]) - solved[self._roots]
        for level in self._levels:
            parts = solved[self._children[level]]
            before[self._children[level]] = (
                before[self._refined[level]][:, None] + np.cumsum(parts, axis=1) - parts
            )
        ordered = np.empty((self.tetrahedra, _CORNERS), dtype=self._corners.dtype)
        ordered[before[self._solved]] = self._corners[self._solved]
        # Written backwards, so the first element that names a node is the last to write its position.
        position = np.zeros(len(self._numbers), dtype=np.int64)
        position[ordered.ravel()[::-1]] = np.arange(ordered.size)[::-1]
        made = self._between[:, 0]
        return made[np.argsort(position[made])]

    def node_count(self, order: int) -> int:
        """How many nodes the solved elements have when they are of ``order``.

        MFEM gives each different corner, edge, face and element its own, also an edge or face beside smaller
        elements (``FiniteElementSpace::Construct``, ``H1_FECollection``).
        """
        corners = self._corners[self._solved]
        nodes = len(self._numbers)
        inner = order - 1
        if inner:
            corners = np.sort(corners, axis=1)
            edges = np.unique(_paired(corners[:, _EDGES]))
            nodes += inner * len(edges)
            faces = np.unique(_triples(corners[:, _FACES], edges)) if inner > 1 else ()
            nodes += inner * (inner - 1) // 2 * len(faces)
            nodes += inner * (inner - 1) * (inner - 2) // 6 * len(corners)
        return nodes

    def _refined_levels(self) -> list[np.ndarray]:
        """The refined elements, as places in ``refined``: those of the first mesh, their children, and so on."""
        place = np.full(len(self._attributes), -1, dtype=np.int32)
        place[self._refined] = np.arange(len(self._refined))
        level, levels = np.flatnonzero(self._roots[self._refined]), []
        while len(level) and len(levels) < _MOST_LEVELS:
            levels.append(level)
            children = place[self._children[level].ravel()]
            level = children[children >= 0]
        if sum(map(len, levels)) != len(self._refined):
            raise ValueError(
                f"refines an element into itself, or more than {_MOST_LEVELS} times"
            )
        return levels

    def _nodes_between(self) -> np.ndarray:
        """Each node refinement made and the two it lies between, by number; fills in the corners of the refined."""
        middles = []
        for level in reversed(self._levels):
            parts = self._corners[self._children[level]]
            points = np.empty(
                (len(level), _CORNERS + len(_EDGES)), dtype=self._corners.dtype
            )
            corner = np.arange(_CORNERS)
            points[:, :_CORNERS] = parts[:, corner, corner]
            points[:, _CORNERS:] = parts[:, _EDGES[:, 0], _EDGES[:, 1]]
            if (points[:, _CHILDREN] != parts).any():
                raise ValueError(
                    "refines an element into eight that do not fill it as MFEM refines a tetrahedron"
                )
            self._corners[self._refined[level]] = points[:, :_CORNERS]
            ends = np.sort(points[:, _EDGES], axis=2)
            middles.append(np.dstack([points[:, _CORNERS:], ends]).reshape(-1, 3))
        if not middles:
            return np.empty((0, 3), dtype=np.int64)
        return _by_node(np.concatenate(middles))


class _Triangles:
    """The ``count`` different triangles of a file, by place in a list, each with one attribute.

    Each row of ``nodes`` is a triangle, its nodes below ``most``.  Place -1 is no triangle, and its attribute is 0.
    """

    def __init__(self, attributes: np.ndarray, nodes: np.ndarray, most: int) -> None:
        nodes = np.sort(nodes, axis=1)
        self._edges = np.unique(_paired(nodes[:, :2]))
        numbers = _triples(nodes, self._edges)
        self._numbers, first = np.unique(numbers, return_index=True)
        self.count = len(first)
        self.attributes = np.append(attributes[first], 0)
        if (self.attributes[_places(self._numbers, numbers)] != attributes).any():
            raise ValueError("gives a triangle of a surface two attributes")
        self._used = np.zeros(most, dtype=bool)
        self._used[nodes] = True

    def places(self, corners: np.ndarray) -> np.ndarray:
        """The place of each face of the tetrahedra with these ``corners``."""
        near = self._used[corners]
        places = np.full(corners.shape, -1, dtype=np.int32)
        for face, across in enumerate(_FACES):
            # Few elements touch a surface, and only these are looked up.
            element = np.flatnonzero(near[:, across].all(axis=1))
            nodes = np.sort(corners[element][:, across], axis=1)
            places[element, face] = _places(self._numbers, _triples(nodes, self._edges))
        return places


def _by_node(rows: np.ndarray) -> np.ndarray:
    """The different ``rows`` of a node and the two it lies between, sorted by node."""
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    again = rows[1:, 0] == rows[:-1, 0]
    if (rows[1:][again] != rows[:-1][again]).any():
        raise ValueError("has a node in the middle of two different edges")
    return rows[np.concatenate([[True], ~again])]


def _counted(attributes: np.ndarray) -> dict[int, int]:
    values, counts = np.unique(attributes, return_counts=True)
    return dict(zip(values.tolist(), counts.tolist(), strict=True))


def _paired(nodes: np.ndarray) -> np.ndarray:
    """One number for each pair of nodes, the last axis of ``nodes``."""
    return nodes[..., 0].astype(np.int64) << 31 | nodes[..., 1]


def _triples(nodes: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """One number for each triangle, three rising nodes in the last axis of ``nodes``; it is -1 when the first two
    are not one of ``edges``, sorted pairs."""
    place = _places(edges, _paired(nodes))
    return np.where(place >= 0, place << 31 | nodes[..., 2], -1)


def _places(listed: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Where in ``listed``, which is sorted, each of ``wanted`` is, -1 where it is not."""
    place = np.searchsorted(listed, wanted)
    place[place == len(listed)] = 0
    return np.where(listed[place] == wanted, place, -1)


__all__ = ["ElementRows", "RefinedMesh"]
