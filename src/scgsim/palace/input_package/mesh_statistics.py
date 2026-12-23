"""The numbers a mesh report shows of ``palace.msh``, counted in the file again.

``palace.mesh.summary.observe_native_mesh`` reads them with Gmsh when the mesh is made, and the mesh manifest keeps
them.  A result shows them from there and estimates its unknowns from the corners, edges and faces.  Here they are
taken from the file of a package without Gmsh, in the fields of that record, so the two can be compared
(``mesh_records``).  Left out are the ``reference_coordinates`` of an element type, which are Gmsh's and not of the
mesh (``meshing_record``).
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np

from scgsim.palace.mesh.summary import EDGE_LENGTHS_ARE

_NODES_END = 1 << 31
"""More than any number of a node, so that two of them fit in one 64-bit number."""
_MOST_WAITING = 1 << 22
"""As many edges wait before the ones listed twice are dropped, or as many as are kept already."""
_SHAPES = {2: "Triangle", 3: "Tetrahedron"}


class CornerEdges:
    """The edges between the corners of the elements of one dimension, each once in every physical group."""

    def __init__(self) -> None:
        self._groups: list[np.ndarray] = []
        self._edges: list[np.ndarray] = []
        self._kept = self._waiting = 0

    def add(self, groups: np.ndarray, corners: np.ndarray) -> None:
        """Take the next elements: the physical group of each, and its corners as numbers of nodes."""
        pairs = np.array(list(combinations(range(corners.shape[1]), 2)))
        ends = np.sort(corners[:, pairs].astype(np.int64), axis=2)
        edges = (ends[:, :, 0] * _NODES_END + ends[:, :, 1]).ravel()
        found = _each_once(np.repeat(groups.astype(np.int32), len(pairs)), edges)
        self._groups.append(found[0])
        self._edges.append(found[1])
        self._waiting += len(found[1])
        if self._waiting > max(_MOST_WAITING, self._kept):
            self._merge()

    def _merge(self) -> None:
        groups, edges = np.concatenate(self._groups), np.concatenate(self._edges)
        groups, edges = _each_once(groups, edges)
        self._groups, self._edges = [groups], [edges]
        self._kept, self._waiting = len(edges), 0

    def lengths(self, places: np.ndarray) -> dict[int, dict[str, Any]]:
        """The lengths in each group, by its number; ``places`` are the coordinates of the nodes, from node 1 on."""
        self._merge()
        (groups,), (edges,) = self._groups, self._edges
        numbers, starts = np.unique(groups, return_index=True)
        rows = _edge_lengths(edges, places)
        return {
            int(number): _lengths_record(part)
            for number, part in zip(numbers, np.split(rows, starts[1:]), strict=True)
        }

    def all_lengths(self, places: np.ndarray) -> dict[str, Any]:
        """The lengths of the edges of all groups together, each edge once."""
        self._merge()
        edges = np.sort(self._edges[0])
        new = np.ones(len(edges), dtype=bool)
        new[1:] = edges[1:] != edges[:-1]
        return _lengths_record(_edge_lengths(edges[new], places))


def _each_once(groups: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The pairs of a group and an edge, sorted, without the ones listed before."""
    order = np.lexsort((edges, groups))
    groups, edges = groups[order], edges[order]
    new = np.ones(len(edges), dtype=bool)
    new[1:] = (groups[1:] != groups[:-1]) | (edges[1:] != edges[:-1])
    return groups[new], edges[new]


def _edge_lengths(edges: np.ndarray, places: np.ndarray) -> np.ndarray:
    ends = places[edges // _NODES_END - 1] - places[edges % _NODES_END - 1]
    return np.sqrt((ends**2).sum(axis=1))


def _lengths_record(lengths: np.ndarray) -> dict[str, Any]:
    return {
        "unit": "um",
        "interpretation": EDGE_LENGTHS_ARE,
        "count": len(lengths),
        "minimum": float(lengths.min()),
        "maximum": float(lengths.max()),
        "mean": float(lengths.mean()),
    }


def element_type(
    dimension: int, order: int, code: int, nodes: int, count: int
) -> dict[str, Any]:
    """The record of the ``count`` elements of one type: Gmsh's ``code`` and name for it, and its ``nodes``."""
    return {
        "code": code,
        "name": f"{_SHAPES[dimension]} {nodes}",
        "dimension": dimension,
        "order": order,
        "nodes_per_element": nodes,
        "primary_nodes": dimension + 1,
        "count": count,
    }


__all__ = ["CornerEdges", "element_type"]
