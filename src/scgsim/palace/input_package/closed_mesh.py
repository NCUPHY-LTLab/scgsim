"""Whether tetrahedra and the triangles of surfaces make one mesh, seen a block of them at a time.

Each outer face of a model belongs to a surface, because the geometry puts every face in a group; where Palace has
split a mesh at a conductor sheet, both sides of the cut do.  So a face of a tetrahedron that is on no surface is
also a face of another one.  Where the other one is missing, because an element names another node or stands in the
place of its neighbour, MFEM takes the mesh as cut open.  Palace then solves another model: it warns of this when it
reads ``palace.msh``, and not at all for a mesh it has refined.

The faces are not held in memory.  Each has a number of 64 bits, made of all its nodes in any order, and the numbers
of all faces on no surface are joined by exclusive or: two that are equal leave nothing.  The numbers behave like
random ones, so a face that is alone goes unseen once in 10^19 files.  An element of a higher order has nodes on its
edges and faces too, and two elements that name different ones there differ in shape where they meet; from order 3
on, the order of several nodes on one edge or face is not compared.

Other ways in which the elements of ``palace.msh`` are no mesh are left to MFEM and Palace, which stop at them: a
face of three tetrahedra, a triangle that is no face of a tetrahedron, and two triangles on one face.  An element
written inside out is turned round by MFEM, which gives the same model.
"""

from __future__ import annotations

import numpy as np

# The edges and faces of a tetrahedron by its corners 0 to 3, the edges in the order in which Gmsh writes their nodes.
_EDGES = ((0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3))
_FACES = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))


class ClosedMesh:
    """The elements of a mesh, all of one ``order``, as rows of nodes: first every triangle, then the tetrahedra.

    The nodes are in Gmsh's order: the corners, then the nodes on each edge, on each face and inside.
    """

    def __init__(self, order: int = 1) -> None:
        inner = order - 1
        on_edge, on_face = inner, inner * (inner - 1) // 2
        inside = inner * (inner - 1) * (inner - 2) // 6
        # The corners each node lies between; a node is on a face when the corner across from it is not one of them.
        between = [(corner,) for corner in range(4)]
        between += [edge for edge in _EDGES for _ in range(on_edge)]
        between += [face for face in _FACES for _ in range(on_face)]
        between += [(0, 1, 2, 3)] * inside
        self._nodes_on_face = np.array(
            [[across not in corners for across in range(4)] for corners in between],
            dtype=np.uint64,
        )
        self._triangles: list[np.ndarray] = []
        self._surface = np.empty(0, dtype=np.uint64)
        self._unpaired = 0
        self._inside = 0

    def add_triangles(self, rows: np.ndarray) -> None:
        """Take the next triangles of surfaces, a row of nodes each."""
        self._triangles.append(_mixed(_mixed(rows).sum(axis=1)))

    def add_tetrahedra(self, rows: np.ndarray) -> None:
        """Take the next tetrahedra, a row of nodes each."""
        if self._triangles:
            self._surface = np.unique(np.concatenate(self._triangles))
            self._triangles = []
        faces = _mixed(_mixed(rows) @ self._nodes_on_face).ravel()
        if len(self._surface):
            place = np.searchsorted(self._surface, faces)
            place[place == len(self._surface)] = 0
            faces[self._surface[place] == faces] = 0
        self._inside += np.count_nonzero(faces)
        self._unpaired ^= int(np.bitwise_xor.reduce(faces))

    def require_closed(self) -> None:
        """Every face is on a surface or a face of two tetrahedra.

        Raises:
            ValueError: one is not.
        """
        if self._unpaired:
            raise ValueError(
                "has a face that is on no surface and that not exactly two tetrahedra have, so the mesh is cut open "
                "or overlaps there"
            )

    def faces(self) -> int:
        """The faces of a closed mesh, each once: those on a surface, and those two tetrahedra share inside."""
        return len(self._surface) + int(self._inside) // 2


def require_different_nodes(elements: np.ndarray) -> None:
    """No element, a row of its nodes, names one of them twice.

    MFEM reads one that does: the element has no volume, and two of its faces are one.
    """
    nodes = np.sort(elements, axis=1)
    if (nodes[:, 1:] == nodes[:, :-1]).any():
        raise ValueError("has an element that names a node twice")


def _mixed(numbers: np.ndarray) -> np.ndarray:
    """64 bits for each of ``numbers`` that look drawn at random, the same for the same number (SplitMix64)."""
    bits = numbers.astype(np.uint64)
    bits += np.uint64(0x9E3779B97F4A7C15)
    bits ^= bits >> np.uint64(30)
    bits *= np.uint64(0xBF58476D1CE4E5B9)
    bits ^= bits >> np.uint64(27)
    bits *= np.uint64(0x94D049BB133111EB)
    return bits ^ (bits >> np.uint64(31))


__all__ = ["ClosedMesh", "require_different_nodes"]
