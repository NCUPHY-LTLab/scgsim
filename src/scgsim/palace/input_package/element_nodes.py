"""Where Gmsh puts the nodes of an element, in the order it numbers them.

A row of ``palace.msh`` names the nodes of an element in this order.  The mesh manifest states it for each kind of
element, and a view of a curved mesh puts the nodes in place by what is stated there.
"""

from __future__ import annotations

Point = tuple[int, ...]

_EDGES = {
    3: ((0, 1), (1, 2), (2, 0)),
    4: ((0, 1), (1, 2), (2, 0), (3, 0), (3, 2), (3, 1)),
}
"""The edges of a triangle and of a tetrahedron, by their number of corners, each in the direction it is numbered."""
_FACES = {3: (), 4: ((0, 2, 1), (0, 1, 3), (0, 3, 2), (3, 1, 2))}


def element_nodes(dimension: int, order: int) -> list[Point]:
    """The nodes of the triangle or tetrahedron of this ``order``, in steps of one ``order``-th of its edge."""
    corners: list[Point] = [(0,) * dimension]
    corners += [
        tuple(order * (axis == step) for axis in range(dimension))
        for step in range(dimension)
    ]
    return _filled(corners, order)


def _filled(corners: list[Point], order: int) -> list[Point]:
    """The corners, the nodes on each edge and each face, then those inside, which are those of a smaller element."""
    nodes: list[Point] = []
    while order > 0:
        nodes += corners
        for start, end in _EDGES[len(corners)]:
            nodes += [
                _between(corners[start], corners[end], step, order)
                for step in range(1, order)
            ]
        for face in _FACES[len(corners)]:
            nodes += _filled(*_inside([corners[corner] for corner in face], order))
        corners, order = _inside(corners, order)
    return [*nodes, corners[0]] if order == 0 else nodes


def _between(start: Point, end: Point, step: int, order: int) -> Point:
    return tuple(
        first + (last - first) * step // order
        for first, last in zip(start, end, strict=True)
    )


def _inside(corners: list[Point], order: int) -> tuple[list[Point], int]:
    """The element whose corners are the inner nodes nearest to these ``corners``, and its order; below 0 is none."""
    left = order - len(corners)
    middle = [sum(axis) for axis in zip(*corners, strict=True)]
    inner = [
        tuple(
            (left * place + total) // order
            for place, total in zip(corner, middle, strict=True)
        )
        for corner in corners
    ]
    return inner, left


__all__ = ["element_nodes"]
