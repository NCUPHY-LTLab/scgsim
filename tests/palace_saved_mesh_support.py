"""Meshes as Palace saves them after refinement: ``palace.meshgz``, or ``palace.mesh`` without compression.

``refined_mesh`` refines the elements a mesh manifest states as MFEM does and writes them in the layout of the files
Palace 0.18.1 wrote.  Before that they have no corner in common, so nothing could solve on them; no test here
starts Palace.  ``SPOILED`` is the ways such a file is spoiled in the tests.  MFEM stops at the ones with other
nodes and reads the rest without a word (tried with MFEM 4.10).
"""

from __future__ import annotations

import re
import zlib
from collections.abc import Callable, Iterator, Mapping
from itertools import combinations
from typing import Any

_SAVED_HEAD = """MFEM NC mesh v1.0

# NCMesh supported geometry types:
# SEGMENT     = 1
# TRIANGLE    = 2
# SQUARE      = 3
# TETRAHEDRON = 4
# CUBE        = 5
# PRISM       = 6
# PYRAMID     = 7

dimension
3

rank
0

# rank attr geom ref_type nodes/children
elements
"""
_SAVED_NODES = """
# mesh curvature GridFunction
nodes
FiniteElementSpace
FiniteElementCollection: H1_3D_P1
VDim: 3
Ordering: 1

"""
SAVED_END = "\nmfem_mesh_end\n"
MEMBER_HEAD = b"\x1f\x8b\x08\0\0\0\0\0\0\x03"
"""The start of a gzip member as in the files Palace wrote: no file name, comment or time, and Unix."""
OTHER_HEADS = {
    "a file name": MEMBER_HEAD[:3] + b"\x08" + MEMBER_HEAD[4:] + b"design.mesh\0",
    "a comment": MEMBER_HEAD[:3] + b"\x10" + MEMBER_HEAD[4:] + b"by someone\0",
    "more fields": MEMBER_HEAD[:3] + b"\x04" + MEMBER_HEAD[4:] + b"\x04\0more",
    "a time": MEMBER_HEAD[:4] + b"\x01\x02\x03\x04" + MEMBER_HEAD[8:],
    "another level": MEMBER_HEAD[:8] + b"\x02" + MEMBER_HEAD[9:],
    "another program": MEMBER_HEAD[:9] + b"\xff",
}
"""The start of a gzip member that carries more than its text."""


class _Tetrahedron:
    """One element of a mesh that is refined: its corners and the attribute of the face across from each, 0 without."""

    def __init__(self, attribute: int, corners: list[int], faces: list[int]) -> None:
        self.attribute, self.corners, self.faces = attribute, corners, faces
        self.children: range | None = None

    def split(self, middle: Mapping[tuple[int, int], int]) -> Iterator[_Tetrahedron]:
        """The eight elements MFEM makes of it, given the node in the ``middle`` of two corners."""
        points = {(i, i): node for i, node in enumerate(self.corners)} | dict(middle)
        faces = [*self.faces, 0]
        for corners, on in _CHILDREN:
            yield _Tetrahedron(
                self.attribute,
                [points[int(pair[0]), int(pair[1])] for pair in corners.split()],
                [faces[face] for face in on],
            )


# The corners of each child, a corner of its element or the middle of two, and the face of the element each of its
# faces lies on, 4 for none.
_CHILDREN = (
    ("00 01 02 03", (4, 1, 2, 3)),
    ("01 11 12 13", (0, 4, 2, 3)),
    ("02 12 22 23", (0, 1, 4, 3)),
    ("03 13 23 33", (0, 1, 2, 4)),
    ("01 23 02 03", (1, 4, 4, 4)),
    ("01 23 03 13", (4, 2, 4, 4)),
    ("01 23 13 12", (0, 4, 4, 4)),
    ("01 23 12 02", (4, 3, 4, 4)),
)


def refined_mesh(
    tetrahedra: int, regions: list[dict[str, Any]] | None = None, *, order: int = 1
) -> bytes:
    """The mesh of ``regions`` as Palace saves it once refinement has made ``tetrahedra`` elements of it.

    ``regions`` are the physical groups of the mesh manifest; without them it is one volume with one surface.  The
    first elements are refined, each into eight that follow, so ``tetrahedra`` is seven more for each of them.  Of
    ``order`` 2, each of their edges has a node too.
    """
    elements = _unrefined(regions or _ONE_VOLUME)
    refined, left = divmod(tetrahedra - len(elements), 7)
    if left or refined < 0:
        raise ValueError(f"{len(elements)} elements do not refine into {tetrahedra}")
    nodes = 4 * len(elements)
    middles: dict[tuple[int, ...], int] = {}
    for number in range(refined):
        element = elements[number]
        middle = {}
        for pair in combinations(range(4), 2):
            ends = tuple(sorted(element.corners[i] for i in pair))
            middle[pair] = middles.setdefault(ends, nodes + len(middles))
        element.children = range(len(elements), len(elements) + 8)
        elements += element.split(middle)
    solved = [element for element in elements if element.children is None]
    rows = [
        f"0 {element.attribute} 4 0 {_words(element.corners)}"
        if element.children is None
        else f"-1 {element.attribute} 4 7 {_words(element.children)}"
        for element in elements
    ]
    surfaces = [
        f"{attribute} 2 {_words(c for i, c in enumerate(element.corners) if i != face)}"
        for element in solved
        for face, attribute in enumerate(element.faces)
        if attribute
    ]
    parents = [f"{node} {_words(ends)}" for ends, node in middles.items()]
    edges = {frozenset(pair) for e in solved for pair in combinations(e.corners, 2)}
    count = nodes + len(middles) + (len(edges) if order == 2 else 0)
    return (
        _SAVED_HEAD
        + _counted_rows(rows)
        + "\n# attr geom nodes\nboundary\n"
        + _counted_rows(surfaces)
        + (
            "\n# vert_id p1 p2\nvertex_parents\n" + _counted_rows(parents)
            if parents
            else ""
        )
        + _SAVED_NODES.replace("P1", f"P{order}")
        + "".join(f"{node} 0 0.5\n" for node in range(count))
        + SAVED_END
    ).encode()


_ONE_VOLUME = [
    {"dimension": 3, "attribute": 1, "element_count": 1},
    {"dimension": 2, "attribute": 2, "element_count": 1},
]


def _unrefined(regions: list[dict[str, Any]]) -> list[_Tetrahedron]:
    """An element for each one the volumes of ``regions`` have, with the triangles of the surfaces as faces."""
    volumes, surfaces = (
        [
            region["attribute"]
            for region in regions
            if region["dimension"] == dimension
            for _ in range(region["element_count"])
        ]
        for dimension in (3, 2)
    )
    if len(surfaces) > 4 * len(volumes):
        raise ValueError(f"{len(volumes)} elements have no {len(surfaces)} faces")
    surfaces += [0] * (4 * len(volumes) - len(surfaces))
    return [
        _Tetrahedron(attribute, [*range(4 * i, 4 * i + 4)], surfaces[i :: len(volumes)])
        for i, attribute in enumerate(volumes)
    ]


def _words(numbers: Iterator[int] | range | list[int] | tuple[int, ...]) -> str:
    return " ".join(map(str, numbers))


def _counted_rows(rows: list[str]) -> str:
    return "\n".join([str(len(rows)), *rows, ""])


def compressed(mesh: bytes) -> bytes:
    """``mesh`` as MFEM writes ``palace.meshgz``: a gzip member for each time it flushes the file, the last empty."""
    text, end, _ = mesh.partition(SAVED_END.encode())
    return b"".join(map(member, (text, end, b"")))


def member(text: bytes, head: bytes = MEMBER_HEAD) -> bytes:
    """``text`` as one gzip member; its ``head`` is the one zlib writes for Palace on Linux unless another is given."""
    packed = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    ends = zlib.crc32(text).to_bytes(4, "little") + len(text).to_bytes(4, "little")
    return head + packed.compress(text) + packed.flush() + ends


# ---- Files that are spoiled --------------------------------------------------------------------------------


def _changed(pattern: bytes, new: bytes) -> Callable[[bytes], bytes]:
    """The change of the first text of a mesh that ``pattern`` matches."""

    def change(mesh: bytes) -> bytes:
        spoiled, count = re.subn(pattern, new, mesh, count=1)
        assert count == 1, pattern
        return spoiled

    return change


def _with_rows(
    section: bytes, change: Callable[[list[bytes]], object]
) -> Callable[[bytes], bytes]:
    """The change of the rows of one section of a mesh, which still states how many it has."""

    def changed(mesh: bytes) -> bytes:
        start = mesh.index(b"\n" + section + b"\n") + len(section) + 2
        end = mesh.index(b"\n\n", start)
        rows = mesh[start:end].split(b"\n")[1:]
        change(rows)
        return mesh[:start] + b"\n".join([b"%d" % len(rows), *rows]) + mesh[end:]

    return changed


def _other_attribute(rows: list[bytes]) -> None:
    attribute, rest = rows[0].split(b" ", 1)
    rows.append(b"%d %s" % (int(attribute) + 1, rest))


SPOILED: dict[str, Callable[[bytes], bytes]] = {
    # Text that MFEM passes over.
    "a comment more": _changed(
        rb"\ndimension\n", rb"\n# by someone, in a folder\ndimension\n"
    ),
    "another comment": _changed(rb"# vert_id p1 p2", rb"# by someone, in a folder"),
    "an empty line more": _changed(rb"\nrank\n", rb"\n\nrank\n"),
    "an unused place": _with_rows(
        b"elements", lambda rows: rows.append(b"20261222 1430 -1")
    ),
    # Nodes of another kind, or not all of them.
    "nodes of an unknown kind": _changed(rb"H1_3D_P1", rb"Anything"),
    "nodes of discontinuous elements": _changed(rb"H1_3D_P1", rb"L2_T1_3D_P1"),
    "corners only of second-order elements": _changed(rb"H1_3D_P1", rb"H1_3D_P2"),
    "a node less of straight elements": _changed(rb"\n0 0 0.5\n", rb"\n"),
    # Surfaces that Palace would solve without, or in part.
    "a triangle that is no face": _changed(
        rb"(boundary\n[0-9]+\n[0-9]+ 2) .*\n", rb"\1 0 4 8\n"
    ),
    "a triangle with two attributes": _with_rows(b"boundary", _other_attribute),
    "a part of a surface missing": _with_rows(b"boundary", lambda rows: rows.pop()),
    # Nodes between two others that would cut the mesh open.
    "a node between the wrong two": _changed(
        rb"(vertex_parents\n[0-9]+\n[0-9]+ [0-9]+) [0-9]+\n", rb"\1 9\n"
    ),
    "a node between two others not stated": _with_rows(
        b"vertex_parents", lambda rows: rows.pop()
    ),
    # Elements that do not come from the ones they replace.
    "a part of an element with another material": _changed(
        rb"\n0 1 4 0 ", rb"\n0 2 4 0 "
    ),
    "a part of an element with another corner": _changed(
        rb"(\n0 1 4 0 [0-9]+ [0-9]+) [0-9]+ ", rb"\1 1 "
    ),
}


__all__ = [
    "MEMBER_HEAD",
    "OTHER_HEADS",
    "SAVED_END",
    "SPOILED",
    "compressed",
    "member",
    "refined_mesh",
]
