"""Meshes as Palace saves them after refinement: ``palace.meshgz``, or ``palace.mesh`` without compression.

``refined_mesh`` refines the elements a mesh manifest states as MFEM does and writes them in the layout of the files
Palace 0.18.1 wrote, and ``by_processes`` makes of that the one of 0.20.0; ``cut_mesh`` halves them, as conforming refinement does.  Before that they are the pairs of
``palace_mesh_file_support``, so nothing could solve the model on them; no test here starts Palace.  ``cut_mesh`` puts
a conductor sheet between elements when it is told whether Palace cut the mesh open there.  ``SPOILED`` is the ways
such a file is spoiled in the tests, and ``SPOILED_FIRST`` the ways an element that was not refined is.  MFEM stops
at the ones with other kinds or numbers of nodes and reads the rest without a word (tried with MFEM 4.10).
"""

from __future__ import annotations

import re
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping
from itertools import combinations, count, cycle, islice
from types import MappingProxyType
from typing import Any

import numpy as np
from palace_mesh_file_support import NO_VERTICES, Place, Vertices, pairs, tips_of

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
_CUT_HEAD = """MFEM mesh v1.0

#
# MFEM Geometry Types (see fem/geom.hpp):
#
# POINT       = 0
# SEGMENT     = 1
# TRIANGLE    = 2
# SQUARE      = 3
# TETRAHEDRON = 4
# CUBE        = 5
# PRISM       = 6
# PYRAMID     = 7
#

dimension
3

elements
"""
_NODES = """
nodes
FiniteElementSpace
FiniteElementCollection: H1_3D_P1
VDim: 3
Ordering: 1

"""
_SAVED_NODES = "\n# mesh curvature GridFunction" + _NODES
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
    tetrahedra: int,
    regions: list[dict[str, Any]] | None = None,
    *,
    vertices: Vertices = NO_VERTICES,
    order: int = 1,
    number_of: Callable[[int], int] = int,
) -> bytes:
    """The mesh of ``regions`` as Palace saves it once refinement has made ``tetrahedra`` elements of it.

    ``regions`` are the physical groups of the mesh manifest; without them it is one volume with one surface.  The
    first elements are refined, each into eight that follow, so ``tetrahedra`` is seven more for each of them; the
    last one there was before refinement stays as it is, unless it is the only one.  Before refinement each surface
    has a node at each of its ``vertices``.  Of ``order`` 2, each of their edges has a node too; these are all at one place,
    which the check does not compare.  ``number_of`` gives each node its number in the file, rising as they do.
    """
    regions = regions or _ONE_VOLUME
    elements = _unrefined(regions)
    kept = len(elements) - 1 or None
    refined, left = divmod(tetrahedra - len(elements), 7)
    if left or refined < 0:
        raise ValueError(f"{len(elements)} elements do not refine into {tetrahedra}")
    tips = tips_of((region.get("name", "") for region in regions), vertices)
    places = dict(enumerate(pairs(len(elements), tips).places))
    nodes, first = len(places), elements[:]
    middles: dict[tuple[int, ...], int] = {}
    left_to_refine = (number for number in count() if number != kept)
    for number in islice(left_to_refine, refined):
        element = elements[number]
        middle = {}
        for pair in combinations(range(4), 2):
            ends = tuple(sorted(element.corners[i] for i in pair))
            middle[pair] = middles.setdefault(ends, nodes + len(middles))
        element.children = range(len(elements), len(elements) + 8)
        elements += element.split(middle)
    solved = [element for element in elements if element.children is None]
    rows = [
        f"0 {element.attribute} 4 0 {_words(map(number_of, element.corners))}"
        if element.children is None
        else f"-1 {element.attribute} 4 7 {_words(element.children)}"
        for element in elements
    ]
    surfaces = [
        f"{attribute} 2 {_words(number_of(c) for i, c in enumerate(element.corners) if i != face)}"
        for element in solved
        for face, attribute in enumerate(element.faces)
        if attribute
    ]
    parents = [_words(map(number_of, (node, *ends))) for ends, node in middles.items()]
    edges = {frozenset(pair) for e in solved for pair in combinations(e.corners, 2)}
    for (one, other), node in middles.items():
        x, y, z = ((a + b) / 2 for a, b in zip(places[one], places[other], strict=True))
        places[node] = (x, y, z)
    written = [places[node] for node in _as_written(first, elements, nodes)]
    written += [(0, 0, 0)] * (len(edges) if order == 2 else 0)
    return _saved(rows, surfaces, parents, np.array(written), order)


def cut_mesh(
    tetrahedra: int,
    regions: list[dict[str, Any]] | None = None,
    *,
    vertices: Vertices = NO_VERTICES,
    order: int = 1,
    sheets: Mapping[int, bool] = MappingProxyType({}),
) -> bytes:
    """The mesh of ``regions`` as Palace saves it once conforming refinement has made ``tetrahedra`` elements of it.

    One element more comes from halving the edge from corner 0 of an element, which no other element has, to its
    corner 1; the elements are halved in turn.  A triangle on that edge is halved too.  The file has only the parts,
    in MFEM's format of any conforming mesh.  Of ``order`` 2, the nodes of the edges are all at one place.

    ``sheets`` are the attributes of the conductor sheets and whether Palace cut the mesh open at each.  The pairs at
    their vertices, or all without ``vertices``, get elements on the other side too (``_with_sheet``).  The faces that
    are left, which the last surface has, stay outer ones.
    """
    regions = regions or _ONE_VOLUME
    elements = _unrefined(regions)
    tips = tips_of((region.get("name", "") for region in regions), vertices)
    places = list(pairs(len(elements), tips).places)
    outside = elements[0].faces[1]
    left_of = {
        region["attribute"]: len(vertices.get(region.get("name", ""), elements)) // 2
        for region in regions
        if region["attribute"] in sheets
    }
    at_sheets, others = [], []
    for start in range(0, len(elements), 2):
        pair = elements[start : start + 2]
        if left_of.get(sheet := pair[0].faces[1], 0):
            left_of[sheet] -= 1
            at_sheets += _with_sheet(pair, places, cut=sheets[sheet], outside=outside)
        else:
            others += pair
    left = tetrahedra - len(at_sheets) - len(others)
    if left < 0:
        raise ValueError(f"{-left} elements too many to become {tetrahedra}")
    for number in islice(cycle(range(len(others))), left):
        others[number], more = _halved(
            others[number], 0, 1, _halfway(places, *others[number].corners[:2])
        )
        others.append(more)
    elements = at_sheets + others
    rows = [f"{e.attribute} 4 {_words(e.corners)}" for e in elements]
    # A triangle between two elements is in the file once.
    triangles = {
        frozenset(e.corners) - {e.corners[face]}: attribute
        for e in elements
        for face, attribute in enumerate(e.faces)
        if attribute
    }
    surfaces = [f"{found} 2 {_words(nodes)}" for nodes, found in triangles.items()]
    corners = len(places)
    if order == 2:
        edges = {frozenset(p) for e in elements for p in combinations(e.corners, 2)}
        places += [(0, 0, 0)] * len(edges)
    return _saved_cut(rows, surfaces, corners, np.array(places), order)


def _with_sheet(
    pair: list[_Tetrahedron], places: list[Place], *, cut: bool, outside: int
) -> list[_Tetrahedron]:
    """The parts of a ``pair`` whose surface is a sheet, with elements on the other side of it too.

    The pair shares a face with the corners a, b and c.  The sheet is its four faces that have b, so b lies inside
    the sheet, and the two tips, a and c lie on its edge.  Behind it four elements lie around b and one more node.  The
    edge from the first tip to b is halved, which makes six triangles, as many as the pair had.

    Where Palace ``cut`` the mesh open, the nodes inside the sheet, b and the new one, are there twice, one for the
    elements on each side; the nodes on its edge stay one.  The other faces lie on the surface ``outside``.
    """
    tip, a, b, c = pair[0].corners
    sheet, behind = pair[0].faces[1], len(places)
    assert {*pair[0].faces[1:], *pair[1].faces[1:]} == {sheet}
    at = np.array([places[node] for node in (a, b, c)])
    # Beyond b, so that b lies inside the elements around it.
    places.append(tuple((at.T @ (-1.0, 2.5, -0.5)).tolist()))
    other_b = b
    if cut:
        other_b = len(places)
        places.append(places[b])
    parts = []
    for element in pair:
        end, one, _, other = element.corners
        element.faces = [0, sheet, outside, sheet]
        for corners, faces in (
            ([one, end, other_b, behind], [0, 0, outside, sheet]),
            ([behind, end, other_b, other], [sheet, 0, outside, 0]),
        ):
            parts.append(_Tetrahedron(element.attribute, corners, faces))
    middles = {node: _halfway(places, tip, node) for node in {b, other_b}}
    halves = []
    for element in (*pair, *parts):
        node = b if b in element.corners else other_b
        if tip in element.corners:
            ends = element.corners.index(tip), element.corners.index(node)
            halves += _halved(element, *ends, middles[node])
        else:
            halves.append(element)
    return halves


def _halfway(places: list[Place], one: int, other: int) -> int:
    """The number of a new node in the middle of two others."""
    places.append(
        tuple(((np.array(places[one]) + np.array(places[other])) / 2).tolist())
    )
    return len(places) - 1


def _halved(
    element: _Tetrahedron, one: int, other: int, middle: int
) -> tuple[_Tetrahedron, _Tetrahedron]:
    """The parts of ``element``, whose edge between its corners ``one`` and ``other`` has the node ``middle`` now."""

    def part(kept: int, replaced: int) -> _Tetrahedron:
        corners, faces = element.corners[:], element.faces[:]
        corners[replaced], faces[kept] = middle, 0
        return _Tetrahedron(element.attribute, corners, faces)

    return part(one, other), part(other, one)


def opened_mesh(
    built: bytes, *, scale: float = 1.0, split: bool = False, conforming: bool = False
) -> bytes:
    """``built``, a whole ``palace.msh``, as Palace saves it without refining it, in the format of either refinement.

    It is opened at every surface between two volumes, as at a conductor sheet: each volume has nodes of its own, and
    such a surface has a triangle on both sides.  With ``split``, an edge of an element of every group is halved
    before, with all elements that have it, as Palace does where two sheets are close; that is for straight elements.
    Elements of the second order keep the node of each edge, whose places follow those of the corners.
    """
    lines = built.decode().splitlines()
    nodes, elements = (
        lines[lines.index(f"${name}") + 2 : lines.index(f"$End{name}")]
        for name in ("Nodes", "Elements")
    )
    places = [tuple(map(float, row.split()[1:])) for row in nodes]
    # Gmsh's row of an element: its number, its kind, two tags of which the first is the group, and its nodes.
    rows = [tuple(map(int, row.split())) for row in elements]
    curved = [((row[1], row[3]), row[5:]) for row in rows]
    # Of an element of the second order the corners come first.
    groups = [
        ((straight, group), nodes[:corners])
        for (kind, group), nodes in curved
        for straight, corners in [_STRAIGHT.get(kind, (kind, len(nodes)))]
    ]
    if split:
        for group in dict(groups):
            groups = _with_split_edge(groups, group, places)
    surfaces = {
        frozenset(corners): attribute
        for (kind, attribute), corners in groups
        if kind == _TRIANGLE
    }
    volumes = [
        (attribute, corners)
        for (kind, attribute), corners in groups
        if kind == _TETRAHEDRON
    ]
    on_edges = {
        (node, attribute)
        for (kind, attribute), corners in curved
        if kind == _CURVED_TETRAHEDRON
        for node in corners[4:]
    }
    own = sorted({(node, volume) for volume, corners in volumes for node in corners})
    numbers = {node: number for number, node in enumerate(own)}
    triangles = [
        f"{surfaces[face]} 2 {_words(numbers[node, volume] for node in face)}"
        for volume, corners in volumes
        for face in map(frozenset, combinations(corners, 3))
        if face in surfaces
    ]
    tetrahedra = [
        (volume, _words(numbers[node, volume] for node in corners))
        for volume, corners in volumes
    ]
    order = 2 if on_edges else 1
    opened = np.multiply(
        [places[node - 1] for node, _ in (*own, *sorted(on_edges))], scale
    )
    if conforming:
        rows = [f"{volume} 4 {corners}" for volume, corners in tetrahedra]
        return _saved_cut(rows, triangles, len(own), opened, order)
    rows = [f"0 {volume} 4 0 {corners}" for volume, corners in tetrahedra]
    return _saved(rows, triangles, [], opened, order)


_Elements = list[tuple[tuple[int, int], tuple[int, ...]]]


def _with_split_edge(
    elements: _Elements, group: tuple[int, int], places: list[tuple[float, ...]]
) -> _Elements:
    """The ``elements``, each a group and its nodes, with one edge of the first of ``group`` halved in all of them."""
    one, other = next(corners for found, corners in elements if found == group)[:2]
    ends = (places[one - 1], places[other - 1])
    places.append(tuple(sum(axis) / 2 for axis in zip(*ends, strict=True)))
    middle, halved = len(places), []
    for found, corners in elements:
        if one in corners and other in corners:
            for end in (one, other):
                half = tuple(middle if node == end else node for node in corners)
                halved.append((found, half))
        else:
            halved.append((found, corners))
    return halved


_TRIANGLE, _TETRAHEDRON, _CURVED_TETRAHEDRON = 2, 4, 11
"""Gmsh's codes for straight elements, and for a tetrahedron of the second order."""
_STRAIGHT = {9: (_TRIANGLE, 3), _CURVED_TETRAHEDRON: (_TETRAHEDRON, 4)}
"""The code of the straight element with the corners of one of the second order, and how many these are."""


def _saved_cut(
    elements: list[str],
    surfaces: list[str],
    corners: int,
    places: np.ndarray,
    order: int,
) -> bytes:
    """The file of conforming refinement with these rows, of whose ``places`` the first ``corners`` are of corners."""
    return (
        _CUT_HEAD
        + _counted_rows(elements)
        + "\nboundary\n"
        + _counted_rows(surfaces)
        + f"\nvertices\n{corners}\n"
        + _NODES.replace("P1", f"P{order}")
        + "".join(f"{x:.16g} {y:.16g} {z:.16g}\n" for x, y, z in places)
    ).encode()


def _saved(
    elements: list[str],
    surfaces: list[str],
    parents: list[str],
    places: np.ndarray,
    order: int,
) -> bytes:
    """The file with these rows, and the coordinates with the 16 digits MFEM writes."""
    return (
        _SAVED_HEAD
        + _counted_rows(elements)
        + "\n# attr geom nodes\nboundary\n"
        + _counted_rows(surfaces)
        + (
            "\n# vert_id p1 p2\nvertex_parents\n" + _counted_rows(parents)
            if parents
            else ""
        )
        + _SAVED_NODES.replace("P1", f"P{order}")
        + "".join(f"{x:.16g} {y:.16g} {z:.16g}\n" for x, y, z in places)
        + SAVED_END
    ).encode()


def _as_written(
    first: list[_Tetrahedron], elements: list[_Tetrahedron], nodes: int
) -> dict[int, None]:
    """The nodes in the order MFEM writes their coordinates: the ``nodes`` there were before refinement, and then
    each one refinement made where a solved element first names it, going through the parts of each of the ``first``."""
    order = dict.fromkeys(range(nodes))
    left = first[::-1]
    while left:
        element = left.pop()
        if element.children is None:
            order.update(dict.fromkeys(element.corners))
        else:
            left += [elements[child] for child in reversed(element.children)]
    return order


_ONE_VOLUME = [
    {"dimension": 3, "attribute": 1, "element_count": 1},
    {"dimension": 2, "attribute": 2, "element_count": 4},
]


def _unrefined(regions: list[dict[str, Any]]) -> list[_Tetrahedron]:
    """An element for each one the volumes of ``regions`` have, with the triangles of the surfaces as outer faces; the
    last surface has the faces that are left."""
    volumes, surfaces = (
        [
            region["attribute"]
            for region in regions
            if region["dimension"] == dimension
            for _ in range(region["element_count"])
        ]
        for dimension in (3, 2)
    )
    _, corners, faces = pairs(len(volumes))
    surfaces += surfaces[-1:] * (len(faces) - len(surfaces))
    on = [[0] * 4 for _ in volumes]
    for (element, across), attribute in zip(faces, surfaces, strict=True):
        on[element][across] = attribute
    return [
        _Tetrahedron(attribute, list(nodes), across)
        for attribute, nodes, across in zip(volumes, corners, on, strict=True)
    ]


def _words(numbers: Iterable[int]) -> str:
    return " ".join(map(str, numbers))


def _counted_rows(rows: list[str]) -> str:
    return "\n".join([str(len(rows)), *rows, ""])


def compressed(mesh: bytes) -> bytes:
    """``mesh`` as MFEM writes ``palace.meshgz``: a gzip member for each time it flushes the file, the last empty."""
    text, end, _ = mesh.partition(SAVED_END.encode())
    return b"".join(map(member, (text, end, b"") if end else (text, b"")))


def by_processes(mesh: bytes) -> bytes:
    """``mesh``, which ``refined_mesh`` wrote, as Palace writes it from 0.20.0 on (``utils/ncmeshio.cpp``).

    A refined element is marked 0 and not -1, the nodes between two others have a head also without a row, and each
    of the first elements has the orientation 0.
    """
    first = _refined_from(mesh)
    head, nodes, places = mesh.partition(b"\n# mesh curvature")
    head = re.sub(rb"^-1 ", b"0 ", head, flags=re.MULTILINE)
    if b"vertex_parents" not in head:
        head += b"\n# vert_id p1 p2\nvertex_parents\n0\n"
    states = b"\n# root element orientation\nroot_state\n%d\n" % first + b"0\n" * first
    return head + states + nodes + places


def _refined_from(mesh: bytes) -> int:
    """How many elements of ``mesh`` are no part of another one."""
    rows = mesh[mesh.index(b"\nelements\n") : mesh.index(b"\n# attr geom")].split(b"\n")
    return len(rows) - 4 - 8 * sum(b" 4 7 " in row for row in rows)


def compressed_by(processes: int, mesh: bytes) -> bytes:
    """``mesh`` as so many ``processes`` compress it: each writes its rows of each section, and the first the heads."""
    parts = []
    for section in re.split(rb"(?=\n\n)", mesh):
        rows = section.splitlines(keepends=True)
        size = -(-len(rows) // processes)
        parts += [rows[start : start + size] for start in range(0, len(rows), size)]
    return b"".join(member(b"".join(part)) for part in parts)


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


def _in_last_part(column: int, new: bytes) -> Callable[[list[bytes]], None]:
    """The change of one number of the last element, which is a part of a refined one."""

    def change(rows: list[bytes]) -> None:
        numbers = rows[-1].split()
        numbers[column] = new
        rows[-1] = b" ".join(numbers)

    return change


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
    "a node less of straight elements": _changed(rb"(Ordering: 1\n\n).*\n", rb"\1"),
    # Surfaces that Palace would solve without, or in part.
    "a triangle that is no face": _changed(
        rb"(boundary\n[0-9]+\n[0-9]+ 2) .*\n", rb"\1 0 4 8\n"
    ),
    "a triangle that names a node twice": _changed(
        rb"(boundary\n[0-9]+\n[0-9]+ 2 [0-9]+( [0-9]+)) .*\n", rb"\1\2\n"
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
    "a node refinement made in another place": _changed(
        rb"\n[^\n ]+( [^\n]+\n" + SAVED_END.encode() + rb")", rb"\n-99\1"
    ),
    # Elements that do not come from the ones they replace.
    "a part of an element with another material": _with_rows(
        b"elements", _in_last_part(1, b"999")
    ),
    "a part of an element with another corner": _with_rows(
        b"elements", _in_last_part(-1, b"0")
    ),
}


# The first element that is solved is the last one there was before refinement, which behind a face of its own has
# another one.  Its corner 0 is in no other element, and its triangles are the faces with that corner.
_FIRST_SOLVED = re.compile(rb"\n0 [0-9]+ 4 0((?: [0-9]+){4})\n")
_ELEMENT_OR_TRIANGLE = re.compile(
    rb"^(0 [0-9]+ 4 0|[0-9]+ 2)((?: [0-9]+){3,4})$", re.MULTILINE
)


def _with_corner(new: Callable[[list[bytes]], bytes]) -> Callable[[bytes], bytes]:
    """The change of the last corner of that element into the node ``new`` gives, in its triangles too."""

    def change(mesh: bytes) -> bytes:
        corners = _FIRST_SOLVED.search(mesh)[1].split()
        own, *_, old = corners

        def renamed(row: re.Match[bytes]) -> bytes:
            nodes = row[2].split()
            if own in nodes:
                nodes = [new(corners) if node == old else node for node in nodes]
            return b" ".join([row[1], *nodes])

        return _ELEMENT_OR_TRIANGLE.sub(renamed, mesh)

    return change


def _with_place(
    new: Callable[[list[bytes], list[int]], bytes],
) -> Callable[[bytes], bytes]:
    """The change of the place of its corner 0 into what ``new`` gives of all places and its corners."""

    def change(mesh: bytes) -> bytes:
        corners = [int(node) for node in _FIRST_SOLVED.search(mesh)[1].split()]
        head, start, rest = mesh.partition(b"Ordering: 1\n\n")
        places = rest.split(b"\n")
        places[corners[0]] = new(places, corners)
        return head + start + b"\n".join(places)

    return change


SPOILED_FIRST: dict[str, Callable[[bytes], bytes]] = {
    "an element that names a node twice": _with_corner(lambda corners: corners[2]),
    "an element that names a node of another one": _with_corner(lambda _: b"0"),
    "an element turned inside out": _changed(
        rb"(\n0 [0-9]+ 4 0) ([0-9]+) ([0-9]+) ", rb"\1 \3 \2 "
    ),
    "an element turned inside out by a place": _with_place(lambda *_: b"-99 -99 -99"),
    "an element without a volume": _with_place(
        lambda places, corners: places[corners[1]]
    ),
}


def exchanged(mesh: bytes) -> bytes:
    """``mesh`` with its first two elements in each other's place, both refined.

    The elements are the same, but MFEM gives the nodes in the middle of their edges the coordinates in this order.
    """

    def change(rows: list[bytes]) -> None:
        assert all(b" 4 7 " in row for row in rows[:2])
        rows[:2] = reversed(rows[:2])

    return _with_rows(b"elements", change)(mesh)


SPOILED_ANYWHERE = {**SPOILED, **SPOILED_FIRST, "two elements exchanged": exchanged}
"""Every way, for a mesh of straight elements of which two that follow each other are refined."""


__all__ = [
    "MEMBER_HEAD",
    "OTHER_HEADS",
    "SAVED_END",
    "SPOILED",
    "SPOILED_ANYWHERE",
    "SPOILED_FIRST",
    "by_processes",
    "compressed",
    "compressed_by",
    "cut_mesh",
    "exchanged",
    "member",
    "refined_mesh",
]
