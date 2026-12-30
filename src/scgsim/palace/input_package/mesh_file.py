"""The mesh of an input package: whether it is one, and what it holds.

The nodes, the tetrahedra and the physical groups are read in the file itself, in blocks, so what an approver is
shown does not depend on a record beside it, and the records can be compared with it (``mesh_records``).
``palace.msh`` is MSH 2.2 text, as ``mesh()`` writes it.  A mesh Palace saved is MFEM text, gzip-compressed when its
name ends in ``.meshgz`` (``packed_mesh``), in one of two formats.  The one of nonconforming refinement lists the
refined elements together with the ones they came from, so only the elements that are solved are counted.  The one of
conforming refinement lists the solved elements alone and does not say what they were cut from.

Two programs write the first format.  MFEM does up to Palace 0.18.1, and marks a refined element with -1.  From 0.20.0
each process of Palace writes its part, which marks it with 0 and always states the orientations (``_STATES_HEAD``)
and the number of the nodes between two others.  A file is taken when it is wholly of one of them.

A file is read to its end, and nothing in it is passed over: a line is one that Gmsh or MFEM writes, in its place, and
what it says is taken into ``MeshContents`` or compared with the rest of the file (``closed_mesh``, and
``refined_mesh`` for one Palace saved).  A comment, a section, a value in a head or a row other than theirs is
refused.  Two things are only read as numbers, because nothing in a package says what they must be: the coordinates
of the nodes, but for those at a vertex of the geometry (``mesh_records``) and what the refinement fixes in a mesh
Palace saved, and the numbers Gmsh gives the elements, which Palace does not use.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from math import comb
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np

from scgsim.contracts.palace_run_folder import MESH

from .closed_mesh import ClosedMesh, require_different_nodes
from .mesh_statistics import CornerEdges, element_type
from .packed_mesh import unpacked
from .refined_mesh import ElementRows, RefinedMesh

_LONGEST_LINE = 1 << 20
_BLOCK = 1 << 20
_MOST_GROUPS = 1 << 20
"""More physical groups, or pairs of a group and an entity, than a design has; a made-up mesh could have as many
as elements, and the check would hold them all in memory."""


class MeshGroup(NamedTuple):
    """One physical group of a mesh file.

    ``elements`` in a mesh of nonconforming refinement are the ones it had before, and in one of conforming
    refinement the ones it has.  The ``name`` and the ``entities``, the tags
    of the geometry its elements lie on, are only in ``palace.msh``.
    """

    elements: int
    name: str | None = None
    entities: frozenset[int] = frozenset()


class Box(NamedTuple):
    """The smallest and the largest coordinate on each axis over every node of a mesh, those inside an edge, a face or
    an element of a higher order too."""

    least: np.ndarray = np.zeros(3)
    greatest: np.ndarray = np.zeros(3)


class MeshSurfaces(NamedTuple):
    """The triangles in the surface groups of a mesh, of one of nonconforming refinement those it had before.

    A row of ``triangles`` is the attribute of one and its corners, which are rows of ``places``, the coordinates of
    the nodes; of a mesh Palace saved, only of those that are corners.
    """

    places: np.ndarray = np.empty((0, 3))
    triangles: np.ndarray = np.empty((0, 4), dtype=np.int32)


class MeshContents(NamedTuple):
    """The nodes of a mesh file, None for one Palace saved, the tetrahedra that are solved, its physical groups by
    dimension and attribute, the order of its elements, 1 for straight ones, and its surfaces.

    ``statistics`` are what a report shows of ``palace.msh`` (``mesh_statistics``), empty for a mesh Palace saved,
    of which a report shows nothing.  ``box`` is where all its nodes are.  ``cut`` is whether the elements are the
    parts conforming refinement cut the first ones into, which the file does not hold.  In such a mesh ``uncut`` are
    the attributes of the surfaces Palace has not cut it open at: they have a triangle between two elements.
    """

    nodes: int | None
    tetrahedra: int
    groups: Mapping[tuple[int, int], MeshGroup]
    order: int = 1
    surfaces: MeshSurfaces = MeshSurfaces()
    statistics: Mapping[str, Any] = MappingProxyType({})
    box: Box = Box()
    cut: bool = False
    uncut: frozenset[int] = frozenset()


def mesh_contents(name: str, blocks: Iterator[bytes]) -> MeshContents:
    """What the mesh file ``name`` with the bytes ``blocks`` holds.

    Raises:
        ValueError: the file is not a whole mesh of the format its name says, or it holds no tetrahedron.
    """
    if name == MESH:
        return _built_mesh(_whole_lines(blocks))
    text = unpacked(blocks) if name.endswith(".meshgz") else blocks
    return _saved_mesh(_Lines(_whole_lines(text)))


def _whole_lines(blocks: Iterator[bytes]) -> Iterator[bytes]:
    """The text of ``blocks`` in pieces that each end with a line."""
    rest = b""
    for block in blocks:
        text = rest + block
        end = text.rfind(b"\n") + 1
        rest = text[end:]
        if len(rest) > _LONGEST_LINE:
            raise ValueError("has a line far longer than a mesh has")
        if end:
            yield text[:end]
    if rest:
        raise ValueError("ends in the middle of a line")


_REAL = rb"[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?"
"""A number as a mesh writes a coordinate; it can still be too large to be finite."""


def _numbers(rows: bytes, dtype: type = np.float64) -> np.ndarray:
    """The numbers of ``rows``, which a pattern has found to hold nothing else."""
    return np.fromstring(rows, dtype=dtype, sep=" ") if rows else np.empty(0, dtype)


_NUMBERS_END = 1 << 31
"""MFEM reads the numbers of elements, nodes and attributes as 32-bit integers."""


def _whole_numbers(rows: bytes, pattern: re.Pattern[bytes], what: str) -> np.ndarray:
    """The numbers of ``rows``, once ``pattern`` matches each line; one it does not match is no ``what``."""
    if len(pattern.findall(rows)) != rows.count(b"\n"):
        raise ValueError(
            f"has a row that is not {what} as such a file writes it, or fewer rows than it states"
        )
    numbers = _numbers(rows, np.int64)
    if numbers.max() >= _NUMBERS_END:
        raise ValueError("has a number larger than MFEM can read")
    return numbers.astype(np.int32)


# ---- A mesh Palace saved: MFEM text ------------------------------------------------------------------------

_HEAD_BYTES = 1 << 12
_NUMBER = rb"[1-9][0-9]{0,9}"


def _head(text: bytes, value: bytes = _NUMBER) -> re.Pattern[bytes]:
    """The lines MFEM writes before the rows of a section: ``text``, comments included, and one ``value``."""
    before, after = map(re.escape, text.split(b"?"))
    return re.compile(before + b"(" + value + b")" + after)


_ELEMENTS_HEAD = _head(
    b"""MFEM NC mesh v1.0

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
?
"""
)
_BOUNDARY_HEAD = _head(b"\n# attr geom nodes\nboundary\n?\n")
_PARENTS_HEAD = _head(b"\n# vert_id p1 p2\nvertex_parents\n?\n", rb"0|" + _NUMBER)
_STATES_HEAD = _head(b"\n# root element orientation\nroot_state\n?\n")
"""How the first elements are turned along the curve MFEM orders them by.  It turns squares and cubes only
(``NCMesh::InitRootState``), so of tetrahedra each is 0; MFEM then leaves the section out, and Palace writes it."""
_NODES_TEXT = b"""nodes
FiniteElementSpace
FiniteElementCollection: H1_3D_P?
VDim: 3
Ordering: 1

"""
_ORDER = rb"[1-9]|10"
_NODES_HEAD = _head(b"\n# mesh curvature GridFunction\n" + _NODES_TEXT, _ORDER)
"""The nodes of elements of one order from 1 to 10, the orders MFEM reads of ``palace.msh``.  It names any other kind
of nodes otherwise, and Palace makes none of a mesh from ``mesh()``."""
_END = re.compile(rb"\nmfem_mesh_end\n")

_CUT_ELEMENTS_HEAD = _head(
    b"""MFEM mesh v1.0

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
?
"""
)
_CUT_BOUNDARY_HEAD = _head(b"\nboundary\n?\n")
_CORNERS_HEAD = _head(b"\nvertices\n?\n")
_CUT_NODES_HEAD = _head(b"\n" + _NODES_TEXT, _ORDER)

_MOST_ELEMENTS = 1 << 25
"""33 million, almost five times the largest mesh Palace has refined a design into; the check holds the elements in
memory, about 200 bytes each, and a made-up file could state any number."""

# The rows of each section, whole lines as MFEM writes them.  Geometry 2 is a triangle and 4 a tetrahedron.  An
# element is one that is solved, with its corners, or one refined into eight others (refinement type 7, the only one
# of a tetrahedron), with those.  Its second number is its attribute.
_ELEMENT_ROW = re.compile(
    rb"^(?:0 " + _NUMBER + rb" 4 0(?: [0-9]{1,10}){4}"
    rb"|(?:-1|0) " + _NUMBER + rb" 4 7(?: [0-9]{1,10}){8})$",
    re.MULTILINE,
)
_SOLVED_COLUMNS, _REFINED_COLUMNS = 8, 12
_CUT_ELEMENT_ROW = re.compile(
    rb"^" + _NUMBER + rb" 4(?: [0-9]{1,10}){4}$", re.MULTILINE
)
_BOUNDARY_ROW = re.compile(rb"^" + _NUMBER + rb" 2(?: [0-9]{1,10}){3}$", re.MULTILINE)
_PARENTS_ROW = re.compile(rb"^[0-9]{1,10}(?: [0-9]{1,10}){2}$", re.MULTILINE)
_STATE_ROW = re.compile(rb"^0$", re.MULTILINE)
_PLACE_ROW = re.compile(rb"^" + _REAL + rb"(?: " + _REAL + rb"){2}$", re.MULTILINE)


class _Lines:
    """The lines of a text, taken from its start on: what a pattern matches, or a number of rows."""

    def __init__(self, texts: Iterator[bytes]) -> None:
        self._texts = texts
        self._text = b""

    def _more(self) -> bool:
        more = next(self._texts, b"")
        self._text += more
        return bool(more)

    def take(self, pattern: re.Pattern[bytes]) -> re.Match[bytes] | None:
        """What ``pattern`` matches at the start of the rest, None when it does not match there."""
        while len(self._text) < _HEAD_BYTES and self._more():
            pass
        match = pattern.match(self._text)
        if match is not None:
            self._text = self._text[match.end() :]
        return match

    def rows(self, stated: int) -> Iterator[bytes]:
        """The next ``stated`` lines, in pieces."""
        left = stated
        while left:
            if not self._text and not self._more():
                raise ValueError("ends before the rows it states")
            taken = self._text
            lines = taken.count(b"\n")
            if lines > left:
                taken = taken[: len(taken) - len(taken.split(b"\n", left)[-1])]
                lines = left
            self._text = self._text[len(taken) :]
            left -= lines
            yield taken

    def rows_to_an_empty_line(self) -> Iterator[bytes]:
        """The next lines up to an empty one, in pieces."""
        while self._text or self._more():
            if self._text.startswith(b"\n"):
                return
            end = self._text.find(b"\n\n")
            taken = self._text if end < 0 else self._text[: end + 1]
            self._text = self._text[len(taken) :]
            yield taken
        raise ValueError("ends in its nodes")

    def rows_to_the_end(self) -> Iterator[bytes]:
        """All lines that are left, in pieces."""
        while not self.at_end():
            taken, self._text = self._text, b""
            yield taken

    def at_end(self) -> bool:
        """Whether nothing follows; at the end of a compressed file this checks the end of the compression."""
        return not self._text and not self._more()


def _saved_mesh(lines: _Lines) -> MeshContents:
    """The mesh in ``lines``, of nonconforming or conforming refinement: its sections in the order Palace writes them."""
    head = lines.take(_ELEMENTS_HEAD)
    if head is not None:
        return _mesh_with_its_first_elements(lines, head)
    head = lines.take(_CUT_ELEMENTS_HEAD)
    if head is not None:
        return _mesh_of_cut_elements(lines, head)
    raise ValueError(
        "does not start as a mesh Palace refined and saved: MFEM NC mesh v1.0 or MFEM mesh v1.0 of dimension 3, "
        "with the comments MFEM writes and no other text, and a number of elements"
    )


def _mesh_with_its_first_elements(lines: _Lines, head: re.Match[bytes]) -> MeshContents:
    """The mesh of nonconforming refinement whose sections follow ``head``."""
    elements, marks = _elements(lines, int(head[1]))
    mesh = RefinedMesh(elements)
    boundary = lines.take(_BOUNDARY_HEAD)
    if boundary is None:
        raise ValueError(
            "does not hold as many elements as it states, and then its boundary"
        )
    if int(boundary[1]) > min(4 * mesh.tetrahedra, _MOST_ELEMENTS):
        raise ValueError("states more triangles than the surfaces of its elements have")
    triangles = _rows(lines, _BOUNDARY_ROW, int(boundary[1]), "a triangle of a surface")
    surfaces = mesh.surfaces(np.delete(triangles, 1, axis=1))
    parents = lines.take(_PARENTS_HEAD)
    _require_hanging_nodes(lines, 0 if parents is None else int(parents[1]), mesh)
    _require_one_writer(lines, marks, parents, mesh)
    order, places, box = _order_and_places(
        lines, _NODES_HEAD, mesh, lines.rows_to_an_empty_line
    )
    if lines.take(_END) is None or not lines.at_end():
        raise ValueError("does not end where its nodes end")
    before = MeshSurfaces(places, mesh.first_triangles)
    groups = _groups(mesh, surfaces)
    return MeshContents(None, mesh.tetrahedra, groups, order, before, box=box)


def _mesh_of_cut_elements(lines: _Lines, head: re.Match[bytes]) -> MeshContents:
    """The mesh of conforming refinement whose sections follow ``head``: MFEM's format of any conforming mesh.

    Every element is solved, so the mesh is read as one that nothing was refined in.
    """
    if (stated := int(head[1])) > _MOST_ELEMENTS:
        raise ValueError(
            f"states {stated} elements, and at most {_MOST_ELEMENTS} can be read"
        )
    rows = _rows(lines, _CUT_ELEMENT_ROW, stated, "a tetrahedron")
    none = np.empty(0, dtype=np.int32)
    mesh = RefinedMesh(ElementRows(rows[:, 0], rows[:, 2:], none, none.reshape(0, 8)))
    boundary = lines.take(_CUT_BOUNDARY_HEAD)
    if boundary is None:
        raise ValueError(
            "does not hold as many elements as it states, and then its boundary"
        )
    if int(boundary[1]) > min(4 * stated, _MOST_ELEMENTS):
        raise ValueError("states more triangles than the surfaces of its elements have")
    triangles = _rows(lines, _BOUNDARY_ROW, int(boundary[1]), "a triangle of a surface")
    surfaces = mesh.surfaces(np.delete(triangles, 1, axis=1))
    if sum(surfaces.values()) != len(triangles):
        raise ValueError("has a triangle of a surface twice")
    corners = lines.take(_CORNERS_HEAD)
    if corners is None or int(corners[1]) != mesh.corner_nodes:
        raise ValueError(
            f"does not state after its boundary the {mesh.corner_nodes} corners its elements have"
        )
    if mesh.highest_node != mesh.corner_nodes - 1:
        raise ValueError(
            "does not number the corners of its elements one after another"
        )
    order, places, box = _order_and_places(
        lines, _CUT_NODES_HEAD, mesh, lines.rows_to_the_end
    )
    now = MeshSurfaces(places, mesh.first_triangles)
    groups = _groups(mesh, surfaces)
    return MeshContents(
        None,
        mesh.tetrahedra,
        groups,
        order,
        now,
        box=box,
        cut=True,
        uncut=mesh.inner_surfaces,
    )


def _groups(
    mesh: RefinedMesh, surfaces: Mapping[int, int]
) -> dict[tuple[int, int], MeshGroup]:
    """The physical groups of ``mesh``, whose ``surfaces`` have so many triangles of each attribute."""
    return {
        (dimension, attribute): MeshGroup(count)
        for dimension, counts in ((3, mesh.volumes()), (2, surfaces))
        for attribute, count in counts.items()
    }


def _require_hanging_nodes(lines: _Lines, stated: int, mesh: RefinedMesh) -> None:
    """The next ``stated`` rows are the nodes refinement made in ``mesh``, each with the two it lies between."""
    if stated == len(mesh.hanging_nodes):
        rows = _rows(lines, _PARENTS_ROW, stated, "a node between two others")
        rows = rows[np.argsort(rows[:, 0])]
        rows[:, 1:].sort(axis=1)
        if (rows == mesh.hanging_nodes).all():
            return
    raise ValueError(
        "does not state the nodes between two others that the refinement of its elements makes"
    )


def _require_one_writer(
    lines: _Lines,
    marks: bytes,
    parents: re.Match[bytes] | None,
    mesh: RefinedMesh,
) -> None:
    """The orientations of the first elements of ``mesh`` follow when Palace wrote the file, and not when MFEM did.

    ``marks`` are the first characters of the refined elements, and ``parents`` is the head of the nodes between two others, which
    MFEM leaves out when there are none.
    """
    states = lines.take(_STATES_HEAD)
    if states is None:
        mark, none_stated = b"-", parents is not None and parents[1] == b"0"
    else:
        mark, none_stated = b"0", parents is None
        if int(states[1]) != mesh.first_tetrahedra:
            raise ValueError(
                f"states the orientation of {int(states[1])} elements, and {mesh.first_tetrahedra} were there before "
                "refinement"
            )
        _rows(lines, _STATE_ROW, int(states[1]), "the orientation 0 of a tetrahedron")
    if marks.strip(mark) or none_stated:
        raise ValueError(
            "does not mark its refined elements and end its elements as one release of Palace does"
        )


def _order_and_places(
    lines: _Lines,
    nodes_head: re.Pattern[bytes],
    mesh: RefinedMesh,
    node_rows: Callable[[], Iterator[bytes]],
) -> tuple[int, np.ndarray, Box]:
    """The order of the elements of ``mesh``, the coordinates of their corners and the box around all their nodes, once
    each node has its three coordinates.

    ``node_rows`` gives the rows of the nodes, which follow ``nodes_head``.
    """
    head = lines.take(nodes_head)
    if head is None:
        raise ValueError(
            "does not hold its nodes after its boundary as Palace writes those of a mesh from mesh(): "
            "H1_3D_P1 for straight elements, or of a higher order"
        )
    nodes, order = 0, int(head[1])
    corners: list[np.ndarray] = []
    boxes: list[Box] = []
    for rows in node_rows():
        found = len(_PLACE_ROW.findall(rows))
        if (
            found != rows.count(b"\n")
            or not np.isfinite(places := _numbers(rows)).all()
        ):
            raise ValueError("has a node without three finite coordinates")
        places = places.reshape(-1, 3)
        boxes.append(_box(places))
        # The corners come first, and the block with the last of them can hold other nodes.
        if nodes < mesh.corner_nodes:
            corners.append(places[: mesh.corner_nodes - nodes])
        nodes += found
    if nodes != (expected := mesh.node_count(order)):
        raise ValueError(
            f"has the coordinates of {nodes} nodes, and its elements, of order {order}, have {expected}"
        )
    places = np.concatenate(corners)
    mesh.require_places(places, straight=order == 1)
    return order, places, _box(np.concatenate(boxes))


def _box(places: np.ndarray) -> Box:
    return Box(places.min(axis=0), places.max(axis=0))


def _elements(lines: _Lines, stated: int) -> tuple[ElementRows, bytes]:
    """The element section, of ``stated`` rows, and the first characters of its refined elements."""
    if stated > _MOST_ELEMENTS:
        raise ValueError(
            f"states {stated} elements, and at most {_MOST_ELEMENTS} can be read"
        )
    pieces, first = [], 0
    marks = b""
    for rows in lines.rows(stated):
        numbers = _whole_numbers(rows, _ELEMENT_ROW, "a tetrahedron")
        text = np.frombuffer(rows, dtype=np.uint8)
        ends = np.flatnonzero(text == ord("\n"))
        begins = np.concatenate([[0], ends[:-1] + 1])
        spaces = np.add.reduceat(text == ord(" "), begins, dtype=np.int64)
        refined = spaces == _REFINED_COLUMNS - 1
        marks += np.unique(text[begins[refined]]).tobytes()
        columns = np.where(refined, _REFINED_COLUMNS, _SOLVED_COLUMNS)
        starts = np.cumsum(columns) - columns
        corners = np.zeros((len(ends), 4), dtype=np.int32)
        corners[~refined] = numbers[starts[~refined][:, None] + np.arange(4, 8)]
        children = numbers[starts[refined][:, None] + np.arange(4, 12)]
        pieces.append(
            (numbers[starts + 1], corners, first + np.flatnonzero(refined), children)
        )
        first += len(ends)
    return ElementRows(*map(np.concatenate, zip(*pieces, strict=True))), marks


def _rows(
    lines: _Lines, pattern: re.Pattern[bytes], stated: int, what: str
) -> np.ndarray:
    """The numbers of the next ``stated`` lines, each of them ``what`` and matched whole by ``pattern``."""
    pieces = [
        _whole_numbers(rows, pattern, what).reshape(rows.count(b"\n"), -1)
        for rows in lines.rows(stated)
    ]
    return np.concatenate(pieces) if pieces else np.empty((0, 3), dtype=np.int32)


# ---- palace.msh: MSH 2.2 text --------------------------------------------------------------------------------

_NAMES, _NODES, _ELEMENTS = b"PhysicalNames", b"Nodes", b"Elements"
_SECTIONS = (b"MeshFormat", _NAMES, _NODES, _ELEMENTS)
_KEYWORDS = [word for name in _SECTIONS for word in (name, b"End" + name)]
_KEYWORD = re.compile(rb"^\$([A-Za-z]+)\n", re.MULTILINE)
_VERSION = b"2.2 0 8"
"""MSH 2.2 as text, the one form ``mesh()`` writes."""
_OTHER_SECTIONS = "does not have the sections of an MSH 2.2 text mesh"
_ELEMENT = "a triangle or a tetrahedron, the triangles first and all of one order,"
_NAME = re.compile(rb"^([23] " + _NUMBER + rb') "(.*)"$', re.MULTILINE)
_NODE_ROW = re.compile(rb"^[0-9]{1,10}(?: " + _REAL + rb"){3}$", re.MULTILINE)

# Gmsh's element codes of orders 1 to 10, by the dimension of the element.
_CODES = {
    2: (2, 9, 21, 23, 25, 42, 43, 44, 45, 46),
    3: (4, 11, 29, 30, 31, 71, 72, 73, 74, 75),
}


def _built_mesh(texts: Iterator[bytes]) -> MeshContents:
    reader = _MshReader()
    for text in texts:
        reader.read_lines(text)
    return reader.contents()


_FIRST_CODE = re.compile(rb"[0-9]+ ([0-9]{1,2}) ")
_TAGS, _FIRST_NODE = 3, 5
"""The columns of an element row where its tags start, the attribute and the entity, and its nodes."""


def _order_of(rows: bytes) -> int:
    """The order of the first element of ``rows``; Gmsh writes a mesh of one order."""
    code = _FIRST_CODE.match(rows)
    for codes in _CODES.values():
        if code is not None and int(code[1]) in codes:
            return codes.index(int(code[1])) + 1
    raise ValueError(f"does not start its elements with {_ELEMENT} as mesh() does")


def _element_row(dimension: int, order: int) -> re.Pattern[bytes]:
    """The whole line of an element of this ``dimension`` as Gmsh writes it: its number, code, two tags and nodes."""
    nodes = comb(order + dimension, dimension)
    code = _CODES[dimension][order - 1]
    row = rf"^[0-9]{{1,10}} {code} 2(?: [0-9]{{1,10}}){{{2 + nodes}}}$"
    return re.compile(row.encode(), re.MULTILINE)


class _MshReader:
    """What the lines of an MSH file hold, section by section."""

    def __init__(self) -> None:
        self._keywords: list[bytes] = []
        self._first: dict[bytes, bytes] = {}
        self._lines: Counter[bytes] = Counter()
        self._names: dict[bytes, bytes] = {}
        self._elements: dict[int, Counter[tuple[int, int]]] = {
            2: Counter(),
            3: Counter(),
        }
        self._order = 0
        self._element_rows: dict[int, re.Pattern[bytes]] = {}
        self._mesh = ClosedMesh()
        self._places: list[np.ndarray] = []
        self._triangles: list[np.ndarray] = []
        self._edges = {2: CornerEdges(), 3: CornerEdges()}
        self._named = np.empty(0, dtype=bool)
        self._corners = np.empty(0, dtype=bool)

    def read_lines(self, text: bytes) -> None:
        """Take the next whole lines of the file."""
        position = 0
        for keyword in _KEYWORD.finditer(text):
            self._read_section(text[position : keyword.start()])
            self._keywords.append(keyword[1])
            if self._keywords != _KEYWORDS[: len(self._keywords)]:
                raise ValueError(_OTHER_SECTIONS)
            position = keyword.end()
        self._read_section(text[position:])

    def _read_section(self, text: bytes) -> None:
        if not text:
            return
        section = self._keywords[-1] if self._keywords else b""
        if section not in _SECTIONS:
            raise ValueError(_OTHER_SECTIONS)
        rows = text
        if section not in self._first:
            self._first[section], _, rows = text.partition(b"\n")
        if section == _SECTIONS[0] and (self._first[section] != _VERSION or rows):
            raise ValueError(_OTHER_SECTIONS)
        if section == _NODES:
            self._require_nodes(rows)
        elif section == _ELEMENTS and rows:
            self._read_elements(rows)
        elif section == _NAMES:
            self._names.update(_NAME.findall(rows))
            if len(self._names) > _MOST_GROUPS:
                raise ValueError("has more physical groups than a design has")
        self._lines[section] += rows.count(b"\n")

    def _read_elements(self, rows: bytes) -> None:
        """Take the next elements; Gmsh writes every triangle before the first tetrahedron."""
        if not self._order:
            self._order = _order_of(rows)
            self._mesh = ClosedMesh(self._order)
            self._named = np.zeros(self._lines[_NODES], dtype=bool)
            self._corners = np.zeros(self._lines[_NODES], dtype=bool)
            self._element_rows = {
                dimension: _element_row(dimension, self._order) for dimension in _CODES
            }
        start = 0
        if not self._elements[3]:
            first = self._element_rows[3].search(rows)
            start = len(rows) if first is None else first.start()
        if start:
            self._mesh.add_triangles(self._nodes_of(2, rows[:start]))
        if start < len(rows):
            nodes = self._nodes_of(3, rows[start:])
            self._mesh.add_tetrahedra(nodes)
            self._named[nodes - 1] = True
            self._corners[nodes[:, :4] - 1] = True

    def _nodes_of(self, dimension: int, rows: bytes) -> np.ndarray:
        """The nodes of the elements ``rows``, all of ``dimension``, once they are nodes of the file; counts the
        elements by their tags."""
        row = self._element_rows[dimension]
        numbers = _whole_numbers(rows, row, _ELEMENT).reshape(rows.count(b"\n"), -1)
        nodes = numbers[:, _FIRST_NODE:]
        if nodes.min() < 1 or nodes.max() > self._lines[_NODES]:
            raise ValueError("has an element that names a node it does not have")
        require_different_nodes(nodes)
        attributes, entities = numbers[:, _TAGS:_FIRST_NODE].astype(np.int64).T
        tags, counts = np.unique(
            attributes * _NUMBERS_END + entities, return_counts=True
        )
        found = self._elements[dimension]
        for tag, count in zip(tags.tolist(), counts.tolist(), strict=True):
            found[divmod(tag, _NUMBERS_END)] += count
        if len(found) > _MOST_GROUPS:
            raise ValueError("has more physical groups than a design has")
        if found.total() > _MOST_ELEMENTS:
            raise ValueError(f"holds more than {_MOST_ELEMENTS} elements of one kind")
        self._edges[dimension].add(attributes, nodes[:, : dimension + 1])
        if dimension == 2:
            corners = numbers[:, _FIRST_NODE : _FIRST_NODE + 3] - 1
            self._triangles.append(np.column_stack([numbers[:, _TAGS], corners]))
        return nodes

    def _require_nodes(self, rows: bytes) -> None:
        """Each row is a node: the next number, from 1 on, and three finite coordinates."""
        found = len(_NODE_ROW.findall(rows))
        if found != rows.count(b"\n"):
            raise ValueError("has a node that is not a number and three coordinates")
        nodes = _numbers(rows).reshape(-1, 4)
        if not np.isfinite(nodes).all():
            raise ValueError("has a node with a coordinate that is not finite")
        first = self._lines[_NODES] + 1
        if (nodes[:, 0] != np.arange(first, first + found)).any():
            raise ValueError("does not number its nodes 1, 2, 3 and so on")
        self._places.append(nodes[:, 1:])

    def contents(self) -> MeshContents:
        """The contents, once the file is whole and each section holds as many lines as it states."""
        if self._keywords != _KEYWORDS or _SECTIONS[0] not in self._first:
            raise ValueError(_OTHER_SECTIONS)
        self._stated(_ELEMENTS)
        nodes = self._stated(_NODES)
        if self._stated(_NAMES) != len(self._names):
            raise ValueError("does not name each surface and volume group once")
        if not self._elements[3]:
            raise ValueError("holds no tetrahedron")
        self._mesh.require_closed()
        # MFEM leaves such a node out.  Gmsh writes none, so the elements name another node in its place.
        if not self._named.all():
            raise ValueError("has a node that no tetrahedron names")
        tetrahedra, groups = self._elements[3].total(), self._groups()
        places = np.concatenate(self._places)
        statistics = self._statistics(places, groups)
        surfaces = MeshSurfaces(places, np.concatenate(self._triangles))
        return MeshContents(
            nodes, tetrahedra, groups, self._order, surfaces, statistics, _box(places)
        )

    def _statistics(
        self, places: np.ndarray, groups: Mapping[tuple[int, int], MeshGroup]
    ) -> dict[str, Any]:
        """What a report shows of the mesh, in the fields the mesh manifest states it in."""
        lengths = {
            (dimension, attribute): record
            for dimension, edges in self._edges.items()
            for attribute, record in edges.lengths(places).items()
        }
        all_lengths = self._edges[3].all_lengths(places)
        counts = {
            dimension: found.total() for dimension, found in self._elements.items()
        }
        codes = {dimension: _CODES[dimension][self._order - 1] for dimension in counts}
        return {
            "node_count": len(places),
            "element_count": sum(counts.values()),
            "element_types": [
                element_type(
                    dimension,
                    self._order,
                    codes[dimension],
                    comb(self._order + dimension, dimension),
                    count,
                )
                for dimension, count in counts.items()
            ],
            "physical_regions": [
                {
                    "dimension": dimension,
                    "attribute": attribute,
                    "name": groups[dimension, attribute].name,
                    "element_count": groups[dimension, attribute].elements,
                    "element_types": {
                        str(codes[dimension]): groups[dimension, attribute].elements
                    },
                    "corner_chord_edge_lengths": record,
                }
                for (dimension, attribute), record in sorted(lengths.items())
            ],
            "tetrahedral_topology": {
                "vertices": int(np.count_nonzero(self._corners)),
                "edges": all_lengths["count"],
                "faces": self._mesh.faces(),
                "tetrahedra": counts[3],
            },
            "corner_chord_edge_lengths": all_lengths,
        }

    def _groups(self) -> dict[tuple[int, int], MeshGroup]:
        """The physical groups that have elements or a name."""
        counts: Counter[tuple[int, int]] = Counter()
        entities: dict[tuple[int, int], set[int]] = {}
        for dimension, found in self._elements.items():
            for (attribute, entity), count in found.items():
                counts[dimension, attribute] += count
                entities.setdefault((dimension, attribute), set()).add(entity)
        names = {
            (int(group[:1]), int(group[2:])): name.decode("utf-8")
            for group, name in self._names.items()
        }
        return {
            group: MeshGroup(
                counts[group], names.get(group), frozenset(entities.get(group, ()))
            )
            for group in {*counts, *names}
        }

    def _stated(self, section: bytes) -> int:
        """The number a section states in its first line, which Palace reads, compared with its other lines."""
        rows = self._lines[section]
        if self._first.get(section) != b"%d" % rows:
            raise ValueError(f"does not have as many {section.decode()} as it states")
        return rows


__all__ = ["MeshContents", "MeshGroup", "mesh_contents"]
