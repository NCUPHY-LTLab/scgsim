"""The mesh of an input package: whether it is one, and what it holds.

The nodes, the tetrahedra and the physical groups are read in the file itself, in blocks, so what an approver is
shown does not depend on a record beside it, and the records can be compared with it (``mesh_records``).
``palace.msh`` is MSH 2.2 text, as ``mesh()`` writes it.  A mesh Palace saved is MFEM text, gzip-compressed when its
name ends in ``.meshgz``, in the one format of nonconforming refinement, the only one ``reuse_mesh`` takes a mesh
of.  That format lists the refined elements together with the ones they came from, so only the elements that are
solved are counted.

A file is read to its end, and one that is cut short or has a section Palace could not read is refused.
"""

from __future__ import annotations

import re
import zlib
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from typing import NamedTuple

import numpy as np

from scgsim.contracts.palace_run_folder import MESH

_LONGEST_LINE = 1 << 20
_BLOCK = 1 << 20
_MOST_MEMBERS = 16
_MOST_GROUPS = 1 << 20
"""More physical groups, or pairs of a group and an entity, than a design has; a made-up mesh could have as many
as elements, and the check would hold them all in memory."""


class MeshGroup(NamedTuple):
    """One physical group of a mesh file.

    ``elements`` of a volume in a mesh Palace refined are the ones it had before; it is None for a surface there,
    and so is the ``name`` of either.  ``entities`` are the tags of the geometry its elements lie on, which only
    ``palace.msh`` has.
    """

    elements: int | None
    name: str | None = None
    entities: frozenset[int] = frozenset()


class MeshContents(NamedTuple):
    """The nodes of a mesh file, None for one Palace saved, the tetrahedra that are solved, and its physical groups
    by dimension and attribute."""

    nodes: int | None
    tetrahedra: int
    groups: Mapping[tuple[int, int], MeshGroup]


def mesh_contents(name: str, blocks: Iterator[bytes]) -> MeshContents:
    """What the mesh file ``name`` with the bytes ``blocks`` holds.

    Raises:
        ValueError: the file is not a whole mesh of the format its name says, or it holds no tetrahedron.
    """
    if name == MESH:
        contents = _built_mesh(_whole_lines(blocks))
    else:
        text = _unpacked(blocks) if name.endswith(".meshgz") else blocks
        contents = _saved_mesh(_Lines(_whole_lines(text)))
    if contents.tetrahedra == 0:
        raise ValueError("holds no tetrahedron")
    return contents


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


def _unpacked(blocks: Iterator[bytes]) -> Iterator[bytes]:
    """The content of the gzip file ``blocks`` in small pieces, checked to the end of the last member.

    MFEM starts another member each time it flushes the file, so a whole mesh is in three: the text, its last line
    and nothing.
    """
    member, members = zlib.decompressobj(zlib.MAX_WBITS | 16), 1
    for block in blocks:
        packed = block
        while packed:
            if member.eof:
                member, members = zlib.decompressobj(zlib.MAX_WBITS | 16), members + 1
                if members > _MOST_MEMBERS:
                    raise ValueError("is compressed in more pieces than a mesh is")
            try:
                yield member.decompress(packed, _BLOCK)
            except zlib.error as error:
                raise ValueError(f"is not a gzip file: {error}") from error
            packed = member.unused_data if member.eof else member.unconsumed_tail
    if not member.eof:
        raise ValueError("ends before its compressed mesh does")


def _count(counter: Counter[bytes], found: Iterable[bytes]) -> None:
    counter.update(found)
    if len(counter) > _MOST_GROUPS:
        raise ValueError("has more physical groups than a design has")


# ---- A mesh Palace saved: MFEM text ------------------------------------------------------------------------

_HEAD_BYTES = 1 << 12
_NOTES = rb"(?:#.*\n|\n)*"
_NUMBER = rb"[1-9][0-9]{0,9}"
_ELEMENTS_HEAD = re.compile(
    rb"MFEM NC mesh v1\.0\n"
    + _NOTES
    + rb"dimension\n3\n"
    + _NOTES
    + rb"rank\n0\n"
    + _NOTES
    + rb"elements\n("
    + _NUMBER
    + rb")\n"
)
"""The start of the file up to its first element: the format, comments, and the number of elements."""
_BOUNDARY_HEAD = re.compile(_NOTES + rb"boundary\n(" + _NUMBER + rb")\n")
_PARENTS_HEAD = re.compile(_NOTES + rb"vertex_parents\n(" + _NUMBER + rb")\n")
_NODES_HEAD = re.compile(
    _NOTES
    + rb"nodes\nFiniteElementSpace\nFiniteElementCollection: [A-Za-z0-9_@.-]+\nVDim: 3\nOrdering: [01]\n\n"
)
_END = re.compile(rb"\nmfem_mesh_end\n")

_MOST_ROWS = (1 << 31) - 1
"""MFEM numbers its elements with 32-bit integers."""

# The rows of each section, whole lines as MFEM writes them.  Geometry 2 is a triangle and 4 a tetrahedron.  An
# element is one that is solved, one refined into eight others (refinement type 7, the only one of a tetrahedron),
# or an unused place.  The group of each is its attribute.
_LEAF_ROW = re.compile(rb"^0 (" + _NUMBER + rb") 4 0(?: [0-9]+){4}$", re.MULTILINE)
_REFINED_ROW = re.compile(
    rb"^-1 (" + _NUMBER + rb") 4 7((?: [0-9]{1,10}){8})$", re.MULTILINE
)
_UNUSED_ROW = re.compile(rb"^-?[0-9]+ [0-9]+ -1$", re.MULTILINE)
_BOUNDARY_ROW = re.compile(rb"^(" + _NUMBER + rb") 2(?: [0-9]+){3}$", re.MULTILINE)
_PARENTS_ROW = re.compile(rb"^[0-9]+ [0-9]+ [0-9]+$", re.MULTILINE)
_IN_NUMBERS = b"0123456789.eE+- \n"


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

    def at_end(self) -> bool:
        """Whether nothing follows; at the end of a compressed file this checks the end of the compression."""
        return not self._text and not self._more()


def _saved_mesh(lines: _Lines) -> MeshContents:
    """The mesh of nonconforming refinement in ``lines``: its sections in the order Palace writes them."""
    head = lines.take(_ELEMENTS_HEAD)
    if head is None:
        raise ValueError(
            "does not start as a mesh Palace refined and saved: MFEM NC mesh v1.0, of dimension 3 and with a "
            "number of elements"
        )
    elements = _refined_elements(lines, int(head[1]))
    surfaces: Counter[bytes] = Counter()
    boundary = lines.take(_BOUNDARY_HEAD)
    if boundary is None:
        raise ValueError(
            "does not hold as many elements as it states, and then its boundary"
        )
    for rows in lines.rows(int(boundary[1])):
        found = _BOUNDARY_ROW.findall(rows)
        _require_all_rows(rows, len(found), "boundary element that is no triangle")
        _count(surfaces, found)
    if (parents := lines.take(_PARENTS_HEAD)) is not None:
        for rows in lines.rows(int(parents[1])):
            found = _PARENTS_ROW.findall(rows)
            _require_all_rows(
                rows, len(found), "node between two others that is not one"
            )
    if lines.take(_NODES_HEAD) is None:
        raise ValueError("does not hold its nodes after its boundary")
    for rows in lines.rows_to_an_empty_line():
        if rows.translate(None, _IN_NUMBERS):
            raise ValueError("has a node that is not written in numbers")
    if lines.take(_END) is None or not lines.at_end():
        raise ValueError("does not end where its nodes end")
    groups = {
        (3, int(attribute)): MeshGroup(count)
        for attribute, count in elements.before_refinement().items()
    } | {(2, int(attribute)): MeshGroup(None) for attribute in surfaces}
    return MeshContents(None, elements.solved.total(), groups)


def _refined_elements(lines: _Lines, stated: int) -> _Refinement:
    if stated > _MOST_ROWS:
        raise ValueError(f"states {stated} elements, more than MFEM can number")
    elements = _Refinement(stated)
    for rows in lines.rows(stated):
        elements.read(rows)
    return elements


def _require_all_rows(rows: bytes, found: int, other: str) -> None:
    """Refuse ``rows`` unless all of them were ``found`` to be what the section holds, and none is the ``other``."""
    if found != rows.count(b"\n"):
        raise ValueError(
            f"has a {other} as Palace writes one, or fewer rows than it states"
        )


class _Refinement:
    """The elements of a nonconforming mesh: ``solved``, by attribute, and ``refined``, each replaced by eight others,
    its children.

    MFEM solves an element once for every refined element that names it as a child, so a second one would hide
    elements from the count.  It is refused: Palace writes each child under one element.  The count is therefore
    never below what is solved.  It is above only for a made-up mesh with refined elements that are children of
    each other: MFEM reaches none of these.
    """

    def __init__(self, elements: int) -> None:
        self.solved: Counter[bytes] = Counter()
        self.refined: Counter[bytes] = Counter()
        self._elements = elements
        self._has_parent = np.zeros(elements // 8 + 1, dtype=np.uint8)  # One bit each.

    def read(self, rows: bytes) -> None:
        """Take the next ``rows`` of the element section."""
        solved = _LEAF_ROW.findall(rows)
        refined = _REFINED_ROW.findall(rows)
        unused = len(_UNUSED_ROW.findall(rows))
        _require_all_rows(
            rows, len(solved) + len(refined) + unused, "element that is no tetrahedron"
        )
        _count(self.solved, solved)
        if refined:
            attributes, children = zip(*refined, strict=True)
            _count(self.refined, attributes)
            self._note_children(np.array(b"".join(children).split()).astype(np.int64))

    def before_refinement(self) -> dict[bytes, int]:
        """How many elements of each attribute the mesh had before Palace refined it.

        A child has the attribute of the element it replaces a part of.
        """
        return {
            attribute: self.solved[attribute] - 7 * self.refined[attribute]
            for attribute in self.solved | self.refined
        }

    def _note_children(self, children: np.ndarray) -> None:
        if children.max() >= self._elements:
            raise ValueError("refines an element into one it does not have")
        places, bits = children >> 3, np.left_shift(1, children & 7).astype(np.uint8)
        if (
            len(np.unique(children)) != len(children)
            or (self._has_parent[places] & bits).any()
        ):
            raise ValueError("refines two elements into the same one")
        np.bitwise_or.at(self._has_parent, places, bits)


# ---- palace.msh: MSH 2.2 text --------------------------------------------------------------------------------

_NAMES, _NODES, _ELEMENTS = b"PhysicalNames", b"Nodes", b"Elements"
_SECTIONS = (b"MeshFormat", _NAMES, _NODES, _ELEMENTS)
_KEYWORDS = [word for name in _SECTIONS for word in (name, b"End" + name)]
_KEYWORD = re.compile(rb"^\$([A-Za-z]+)\n", re.MULTILINE)
_VERSION = b"2.2 0 8"
"""MSH 2.2 as text, the one form ``mesh()`` writes."""
_NAME = re.compile(rb"^([23] " + _NUMBER + rb') "(.*)"$', re.MULTILINE)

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


def _element_line(codes: tuple[int, ...], dimension: int) -> re.Pattern[bytes]:
    """The whole line of an element of these ``codes`` as Gmsh writes it: its number, code, two tags and nodes.

    What the pattern gives of a line is the two tags, the attribute and the entity.
    """
    lines = []
    nodes = dimension + 1
    for order, code in enumerate(codes, start=1):
        lines.append(rf"{code} 2(?: [0-9]+){{{nodes + 2}}}")
        # The nodes of the simplex of the next order.
        nodes = nodes * (order + 1 + dimension) // (order + 1)
    tags = r"(?=[0-9]+ 2 ([0-9]{1,10} [0-9]{1,10}) )"
    return re.compile(rf"^[0-9]+ {tags}(?:{'|'.join(lines)})$".encode(), re.MULTILINE)


_ELEMENT = {
    dimension: _element_line(codes, dimension) for dimension, codes in _CODES.items()
}


class _MshReader:
    """What the lines of an MSH file hold, section by section."""

    def __init__(self) -> None:
        self._keywords: list[bytes] = []
        self._first: dict[bytes, bytes] = {}
        self._lines: Counter[bytes] = Counter()
        self._names: dict[bytes, bytes] = {}
        self._elements: dict[int, Counter[bytes]] = {2: Counter(), 3: Counter()}

    def read_lines(self, text: bytes) -> None:
        """Take the next whole lines of the file."""
        position = 0
        for keyword in _KEYWORD.finditer(text):
            self._read_section(text[position : keyword.start()])
            self._keywords.append(keyword[1])
            if len(self._keywords) > len(_KEYWORDS):
                break
            position = keyword.end()
        self._read_section(text[position:])

    def _read_section(self, text: bytes) -> None:
        if not text:
            return
        section = self._keywords[-1] if self._keywords else b""
        self._first.setdefault(section, text[: text.index(b"\n")])
        self._lines[section] += text.count(b"\n")
        if section == _ELEMENTS:
            for dimension, line in _ELEMENT.items():
                _count(self._elements[dimension], line.findall(text))
        elif section == _NAMES:
            self._names.update(_NAME.findall(text))
            if len(self._names) > _MOST_GROUPS:
                raise ValueError("has more physical groups than a design has")

    def contents(self) -> MeshContents:
        """The contents, once the file is whole and each section holds as many lines as it states."""
        if (
            self._keywords != _KEYWORDS
            or not self._lines.keys() <= set(_SECTIONS)
            or self._first.get(_SECTIONS[0]) != _VERSION
        ):
            raise ValueError("does not have the sections of an MSH 2.2 text mesh")
        nodes, elements = self._stated(_NODES), self._stated(_ELEMENTS)
        if elements != sum(found.total() for found in self._elements.values()):
            raise ValueError(
                "has an element that is no triangle or tetrahedron as mesh() writes one"
            )
        if self._stated(_NAMES) != len(self._names):
            raise ValueError("does not name each surface and volume group once")
        return MeshContents(nodes, self._elements[3].total(), self._groups())

    def _groups(self) -> dict[tuple[int, int], MeshGroup]:
        """The physical groups that have elements or a name."""
        counts: Counter[tuple[int, int]] = Counter()
        entities: dict[tuple[int, int], set[int]] = {}
        for dimension, found in self._elements.items():
            for tags, count in found.items():
                attribute, entity = map(int, tags.split())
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
        rows = self._lines[section] - 1
        if self._first.get(section) != b"%d" % rows:
            raise ValueError(f"does not have as many {section.decode()} as it states")
        return rows


__all__ = ["MeshContents", "MeshGroup", "mesh_contents"]
