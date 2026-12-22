"""The mesh of an input package: whether it is one, and how many nodes and tetrahedra it holds.

Both numbers are counted in the file itself, while it is read in blocks, so what an approver is shown does not
depend on a record beside it.  ``palace.msh`` is MSH 2.2 text, as ``mesh()`` writes it.  A mesh Palace saved is
MFEM text, gzip-compressed when its name ends in ``.meshgz``.  That format lists the refined elements together
with the ones they came from, so only the elements that are solved are counted.  Its nodes are not counted.
"""

from __future__ import annotations

import re
import zlib
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain

import numpy as np

from scgsim.contracts.palace_run_folder import MESH

_LONGEST_LINE = 1 << 20
_BLOCK = 1 << 20

_NODES, _ELEMENTS = b"Nodes", b"Elements"
_SECTIONS = (b"MeshFormat", b"PhysicalNames", _NODES, _ELEMENTS)
_KEYWORDS = [word for name in _SECTIONS for word in (name, b"End" + name)]
_KEYWORD = re.compile(rb"^\$([A-Za-z]+)\n", re.MULTILINE)
_VERSION = b"2.2 0 8"
"""MSH 2.2 as text, the one form ``mesh()`` writes."""

# Gmsh's element codes of orders 1 to 10.
_TRIANGLE_CODES = (2, 9, 21, 23, 25, 42, 43, 44, 45, 46)
_TETRAHEDRON_CODES = (4, 11, 29, 30, 31, 71, 72, 73, 74, 75)


@dataclass(frozen=True)
class MeshCounts:
    """The nodes and the tetrahedra of a mesh file; the nodes are None for a mesh Palace saved."""

    nodes: int | None
    tetrahedra: int


def mesh_counts(name: str, blocks: Iterator[bytes]) -> MeshCounts:
    """The counts of the mesh file ``name`` with the bytes ``blocks``.

    Raises:
        ValueError: the file is not a mesh of the format its name says, or it holds no tetrahedron.
    """
    if name == MESH:
        counts = _msh_counts(_whole_lines(blocks))
    else:
        text = _unpacked(blocks) if name.endswith(".meshgz") else blocks
        counts = MeshCounts(None, _saved_tetrahedra(_whole_lines(text)))
    if counts.tetrahedra == 0:
        raise ValueError("holds no tetrahedron")
    return counts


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
    """The content of the gzip file ``blocks``, which holds one member and nothing after it, in small pieces."""
    member = zlib.decompressobj(zlib.MAX_WBITS | 16)
    for block in blocks:
        packed = block
        while packed and not member.eof:
            try:
                yield member.decompress(packed, _BLOCK)
            except zlib.error as error:
                raise ValueError(f"is not a gzip file: {error}") from error
            packed = member.unconsumed_tail
        if packed or member.unused_data:
            raise ValueError("holds bytes after its compressed mesh")
    if not member.eof:
        raise ValueError("ends before its compressed mesh does")


# ---- A mesh Palace saved: MFEM text ------------------------------------------------------------------------

_HEAD_BYTES = 1 << 12
_NOTES = rb"(?:#.*\n|\n)*"
_SAVED_HEAD = re.compile(
    rb"(?P<format>.*)\n"
    + _NOTES
    + rb"dimension\n3\n"
    + _NOTES
    + rb"(?:rank\n0\n"
    + _NOTES
    + rb")?elements\n(?P<rows>[1-9][0-9]{0,9})\n"
)
"""The start of an MFEM text mesh up to its first element: the format, comments, and the number of elements."""

_CONFORMING = (b"MFEM mesh v1.0", b"MFEM mesh v1.2", b"MFEM mesh v1.3")
_NONCONFORMING = b"MFEM NC mesh v1.0"
_MOST_ROWS = (1 << 31) - 1
"""MFEM numbers its elements with 32-bit integers."""

# The rows of the elements, whole lines as MFEM writes them.  Geometry 4 is a tetrahedron.
_PLAIN_ROW = re.compile(rb"^[0-9]+ 4(?: [0-9]+){4}$", re.MULTILINE)
# In a nonconforming mesh: an element that is solved, one refined into eight others (refinement type 7, the only
# one of a tetrahedron), and an unused place.
_LEAF_ROW = re.compile(rb"^0 [0-9]+ 4 0(?: [0-9]+){4}$", re.MULTILINE)
_REFINED_ROW = re.compile(rb"^-1 [0-9]+ 4 7((?: [0-9]{1,10}){8})$", re.MULTILINE)
_UNUSED_ROW = re.compile(rb"^-?[0-9]+ [0-9]+ -1$", re.MULTILINE)


def _saved_tetrahedra(texts: Iterator[bytes]) -> int:
    """How many tetrahedra Palace solves on the MFEM mesh of whole lines ``texts``.

    What follows the elements (their boundary, the nodes) adds no element and is not looked at.
    """
    start = b""
    while len(start) < _HEAD_BYTES and (text := next(texts, b"")):
        start += text
    head = _SAVED_HEAD.match(start)
    if head is None or head["format"] not in (*_CONFORMING, _NONCONFORMING):
        raise ValueError(
            "does not start as a mesh Palace saves: MFEM NC mesh v1.0, or MFEM mesh v1.0, v1.2 or v1.3, of "
            "dimension 3 and with a number of elements"
        )
    stated = int(head["rows"])
    if stated > _MOST_ROWS:
        raise ValueError(f"states {stated} elements, more than MFEM can number")
    refinement = _Refinement(stated) if head["format"] == _NONCONFORMING else None
    tetrahedra = 0
    for rows in _rows(chain((start[head.end() :],), texts), stated):
        if refinement is None:
            solved, others = len(_PLAIN_ROW.findall(rows)), 0
        else:
            solved, others = len(_LEAF_ROW.findall(rows)), refinement.read(rows)
        if solved + others != rows.count(b"\n"):
            raise ValueError(
                "has an element that is no tetrahedron as Palace writes one, or has fewer elements than it states"
            )
        tetrahedra += solved
    return tetrahedra


def _rows(texts: Iterator[bytes], stated: int) -> Iterator[bytes]:
    """The ``stated`` lines ``texts`` begins with; an empty line must follow them, as MFEM writes one."""
    left = stated
    for text in texts:
        lines = text.count(b"\n")
        if lines <= left:
            left -= lines
            yield text
            continue
        rest = text.split(b"\n", left)[-1]
        if not rest.startswith(b"\n"):
            break
        yield text[: len(text) - len(rest)]
        return
    raise ValueError(
        "does not hold as many elements as it states, and then an empty line"
    )


class _Refinement:
    """The refined elements of a nonconforming mesh: each is replaced by eight others, its children.

    MFEM solves an element once for every refined element that names it as a child, so a second one would hide
    elements from the count.  It is refused: Palace writes each child under one element.  The count is therefore
    never below what is solved.  It is above only for a made-up mesh with refined elements that are children of
    each other: MFEM reaches none of these.
    """

    def __init__(self, elements: int) -> None:
        self._elements = elements
        self._has_parent = np.zeros(elements // 8 + 1, dtype=np.uint8)  # One bit each.

    def read(self, rows: bytes) -> int:
        """The number of ``rows`` that are not solved themselves: refined elements and unused places."""
        refined = _REFINED_ROW.findall(rows)
        if refined:
            self._note_children(np.array(b"".join(refined).split()).astype(np.int64))
        return len(refined) + len(_UNUSED_ROW.findall(rows))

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


def _msh_counts(texts: Iterator[bytes]) -> MeshCounts:
    reader = _MshReader()
    for text in texts:
        reader.read_lines(text)
    return reader.counts()


def _element_line(codes: tuple[int, ...], dimension: int) -> re.Pattern[bytes]:
    """The whole line of an element of these ``codes``: its number, code, two tags and nodes, as Gmsh writes it."""
    lines = []
    nodes = dimension + 1
    for order, code in enumerate(codes, start=1):
        lines.append(rf"{code} 2(?: [0-9]+){{{nodes + 2}}}")
        # The nodes of the simplex of the next order.
        nodes = nodes * (order + 1 + dimension) // (order + 1)
    return re.compile(rf"^[0-9]+ (?:{'|'.join(lines)})$".encode(), re.MULTILINE)


_TRIANGLE = _element_line(_TRIANGLE_CODES, 2)
_TETRAHEDRON = _element_line(_TETRAHEDRON_CODES, 3)


class _MshReader:
    """What the lines of an MSH file hold, section by section."""

    def __init__(self) -> None:
        self._keywords: list[bytes] = []
        self._first: dict[bytes, bytes] = {}
        self._lines: Counter[bytes] = Counter()
        self._triangles = 0
        self._tetrahedra = 0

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
            self._triangles += len(_TRIANGLE.findall(text))
            self._tetrahedra += len(_TETRAHEDRON.findall(text))

    def counts(self) -> MeshCounts:
        """The counts, once the file is whole and each section holds as many lines as it states."""
        if (
            self._keywords != _KEYWORDS
            or not self._lines.keys() <= set(_SECTIONS)
            or self._first.get(_SECTIONS[0]) != _VERSION
        ):
            raise ValueError("does not have the sections of an MSH 2.2 text mesh")
        nodes, elements = self._stated(_NODES), self._stated(_ELEMENTS)
        if elements != self._triangles + self._tetrahedra:
            raise ValueError(
                "has an element that is no triangle or tetrahedron as mesh() writes one"
            )
        return MeshCounts(nodes=nodes, tetrahedra=self._tetrahedra)

    def _stated(self, section: bytes) -> int:
        """The number a section states in its first line, which Palace reads, compared with its other lines."""
        rows = self._lines[section] - 1
        if self._first.get(section) != b"%d" % rows:
            raise ValueError(
                f"does not have as many {section.decode().lower()} as it states"
            )
        return rows


__all__ = ["MeshCounts", "mesh_counts"]
