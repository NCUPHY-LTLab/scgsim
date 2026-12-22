"""The mesh of an input package: whether it is one, and how many nodes and tetrahedra it holds.

The nodes and tetrahedra of ``palace.msh`` are counted in the file itself, while it is read in blocks, so what an
approver is shown does not depend on a record beside it.  A mesh Palace saved states no such numbers: MFEM's
format lists the refined elements with the ones they came from, and only its start is looked at.
"""

from __future__ import annotations

import re
import zlib
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import PurePosixPath

from scgsim.contracts.palace_run_folder import MESH

_HEAD_BYTES = 64
_LONGEST_LINE = 1 << 20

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
    """The nodes and the tetrahedra of a mesh file."""

    nodes: int
    tetrahedra: int


def mesh_counts(name: str, blocks: Iterator[bytes]) -> MeshCounts | None:
    """The counts of the mesh file ``name`` with the bytes ``blocks``, None for a mesh Palace saved.

    Raises:
        ValueError: the file is not a mesh of the format its name says.
    """
    if name != MESH:
        _require_mfem_start(name, next(blocks, b""))
        return None
    reader = _MshReader()
    rest = b""
    for block in blocks:
        text = rest + block
        end = text.rfind(b"\n") + 1
        rest = text[end:]
        if len(rest) > _LONGEST_LINE:
            raise ValueError("has a line far longer than a mesh has")
        reader.read_lines(text[:end])
    if rest:
        raise ValueError("ends in the middle of a line")
    return reader.counts()


def _require_mfem_start(name: str, head: bytes) -> None:
    """Refuse a file that does not start as an MFEM mesh; ``.meshgz`` is a compressed ``.mesh``."""
    if name.endswith(".meshgz"):
        try:
            head = zlib.decompressobj(zlib.MAX_WBITS | 16).decompress(head, _HEAD_BYTES)
        except zlib.error:
            head = b""
    if not head.startswith((b"MFEM mesh v", b"MFEM NC mesh v")):
        suffix = PurePosixPath(name).suffix
        raise ValueError(f"does not start as a {suffix} mesh does")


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
