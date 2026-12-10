"""Read the pieces of one cycle of Palace's ParaView fields into numpy arrays: the grid and its point fields.

A piece (``proc<RRRRRR>.vtu``) is one MPI rank's part of one cycle (``scgsim.contracts.palace_field_manifest``).
Palace 0.18.1 writes it as a VTK XML UnstructuredGrid in two encodings
(``CeedParaViewDataCollection::SaveDataVTU``): the grid, written by MFEM's ``Mesh::PrintVTU``, as inline
``binary`` arrays, each the base64 of its byte count followed by the base64 of its bytes; and the point fields
as ``appended`` raw arrays after ``<AppendedData encoding="raw">`` and its ``_``, each its byte count then its
bytes.  Byte counts are UInt32 unless the file says otherwise, values little-endian, and points and fields
Float32 (``VTKFormat::BINARY32``).  Each cell has nodes of its own: MFEM writes no node twice into one cell and
shares none between cells, so a field that jumps between two cells keeps each cell's value.

A compressed file, an ASCII array or any other layout is refused: Palace 0.18.1 writes none of them.
"""

from __future__ import annotations

import base64
import math
import xml.etree.ElementTree as ElementTree
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared, found_text

_APPENDED_START = b'<AppendedData encoding="raw">'
_VALUE_TYPES = {
    "Float32": "f4",
    "Float64": "f8",
    "Int32": "i4",
    "Int64": "i8",
    "UInt8": "u1",
    "UInt32": "u4",
    "UInt64": "u8",
}
_BYTE_ORDERS = {"LittleEndian": "<", "BigEndian": ">"}


@dataclass(frozen=True, eq=False)
class FieldPiece:
    """The grid and point fields of one piece, or of a cycle's pieces joined in order.

    ``points`` are the nodes, in the model's length unit, one row each; ``connectivity`` lists the nodes of
    each cell in turn and ``offsets[c]`` is where cell c's nodes end in it (VTK's layout); ``cell_types`` are VTK
    cell types and ``attributes`` the mesh attribute of each cell.  ``point_fields[name]`` holds one row per
    node, one column per component.
    """

    points: np.ndarray
    connectivity: np.ndarray
    offsets: np.ndarray
    cell_types: np.ndarray
    attributes: np.ndarray
    point_fields: Mapping[str, np.ndarray]


def read_piece(data: bytes, name: str) -> FieldPiece:
    """The piece in ``data``, the bytes of run-folder file ``name``, which refusals name.

    Raises:
        ValueError: the file is not a piece as Palace 0.18.1 writes it: not VTK XML, compressed, with an array
            in another encoding or of another size than it declares, or with cells naming nodes it lacks.
    """
    text, appended = _split_appended(data, name)
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as error:
        raise ValueError(_refusal(name, f"is not VTK XML: {error}")) from error
    piece = root.find("./UnstructuredGrid/Piece")
    if root.tag != "VTKFile" or piece is None:
        raise ValueError(_refusal(name, "holds no UnstructuredGrid piece"))
    arrays = _ArrayReader(root, appended, name)
    cells = {
        item.get("Name"): arrays.values(item)
        for item in piece.findall("./Cells/DataArray")
    }
    points_array = piece.find("./Points/DataArray")
    attribute_array = piece.find("./CellData/DataArray[@Name='attribute']")
    if (
        points_array is None
        or attribute_array is None
        or not {
            "connectivity",
            "offsets",
            "types",
        }
        <= set(cells)
    ):
        raise ValueError(
            _refusal(
                name,
                "lacks its points, its cells' connectivity, offsets or types, or their attribute",
            )
        )
    result = FieldPiece(
        points=arrays.values(points_array, components=3).astype(float),
        connectivity=cells["connectivity"].astype(np.int64),
        offsets=cells["offsets"].astype(np.int64),
        cell_types=cells["types"].astype(np.uint8),
        attributes=arrays.values(attribute_array).astype(np.int64),
        point_fields=MappingProxyType(
            {
                item.get("Name", ""): arrays.values(item).reshape(
                    -1, int(item.get("NumberOfComponents", "1"))
                )
                for item in piece.findall("./PointData/DataArray")
            }
        ),
    )
    _check_counts(result, piece, name)
    return result


def joined_pieces(pieces: Sequence[FieldPiece]) -> FieldPiece:
    """The pieces of one cycle as one grid: the nodes in piece order, each piece's cells naming its own nodes.

    Raises:
        ValueError: the pieces hold different point fields.
    """
    names = [tuple(piece.point_fields) for piece in pieces]
    if not pieces or len(set(names)) != 1:
        raise ValueError(
            Declared("the pieces of one ParaView cycle", RETURNED_RUN_FOLDER).refusal(
                f"must hold the same point fields; {found_text(names)}"
            )
        )
    point_starts = np.cumsum([0, *(len(piece.points) for piece in pieces)])[:-1]
    cell_starts = np.cumsum([0, *(len(piece.connectivity) for piece in pieces)])[:-1]
    return FieldPiece(
        points=np.concatenate([piece.points for piece in pieces]),
        connectivity=np.concatenate(
            [
                piece.connectivity + start
                for piece, start in zip(pieces, point_starts, strict=True)
            ]
        ),
        offsets=np.concatenate(
            [
                piece.offsets + start
                for piece, start in zip(pieces, cell_starts, strict=True)
            ]
        ),
        cell_types=np.concatenate([piece.cell_types for piece in pieces]),
        attributes=np.concatenate([piece.attributes for piece in pieces]),
        point_fields=MappingProxyType(
            {
                field: np.concatenate([piece.point_fields[field] for piece in pieces])
                for field in names[0]
            }
        ),
    )


def same_grid(first: FieldPiece, second: FieldPiece) -> bool:
    """Whether two cycles hold the same grid, node for node and cell for cell, as Palace writes one mesh."""
    return all(
        np.array_equal(getattr(first, part), getattr(second, part))
        for part in ("points", "connectivity", "offsets", "cell_types", "attributes")
    )


def _split_appended(data: bytes, name: str) -> tuple[bytes, memoryview]:
    """The XML of a piece, closed before its raw appended data, and that data, which starts after the ``_``."""
    start = data.find(_APPENDED_START)
    if start < 0:
        return data, memoryview(b"")
    underscore = data.find(b"_", start + len(_APPENDED_START))
    if underscore < 0:
        raise ValueError(_refusal(name, "has raw appended data without its '_' mark"))
    return data[:start] + b"</VTKFile>", memoryview(data)[underscore + 1 :]


class _ArrayReader:
    """Reads the arrays of one piece: inline ``binary`` or raw ``appended``, as the file's header says."""

    def __init__(
        self, root: ElementTree.Element, appended: memoryview, name: str
    ) -> None:
        self.name = name
        self.appended = appended
        if root.get("compressor") is not None:
            raise ValueError(
                _refusal(name, f"is compressed ({root.get('compressor')})")
            )
        order = _BYTE_ORDERS.get(root.get("byte_order", ""))
        header = {"UInt32": "u4", "UInt64": "u8"}.get(root.get("header_type", "UInt32"))
        if order is None or header is None:
            raise ValueError(
                _refusal(
                    name,
                    f"has byte order {root.get('byte_order')!r} and header type "
                    f"{root.get('header_type', 'UInt32')!r}, not ones VTK defines",
                )
            )
        self.order = order
        self.header = np.dtype(order + header)

    def values(self, item: ElementTree.Element, components: int = 1) -> np.ndarray:
        """The values of ``item``, flat, or one row per tuple when ``components`` is above 1."""
        kind = _VALUE_TYPES.get(item.get("type", ""))
        if kind is None:
            raise ValueError(
                _refusal(
                    self.name,
                    f"array {item.get('Name')!r} has type {item.get('type')!r}",
                )
            )
        encoding = item.get("format")
        if encoding == "appended":
            raw = self._appended(item)
        elif encoding == "binary":
            raw = self._inline(item)
        else:
            raise ValueError(
                _refusal(
                    self.name,
                    f"array {item.get('Name')!r} is {encoding!r}, not binary or appended",
                )
            )
        dtype = np.dtype(self.order + kind)
        if len(raw) % dtype.itemsize:
            raise ValueError(
                _refusal(
                    self.name,
                    f"array {item.get('Name')!r} holds {len(raw)} bytes, no whole number of {item.get('type')}",
                )
            )
        values = np.frombuffer(raw, dtype=dtype)
        return values.reshape(-1, components) if components > 1 else values

    def _appended(self, item: ElementTree.Element) -> bytes:
        """The bytes of a raw appended array: a byte count at its offset, then that many bytes."""
        offset = int(item.get("offset", "-1"))
        size = self.header.itemsize
        if offset < 0 or offset + size > len(self.appended):
            raise ValueError(
                _refusal(
                    self.name,
                    f"array {item.get('Name')!r} starts at offset {offset}, beyond the appended data",
                )
            )
        count = int(
            np.frombuffer(self.appended[offset : offset + size], self.header)[0]
        )
        raw = bytes(self.appended[offset + size : offset + size + count])
        if len(raw) != count:
            raise ValueError(
                _refusal(
                    self.name,
                    f"array {item.get('Name')!r} declares {count} bytes and the file holds {len(raw)}",
                )
            )
        return raw

    def _inline(self, item: ElementTree.Element) -> bytes:
        """The bytes of an inline binary array, MFEM's encoding: the base64 of its byte count, then of its bytes."""
        text = "".join((item.text or "").split())
        header_chars = 4 * math.ceil(self.header.itemsize / 3)
        try:
            count = int(
                np.frombuffer(
                    base64.b64decode(text[:header_chars])[: self.header.itemsize],
                    self.header,
                )[0]
            )
            raw = base64.b64decode(text[header_chars:])
        except (ValueError, IndexError) as error:
            raise ValueError(
                _refusal(
                    self.name, f"array {item.get('Name')!r} is not base64: {error}"
                )
            ) from error
        if len(raw) != count:
            raise ValueError(
                _refusal(
                    self.name,
                    f"array {item.get('Name')!r} declares {count} bytes and encodes {len(raw)}",
                )
            )
        return raw


def _check_counts(piece: FieldPiece, element: ElementTree.Element, name: str) -> None:
    """Refuse a piece whose arrays disagree with its declared counts or whose cells name nodes it lacks."""
    points = int(element.get("NumberOfPoints", "-1"))
    cells = int(element.get("NumberOfCells", "-1"))
    sizes = {
        "points": len(piece.points),
        "offsets": len(piece.offsets),
        "types": len(piece.cell_types),
        "attribute": len(piece.attributes),
        **{field: len(values) for field, values in piece.point_fields.items()},
    }
    expected = {
        "points": points,
        "offsets": cells,
        "types": cells,
        "attribute": cells,
        **dict.fromkeys(piece.point_fields, points),
    }
    ends = np.concatenate([[0], piece.offsets])
    if (
        sizes != expected
        or np.any(np.diff(ends) <= 0)
        or (len(piece.offsets) and piece.offsets[-1] != len(piece.connectivity))
        or (
            len(piece.connectivity)
            and (piece.connectivity.min() < 0 or piece.connectivity.max() >= points)
        )
    ):
        raise ValueError(
            _refusal(
                name,
                f"declares {points} points and {cells} cells; its arrays hold {sizes}, or its cells name "
                "nodes it does not have",
            )
        )


def _refusal(name: str, problem: str) -> str:
    """The refusal of field file ``name``, which only fetching the returned run again changes."""
    return Declared(f"field file {name}", RETURNED_RUN_FOLDER).refusal(problem)
