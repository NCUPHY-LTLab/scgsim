"""Synthetic ParaView field files in the layout and encodings Palace 0.18.1 writes, for the field-basis tests.

Every file here is synthetic: written by these helpers, not by Palace, and its fields say nothing about
physics.  They follow what Palace 0.18.1 writes (``CeedParaViewDataCollection``, MFEM's ``Mesh::PrintVTU``):
``paraview/<collection>/<collection>.pvd``, ``Cycle<NNNNNN>/data.pvtu`` and one ``proc<RRRRRR>.vtu`` per rank;
the grid as inline base64 arrays (the byte count and the bytes each encoded on its own), the point fields as
raw appended arrays after ``_``, Float32 values, each cell with nodes of its own on its order-2 Lagrange
lattice in VTK's node order.  The final cycle holds the cell array ``Rank`` and no point field.

The grid is three straight order-2 tetrahedra on two ranks, at coordinates Float32 holds exactly.  Terminal
``k``'s potential per volt is a quadratic, so its field per volt is linear in x and its energy integrals have the
closed form ``linear_product`` gives.  An Eigenmode run's collections (``write_mode_collections``) hold each
mode's complex field as ``E_real`` and ``E_imag``, with ``B_real`` and ``B_imag`` beside them as Palace writes
them, on the same grid.
"""

from __future__ import annotations

import base64
import struct
from collections.abc import Callable
from pathlib import Path

import numpy as np

# The corners of each cell, by rank, in model units.
CELLS = (
    (
        ((0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 3.0)),
        ((4.0, 0.0, 0.0), (4.0, 2.0, 0.0), (0.0, 2.0, 0.0), (4.0, 0.0, 3.0)),
    ),
    (((1.0, 1.0, 1.0), (5.0, 1.0, 1.0), (1.0, 5.0, 1.0), (1.0, 1.0, 6.0)),),
)
# VTK's order-2 tetrahedron after its corners: the middle of edges 0-1, 1-2, 2-0, 0-3, 1-3, 2-3.
_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))


def cell_nodes(corners) -> np.ndarray:
    """The 10 nodes of a straight order-2 tetrahedron in VTK's order."""
    corner = np.array(corners, dtype=float)
    return np.vstack([corner, [(corner[a] + corner[b]) / 2 for a, b in _EDGES]])


def potential(terminal: int, points: np.ndarray) -> np.ndarray:
    """The synthetic potential per volt of terminal ``terminal`` (1, 2, ...): a quadratic in x."""
    gradient, hessian = _coefficients(terminal)
    return (
        0.5
        - points @ gradient
        - 0.5 * np.einsum("ni,ij,nj->n", points, hessian, points)
    )


def field(terminal: int, points: np.ndarray) -> np.ndarray:
    """The field per volt of terminal ``terminal``, −∇ of ``potential``: g + H x."""
    gradient, hessian = _coefficients(terminal)
    return gradient + points @ hessian.T


def _coefficients(terminal: int) -> tuple[np.ndarray, np.ndarray]:
    gradient = np.array([1.0, -2.0, 0.5]) * terminal + np.array([0.0, 0.25, -1.0])
    hessian = np.array([[0.5, 0.25, 0.0], [0.25, -1.0, 0.125], [0.0, 0.125, 0.75]])
    return gradient, hessian * (terminal - 1.5)


def linear_product(corners, first, second) -> float:
    """∫ first · second over a tetrahedron, for fields linear in x, from their corner values (model units³).

    For linear functions on a tetrahedron ∫ λᵢ λⱼ = vol (1 + δᵢⱼ) / 20, so
    ∫ f g = vol / 20 (Σ fᵢ gᵢ + Σ fᵢ Σ gⱼ), summed here over the three components.
    """
    corner = np.array(corners, dtype=float)
    volume = abs(np.linalg.det((corner[1:] - corner[0]).T)) / 6.0
    f, g = first(corner), second(corner)
    return float(
        volume / 20.0 * (np.sum(f * g) + np.sum(f.sum(axis=0) * g.sum(axis=0)))
    )


def write_collections(  # noqa: PLR0913 -- one output folder's collections, each part independent
    folder: Path,
    terminals: dict[int, float],
    attributes: tuple[int, int],
    *,
    scale: float = 1.0,
    skip: tuple[int, ...] = (),
    final: bool = True,
) -> None:
    """Write ``paraview/electrostatic`` and ``paraview/electrostatic_boundary`` into output folder ``folder``.

    ``terminals`` maps each terminal ``Index`` to its excitation voltage V_inc; its cycle holds ``scale`` times
    V_inc times its field per volt.  Cells of rank 0 have the first of ``attributes``, of rank 1 the second.
    ``skip`` leaves out the cycles of those terminals; ``final`` writes the final cycle after the last.
    """
    root = folder / "paraview"
    for collection in ("electrostatic", "electrostatic_boundary"):
        datasets = []
        last = 0
        for step, (index, excitation) in enumerate(sorted(terminals.items())):
            if index in skip:
                continue
            values = scale * excitation
            _write_cycle(
                root / collection / f"Cycle{index:06d}",
                attributes,
                {
                    "E": lambda points, k=index, v=values: v * field(k, points),
                    "V": lambda points, k=index, v=values: (
                        v * potential(k, points)[:, None]
                    ),
                },
            )
            datasets.append((str(step), f"Cycle{index:06d}/data.pvtu"))
            last = index
        if final and collection == "electrostatic":
            _write_cycle(
                root / collection / f"Cycle{last + 1:06d}", attributes, {}, rank=True
            )
            datasets.append(("99", f"Cycle{last + 1:06d}/data.pvtu"))
        _write_pvd(root / collection / f"{collection}.pvd", datasets)


def write_mode_collections(
    folder: Path,
    modes: dict[int, Callable[[np.ndarray], np.ndarray]],
    attributes: tuple[int, int],
    *,
    skip: tuple[int, ...] = (),
) -> None:
    """Write ``paraview/eigenmode`` and ``paraview/eigenmode_boundary`` into output folder ``folder``.

    ``modes`` maps each mode number m to its complex field at given points; mode m is cycle m, at time m − 1,
    as Palace numbers them, and the final cycle follows the last.  ``skip`` leaves out those modes' cycles.
    """
    root = folder / "paraview"
    for collection in ("eigenmode", "eigenmode_boundary"):
        datasets = []
        last = 0
        for mode, make in sorted(modes.items()):
            if mode in skip:
                continue
            _write_cycle(
                root / collection / f"Cycle{mode:06d}",
                attributes,
                {
                    "E_real": lambda points, f=make: np.real(f(points)),
                    "E_imag": lambda points, f=make: np.imag(f(points)),
                    "B_real": lambda points: np.ones((len(points), 3)),
                    "B_imag": lambda points: np.zeros((len(points), 3)),
                },
            )
            datasets.append((str(mode - 1), f"Cycle{mode:06d}/data.pvtu"))
            last = mode
        if collection == "eigenmode":
            _write_cycle(
                root / collection / f"Cycle{last + 1:06d}", attributes, {}, rank=True
            )
            datasets.append(("99", f"Cycle{last + 1:06d}/data.pvtu"))
        _write_pvd(root / collection / f"{collection}.pvd", datasets)


def _write_cycle(folder: Path, attributes, fields, *, rank: bool = False) -> None:
    """One cycle: a piece per rank and the ``data.pvtu`` naming them, each point field with its components."""
    folder.mkdir(parents=True, exist_ok=True)
    components = {}
    for number, cells in enumerate(CELLS):
        points = np.vstack([cell_nodes(corners) for corners in cells])
        values = {name: make(points) for name, make in fields.items()}
        components = {name: np.shape(item)[1] for name, item in values.items()}
        write_piece(
            folder / f"proc{number:06d}.vtu",
            points,
            len(cells),
            np.full(len(cells), attributes[number], dtype=np.int32),
            values,
            rank=np.full(len(cells), number + 1.0) if rank else None,
        )
    point_arrays = "".join(
        f'<PDataArray type="Float32" Name="{name}" NumberOfComponents="{count}" format="binary" />\n'
        for name, count in components.items()
    )
    rank_array = (
        '<PDataArray type="Float32" Name="Rank" NumberOfComponents="1"  format="binary" />\n'
        if rank
        else ""
    )
    pieces = "".join(
        f'<Piece Source="proc{number:06d}.vtu"/>\n' for number in range(len(CELLS))
    )
    (folder / "data.pvtu").write_text(
        '<?xml version="1.0"?>\n'
        '<VTKFile type="PUnstructuredGrid" version ="2.2" byte_order="LittleEndian">\n'
        '<PUnstructuredGrid GhostLevel="0">\n'
        '<PPoints>\n\t<PDataArray type="Float32"  Name="Points" NumberOfComponents="3" format="binary"/>\n</PPoints>\n'
        '<PCells>\n\t<PDataArray type="Int32"  Name="connectivity" NumberOfComponents="1" format="binary"/>\n'
        '\t<PDataArray type="Int32"  Name="offsets"      NumberOfComponents="1" format="binary"/>\n'
        '\t<PDataArray type="UInt8"  Name="types"        NumberOfComponents="1" format="binary"/>\n</PCells>\n'
        f"<PPointData>\n{point_arrays}</PPointData>\n"
        '<PCellData>\n\t<PDataArray type="Int32" Name="attribute" NumberOfComponents="1" format="binary"/>\n'
        f"{rank_array}</PCellData>\n{pieces}</PUnstructuredGrid>\n</VTKFile>\n",
        encoding="utf-8",
    )


def write_piece(  # noqa: PLR0913 -- one piece's grid and arrays
    path: Path,
    points: np.ndarray,
    cells: int,
    attributes: np.ndarray,
    fields: dict[str, np.ndarray],
    *,
    rank: np.ndarray | None = None,
) -> None:
    """One piece of ``cells`` order-2 tetrahedra of 10 nodes each, in Palace 0.18.1's two encodings."""
    connectivity = np.arange(len(points), dtype=np.int32)
    offsets = np.arange(1, cells + 1, dtype=np.int32) * 10
    rank_xml = (
        f'<DataArray type="Float32" Name="Rank" NumberOfComponents="1" format="binary">\n{_inline(rank.astype("<f4"))}</DataArray>\n'
        if rank is not None
        else ""
    )
    headers, payload, offset = [], b"", 0
    for name, values in fields.items():
        data = np.asarray(values, dtype="<f4").tobytes()
        components = 1 if np.ndim(values) == 1 else np.shape(values)[1]
        headers.append(
            f'<DataArray type="Float32" Name="{name}" NumberOfComponents="{components}"  format="appended" offset="{offset}" />\n'
        )
        payload += struct.pack("<I", len(data)) + data
        offset += 4 + len(data)
    text = (
        '<VTKFile type="UnstructuredGrid" version="2.2" byte_order="LittleEndian">\n<UnstructuredGrid>\n'
        f'<Piece NumberOfPoints="{len(points)}" NumberOfCells="{cells}">\n'
        f'<Points>\n<DataArray type="Float32" NumberOfComponents="3" format="binary">\n{_inline(points.astype("<f4"))}</DataArray>\n</Points>\n'
        f'<Cells>\n<DataArray type="Int32" Name="connectivity" format="binary">\n{_inline(connectivity)}</DataArray>\n'
        f'<DataArray type="Int32" Name="offsets" format="binary">\n{_inline(offsets)}</DataArray>\n'
        f'<DataArray type="UInt8" Name="types" format="binary">\n{_inline(np.full(cells, 71, dtype=np.uint8))}</DataArray>\n</Cells>\n'
        f'<CellData Scalars="attribute">\n<DataArray type="Int32" Name="attribute" format="binary">\n{_inline(attributes.astype("<i4"))}</DataArray>\n'
        f"{rank_xml}</CellData>\n<PointData >\n{''.join(headers)}</PointData>\n</Piece>\n</UnstructuredGrid>\n"
    )
    appended = (
        b'<AppendedData encoding="raw">\n_' + payload + b"\n</AppendedData>\n"
        if fields
        else b""
    )
    path.write_bytes(text.encode() + appended + b"</VTKFile>\n")


def _inline(values: np.ndarray) -> str:
    """MFEM's inline binary array: the base64 of its UInt32 byte count, then the base64 of its bytes."""
    data = values.tobytes()
    return (
        base64.b64encode(struct.pack("<I", len(data))).decode()
        + base64.b64encode(data).decode()
        + "\n"
    )


def _write_pvd(path: Path, datasets: list[tuple[str, str]]) -> None:
    """The collection file: one DataSet per cycle, in the order written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<?xml version="1.0"?>\n<VTKFile type="Collection" version="2.2" byte_order="LittleEndian">\n<Collection>\n'
        + "".join(
            f'<DataSet timestep="{time}" group="" part="0" file="{file}" name="mesh"/>\n'
            for time, file in datasets
        )
        + "</Collection>\n</VTKFile>\n",
        encoding="utf-8",
    )
