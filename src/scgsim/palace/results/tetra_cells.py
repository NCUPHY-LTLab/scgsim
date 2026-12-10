"""Exact integrals and point values of fields on a grid of straight Lagrange tetrahedra.

Palace writes a field at the nodes of a Lagrange tetrahedron of order L for each cell (``VTK_TETRA`` for L = 1,
``VTK_LAGRANGE_TETRAHEDRON`` above), the nodes on the cell's lattice of order L, with L the order p of the
solve.  On a straight (affine) cell the fields Palace solves for are polynomials of degree at most L: an
Electrostatic E = −∇V of an order-p potential has degree p − 1, an Eigenmode E of the order-p Nédélec space
degree p.  So the order-L interpolant through the node values is the field itself, and two things are exact.

The integral of a product: it has degree at most 2L, and the cell's Lagrange mass matrix integrates it::

    ∫_cell a · b̄ dV = |det J| Σ_ij a_i M_ij b̄_j        M_ij = ∫ φ_i φ_j over the reference tetrahedron

with J the cell's affine map from the reference tetrahedron (corners (0,0,0), (1,0,0), (0,1,0), (0,0,1)).

The value at a point: the cell holding the point is found from the point's barycentric coordinates, and the
field there is Σ φ_i(ξ) a_i, with ξ the point in the reference tetrahedron.  A point is in a cell when it is
no farther outside any face than the Float32 rounding of the cell's coordinates; a point on a face two or more
cells share is in each of them, and is given to none (``LocatedPoints``): the field may jump across that face,
so no one side's value, and no average, is the field there.

The values themselves are Palace's Float32 numbers, so the integral and the value are exact for them and no
more exact than they.  A cell that is not a tetrahedron, or whose nodes are not at their lattice points of a
straight cell to within the rounding of Float32 coordinates (a curved cell of a higher-order geometry), is
refused: neither rule is exact on it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import numpy as np

from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared

_TETRA_TYPES = {10, 71}
"""``VTK_TETRA`` and ``VTK_LAGRANGE_TETRAHEDRON``."""

_ROUNDING = 32 * float(np.finfo(np.float32).eps)
"""How far a node may sit from its lattice point, per unit of the cell's largest coordinate: Float32 rounding."""

_ON_FACE = 4 * float(np.finfo(np.float32).eps)
"""How far outside a face a point may be and still be in the cell, per unit of the cell's largest coordinate."""

_POINTS_PER_SEARCH = 64
"""Points located together: each batch is tested against the cells whose boxes meet the batch's box."""


@dataclass(frozen=True, eq=False)
class LocatedPoints:
    """Where each of N points lies in a grid of cells.

    ``holding[k]`` is the number of cells point k is in: 0 outside the grid, 1 inside one cell, 2 or more on a
    face, edge or corner shared by that many.  ``cell[k]`` is the one cell holding point k, -1 when ``holding``
    is not 1; ``local[k]`` is the point in that cell's reference tetrahedron, NaN when there is no one cell.
    """

    cell: np.ndarray
    holding: np.ndarray
    local: np.ndarray


@dataclass(frozen=True, eq=False)
class TetraCells:
    """The straight Lagrange tetrahedra of a grid, with what their exact integrals and point values need.

    ``node_index[c]`` are the points of cell c in one node order every cell shares; ``volume_factor_m3[c]`` is
    |det J| of cell c in m³, six times its volume; ``mass`` is the reference mass matrix in that node order.
    ``exponents`` and ``coefficients`` are the Lagrange basis in that order: node n's basis function is
    Σ_m ξ^exponents[m] coefficients[m, n].  ``origin[c]`` is cell c's first corner and ``inverse_jacobian[c]``
    maps a point minus it to the reference tetrahedron, in the grid's length unit; ``face_gradient[c, i]`` is
    |∇λᵢ| of the barycentric coordinate λᵢ that is 1 at corner i, so λᵢ / |∇λᵢ| is the distance from the
    face opposite corner i; ``tolerance[c]`` is how far outside a face a point may be and still be in the cell;
    ``lower`` and ``upper`` bound each cell's box, widened by it.
    """

    node_index: np.ndarray
    volume_factor_m3: np.ndarray
    mass: np.ndarray
    exponents: np.ndarray
    coefficients: np.ndarray
    origin: np.ndarray
    inverse_jacobian: np.ndarray
    face_gradient: np.ndarray
    tolerance: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def cell_products(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """∫ first · conj(second) dV over each cell, in m³ times the fields' units.

        ``first`` and ``second`` hold one row per point and one column per component.
        """
        a = first[self.node_index]
        b = np.conj(second[self.node_index])
        return self.volume_factor_m3 * np.einsum(
            "cik,ij,cjk->c", a, self.mass, b, optimize=True
        )

    def locate(self, points: np.ndarray) -> LocatedPoints:
        """The cells holding each of ``points``, one row per point, in the grid's length unit."""
        count = len(points)
        cell = np.full(count, -1, dtype=np.int64)
        holding = np.zeros(count, dtype=np.int64)
        local = np.full((count, 3), np.nan)
        for start in range(0, count, _POINTS_PER_SEARCH):
            batch = points[start : start + _POINTS_PER_SEARCH]
            pairs, cells, reference = self._holding_pairs(batch)
            counts = np.bincount(pairs, minlength=len(batch))
            holding[start : start + len(batch)] = counts
            single = counts[pairs] == 1
            cell[start + pairs[single]] = cells[single]
            local[start + pairs[single]] = reference[single]
        return LocatedPoints(cell=cell, holding=holding, local=local)

    def values_at(self, field: np.ndarray, located: LocatedPoints) -> np.ndarray:
        """``field`` (one row per grid point) at each located point; NaN where no one cell holds the point."""
        values = np.full((len(located.cell), field.shape[1]), np.nan, dtype=field.dtype)
        found = located.cell >= 0
        if not np.any(found):
            return values
        monomials = np.prod(
            located.local[found][:, None, :] ** self.exponents[None, :, :], axis=2
        )
        basis = monomials @ self.coefficients
        nodes = field[self.node_index[located.cell[found]]]
        values[found] = np.einsum("pn,pnk->pk", basis, nodes)
        return values

    def _holding_pairs(
        self, batch: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Each (point, cell) of ``batch`` whose cell holds the point, and the point in that cell's reference.

        Only cells whose widened box meets the batch's box are tested, then only pairs whose box holds the point.
        """
        near = np.flatnonzero(
            np.all(self.lower <= batch.max(axis=0), axis=1)
            & np.all(self.upper >= batch.min(axis=0), axis=1)
        )
        boxed = np.all(
            (batch[:, None, :] >= self.lower[near][None])
            & (batch[:, None, :] <= self.upper[near][None]),
            axis=2,
        )
        pairs, which = np.nonzero(boxed)
        cells = near[which]
        reference = np.einsum(
            "cij,cj->ci",
            self.inverse_jacobian[cells],
            batch[pairs] - self.origin[cells],
        )
        barycentric = np.column_stack([1.0 - reference.sum(axis=1), reference])
        distance = barycentric / self.face_gradient[cells]
        inside = np.all(distance >= -self.tolerance[cells][:, None], axis=1)
        return pairs[inside], cells[inside], reference[inside]


def tetra_cells(  # noqa: PLR0913 -- the grid's arrays, its unit and who reads it
    points: np.ndarray,
    connectivity: np.ndarray,
    offsets: np.ndarray,
    cell_types: np.ndarray,
    length_unit_m: float,
    where: str,
) -> TetraCells:
    """The cells of a grid of VTK cells, whose ``points`` are in units of ``length_unit_m`` metres.

    ``where`` names the grid for the refusals.

    Raises:
        ValueError: a cell is not a tetrahedron, the cells have different numbers of nodes or node orders, or
            a cell is degenerate or not straight.
    """
    counts = np.diff(np.concatenate([[0], offsets]))
    if not len(counts) or len(set(counts.tolist())) != 1:
        raise ValueError(
            _refusal(where, f"has cells of {sorted(set(counts.tolist()))} nodes")
        )
    types = sorted(set(cell_types.tolist()))
    order = _lattice_order(int(counts[0]))
    if not set(types) <= _TETRA_TYPES or order is None:
        raise ValueError(
            _refusal(
                where,
                f"has cells of VTK types {types} with {int(counts[0])} nodes; only Lagrange tetrahedra "
                "are integrated",
            )
        )
    node_index = connectivity.reshape(len(counts), -1)
    nodes = points[node_index]
    corners = nodes[:, :4]
    jacobian = np.stack([corners[:, k] - corners[:, 0] for k in (1, 2, 3)], axis=-1)
    determinant = np.linalg.det(jacobian)
    if np.any(determinant == 0.0):
        raise ValueError(_refusal(where, "has a degenerate cell of zero volume"))
    inverse = np.linalg.inv(jacobian)
    local = np.einsum("cij,cnj->cni", inverse, nodes - corners[:, :1])
    lattice = np.rint(local * order).astype(np.int64)
    _check_lattice(nodes, corners, jacobian, lattice, order, where)
    exponents, coefficients = _lagrange_basis(lattice[0], order)
    gradients = np.concatenate([-inverse.sum(axis=1)[:, None, :], inverse], axis=1)
    tolerance = _ON_FACE * np.abs(corners).max(axis=(1, 2))
    return TetraCells(
        node_index=node_index,
        volume_factor_m3=np.abs(determinant) * length_unit_m**3,
        mass=_reference_mass(exponents, coefficients),
        exponents=exponents,
        coefficients=coefficients,
        origin=corners[:, 0],
        inverse_jacobian=inverse,
        face_gradient=np.linalg.norm(gradients, axis=2),
        tolerance=tolerance,
        lower=corners.min(axis=1) - tolerance[:, None],
        upper=corners.max(axis=1) + tolerance[:, None],
    )


def _lattice_order(nodes: int) -> int | None:
    """The order L of a Lagrange tetrahedron of ``nodes`` nodes, (L + 1)(L + 2)(L + 3) / 6; None for none."""
    return next(
        (
            order
            for order in range(1, 16)
            if (order + 1) * (order + 2) * (order + 3) // 6 == nodes
        ),
        None,
    )


def _check_lattice(  # noqa: PLR0913 -- the cells' nodes and the lattice they are checked against
    nodes: np.ndarray,
    corners: np.ndarray,
    jacobian: np.ndarray,
    lattice: np.ndarray,
    order: int,
    where: str,
) -> None:
    """Refuse cells whose nodes are not their lattice points, or whose node orders differ.

    Each node must lie at the point of a straight cell its lattice index names, to within the Float32 rounding
    of the cell's coordinates, and every cell must list its lattice points in the first cell's order.
    """
    straight = corners[:, :1] + np.einsum("cij,cnj->cni", jacobian, lattice / order)
    deviation = np.abs(nodes - straight).max(axis=(1, 2))
    scale = np.abs(nodes).max(axis=(1, 2)) + np.abs(jacobian).max(axis=(1, 2))
    curved = np.flatnonzero(deviation > _ROUNDING * scale)
    if len(curved):
        raise ValueError(
            _refusal(
                where,
                f"has {len(curved)} cells whose nodes are not at the lattice points of a straight cell, the "
                f"first cell {int(curved[0])} by {float(deviation[curved[0]]):.3g} model units: a curved "
                "cell is not integrated exactly",
            )
        )
    first = lattice[0]
    full = {
        (i, j, k)
        for i, j, k in product(range(order + 1), repeat=3)
        if i + j + k <= order
    }
    if {tuple(row) for row in first.tolist()} != full or len(full) != len(first):
        raise ValueError(
            _refusal(
                where,
                f"has a first cell whose nodes are not a lattice of order {order}",
            )
        )
    different = np.flatnonzero(np.any(lattice != first, axis=(1, 2)))
    if len(different):
        raise ValueError(
            _refusal(
                where,
                f"has {len(different)} cells whose nodes are in another order than the first cell's; "
                f"first {int(different[0])}",
            )
        )


def _lagrange_basis(lattice: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    """The Lagrange basis on ``lattice`` / ``order`` of the reference tetrahedron: its monomials and coefficients.

    The basis is the monomials x^a y^b z^c, a + b + c ≤ L, combined to be 1 at one node and 0 at the others:
    the coefficients are the inverse of the monomials' values at the nodes.
    """
    exponents = np.array(
        sorted(
            (a, b, c)
            for a, b, c in product(range(order + 1), repeat=3)
            if a + b + c <= order
        )
    )
    nodes = lattice / order
    values = np.prod(nodes[:, None, :] ** exponents[None, :, :], axis=2)
    return exponents, np.linalg.inv(values)


def _reference_mass(exponents: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """The mass matrix of the Lagrange basis over the reference tetrahedron, in the basis's node order.

    A product of monomials integrates exactly over the reference tetrahedron to a! b! c! / (a + b + c + 3)!.
    """
    monomial_products = np.array(
        [
            [
                math.factorial(a1 + a2)
                * math.factorial(b1 + b2)
                * math.factorial(c1 + c2)
                / math.factorial(a1 + a2 + b1 + b2 + c1 + c2 + 3)
                for a2, b2, c2 in exponents.tolist()
            ]
            for a1, b1, c1 in exponents.tolist()
        ]
    )
    return coefficients.T @ monomial_products @ coefficients


def _refusal(where: str, problem: str) -> str:
    """The refusal of a field grid that cannot be integrated or evaluated exactly."""
    return Declared(f"the field grid of {where}", RETURNED_RUN_FOLDER).refusal(problem)
