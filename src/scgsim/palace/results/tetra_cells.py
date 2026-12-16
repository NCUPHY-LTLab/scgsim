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
more exact than they.

Every cell lists its nodes in one order, read from the grid's best-shaped cell: there rounding each node's
reference coordinates times L finds its lattice point, because J⁻¹ magnifies the Float32 rounding of the
coordinates least.  On a flat cell AMR made it magnifies that rounding most, and rounding there can land on
the wrong lattice point, so no other cell's order is read from its own coordinates.  Each cell's nodes are
checked against the points that one order names on the straight cell its corners span.  A cell that is not
a tetrahedron, or whose nodes are not at those points to within the rounding of Float32 coordinates (a curved
cell of a higher-order geometry, or one listing its nodes in another order), is refused: neither rule is exact
on it.  A straight cell passes however flat.

Only a cell so flat that two of its lattice points are closer than that rounding cannot show its node order:
its nodes are within the rounding of their points in either order.  Its volume is then nearly zero for its
size, at most L/6 times the rounding times its longest edge squared, and a wrong order would put each value at
a point no farther from where it was taken than the rounding every node is allowed, so the cell's share of an
integral moves by no more than that rounding already allows.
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

_CORNER_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
"""The six edges of a tetrahedron, by the corners they join."""

_CELLS_NAMED = 5
"""How many refused cells a refusal names, each with its deviation and tolerance."""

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
        ValueError: a cell is not a tetrahedron, the cells have different numbers of nodes, a cell is
            degenerate, the best-shaped cell's nodes are not a lattice of order L, or a cell's nodes are not at
            the lattice points of a straight cell in the grid's node order (a curved cell, or one listing its
            nodes in another order).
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
    best_cell = _best_shaped_cell(corners, determinant)
    lattice = _grid_lattice(best_cell, nodes, inverse, order, where)
    _check_straight(nodes, jacobian, lattice / order, best_cell, where)
    exponents, coefficients = _lagrange_basis(lattice, order)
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


def _best_shaped_cell(corners: np.ndarray, determinant: np.ndarray) -> int:
    """The cell of largest |det J| / (longest edge)³, where J⁻¹ magnifies rounding least for the cell's size.

    The measure is 0 for a flat cell and largest for a regular one, whatever the cell's size.
    """
    longest = np.max(
        [
            np.linalg.norm(corners[:, b] - corners[:, a], axis=1)
            for a, b in _CORNER_PAIRS
        ],
        axis=0,
    )
    return int(np.argmax(np.abs(determinant) / longest**3))


def _grid_lattice(
    best_cell: int, nodes: np.ndarray, inverse: np.ndarray, order: int, where: str
) -> np.ndarray:
    """The lattice point (i, j, k) of each node in the grid's node order, read from cell ``best_cell``.

    A node at reference coordinates ξ is at lattice point rint(L ξ); the points must be the whole lattice of
    order L, each once.
    """
    local = (nodes[best_cell] - nodes[best_cell, 0]) @ inverse[best_cell].T
    lattice = np.rint(local * order).astype(np.int64)
    full = {
        (i, j, k)
        for i, j, k in product(range(order + 1), repeat=3)
        if i + j + k <= order
    }
    if {tuple(row) for row in lattice.tolist()} != full:
        raise ValueError(
            _refusal(
                where,
                f"has its best-shaped cell {best_cell}, whose node order every cell is read in, with nodes "
                f"that are not a lattice of order {order}",
            )
        )
    return lattice


def _check_straight(
    nodes: np.ndarray,
    jacobian: np.ndarray,
    lattice_points: np.ndarray,
    best_cell: int,
    where: str,
) -> None:
    """Refuse cells whose nodes are not at the lattice points of a straight cell in the grid's node order.

    Node n of cell c must lie at corner 0 + J ``lattice_points[n]``, the reference coordinates of its lattice
    point, to within the Float32 rounding of the cell's coordinates.  A curved cell's nodes are off those
    points, and so are those of a cell listing its nodes in another order, by the distance between the
    lattice points it swaps.
    """
    straight = nodes[:, :1] + np.einsum("cij,nj->cni", jacobian, lattice_points)
    deviation = np.abs(nodes - straight).max(axis=(1, 2))
    tolerance = _ROUNDING * (
        np.abs(nodes).max(axis=(1, 2)) + np.abs(jacobian).max(axis=(1, 2))
    )
    refused = np.flatnonzero(deviation > tolerance)
    if not len(refused):
        return
    named = ", ".join(
        f"cell {int(cell)} by {float(deviation[cell]):.3g} (tolerance {float(tolerance[cell]):.3g})"
        for cell in refused[:_CELLS_NAMED]
    )
    more = (
        f" and {len(refused) - _CELLS_NAMED} more"
        if len(refused) > _CELLS_NAMED
        else ""
    )
    raise ValueError(
        _refusal(
            where,
            f"has {len(refused)} cells whose nodes are not at the lattice points of a straight cell in the "
            f"node order of its best-shaped cell {best_cell}: {named}{more}, in model units; a curved cell, "
            "or one listing its nodes in another order, is not integrated exactly",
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
