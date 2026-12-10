"""Exact integrals of products of point fields over a grid of straight Lagrange tetrahedra.

Palace writes a field at the nodes of a Lagrange tetrahedron of order L for each cell (``VTK_TETRA`` for L = 1,
``VTK_LAGRANGE_TETRAHEDRON`` above), the nodes on the cell's lattice of order L, with L the order p of the
solve.  On a straight (affine) cell, E = −∇V of an order-p potential is a polynomial of degree p − 1, so the
order-L interpolant through those node values is E itself; the product of two such fields has degree at most
2L, and the cell's Lagrange mass matrix integrates it exactly::

    ∫_cell a · b̄ dV = |det J| Σ_ij a_i M_ij b̄_j        M_ij = ∫ φ_i φ_j over the reference tetrahedron

with J the cell's affine map from the reference tetrahedron (corners (0,0,0), (1,0,0), (0,1,0), (0,0,1)).  The
values themselves are Palace's Float32 numbers, so the integral is exact for them and no more exact than they.

A cell that is not a tetrahedron, or whose nodes are not at their lattice points of a straight cell to within
the rounding of Float32 coordinates (a curved cell of a higher-order geometry), is refused: neither is
integrated exactly by this rule.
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


@dataclass(frozen=True, eq=False)
class TetraIntegrals:
    """The exact integral, cell by cell, of a product of two point fields over straight Lagrange tetrahedra.

    ``node_index[c]`` are the points of cell c in one node order every cell shares; ``volume_factor_m3[c]`` is
    |det J| of cell c in m³, six times its volume; ``mass`` is the reference mass matrix in that node order.
    """

    node_index: np.ndarray
    volume_factor_m3: np.ndarray
    mass: np.ndarray

    def cell_products(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        """∫ first · conj(second) dV over each cell, in m³ times the fields' units.

        ``first`` and ``second`` hold one row per point and one column per component.
        """
        a = first[self.node_index]
        b = np.conj(second[self.node_index])
        return self.volume_factor_m3 * np.einsum(
            "cik,ij,cjk->c", a, self.mass, b, optimize=True
        )


def tetra_integrals(  # noqa: PLR0913 -- the grid's arrays, its unit and who reads it
    points: np.ndarray,
    connectivity: np.ndarray,
    offsets: np.ndarray,
    cell_types: np.ndarray,
    length_unit_m: float,
    where: str,
) -> TetraIntegrals:
    """The integrals over a grid of VTK cells, whose ``points`` are in units of ``length_unit_m`` metres.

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
    local = np.einsum("cij,cnj->cni", np.linalg.inv(jacobian), nodes - corners[:, :1])
    lattice = np.rint(local * order).astype(np.int64)
    _check_lattice(nodes, corners, jacobian, lattice, order, where)
    return TetraIntegrals(
        node_index=node_index,
        volume_factor_m3=np.abs(determinant) * length_unit_m**3,
        mass=_reference_mass(lattice[0], order),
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


def _reference_mass(lattice: np.ndarray, order: int) -> np.ndarray:
    """The mass matrix of the Lagrange basis on ``lattice`` / ``order`` over the reference tetrahedron.

    The basis is the monomials x^a y^b z^c, a + b + c ≤ L, combined to be 1 at one node and 0 at the others
    (the inverse of their values at the nodes); a product of monomials integrates exactly over the reference
    tetrahedron to a! b! c! / (a + b + c + 3)!.
    """
    exponents = sorted(
        (a, b, c)
        for a, b, c in product(range(order + 1), repeat=3)
        if a + b + c <= order
    )
    nodes = lattice / order
    values = np.array(
        [[x**a * y**b * z**c for a, b, c in exponents] for x, y, z in nodes.tolist()]
    )
    coefficients = np.linalg.inv(values)
    monomial_products = np.array(
        [
            [
                math.factorial(a1 + a2)
                * math.factorial(b1 + b2)
                * math.factorial(c1 + c2)
                / math.factorial(a1 + a2 + b1 + b2 + c1 + c2 + 3)
                for a2, b2, c2 in exponents
            ]
            for a1, b1, c1 in exponents
        ]
    )
    return coefficients.T @ monomial_products @ coefficients


def _refusal(where: str, problem: str) -> str:
    """The refusal of a field grid that cannot be integrated exactly."""
    return Declared(f"the field grid of {where}", RETURNED_RUN_FOLDER).refusal(problem)
