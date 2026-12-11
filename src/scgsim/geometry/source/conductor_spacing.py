"""The narrowest width and gap of each conductor of a prepared layout, measured exactly on the model grid.

The Surface-EPR edge correction (``scgsim.semantics.surface_correction``) multiplies a strip by a factor computed on
a 2D cross-section, and Wang et al. 2015 drew theirs with pads and gaps of at least 10 µm.  The correction report
flags a unit whose conductor is narrower, or whose gap is smaller, from the two lengths ``conductor_spacing``
measures for every conductor Entity of a prepared ``GeometryBuildInput``:

- the **narrowest width w**: the smallest distance between two edges of the conductor's own outline that lie
  opposite each other across its metal;
- the **narrowest gap g**: the smallest distance between one of its gap edges and an edge of another conductor
  on the same level, the two lying opposite each other across bare substrate.

Two edges lie *opposite* each other across a region when they are not neighbours on an outline (they share no
vertex), run against each other at less than 90° (with the region on the left of each, the dot product of their
directions is negative), and a part of one, of some length, lies straight across the region from the other: the
foot of each of its points on the other's line falls on the other edge.  Their distance is the shortest such
perpendicular, from either edge to the other (the projection metric of a design-rule check).  So a corner, where
two edges meet or turn away from each other, never reads as narrow, whatever its angle: a 45° cut corner or a
polygon that approximates an arc reads the distance between its opposite sides, and two corners that only meet
diagonally make no gap.  A tip pointing at a side does count, since the edges at the tip lie straight across
from that side.

A *gap edge* is an edge, or the part of one, along which no other conductor of the level touches it: where two
conductors meet along a common edge (a lead drawn as an Entity of its own against a pad), the common part
borders metal, not substrate.  A hole or slot inside one conductor is no gap, since both sides are the same
conductor's metal; it can still make the conductor's width narrow.  A *level* is the conductors whose metal
starts at the same height.

Worked examples, with the conductors on one level:

- a 7 µm line with a ground plane 6 µm from each side: the line's w is 7 µm (its two long sides), its g 6 µm;
- a 200 µm square pad in a 30 µm gap to the ground around it: w 200 µm and g 30 µm; at each corner two sides meet
  at 90°, which does not count, and the corners of the pad and of the ground's opening, 30√2 µm apart, lie
  opposite no side;
- the same pad with a 2 µm-wide, 20 µm-long lead drawn as part of its outline: w 2 µm, the lead's two sides.

Every length is decided on the model grid in exact arithmetic: coordinates are integer grid steps and a squared
distance is a fraction, so a gap of exactly 10 µm is 10 µm.  A spatial index (shapely's ``STRtree``, in floating
point) only proposes the pairs of edges near enough to matter, searching outward by doubling radii, and floating
point only ranks the proposed pairs; neither decides a length.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np

from scgsim.geometry.exact.footprints import conductor_loops, lattice_ring
from scgsim.geometry.exact.grid import Grid, declared_grid, exact_z
from scgsim.geometry.exact.plane import Point, Ring, ring_twice_area
from scgsim.geometry.models.input import GeometryBuildInput, SemanticEntitySpec

_FIRST_RADIUS_UM = 10.0
"""The first search radius: the pairs within it are examined first, and the radius doubles until each conductor
has its narrowest pair or the radius spans the level.  It sets how much work the search does, never a length."""

# The two regions a pair of edges can lie opposite each other across: the conductor's metal (on the left of each
# edge, as the outlines are oriented) or the bare substrate (on the right).
_ACROSS_METAL = 1
_ACROSS_SUBSTRATE = -1


class ConductorSpacing(NamedTuple):
    """The narrowest width and gap of one conductor, in µm.

    ``width_um`` is None when no two edges of its outline lie opposite each other (a triangle has none), and
    ``gap_um`` when no edge of another conductor of its level lies opposite one of its gap edges.
    """

    width_um: float | None
    gap_um: float | None


def conductor_spacing(build_input: GeometryBuildInput) -> dict[str, ConductorSpacing]:
    """The narrowest width and gap of each conductor Entity of ``build_input``, by Entity, level by level.

    Raises:
        InputError: the input declares no model grid, or a conductor's outline is off it.
    """
    grid = declared_grid(build_input)
    spacing: dict[str, ConductorSpacing] = {}
    for entities in _levels(build_input):
        outlines = _outline_edges(entities, build_input, grid)
        gap_edges = _gap_edges(outlines)
        widths = _narrowest(outlines, _ACROSS_METAL, grid)
        gaps = _narrowest(gap_edges, _ACROSS_SUBSTRATE, grid)
        for owner, entity in enumerate(entities):
            spacing[entity.semantic_id] = ConductorSpacing(
                width_um=_length_um(widths.get(owner), grid),
                gap_um=_length_um(gaps.get(owner), grid),
            )
    return spacing


@dataclass(frozen=True)
class _Edges:
    """Directed edges with their conductor on the left: integer grid coordinates and the owning conductor.

    ``start`` and ``end`` are ``(n, 2)`` integer arrays, ``owner`` the index of each edge's conductor on its
    level.
    """

    start: np.ndarray
    end: np.ndarray
    owner: np.ndarray

    @classmethod
    def of(cls, edges: Sequence[tuple[Point, Point, int]]) -> _Edges:
        """The edges ``(start, end, owner)``, in order."""
        return cls(
            start=np.array([edge[0] for edge in edges], dtype=np.int64).reshape(-1, 2),
            end=np.array([edge[1] for edge in edges], dtype=np.int64).reshape(-1, 2),
            owner=np.array([edge[2] for edge in edges], dtype=np.int64),
        )

    def __len__(self) -> int:
        return len(self.owner)

    def edge(self, index: int) -> tuple[Point, Point]:
        """Edge ``index`` as two integer points, for the exact arithmetic."""
        start, end = self.start[index], self.end[index]
        return (int(start[0]), int(start[1])), (int(end[0]), int(end[1]))

    def lines(self) -> Any:
        """The edges as shapely line strings, for the spatial index."""
        from shapely import linestrings  # noqa: PLC0415 - shapely is needed only when a correction is sealed

        return linestrings(np.stack([self.start, self.end], axis=1).astype(float))


def _levels(build_input: GeometryBuildInput) -> list[list[SemanticEntitySpec]]:
    """The conductor Entities grouped by the height their metal starts at, each group in input order."""
    levels: dict[Fraction | None, list[SemanticEntitySpec]] = defaultdict(list)
    for entity in build_input.entities:
        if entity.material_kind == "conductor":
            z_um = entity.geometry.get("z_um")
            levels[None if z_um is None else exact_z(z_um)].append(entity)
    return list(levels.values())


def _outline_edges(
    entities: Sequence[SemanticEntitySpec], build_input: GeometryBuildInput, grid: Grid
) -> _Edges:
    """Every edge of the outlines of ``entities`` with the metal on its left: outer rings counter-clockwise, holes
    clockwise."""
    edges: list[tuple[Point, Point, int]] = []
    for owner, entity in enumerate(entities):
        loops, _ = conductor_loops(entity, build_input)
        for polygon, (outer, holes) in enumerate(loops):
            what = f"{entity.semantic_id} polygon {polygon}"
            rings = [(lattice_ring(outer, grid, f"{what} outer ring"), True)]
            rings += [
                (lattice_ring(hole, grid, f"{what} hole {k}"), False)
                for k, hole in enumerate(holes)
            ]
            for ring, outer_ring in rings:
                edges.extend(
                    (start, end, owner) for start, end in _ring_edges(ring, outer_ring)
                )
    return _Edges.of(edges)


def _ring_edges(ring: Ring, outer: bool) -> Iterator[tuple[Point, Point]]:
    """The edges of ``ring`` with the metal on their left, without repeated points."""
    area = ring_twice_area(ring)
    if area == 0:
        return
    points = ring if (area > 0) == outer else tuple(reversed(ring))
    for index, start in enumerate(points):
        end = points[(index + 1) % len(points)]
        if start != end:
            yield start, end


def _gap_edges(outlines: _Edges) -> _Edges:
    """The parts of the outline edges that border bare substrate: each edge less the parts another conductor touches.

    Two conductors touch along a part of an edge when an edge of the other runs back along the same line over it
    (collinear, opposite direction, overlapping).  The cut points are endpoints of the two edges, so every part
    keeps integer coordinates.
    """
    if not len(outlines):
        return outlines
    from shapely import STRtree  # noqa: PLC0415 - shapely is needed only when a correction is sealed

    lines = outlines.lines()
    first, second = STRtree(lines).query(lines, predicate="intersects")
    a, b = outlines.start[first], outlines.end[first]
    c, d = outlines.start[second], outlines.end[second]
    touching = (
        (outlines.owner[first] != outlines.owner[second])
        & (_cross(a, b - a, c) == 0)
        & (_cross(a, b - a, d) == 0)
        & (_dot(b - a, d - c) < 0)
    )
    touched_by: dict[int, list[int]] = defaultdict(list)
    for edge, other in zip(first[touching], second[touching], strict=True):
        touched_by[int(edge)].append(int(other))
    parts: list[tuple[Point, Point, int]] = []
    for index in range(len(outlines)):
        start, end = outlines.edge(index)
        owner = int(outlines.owner[index])
        others = [outlines.edge(other) for other in touched_by.get(index, ())]
        parts.extend(
            (part_start, part_end, owner)
            for part_start, part_end in _untouched_parts(start, end, others)
        )
    return _Edges.of(parts)


def _untouched_parts(
    start: Point, end: Point, others: Sequence[tuple[Point, Point]]
) -> list[tuple[Point, Point]]:
    """The parts of edge ``start``–``end`` that none of the collinear edges ``others`` covers, in order."""
    if not others:
        return [(start, end)]
    direction = (end[0] - start[0], end[1] - start[1])

    def along(point: Point) -> int:
        """The position of a point of the edge's line along it, scaled by the edge's squared length."""
        return (point[0] - start[0]) * direction[0] + (point[1] - start[1]) * direction[
            1
        ]

    full = along(end)
    cuts = {0: start, full: end}
    spans = []
    for other in others:
        low, high = sorted((along(other[0]), along(other[1])))
        spans.append((low, high))
        for point in other:
            if 0 < along(point) < full:
                cuts[along(point)] = point
    positions = sorted(cuts)
    parts = []
    for low, high in zip(positions, positions[1:], strict=False):
        # The middle of a part (doubled, to stay an integer) lies in a span exactly when the whole part does.
        if not any(2 * first <= low + high <= 2 * last for first, last in spans):
            parts.append((cuts[low], cuts[high]))
    return parts


def _narrowest(edges: _Edges, across: int, grid: Grid) -> dict[int, Fraction]:
    """The smallest squared distance in grid steps, for each owner, between two of ``edges`` opposite ``across``.

    Across the metal, an edge is opposite edges of its own conductor; across the substrate, those of the others,
    so each conductor's edges have an index of their own and are never paired with themselves for a gap.  The
    radius starts at ``_FIRST_RADIUS_UM`` and doubles: a conductor is settled once its nearest opposite pair lies
    within the radius, so every nearer pair was proposed (a pair's distance is never less than the distance
    between its two edges, which the index proposes by), or once the radius spans the level.
    """
    if not len(edges):
        return {}
    index = _OwnerIndex.of(edges)
    span = float(np.hypot(*(index.high - index.low).astype(float)))
    radius = _FIRST_RADIUS_UM / grid.size_um
    pending = sorted(index.members)
    found: dict[int, Fraction] = {}
    while pending:
        last = radius > span
        for owner in list(pending):
            partners = [owner] if across == _ACROSS_METAL else index.near(owner, radius)
            edge, other = index.pairs(owner, partners, radius)
            nearest = _nearest(edges, edge, other, across)
            if nearest is not None and (last or nearest < (radius * (1.0 - 1e-9)) ** 2):
                found[owner] = nearest
            if owner in found or last:
                pending.remove(owner)
        radius *= 2.0
    return found


@dataclass(frozen=True)
class _OwnerIndex:
    """A spatial index of each owner's edges, and one of the owners as wholes, to propose pairs within a radius."""

    edges: _Edges
    lines: Any
    members: dict[int, np.ndarray]
    trees: dict[int, Any]
    owners: Any
    outlines: Any
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def of(cls, edges: _Edges) -> _OwnerIndex:
        """The index of ``edges``, by owner."""
        from shapely import STRtree, multilinestrings  # noqa: PLC0415 - shapely is needed only when a correction is sealed

        lines = edges.lines()
        members = {
            int(owner): np.nonzero(edges.owner == owner)[0]
            for owner in np.unique(edges.owner)
        }
        outlines = {
            owner: multilinestrings(lines[rows]) for owner, rows in members.items()
        }
        points = np.concatenate([edges.start, edges.end])
        return cls(
            edges=edges,
            lines=lines,
            members=members,
            trees={owner: STRtree(lines[rows]) for owner, rows in members.items()},
            owners=STRtree(list(outlines.values())),
            outlines=outlines,
            low=points.min(axis=0),
            high=points.max(axis=0),
        )

    def near(self, owner: int, radius: float) -> list[int]:
        """The other owners with an edge within ``radius`` of one of ``owner``'s."""
        keys = list(self.members)
        found = self.owners.query(
            self.outlines[owner], predicate="dwithin", distance=radius
        )
        return [keys[int(item)] for item in found if keys[int(item)] != owner]

    def pairs(
        self, owner: int, partners: Sequence[int], radius: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """The pairs of an edge of ``owner`` and an edge of a partner within ``radius`` that can lie opposite.

        Kept: pairs that are no neighbours (they share no vertex) and run against each other (their directions'
        dot product is negative), both decided on integer coordinates.  Whether a part of one lies straight across
        from the other is the distance's to decide (``_opposite_distance``).
        """
        rows = self.members[owner]
        lines = self.lines[rows]
        found_edges, found_others = [], []
        for partner in partners:
            local, other = self.trees[partner].query(
                lines, predicate="dwithin", distance=radius
            )
            found_edges.append(rows[local])
            found_others.append(self.members[partner][other])
        edge = np.concatenate(found_edges) if found_edges else np.zeros(0, np.int64)
        other = np.concatenate(found_others) if found_others else np.zeros(0, np.int64)
        a, b = self.edges.start[edge], self.edges.end[edge]
        c, d = self.edges.start[other], self.edges.end[other]
        neighbours = (
            np.all(a == c, axis=1)
            | np.all(a == d, axis=1)
            | np.all(b == c, axis=1)
            | np.all(b == d, axis=1)
        )
        keep = ~neighbours & (_dot(b - a, d - c) < 0)
        return edge[keep], other[keep]


def _nearest(
    edges: _Edges, edge: np.ndarray, other: np.ndarray, across: int
) -> Fraction | None:
    """The exact smallest squared distance of the pairs ``edge``–``other`` that lie opposite, or None.

    Floating point ranks the pairs, nearest first; the exact arithmetic decides each in turn.  A pair the exact
    test finds touching or not opposite is passed over, so a rounding in the ranking never hides a farther pair.
    Once one pair is decided, only the pairs within rounding of its distance are looked at, and of those whose
    floating-point distances are equal one decides for all (they are taken as equal).
    """
    a, b = edges.start[edge].astype(float), edges.end[edge].astype(float)
    c, d = edges.start[other].astype(float), edges.end[other].astype(float)
    distance = np.minimum(
        _float_across(a, b, c, d, across), _float_across(c, d, a, b, across)
    )
    candidates = np.nonzero(np.isfinite(distance))[0]
    best: Fraction | None = None
    decided: set[float] = set()
    for k in candidates[np.argsort(distance[candidates], kind="stable")]:
        value = float(distance[k])
        if best is not None and value > math.sqrt(best) * (1.0 + 1e-9):
            break
        if value in decided:
            continue
        exact = _opposite_distance(
            edges.edge(int(edge[k])), edges.edge(int(other[k])), across
        )
        if exact is not None:
            decided.add(value)
            best = exact if best is None else min(best, exact)
    return best


def _float_across(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, across: int
) -> np.ndarray:
    """``_across`` in floating point, row by row, infinite where nothing of ``c``–``d`` lies across ``a``–``b``."""
    along = b - a
    length_sq = np.einsum("ij,ij->i", along, along)
    start = np.einsum("ij,ij->i", c - a, along)
    # Never 0: the two edges run against each other, so ``c``–``d`` is not perpendicular to ``a``–``b``.
    rise = np.einsum("ij,ij->i", d - c, along)
    low, high = (0.0 - start) / rise, (length_sq - start) / rise
    first = np.clip(np.minimum(low, high), 0.0, 1.0)
    last = np.clip(np.maximum(low, high), 0.0, 1.0)
    height = across * np.stack([_cross(a, along, c), _cross(a, along, d)], 1)
    least = np.minimum(
        height[:, 0] + first * (height[:, 1] - height[:, 0]),
        height[:, 0] + last * (height[:, 1] - height[:, 0]),
    )
    return np.where((last > first) & (least > 0), least / np.sqrt(length_sq), np.inf)


def _opposite_distance(
    first: tuple[Point, Point], second: tuple[Point, Point], across: int
) -> Fraction | None:
    """The exact squared distance of two edges lying opposite each other across the region, or None.

    The shorter of the two perpendiculars, from either edge to the part of the other straight across from it.
    None when no part of either lies straight across from the other, or when the two touch (a part straight
    across lies on the other edge): touching metal is no width and no gap.
    """
    distances = [_across(*first, *second, across), _across(*second, *first, across)]
    if any(distance == 0 for distance in distances):
        return None
    found = [distance for distance in distances if distance is not None]
    return min(found) if found else None


def _across(a: Point, b: Point, c: Point, d: Point, across: int) -> Fraction | None:
    """The squared perpendicular distance from edge ``a``–``b`` to the nearest point of ``c``–``d`` straight across.

    The part of ``c``–``d`` whose foot on the line of ``a``–``b`` falls on ``a``–``b``; the height above the line,
    on the region's side, changes linearly along it, so the nearest point is an end of that part.  None when no
    part of some length lies there (a single point is a corner meeting a corner); 0 when a point of it lies on
    the edge or on its far side.
    """
    along = (b[0] - a[0], b[1] - a[1])
    length_sq = along[0] ** 2 + along[1] ** 2

    def position(point: Point) -> int:
        return (point[0] - a[0]) * along[0] + (point[1] - a[1]) * along[1]

    def height(point: Point) -> int:
        return across * (along[0] * (point[1] - a[1]) - along[1] * (point[0] - a[0]))

    start, rise = position(c), position(d) - position(c)
    if rise == 0:
        return None
    low, high = sorted((Fraction(-start, rise), Fraction(length_sq - start, rise)))
    first, last = max(low, Fraction(0)), min(high, Fraction(1))
    if first >= last:
        return None
    least = min(height(c) + t * (height(d) - height(c)) for t in (first, last))
    if least <= 0:
        return Fraction(0)
    return least * least / length_sq


def _cross(origin: np.ndarray, direction: np.ndarray, point: np.ndarray) -> np.ndarray:
    """The cross product ``direction × (point − origin)``, row by row: positive when the point is on the left."""
    offset = point - origin
    return direction[:, 0] * offset[:, 1] - direction[:, 1] * offset[:, 0]


def _dot(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return first[:, 0] * second[:, 0] + first[:, 1] * second[:, 1]


def _length_um(square: Fraction | None, grid: Grid) -> float | None:
    """The length in µm of a squared distance in grid steps; exact when the length is a rational number.

    A length that is a whole number of grid steps, as every width or gap between edges along the axes is,
    converts exactly, so 10 µm compares equal to 10 µm.
    """
    if square is None:
        return None
    root = (math.isqrt(square.numerator), math.isqrt(square.denominator))
    step = Fraction(repr(grid.size_um))
    if root[0] ** 2 == square.numerator and root[1] ** 2 == square.denominator:
        return float(Fraction(*root) * step)
    return math.sqrt(square) * float(step)


__all__ = ["ConductorSpacing", "conductor_spacing"]
