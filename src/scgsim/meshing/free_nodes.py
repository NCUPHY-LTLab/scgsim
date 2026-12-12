"""Raise the tetrahedra below the threshold by moving their free nodes, in the current Gmsh session.

Owns the one change the worker makes to a generated mesh before the audit.  A free node is a node inside a
volume, classified on no point, curve or face of the model: moving it changes the shape of the tetrahedra
around it and nothing of the geometry.

Why (issue #352): at the 0.1 um film walls of Route B, Gmsh can leave a sliver whose base is a wall triangle,
0.1 um tall and over a micrometre long, and whose fourth corner is a vacuum node a micrometre or two above the
wall and a tenth of a micrometre or less from the wall's plane.  The wall triangle's circumcircle is
micrometres wide and centred in that plane, where Delaunay inserts its points.  The three wall corners cannot
move, and Gmsh's ``Relocate3D`` left the fourth in place.  Refining around such a sliver does not remove it
either: every round meshes the whole model again, and the next round's sliver appears at another place along
the walls, so the repair loop stalled with one per round.  Moving the vacuum node off the wall's plane raises
the sliver well above the threshold.

Each free node of a tetrahedron below the threshold, in tag order, is moved by a compass search: a step along
one of the three axes, either way, taken when it raises the worst quality of the tetrahedra around the node
and leaves no more of them below the threshold; when no step does, the step is halved.  The move is kept
only when fewer tetrahedra around the node are below the threshold than before; otherwise the node goes back.
A tetrahedron whose quality a short model edge sets (a needle, which no node move lengthens) therefore keeps
its nodes and is left to the repair loop.  The worst quality around a moved node never falls, so no
tetrahedron inverts, and a mesh with no tetrahedron below the threshold is not touched.

This module imports Gmsh at load time, so only the worker process (``worker``) imports it.
"""

from __future__ import annotations

from dataclasses import dataclass

import gmsh
import numpy as np

from .audit import qualities, tetrahedra
from .findings import NodeMoves

_VOLUME = 3
# One step along each axis, both ways.
_STEPS = np.vstack([np.eye(3), -np.eye(3)])
# The first step is this fraction of the distance from the node to its nearest neighbour, the scale of the
# tetrahedra around it.  The search ends after this many halvings of the step, or this many steps taken.
_FIRST_STEP_FRACTION = 0.25
_HALVINGS = 8
_MAX_STEPS = 64


def raise_bad_tetrahedra(threshold: float) -> NodeMoves:
    """Move each free node of a tetrahedron below ``threshold`` where that leaves fewer below it around the node."""
    element_tags, element_nodes = tetrahedra()
    bad_corners = element_nodes[qualities(element_tags) < threshold]
    if not len(bad_corners):
        return NodeMoves(bad_before=0, moved_nodes=0)
    moved = 0
    for node in sorted(set(bad_corners.ravel().tolist()) & _free_nodes()):
        around = (element_nodes == node).any(axis=1)
        if _move(node, element_tags[around], element_nodes[around], threshold):
            moved += 1
    return NodeMoves(bad_before=len(bad_corners), moved_nodes=moved)


@dataclass(frozen=True)
class _Score:
    """The tetrahedra around a node at one place: how many are below the threshold, and the worst quality."""

    below: int
    worst: float

    def better_than(self, other: _Score) -> bool:
        """A higher worst quality with no more tetrahedra below the threshold."""
        return self.below <= other.below and self.worst > other.worst


def _free_nodes() -> set[int]:
    """Tags of the nodes classified on a volume, not on any point, curve or face of the model."""
    tags = gmsh.model.mesh.getNodes(_VOLUME, -1, includeBoundary=False)[0]
    return {int(tag) for tag in tags}


def _move(node: int, around: np.ndarray, corners: np.ndarray, threshold: float) -> bool:
    """Search a place for ``node`` that betters the tetrahedra ``around`` it; keep it only when fewer are below ``threshold``."""
    start = _position(node)
    before = _score_at(node, start, around, threshold)
    place, score = start, before
    step = _FIRST_STEP_FRACTION * _nearest_neighbour(node, start, corners)
    halvings = taken = 0
    while halvings <= _HALVINGS and taken < _MAX_STEPS:
        trials = [place + step * direction for direction in _STEPS]
        scored = [
            (_score_at(node, trial, around, threshold), trial) for trial in trials
        ]
        better = [(s, trial) for s, trial in scored if s.better_than(score)]
        if better:
            score, place = max(better, key=lambda pair: pair[0].worst)
            taken += 1
        else:
            step /= 2
            halvings += 1
    keep = score.below < before.below
    _place(node, place if keep else start)
    return keep


def _score_at(
    node: int, place: np.ndarray, around: np.ndarray, threshold: float
) -> _Score:
    """The score of the tetrahedra ``around`` ``node`` with the node at ``place`` (the node stays there)."""
    _place(node, place)
    quality = qualities(around)
    return _Score(below=int((quality < threshold).sum()), worst=float(quality.min()))


def _nearest_neighbour(node: int, at: np.ndarray, corners: np.ndarray) -> float:
    """Distance from ``node`` to the nearest other corner of the tetrahedra around it."""
    others = sorted({int(n) for n in corners.ravel()} - {node})
    return min(float(np.linalg.norm(_position(other) - at)) for other in others)


def _position(node: int) -> np.ndarray:
    return np.asarray(gmsh.model.mesh.getNode(node)[0], dtype=float)


def _place(node: int, at: np.ndarray) -> None:
    # A free node has no parametric coordinates: it lies on no curve or face.
    gmsh.model.mesh.setNode(node, at.tolist(), [])
