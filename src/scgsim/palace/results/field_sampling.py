"""Where a field is sampled, and the values it has there: ``FieldSampling`` and ``FieldSamples``.

A sampling is a fixed set of points in micrometres, in the model's frame (the layout's x and y, the stack's z):
given points, evenly spaced points on a line, or an even grid on a plane.  It is defined by its kind and its
numbers alone, so the same definition gives the same points and the same ``digest``, the SHA-256 of its
canonical JSON, on any machine: two comparisons with one digest sampled the same points.

``FieldMap.sample(sampling)`` evaluates a field at the sampling's points on the field's own grid, with no field
moved between grids (``tetra_cells``).  Each sample says where its point lies (``SAMPLE_STATUSES``): inside one
cell, which gives its value and its attribute; on a face, edge or corner shared by two or more cells, which
gives no value, since the field may jump there; or outside the grid.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers as numbers_
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from scgsim.refusal import Declared, found_text

SAMPLING_SCHEMA = "scgsim.palace.field-sampling.v1"
"""The schema of a sampling's canonical JSON, which its digest hashes."""

SamplingKind = Literal["points", "line", "plane"]

SampleStatus = Literal["inside", "shared", "outside"]
"""``inside``: in one cell, which gives the value.  ``shared``: on a face, edge or corner of two or more cells,
no value.  ``outside``: in no cell of the grid, no value."""
SAMPLE_STATUSES: tuple[SampleStatus, ...] = ("inside", "shared", "outside")

_WHERE_SAMPLING = (
    "the call to FieldSampling.points, FieldSampling.line or FieldSampling.plane"
)


@dataclass(frozen=True, eq=False)
class FieldSampling:
    """A fixed set of points, in micrometres in the model's frame, defined by its kind and numbers.

    Build one with ``FieldSampling.points``, ``.line`` or ``.plane``.  ``definition`` holds the numbers that
    define it, as JSON; ``points_um`` the points in order, one row each; ``shape`` how they are laid out, ``(N,)``
    for points and a line, ``(nu, nv)`` for a plane, so ``values.reshape(*shape, 3)`` lays a plane's values out
    on its grid; ``digest`` the SHA-256 of the canonical JSON of the kind and definition.
    """

    kind: SamplingKind
    definition: Mapping[str, Any]
    points_um: np.ndarray = field(init=False, repr=False)
    shape: tuple[int, ...] = field(init=False)
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        definition = _canonical(self.kind, self.definition)
        points, shape = _laid_out(self.kind, definition)
        points.flags.writeable = False
        object.__setattr__(self, "definition", MappingProxyType(definition))
        object.__setattr__(self, "points_um", points)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "digest", _digest(self.kind, self.definition))

    @classmethod
    def points(cls, points_um: Sequence[Sequence[float]]) -> FieldSampling:
        """The given points, each ``(x, y, z)`` in micrometres, in order.

        Raises:
            ValueError: no point is given, or a point is not three finite numbers.
        """
        return cls("points", {"points_um": points_um})

    @classmethod
    def line(
        cls,
        start_um: Sequence[float],
        end_um: Sequence[float],
        *,
        count: int,
    ) -> FieldSampling:
        """``count`` evenly spaced points from ``start_um`` to ``end_um``, both ends included.

        Raises:
            ValueError: an end is not three finite numbers, the ends are one point, or ``count`` is not an
                integer of at least 2.
        """
        return cls("line", {"start_um": start_um, "end_um": end_um, "count": count})

    @classmethod
    def plane(
        cls,
        origin_um: Sequence[float],
        u_um: Sequence[float],
        v_um: Sequence[float],
        *,
        counts: tuple[int, int],
    ) -> FieldSampling:
        """An even grid on the parallelogram ``origin + s u + t v``, s and t from 0 to 1, edges included.

        ``counts`` is ``(nu, nv)``, the points along ``u`` and along ``v``; point ``i * nv + j`` is at
        s = i / (nu − 1), t = j / (nv − 1).

        Raises:
            ValueError: a vector is not three finite numbers, ``u`` and ``v`` are parallel or zero, or a count is
                not an integer of at least 2.
        """
        return cls(
            "plane",
            {"origin_um": origin_um, "u_um": u_um, "v_um": v_um, "counts": counts},
        )

    def record(self) -> dict[str, Any]:
        """The sampling as JSON: its kind, definition, digest and number of points."""
        return {
            "schema": SAMPLING_SCHEMA,
            "kind": self.kind,
            "definition": json.loads(json.dumps(dict(self.definition))),
            "digest": self.digest,
            "count": len(self.points_um),
        }


@dataclass(frozen=True, eq=False)
class FieldSamples:
    """A field's values at the points of one sampling, each with where its point lies.

    ``electric_field_v_per_m`` has one row per point and three columns, real or complex as the field is; NaN
    where ``status`` is not ``"inside"``.  ``status[k]`` is one of ``SAMPLE_STATUSES``; ``attribute[k]`` is
    the mesh attribute of the one cell holding point k, 0 where no one cell holds it.  ``source`` says which
    field was sampled (``FieldMap.source``); a comparison's aligned samples are that field scaled and rotated
    as its alignment records.
    """

    sampling: FieldSampling
    electric_field_v_per_m: np.ndarray
    status: np.ndarray
    attribute: np.ndarray
    source: Mapping[str, Any]

    def __post_init__(self) -> None:
        for array in (self.electric_field_v_per_m, self.status, self.attribute):
            array.flags.writeable = False
        object.__setattr__(self, "source", MappingProxyType(dict(self.source)))

    @property
    def inside(self) -> np.ndarray:
        """Whether each point lies inside one cell, and so has a value."""
        return self.status == "inside"


def sample_statuses(holding: np.ndarray) -> np.ndarray:
    """The status of each point from the number of cells holding it."""
    return np.where(
        holding == 1, "inside", np.where(holding == 0, "outside", "shared")
    ).astype("<U7")


def _canonical(kind: str, definition: Mapping[str, Any]) -> dict[str, Any]:
    """The definition of a ``kind`` sampling with every number in one form: points as floats, counts as integers.

    Raises:
        ValueError: ``kind`` is not a sampling kind, the definition names other numbers than the kind's, or a
            number is not of its form.
    """
    keys = {
        "points": {"points_um"},
        "line": {"start_um", "end_um", "count"},
        "plane": {"origin_um", "u_um", "v_um", "counts"},
    }
    if (
        kind not in keys
        or not isinstance(definition, Mapping)
        or set(definition) != keys[kind]
    ):
        raise ValueError(
            Declared("the sampling", _WHERE_SAMPLING).refusal(
                f"must be points, a line or a plane with its numbers; {found_text((kind, definition))}"
            )
        )
    if kind == "points":
        return {"points_um": [_point(item) for item in _items(definition["points_um"])]}
    if kind == "line":
        return {
            "start_um": _point(definition["start_um"]),
            "end_um": _point(definition["end_um"]),
            "count": _count(definition["count"], "count"),
        }
    counts = definition["counts"]
    if isinstance(counts, np.ndarray):
        counts = counts.tolist()
    if not isinstance(counts, Sequence) or isinstance(counts, str) or len(counts) != 2:
        raise ValueError(
            Declared("counts", _WHERE_SAMPLING).refusal(
                f"must be (nu, nv), two counts; {found_text(counts)}"
            )
        )
    return {
        "origin_um": _point(definition["origin_um"]),
        "u_um": _point(definition["u_um"]),
        "v_um": _point(definition["v_um"]),
        "counts": [_count(counts[0], "nu"), _count(counts[1], "nv")],
    }


def _laid_out(
    kind: str, definition: Mapping[str, Any]
) -> tuple[np.ndarray, tuple[int, ...]]:
    """The points of a canonical sampling, in order, and their layout; refuse a line or plane of no extent."""
    if kind == "points":
        points = np.array(definition["points_um"], dtype=float).reshape(-1, 3)
        return points, (len(points),)
    if kind == "line":
        start, end = np.array(definition["start_um"]), np.array(definition["end_um"])
        if np.array_equal(start, end):
            raise ValueError(
                Declared("the line's ends", _WHERE_SAMPLING).refusal(
                    f"must be two points; both are {start.tolist()}"
                )
            )
        steps = np.linspace(0.0, 1.0, definition["count"])
        return start + steps[:, None] * (end - start), (definition["count"],)
    origin = np.array(definition["origin_um"])
    u, v = np.array(definition["u_um"]), np.array(definition["v_um"])
    if not np.any(np.cross(u, v)):
        raise ValueError(
            Declared("the plane's u and v", _WHERE_SAMPLING).refusal(
                f"must span a plane; {u.tolist()} and {v.tolist()} are parallel or zero"
            )
        )
    nu, nv = definition["counts"]
    s, t = np.meshgrid(
        np.linspace(0.0, 1.0, nu), np.linspace(0.0, 1.0, nv), indexing="ij"
    )
    points = origin + s.reshape(-1, 1) * u + t.reshape(-1, 1) * v
    return points, (nu, nv)


def _digest(kind: str, definition: Mapping[str, Any]) -> str:
    """The SHA-256 of the canonical JSON of a sampling: sorted keys, no spaces, shortest round-trip floats."""
    canonical = json.dumps(
        {"schema": SAMPLING_SCHEMA, "kind": kind, "definition": dict(definition)},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _items(points_um: object) -> list[object]:
    """The points given, refusing none."""
    if isinstance(points_um, np.ndarray):
        points_um = points_um.tolist()
    if (
        not isinstance(points_um, Sequence)
        or isinstance(points_um, str)
        or not points_um
    ):
        raise ValueError(
            Declared("points_um", _WHERE_SAMPLING).refusal(
                f"must be one or more (x, y, z) points; {found_text(points_um)}"
            )
        )
    return list(points_um)


def _point(value: object) -> list[float]:
    """A point or vector as three floats, -0.0 written as 0.0 so one point has one canonical form."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    numbers = (
        list(value)
        if isinstance(value, Sequence) and not isinstance(value, str)
        else None
    )
    if (
        numbers is None
        or len(numbers) != 3
        or not all(
            isinstance(item, numbers_.Real)
            and not isinstance(item, bool)
            and math.isfinite(item)
            for item in numbers
        )
    ):
        raise ValueError(
            Declared("a point or vector", _WHERE_SAMPLING).refusal(
                f"must be three finite numbers (x, y, z) in micrometres; {found_text(value)}"
            )
        )
    return [float(item) + 0.0 for item in numbers]


def _count(value: object, name: str) -> int:
    """A number of points along a line or an edge of a plane: an integer of at least 2."""
    if isinstance(value, bool) or not isinstance(value, numbers_.Integral) or value < 2:
        raise ValueError(
            Declared(name, _WHERE_SAMPLING).refusal(
                f"must be an integer of at least 2; {found_text(value)}"
            )
        )
    return int(value)
