"""A Surface-EPR correction record sealed with the plan it was set on: the record and the facts of the plan's conductors.

``GeometryPlan.set_surface_epr_correction`` sets a record (``scgsim.semantics.surface_correction``) on a plan, and
``prepare()`` seals it (``SealedSurfaceCorrection``) with the facts of the plan's conductors that the correction
report flags units by and a run's own records do not hold (``ConductorFacts``): each conductor's narrowest width w
and narrowest gap g, which Wang et al. 2015 validated from 10 µm up, and the junctions whose sheet lands on it.  A
Palace Electrostatic handoff writes the sealed record into its run folder, under
``SEALED_SURFACE_CORRECTION_SCHEMA``, and reading that run applies the record and flags its units from these facts.
Standard library only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from scgsim.refusal import Declared, found_text
from scgsim.semantics.surface_correction import SurfaceEprCorrection

SEALED_SURFACE_CORRECTION_SCHEMA = "scgsim.sealed-surface-epr-correction.v1"
"""The schema of a sealed correction's JSON payload, the file a Palace Electrostatic handoff writes."""

_WHERE_SEAL = "the plan: set the record with GeometryPlan.set_surface_epr_correction and prepare() the plan again"
_PAYLOAD_KEYS = ("schema_version", "record", "conductors")
_CONDUCTOR_KEYS = ("entity", "narrowest_width_um", "narrowest_gap_um", "junctions")


@dataclass(frozen=True)
class ConductorFacts:
    """What the plan says of one conductor Entity that the correction report flags its units by.

    ``narrowest_width_um`` is the narrowest width of the conductor's metal and ``narrowest_gap_um`` the narrowest
    gap from it to another conductor across bare substrate, both in µm as
    ``scgsim.geometry.source.conductor_spacing`` measures them: None when no two edges of its outline lie
    opposite each other (a width), or when no other conductor lies opposite it (a gap, which is then no narrow
    gap).  ``junctions`` are the names of the plan's junctions, the lumped elements with an inductance, whose
    sheet lands on it.

    Raises on build:
        ValueError: the Entity is not non-empty text, a length is not None or a finite positive number, or a
            junction name is not non-empty text.
    """

    entity: str
    narrowest_width_um: float | None
    narrowest_gap_um: float | None
    junctions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        declared = Declared(f"conductor facts {self.entity!r}", _WHERE_SEAL)
        if not isinstance(self.entity, str) or not self.entity:
            raise ValueError(declared.expected("entity", "non-empty text", self.entity))
        for field in ("narrowest_width_um", "narrowest_gap_um"):
            object.__setattr__(
                self, field, _length(getattr(self, field), declared.part(field))
            )
        junctions = tuple(self.junctions)
        if any(not isinstance(name, str) or not name for name in junctions):
            raise ValueError(
                declared.expected(
                    "junctions", "names of junction sheets", list(junctions)
                )
            )
        object.__setattr__(self, "junctions", junctions)

    def to_payload(self) -> dict[str, Any]:
        """The facts as JSON values."""
        return {
            "entity": self.entity,
            "narrowest_width_um": self.narrowest_width_um,
            "narrowest_gap_um": self.narrowest_gap_um,
            "junctions": list(self.junctions),
        }


@dataclass(frozen=True)
class SealedSurfaceCorrection:
    """A correction record and the facts of the conductors of the plan it was sealed with, one per conductor.

    ``conductors`` are in Entity order; ``conductor(entity)`` is one of them or None.  ``to_payload()`` gives the
    JSON values a run folder holds, and ``from_payload`` reads them back, checked.

    Raises on build:
        ValueError: ``record`` is not a ``SurfaceEprCorrection``, or a conductor is not ``ConductorFacts`` or is
            named twice.
    """

    record: SurfaceEprCorrection
    conductors: tuple[ConductorFacts, ...]

    def __post_init__(self) -> None:
        declared = Declared("sealed Surface-EPR correction", _WHERE_SEAL)
        if not isinstance(self.record, SurfaceEprCorrection):
            raise ValueError(
                declared.expected(
                    "record", "a SurfaceEprCorrection", type(self.record).__name__
                )
            )
        conductors = tuple(self.conductors)
        if any(not isinstance(item, ConductorFacts) for item in conductors):
            raise ValueError(
                declared.expected("conductors", "ConductorFacts", conductors)
            )
        names = [item.entity for item in conductors]
        if len(set(names)) != len(names):
            repeated = sorted({name for name in names if names.count(name) > 1})
            raise ValueError(
                declared.refusal(f"names conductors {repeated} more than once")
            )
        object.__setattr__(
            self, "conductors", tuple(sorted(conductors, key=lambda item: item.entity))
        )

    def conductor(self, entity: str) -> ConductorFacts | None:
        """The facts of conductor ``entity``, or None when the plan had no such conductor."""
        return next((item for item in self.conductors if item.entity == entity), None)

    def to_payload(self) -> dict[str, Any]:
        """The sealed record as JSON values, under ``SEALED_SURFACE_CORRECTION_SCHEMA``."""
        return {
            "schema_version": SEALED_SURFACE_CORRECTION_SCHEMA,
            "record": self.record.to_payload(),
            "conductors": [item.to_payload() for item in self.conductors],
        }

    @classmethod
    def from_payload(cls, payload: Any) -> SealedSurfaceCorrection:
        """Read a sealed record from the JSON values ``to_payload`` writes, every key and value checked.

        Raises:
            ValueError: the payload is of another schema, has other keys, or a value is missing or malformed.
        """
        declared = Declared("sealed Surface-EPR correction payload", _WHERE_SEAL)
        if not isinstance(payload, Mapping):
            raise ValueError(
                declared.refusal(f"must be a mapping; {found_text(payload)}")
            )
        if payload.get("schema_version") != SEALED_SURFACE_CORRECTION_SCHEMA:
            raise ValueError(
                declared.expected(
                    "schema_version",
                    repr(SEALED_SURFACE_CORRECTION_SCHEMA),
                    payload.get("schema_version"),
                )
            )
        if set(payload) != set(_PAYLOAD_KEYS):
            raise ValueError(
                declared.refusal(found_text(sorted(payload), sorted(_PAYLOAD_KEYS)))
            )
        return cls(
            record=SurfaceEprCorrection.from_payload(payload["record"]),
            conductors=tuple(
                _conductor(item, declared.part("conductor"))
                for item in _list(payload["conductors"], declared.part("conductors"))
            ),
        )


def _conductor(value: Any, declared: Declared) -> ConductorFacts:
    """One conductor's facts, with exactly their keys."""
    if not isinstance(value, Mapping) or set(value) != set(_CONDUCTOR_KEYS):
        raise ValueError(
            declared.refusal(
                found_text(
                    sorted(value) if isinstance(value, Mapping) else value,
                    sorted(_CONDUCTOR_KEYS),
                )
            )
        )
    return ConductorFacts(
        entity=value["entity"],
        narrowest_width_um=value["narrowest_width_um"],
        narrowest_gap_um=value["narrowest_gap_um"],
        junctions=tuple(_list(value["junctions"], declared.part("junctions"))),
    )


def _list(value: Any, declared: Declared) -> Sequence[Any]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(declared.refusal(f"must be a list; {found_text(value)}"))
    return value


def _length(value: Any, declared: Declared) -> float | None:
    """None, or ``value`` as a float when it is a finite positive real number (a bool is not)."""
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(
            declared.refusal(found_text(value, "None or a positive length in µm"))
        )
    return float(value)
