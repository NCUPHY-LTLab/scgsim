"""The record of a global Surface-EPR edge correction: one factor per interface type, and the 2D section behind it.

Surface EPR estimates the energy of a thin lossy film from the field at an interface of the 3D model.  The field
is strongest, and resolved worst, within about 1 µm of a gap edge.  Wang et al. replace that strip with a factor
from a 2D cross-section (C. Wang et al., "Surface participation and dielectric loss in superconducting qubits",
Appl. Phys. Lett. 107, 162601 (2015), arXiv:1509.01854, supplementary Sec. I.A, Eqs. S1-S4).  For an interface
type τ, MA (metal-air), MS (metal-substrate) or SA (substrate-air; Smirnov et al., arXiv:2311.16794, Eq. S5):

    p_τ = p_τ(≥ x₀) + F_τ · p_τ[x₀/2, x₀)

p(≥ m) is the participation of the part of a surface at least m from the nearest gap edge, from the 3D model, and
p[x₀/2, x₀) the strip between the two margins.  F_τ is the 2D ratio ∫₀^x₀ ÷ ∫_{x₀/2}^x₀ of the film's |E|² shape
across the edge, so it is at least 1.  F_MA's numerator also holds the film on the metal's side wall (Eq. S4): the
3D strip [0, x₀/2) and the 3D side wall are both replaced, by F_τ times the strip [x₀/2, x₀).

This module holds the record only (``SurfaceEprCorrection``): its ``EdgeFactor`` per type, the film
(``SectionFilm``) and conductor (``SectionConductor``) the 2D section was drawn with, which sections and who
produced it, and its JSON payload, schema ``SURFACE_EPR_CORRECTION_SCHEMA``, which a producer such as the OrcaPen
SC PDK writes to a file (``read_surface_epr_correction``).  A solver backend applies it to its own result.
Standard library only.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from scgsim.refusal import Declared, found_text
from scgsim.semantics.snapshot import canonical_sha256, freeze_plain, to_plain

SURFACE_EPR_CORRECTION_SCHEMA = "scgsim.surface-epr-correction.v1"
"""The schema of a correction record's JSON payload."""

WANG_2015_EDGE_FACTOR = "wang2015-edge-factor.v1"
"""The definition of Wang et al. 2015 (Eqs. S1-S4, F_SA by Eq. S5 of Smirnov et al.), the only one version 1 has."""

WANG_2015_SMALLEST_FEATURE_UM = 10.0
"""The narrowest pad and gap, in µm, of the cross-sections Wang et al. 2015 validated their factors on: a unit whose
conductor is narrower, or whose gap is smaller, lies outside that range, and the correction report flags it."""

GLOBAL_SCOPE = "global"
"""One factor per interface type for every region, Entity and mode: the only scope version 1 has."""

INTERFACE_TYPES = ("MA", "MS", "SA")
"""Metal-air, metal-substrate and substrate-air."""

_WHERE_RECORD = "the Surface-EPR correction record, which its producer (such as the OrcaPen SC PDK) writes"
# Margins, films and thicknesses are written as decimal numbers in µm and metres; this tolerance absorbs their
# conversion only, never a physical difference.
_SAME = 1e-9
_PAYLOAD_KEYS = (
    "schema_version",
    "definition",
    "factors",
    "films",
    "conductor",
    "cross_sections",
    "producer",
)


@dataclass(frozen=True)
class EdgeFactor:
    """The factor F of one interface type, and the two margins x₀/2 and x₀ (µm) it multiplies the strip between.

    ``inner_margin_um`` is x₀/2 and ``outer_margin_um`` is x₀, the distances from the nearest gap edge at which the
    3D run's margin rows start: a run is corrected with the margin rows at exactly these two margins.

    Raises on build:
        ValueError: the interface type is not MA, MS or SA; a margin is not a finite positive number or the inner
            margin is not half the outer; the factor is not a finite number of at least 1, which the definition
            implies; or the scope is not ``"global"``.
    """

    interface_type: str
    inner_margin_um: float
    outer_margin_um: float
    factor: float
    scope: str = GLOBAL_SCOPE

    def __post_init__(self) -> None:
        declared = Declared(f"edge factor {self.interface_type!r}", _WHERE_RECORD)
        if self.interface_type not in INTERFACE_TYPES:
            raise ValueError(
                declared.expected("interface_type", "MA, MS or SA", self.interface_type)
            )
        for field in ("inner_margin_um", "outer_margin_um"):
            object.__setattr__(
                self, field, _positive(getattr(self, field), declared.part(field))
            )
        # The definition's strip is [x₀/2, x₀): two margins in another ratio are another definition.
        if not math.isclose(
            2.0 * self.inner_margin_um, self.outer_margin_um, rel_tol=1e-12
        ):
            raise ValueError(
                declared.refusal(
                    "inner_margin_um must be half of outer_margin_um, the strip [x₀/2, x₀) of the definition; "
                    + found_text((self.inner_margin_um, self.outer_margin_um))
                )
            )
        factor = _finite(self.factor, declared.part("factor"))
        # F is ∫₀^x₀ ÷ ∫_{x₀/2}^x₀ of a non-negative shape: its numerator holds its denominator.
        if factor < 1.0:
            raise ValueError(
                declared.expected(
                    "factor", "at least 1, as ∫₀^x₀ ÷ ∫_{x₀/2}^x₀ of |E|² is", factor
                )
            )
        object.__setattr__(self, "factor", factor)
        if self.scope != GLOBAL_SCOPE:
            raise ValueError(
                declared.refusal(
                    f"scope {self.scope!r} is not supported: version 1 of the record has only "
                    f"{GLOBAL_SCOPE!r}, one factor per interface type for every region, Entity and mode"
                )
            )

    def cut_at(self, margins_um: Sequence[float]) -> bool:
        """Whether inset margins ``margins_um`` hold both of this factor's: the bands it multiplies are cut there."""
        return all(
            any(same_decimal(item, margin) for item in margins_um)
            for margin in (self.inner_margin_um, self.outer_margin_um)
        )


@dataclass(frozen=True)
class SectionFilm:
    """The film of one interface type as the 2D section draws it: thickness in metres and relative permittivity.

    A run is corrected only when its own Surface-EPR film of that type is the same, since F depends on it.

    Raises on build:
        ValueError: a value is not a finite positive number.
    """

    thickness_m: float
    relative_permittivity: float

    def __post_init__(self) -> None:
        declared = Declared("section film", _WHERE_RECORD)
        for field in ("thickness_m", "relative_permittivity"):
            object.__setattr__(
                self, field, _positive(getattr(self, field), declared.part(field))
            )

    def matches(self, thickness_m: float, relative_permittivity: float) -> bool:
        """Whether a run's or a plan's Surface-EPR film is this one, as their decimals give it."""
        return same_decimal(thickness_m, self.thickness_m) and same_decimal(
            relative_permittivity, self.relative_permittivity
        )


@dataclass(frozen=True)
class SectionConductor:
    """The conductor of the 2D section: its thickness in metres, which shapes the field at its edge and side wall.

    A unit on a run's conductor of another thickness, or an SA unit whose bands are measured from one, keeps its 3D
    value, flagged.

    Raises on build:
        ValueError: the thickness is not a finite positive number.
    """

    thickness_m: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "thickness_m",
            _positive(
                self.thickness_m,
                Declared("section conductor thickness_m", _WHERE_RECORD),
            ),
        )


@dataclass(frozen=True)
class SurfaceEprCorrection:
    """A global Surface-EPR edge correction: one ``EdgeFactor`` per interface type, and where the factors came from.

    ``factors`` hold one factor per interface type the record corrects, and ``films`` the film of each of those
    types as the 2D section drew it; ``conductor`` is the section's conductor.  ``cross_sections`` describe the
    sections the factors were computed on (a name, the conductor width and gap, the substrate, the solver, as the
    producer states them) and ``producer`` names who computed them (``name``, and a version or record id); both
    are JSON values, kept as provenance.  ``definition`` names the method, ``WANG_2015_EDGE_FACTOR``.

    ``factor("MA")`` is the MA factor or None, ``to_payload()`` the JSON values, ``sha256`` their hash.

    Raises on build:
        ValueError: the definition is not one version 1 has; a type has two factors; ``films`` are not exactly
            the types of the factors; there is no cross-section; or the producer names nobody.
    """

    factors: tuple[EdgeFactor, ...]
    films: Mapping[str, SectionFilm]
    conductor: SectionConductor
    cross_sections: tuple[Mapping[str, Any], ...]
    producer: Mapping[str, Any]
    definition: str = WANG_2015_EDGE_FACTOR

    def __post_init__(self) -> None:
        declared = Declared("Surface-EPR correction record", _WHERE_RECORD)
        if self.definition != WANG_2015_EDGE_FACTOR:
            raise ValueError(
                declared.expected(
                    "definition", repr(WANG_2015_EDGE_FACTOR), self.definition
                )
            )
        factors = tuple(self.factors)
        types = [factor.interface_type for factor in factors]
        if (
            not factors
            or any(not isinstance(factor, EdgeFactor) for factor in factors)
            or len(set(types)) != len(types)
        ):
            raise ValueError(
                declared.refusal(
                    f"factors must be at least one EdgeFactor, one per interface type; {found_text(types)}"
                )
            )
        films = dict(self.films)
        if set(films) != set(types) or any(
            not isinstance(film, SectionFilm) for film in films.values()
        ):
            raise ValueError(
                declared.refusal(
                    "films must give one SectionFilm for each interface type of the factors; "
                    + found_text(sorted(films), sorted(types))
                )
            )
        if not isinstance(self.conductor, SectionConductor):
            raise ValueError(
                declared.expected(
                    "conductor", "a SectionConductor", type(self.conductor).__name__
                )
            )
        object.__setattr__(self, "factors", tuple(sorted(factors, key=_type_order)))
        object.__setattr__(
            self, "films", MappingProxyType({key: films[key] for key in sorted(films)})
        )
        object.__setattr__(
            self, "cross_sections", _cross_sections(self.cross_sections, declared)
        )
        object.__setattr__(self, "producer", _producer(self.producer, declared))

    def factor(self, interface_type: str) -> EdgeFactor | None:
        """The factor of ``interface_type``, or None when the record does not correct that type."""
        return next(
            (item for item in self.factors if item.interface_type == interface_type),
            None,
        )

    @property
    def sha256(self) -> str:
        """The SHA-256 of the record's canonical JSON payload: it names this record in a result."""
        return canonical_sha256(self.to_payload())

    def to_payload(self) -> dict[str, Any]:
        """The record as JSON values, under ``SURFACE_EPR_CORRECTION_SCHEMA``."""
        return {
            "schema_version": SURFACE_EPR_CORRECTION_SCHEMA,
            "definition": self.definition,
            "factors": [
                {
                    "interface_type": item.interface_type,
                    "inner_margin_um": item.inner_margin_um,
                    "outer_margin_um": item.outer_margin_um,
                    "factor": item.factor,
                    "scope": item.scope,
                }
                for item in self.factors
            ],
            "films": {
                interface_type: {
                    "thickness_m": film.thickness_m,
                    "relative_permittivity": film.relative_permittivity,
                }
                for interface_type, film in self.films.items()
            },
            "conductor": {"thickness_m": self.conductor.thickness_m},
            "cross_sections": to_plain(self.cross_sections),
            "producer": to_plain(self.producer),
        }

    @classmethod
    def from_payload(cls, payload: Any) -> SurfaceEprCorrection:
        """Read a record from the JSON values ``to_payload`` writes, every key and value checked.

        Raises:
            ValueError: the payload is of another schema, has other keys, or a value is missing or malformed.
        """
        declared = Declared("Surface-EPR correction payload", _WHERE_RECORD)
        record = _mapping(payload, declared)
        if record.get("schema_version") != SURFACE_EPR_CORRECTION_SCHEMA:
            raise ValueError(
                declared.expected(
                    "schema_version",
                    repr(SURFACE_EPR_CORRECTION_SCHEMA),
                    record.get("schema_version"),
                )
            )
        if set(record) != set(_PAYLOAD_KEYS):
            raise ValueError(
                declared.refusal(found_text(sorted(record), sorted(_PAYLOAD_KEYS)))
            )
        films = _mapping(record["films"], declared.part("films"))
        return cls(
            definition=record["definition"],
            factors=tuple(
                _edge_factor(item, declared.part("factor"))
                for item in _sequence(record["factors"], declared.part("factors"))
            ),
            films={
                key: SectionFilm(
                    **_fields(
                        value,
                        ("thickness_m", "relative_permittivity"),
                        declared.part(f"film {key!r}"),
                    )
                )
                for key, value in films.items()
            },
            conductor=SectionConductor(
                **_fields(
                    record["conductor"], ("thickness_m",), declared.part("conductor")
                )
            ),
            cross_sections=tuple(
                _sequence(record["cross_sections"], declared.part("cross_sections"))
            ),
            producer=record["producer"],
        )


def read_surface_epr_correction(path: Path | str) -> SurfaceEprCorrection:
    """The correction record in the JSON file ``path``, as a producer such as the OrcaPen SC PDK writes it.

    Raises:
        ValueError: the file is not JSON, or its record is not a valid ``SURFACE_EPR_CORRECTION_SCHEMA`` payload.
    """
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            Declared(
                f"Surface-EPR correction file {str(path)!r}", _WHERE_RECORD
            ).refusal(f"is not JSON: {error}")
        ) from None
    return SurfaceEprCorrection.from_payload(payload)


def same_decimal(first: float, second: float) -> bool:
    """Whether two margins, films or thicknesses written as decimals are the same number."""
    return math.isclose(first, second, rel_tol=_SAME)


def _type_order(factor: EdgeFactor) -> int:
    """MA, MS, SA: the order a record lists its factors in."""
    return INTERFACE_TYPES.index(factor.interface_type)


def _cross_sections(values: Any, declared: Declared) -> tuple[Mapping[str, Any], ...]:
    """At least one cross-section, each a mapping of JSON values, frozen."""
    items = (
        tuple(values)
        if isinstance(values, Sequence) and not isinstance(values, str)
        else ()
    )
    if not items or any(not isinstance(item, Mapping) for item in items):
        raise ValueError(
            declared.refusal(
                "cross_sections must list at least one section the factors were computed on, each a mapping "
                f"such as its name, conductor width and gap; {found_text(values)}"
            )
        )
    for item in items:
        _require_json(item, declared.part("cross_sections"))
    return tuple(freeze_plain(item) for item in items)


def _producer(value: Any, declared: Declared) -> Mapping[str, Any]:
    """The producer, a mapping of JSON values whose ``name`` is non-empty text, frozen."""
    if (
        not isinstance(value, Mapping)
        or not isinstance(value.get("name"), str)
        or not value.get("name")
    ):
        raise ValueError(
            declared.refusal(
                f"producer must be a mapping naming who computed the factors in 'name'; {found_text(value)}"
            )
        )
    _require_json(value, declared.part("producer"))
    return freeze_plain(value)


def _require_json(value: Any, declared: Declared) -> None:
    """``value`` is JSON: text, finite numbers, true, false, null, lists and mappings with text keys."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(declared.expected("key", "text", key))
            _require_json(item, declared)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _require_json(item, declared)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(declared.expected("value", "a finite number", value))
    elif value is not None and not isinstance(value, (str, bool, int, float)):
        raise ValueError(
            declared.expected("value", "a JSON value", type(value).__name__)
        )


def _edge_factor(value: Any, declared: Declared) -> EdgeFactor:
    """One factor of a payload, with exactly its keys."""
    return EdgeFactor(
        **_fields(
            value,
            (
                "interface_type",
                "inner_margin_um",
                "outer_margin_um",
                "factor",
                "scope",
            ),
            declared,
        )
    )


def _fields(value: Any, keys: tuple[str, ...], declared: Declared) -> dict[str, Any]:
    """A payload mapping with exactly ``keys``; the record's own classes check the values."""
    item = _mapping(value, declared)
    if set(item) != set(keys):
        raise ValueError(declared.refusal(found_text(sorted(item), sorted(keys))))
    return {key: item[key] for key in keys}


def _mapping(value: Any, declared: Declared) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(declared.refusal(f"must be a mapping; {found_text(value)}"))
    return value


def _sequence(value: Any, declared: Declared) -> list[Any]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(declared.refusal(f"must be a list; {found_text(value)}"))
    return list(value)


def _finite(value: Any, declared: Declared) -> float:
    """``value`` as a float, when it is a finite real number (a bool is not)."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(declared.refusal(found_text(value, "a finite number")))
    return float(value)


def _positive(value: Any, declared: Declared) -> float:
    """``value`` as a float, when it is a finite positive real number."""
    number = _finite(value, declared)
    if number <= 0.0:
        raise ValueError(declared.refusal(found_text(number, "a positive number")))
    return number
