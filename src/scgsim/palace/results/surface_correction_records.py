"""What a Surface-EPR edge correction does with each surface unit of an Electrostatic run, and its values for voltages.

A **unit** is one whole-surface region of the run: a banded Surface-EPR row over all its bands
(``MA::chip/PAD__top``), or an unbanded row (an MA side wall on a gap edge or on none, a face with no gap edge).  The correction record
(``scgsim.semantics.surface_correction``) gives one factor F per interface type, and two margins x₀/2 and x₀;
``SurfaceUnit`` says what the correction does with one unit:

- ``corrected``: a banded unit with margin rows at x₀/2 and x₀.  Its corrected matrix is
  Cp(≥ x₀) + F · [Cp(≥ x₀/2) − Cp(≥ x₀)]: the part from x₀ inward as the 3D run has it, and F times the strip
  [x₀/2, x₀) for everything nearer the edge.
- ``replaced``: an MA side wall on a gap edge whose conductor's MA units are all corrected.  F_MA covers the side
  wall (Eq. S4 of Wang et al. 2015), so the side wall's 3D value is replaced along with the 3D strip [0, x₀/2).
  SGB keeps the side walls separate unbanded rows, the faces on a gap edge apart from the others; a side wall of a
  conductor with one corrected MA unit is listed with that unit (``sidewalls``), one of a conductor with several
  only in the MA total.
- ``kept_raw``: every other unit keeps its 3D value, and ``reason`` says why.  The MA side-wall row on no gap edge
  (such as a conductor's edge on the die edge with vacuum beyond it) is one of them, listed apart in its type's
  total (``sidewall_no_gap``).

Each unit also carries two flags (``UnitFlags``, ``surface_correction_flags``): its narrowest width or gap, and
whether it is a junction lead.  They mark it and change nothing the correction does.

What a run folder says that the rules read, and a saved result cannot rebuild from its regions, is kept as
``SurfaceFacts``: each whole surface's bands, margins, film and conductors (``UnitFacts``), each conductor's
thickness, and the correction record sealed with the run's plan, with the plan's facts of its conductors.  Whether
a side-wall row lies on a gap edge is on its region (``SurfaceSelection.sidewall_edge``).  The units are always
derived from the record, the regions and these facts (``surface_correction.apply_surface_correction``), when a run
is read and when a saved result is read back.

For one set of terminal voltages, ``corrected_surface_epr`` gives each unit's participation before and after
(``UnitCorrection``) and each interface type's totals (``TypeCorrection``), with Band0 [0, x₀/2), Band1
[x₀/2, x₀), Sidewall, the side walls on no gap edge and the interior (≥ x₀) listed apart.  Every value is a participation: a share of the
model's electric energy ½ vᴴ C v, which the correction does not change.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, NamedTuple

from scgsim.palace.results.energy_regions import EnergyRegion, SurfaceSelection
from scgsim.palace.results.surface_correction_flags import NOT_SEALED, UnitFlags
from scgsim.refusal import Declared, internal
from scgsim.semantics.surface_correction import (
    INTERFACE_TYPES,
    SurfaceEprCorrection,
)
from scgsim.semantics.surface_correction_seal import SealedSurfaceCorrection

CORRECTED = "corrected"
"""A banded unit corrected with its type's factor."""

REPLACED = "replaced"
"""An MA side wall on a gap edge whose 3D value F_MA replaces, with its conductor's corrected MA units."""

KEPT_RAW = "kept_raw"
"""A unit that keeps its 3D value; its ``reason`` says why."""

SEALED = "sealed"
"""The origin of a record the run folder holds, sealed with the plan the run was prepared with."""

ARGUMENT = "argument"
"""The origin of a record passed to ``electrostatic_result(surface_correction=...)``."""

_STATUSES = (CORRECTED, REPLACED, KEPT_RAW)
_ORIGINS = (SEALED, ARGUMENT)
_WHERE_PAYLOAD = "the payload passed to PalaceElectrostaticResult.from_payload"
_WHERE_UNITS = "the region passed to the result: use a whole-surface region of its surface correction"


@dataclass(frozen=True)
class SurfaceUnit:
    """One whole-surface unit of a run and what the correction does with it.

    ``region`` is the whole-surface region, ``status`` one of ``corrected``, ``replaced`` and ``kept_raw``, and
    ``reason`` says why a unit is replaced or kept raw (None for a corrected unit).  A corrected unit has its
    type's ``factor`` and its margin rows at x₀/2 (``inner``) and x₀ (``outer``), and ``sidewalls`` are the MA side
    walls replaced with it.  ``flags`` are its narrowest width or gap and whether it is a junction lead
    (``UnitFlags``), which change nothing the correction does; ``NOT_SEALED`` until the facts they come from are
    read.

    Raises on build:
        ValueError: the status is not one of the three, or the margin rows, factor and side walls do not fit it.
    """

    region: EnergyRegion
    status: str
    reason: str | None
    factor: float | None
    inner: EnergyRegion | None
    outer: EnergyRegion | None
    sidewalls: tuple[EnergyRegion, ...]
    flags: UnitFlags = NOT_SEALED

    def __post_init__(self) -> None:
        object.__setattr__(self, "sidewalls", tuple(self.sidewalls))
        corrected = self.status == CORRECTED
        fits = (
            self.status in _STATUSES
            and (self.reason is None) == corrected
            and (self.inner is not None and self.outer is not None) == corrected
            and (self.factor is not None) == (self.status != KEPT_RAW)
            and (not self.sidewalls or corrected)
            and isinstance(self.flags, UnitFlags)
        )
        if not fits:
            raise ValueError(
                Declared(f"surface unit {self.region.name!r}", _WHERE_PAYLOAD).refusal(
                    f"status {self.status!r} must be one of {list(_STATUSES)}: a corrected unit has a factor and "
                    "its two margin rows and no reason, a replaced side wall a factor and a reason, a unit kept "
                    "raw a reason alone"
                )
            )

    @property
    def name(self) -> str:
        """The unit's name, its whole-surface region's."""
        return self.region.name

    @property
    def interface_type(self) -> str:
        """MA, MS or SA."""
        return surface_type(self.region)

    def corrected_terms(self) -> tuple[tuple[EnergyRegion, float], ...]:
        """The regions and weights w whose sum Σ w · Cp(region) is the unit's corrected matrix.

        Cp(≥ x₀) + F · [Cp(≥ x₀/2) − Cp(≥ x₀)] for a corrected unit, the unit's own Cp kept raw, and nothing for a
        replaced side wall, whose value is in its conductor's corrected MA units.
        """
        if (
            self.status == CORRECTED
            and self.factor is not None
            and self.inner is not None
            and self.outer is not None
        ):
            return ((self.outer, 1.0 - self.factor), (self.inner, self.factor))
        if self.status == KEPT_RAW:
            return ((self.region, 1.0),)
        return ()


class UnitFacts(NamedTuple):
    """What a run folder says of one whole-surface unit: banded or not, its margins, its film and its conductors.

    The index map gives the first four; ``conductors`` are the conductors it lies on for MA and MS, and for SA
    those whose gap edges its bands are measured from, as the run's sidecar records them.
    """

    banded: bool
    margins_um: tuple[float, ...]
    film_thickness_m: float
    relative_permittivity: float
    conductors: tuple[str, ...] = ()


@dataclass(frozen=True)
class SurfaceFacts:
    """The facts of a run folder the correction reads, which a saved result keeps because its regions do not hold them.

    ``units`` are each whole surface's ``UnitFacts`` by its surface Index (from the index map and the sidecar),
    ``conductors_um`` each conductor's prism thicknesses in µm by Entity, 0 for a sheet (from the geometry sidecar),
    and ``sealed`` the correction record sealed with the run's plan, with the plan's facts of its conductors, or None
    when the run folder holds none.
    """

    units: Mapping[int, UnitFacts]
    conductors_um: Mapping[str, tuple[float, ...]]
    sealed: SealedSurfaceCorrection | None = None

    def __post_init__(self) -> None:
        for field in ("units", "conductors_um"):
            object.__setattr__(
                self,
                field,
                MappingProxyType(dict(sorted(getattr(self, field).items()))),
            )

    def to_payload(self) -> dict[str, Any]:
        """The facts as JSON lists, one entry per surface or conductor, and the sealed record as its payload."""
        return {
            "units": [
                {
                    "index": index,
                    "banded": fact.banded,
                    "margins_um": list(fact.margins_um),
                    "film_thickness_m": fact.film_thickness_m,
                    "relative_permittivity": fact.relative_permittivity,
                    "conductors": list(fact.conductors),
                }
                for index, fact in self.units.items()
            ],
            "conductors": [
                {"entity": entity_id, "thickness_um": list(values)}
                for entity_id, values in self.conductors_um.items()
            ],
            "sealed": None if self.sealed is None else self.sealed.to_payload(),
        }


@dataclass(frozen=True)
class AppliedSurfaceCorrection:
    """A correction record applied to one run: the record, the run's facts, how its conductor was checked, every unit.

    ``units`` are the run's whole-surface units in region order, each with what the correction does with it and
    its flags, and ``conductor_check`` says whether the run's conductors have the thickness of the record's 2D
    section: ``"matches: ..."``, ``"differs: ..."`` (the units on the others are kept raw), or ``"not evaluated:
    <why>"``.  Both are derived from ``record`` and ``facts`` by ``surface_correction.apply_surface_correction``,
    which builds this record; ``record_sha256`` names the record.  ``origin`` says where the record came from:
    ``"sealed"``, the record the run folder holds (``facts.sealed``), or ``"argument"``, one passed to
    ``electrostatic_result``, which takes the place of a sealed one; ``sealed_record_sha256`` names the sealed
    record, None when the run folder holds none.

    Raises on build:
        ValueError: ``origin`` is neither, or is ``"sealed"`` while the record is not the run folder's.
    """

    record: SurfaceEprCorrection
    facts: SurfaceFacts
    conductor_check: str
    units: tuple[SurfaceUnit, ...]
    origin: str = ARGUMENT

    def __post_init__(self) -> None:
        object.__setattr__(self, "units", tuple(self.units))
        if self.origin not in _ORIGINS or (
            self.origin == SEALED and self.sealed_record_sha256 != self.record_sha256
        ):
            raise ValueError(
                Declared("surface correction origin", _WHERE_PAYLOAD).refusal(
                    f"must be one of {list(_ORIGINS)}, and {SEALED!r} only for the record the run folder "
                    f"holds; found {self.origin!r} for record {self.record_sha256}, sealed "
                    f"{self.sealed_record_sha256}"
                )
            )

    @property
    def record_sha256(self) -> str:
        """The SHA-256 of the record's canonical payload."""
        return self.record.sha256

    @property
    def sealed_record_sha256(self) -> str | None:
        """The SHA-256 of the record sealed in the run folder, None when it holds none."""
        return None if self.facts.sealed is None else self.facts.sealed.record.sha256

    def unit(self, region: EnergyRegion) -> SurfaceUnit:
        """The unit whose whole-surface region is ``region``.

        Raises:
            KeyError: ``region`` is not a whole-surface region of the run.
        """
        for unit in self.units:
            if unit.region == region:
                return unit
        raise KeyError(
            Declared(
                f"region {getattr(region, 'name', region)!r}", _WHERE_UNITS
            ).refusal(
                f"is no whole-surface unit of the correction; its units are {[u.name for u in self.units]}"
            )
        )

    def to_payload(self) -> dict[str, Any]:
        """The record, the run's facts, and as a view the conductor check and the units, by surface Index.

        Reading it back derives the units and the check again from the record and the facts; the view must be
        what that gives.
        """
        return {
            "record": self.record.to_payload(),
            "record_sha256": self.record_sha256,
            "origin": self.origin,
            "facts": self.facts.to_payload(),
            "conductor_check": self.conductor_check,
            "units": [
                {
                    "index": unit.region.index,
                    "status": unit.status,
                    "reason": unit.reason,
                    "factor": unit.factor,
                    "inner_index": None if unit.inner is None else unit.inner.index,
                    "outer_index": None if unit.outer is None else unit.outer.index,
                    "sidewall_indices": [item.index for item in unit.sidewalls],
                    "narrowest_w_um": unit.flags.narrowest_w_um,
                    "narrowest_g_um": unit.flags.narrowest_g_um,
                    "narrowest_w_or_g": unit.flags.narrowest_w_or_g,
                    "junction_lead": unit.flags.junction_lead,
                }
                for unit in self.units
            ],
        }


@dataclass(frozen=True)
class _CorrectionColumns:
    """The columns a unit and a type total share, as participations.

    ``band0`` is [0, x₀/2), ``band1`` [x₀/2, x₀) and ``interior`` ≥ x₀ from the nearest gap edge, ``sidewall`` the
    replaced MA side walls (0 when none is); ``before`` is the 3D value and ``after`` the corrected one.  A value
    kept raw has none of the four (None).
    """

    band0: float | None
    band1: float | None
    interior: float | None
    sidewall: float | None
    factor: float | None
    before: float
    after: float

    @property
    def sidewall_plus_band0(self) -> float | None:
        """Sidewall + Band0: the 3D values the correction replaces."""
        if self.band0 is None or self.sidewall is None:
            return None
        return self.sidewall + self.band0

    @property
    def factor_times_band1(self) -> float | None:
        """F × Band1: what replaces them."""
        if self.factor is None or self.band1 is None:
            return None
        return self.factor * self.band1

    @property
    def absolute_difference(self) -> float:
        """After − before."""
        return self.after - self.before

    @property
    def relative_difference(self) -> float | None:
        """(After − before) ÷ before; None when before is 0."""
        return None if self.before == 0.0 else self.absolute_difference / self.before

    @property
    def run_ratio(self) -> float | None:
        """(Band0 + Band1 + Sidewall) ÷ Band1, the run's own 3D ratio: the factor that would leave it unchanged.

        None when Band1 is 0 or the value has no bands.
        """
        replaced = self.sidewall_plus_band0
        if replaced is None or self.band1 is None or self.band1 == 0.0:
            return None
        return (replaced + self.band1) / self.band1


@dataclass(frozen=True)
class UnitCorrection(_CorrectionColumns):
    """One unit's participation before and after the correction, for one set of terminal voltages.

    A corrected unit has Band0, Band1, the interior and the Sidewall of its replaced side walls: before is
    Band0 + Band1 + interior + Sidewall, the 3D value, and after is interior + F × Band1.  A unit kept raw, a side
    wall at no gap included, has no bands and no Sidewall (None), and before and after are its 3D value.
    """

    unit: SurfaceUnit


@dataclass(frozen=True)
class TypeCorrection(_CorrectionColumns):
    """One interface type's totals before and after the correction, for one set of terminal voltages.

    Band0, Band1, the interior and Sidewall add up over the type's corrected units and every replaced side wall,
    those listed with a unit and those in the total only; ``kept_raw`` adds up the units kept raw, and
    ``sidewall_no_gap`` the MA side walls on no gap edge among them (0 when there are none).  Before and after are
    the type's whole participation, ``kept_raw`` in both.  Without a corrected unit the bands are 0.
    """

    interface_type: str
    corrected_units: tuple[str, ...]
    sidewalls: tuple[str, ...]
    kept_raw_units: tuple[str, ...]
    kept_raw: float
    sidewall_no_gap: float


@dataclass(frozen=True)
class CorrectedSurfaceEpr:
    """The corrected Surface EPR of one set of terminal voltages, beside the participation as solved.

    ``units[region]`` is the ``UnitCorrection`` of each corrected unit and each unit kept raw, by its
    whole-surface region; a replaced side wall is in its unit's Sidewall or its type's.  ``by_type["MA"]`` is the
    ``TypeCorrection`` of each interface type the run has.
    """

    units: Mapping[EnergyRegion, UnitCorrection]
    by_type: Mapping[str, TypeCorrection]


def corrected_surface_epr(
    applied: AppliedSurfaceCorrection, participation: Mapping[EnergyRegion, float]
) -> CorrectedSurfaceEpr:
    """Each unit's and each type's participation before and after ``applied``, from the regions' ``participation``."""
    units = {
        unit.region: _unit_correction(unit, participation)
        for unit in applied.units
        if unit.status != REPLACED
    }
    types = [
        interface_type
        for interface_type in INTERFACE_TYPES
        if any(unit.interface_type == interface_type for unit in applied.units)
    ]
    return CorrectedSurfaceEpr(
        units=MappingProxyType(units),
        by_type=MappingProxyType(
            {
                interface_type: _type_correction(
                    interface_type, applied, units, participation
                )
                for interface_type in types
            }
        ),
    )


def on_no_gap_edge(region: EnergyRegion) -> bool:
    """Whether ``region`` is an MA side-wall row on no gap edge, as the index map records it."""
    selection = region.selection
    return (
        isinstance(selection, SurfaceSelection) and selection.sidewall_edge == "no_gap"
    )


def surface_type(region: EnergyRegion) -> str:
    """The interface type of a surface region: MA, MS or SA."""
    if not isinstance(region.selection, SurfaceSelection):
        raise TypeError(internal(f"region {region.name!r} is not a surface region"))
    return region.selection.interface_type


def _unit_correction(
    unit: SurfaceUnit, participation: Mapping[EnergyRegion, float]
) -> UnitCorrection:
    """One unit's columns: its bands from the differences of its margin rows, and its side walls."""
    whole = participation[unit.region]
    after = sum(
        weight * participation[region] for region, weight in unit.corrected_terms()
    )
    if unit.status != CORRECTED or unit.inner is None or unit.outer is None:
        return UnitCorrection(
            band0=None,
            band1=None,
            interior=None,
            sidewall=None,
            factor=None,
            before=whole,
            after=after,
            unit=unit,
        )
    inner = participation[unit.inner]
    interior = participation[unit.outer]
    sidewall = sum(participation[region] for region in unit.sidewalls)
    return UnitCorrection(
        band0=whole - inner,
        band1=inner - interior,
        interior=interior,
        sidewall=sidewall,
        factor=unit.factor,
        before=whole + sidewall,
        after=after,
        unit=unit,
    )


def _type_correction(
    interface_type: str,
    applied: AppliedSurfaceCorrection,
    units: Mapping[EnergyRegion, UnitCorrection],
    participation: Mapping[EnergyRegion, float],
) -> TypeCorrection:
    """The totals of one type: its corrected units with every replaced side wall, and its units kept raw apart."""
    of_type = [unit for unit in applied.units if unit.interface_type == interface_type]
    corrected = [units[unit.region] for unit in of_type if unit.status == CORRECTED]
    replaced = [unit for unit in of_type if unit.status == REPLACED]
    kept = [units[unit.region] for unit in of_type if unit.status == KEPT_RAW]
    # A side wall listed with a unit is in that unit's Sidewall already; one in the total only is added here.
    unlisted = [
        unit.region
        for unit in replaced
        if not any(unit.region in item.unit.sidewalls for item in corrected)
    ]
    sidewall = sum(item.sidewall or 0.0 for item in corrected) + sum(
        participation[region] for region in unlisted
    )
    kept_raw = sum(item.before for item in kept)
    no_gap = sum(item.before for item in kept if on_no_gap_edge(item.unit.region))
    factor = applied.record.factor(interface_type)
    return TypeCorrection(
        band0=sum(item.band0 or 0.0 for item in corrected),
        band1=sum(item.band1 or 0.0 for item in corrected),
        interior=sum(item.interior or 0.0 for item in corrected),
        sidewall=sidewall,
        factor=None if factor is None else factor.factor,
        before=sum(item.before for item in corrected)
        + sum(participation[region] for region in unlisted)
        + kept_raw,
        after=sum(item.after for item in corrected) + kept_raw,
        interface_type=interface_type,
        corrected_units=tuple(item.unit.name for item in corrected),
        sidewalls=tuple(unit.name for unit in replaced),
        kept_raw_units=tuple(item.unit.name for item in kept),
        kept_raw=kept_raw,
        sidewall_no_gap=no_gap,
    )
