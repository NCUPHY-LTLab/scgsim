"""What a Surface-EPR edge correction does with each surface unit of an Electrostatic run, and its values for voltages.

A **unit** is one whole-surface region of the run: a banded Surface-EPR row over all its bands
(``MA::chip/PAD__top``), or an unbanded row (an MA side wall, a face with no gap edge).  The correction record
(``scgsim.semantics.surface_correction``) gives one factor F per interface type, and two margins x₀/2 and x₀;
``SurfaceUnit`` says what the correction does with one unit:

- ``corrected``: a banded unit with margin rows at x₀/2 and x₀.  Its corrected matrix is
  Cp(≥ x₀) + F · [Cp(≥ x₀/2) − Cp(≥ x₀)]: the part from x₀ inward as the 3D run has it, and F times the strip
  [x₀/2, x₀) for everything nearer the edge.
- ``replaced``: an MA side wall whose conductor's MA units are all corrected.  F_MA covers the side wall (Eq. S4
  of Wang et al. 2015), so the side wall's 3D value is replaced along with the 3D strip [0, x₀/2).  SGB keeps the
  side wall a separate unbanded row; a side wall of a conductor with one corrected MA unit is listed with that
  unit (``sidewalls``), one of a conductor with several only in the MA total.  A row that also holds faces on no
  gap edge (``non_gap_faces``, such as a conductor's edge on the die edge with vacuum beyond it) cannot be split
  in a run, since Palace integrates it as one row: it is replaced whole and flagged ``mixed``.
- ``kept_raw``: every other unit keeps its 3D value, and ``reason`` says why.

For one set of terminal voltages, ``corrected_surface_epr`` gives each unit's participation before and after
(``UnitCorrection``) and each interface type's totals (``TypeCorrection``), with Band0 [0, x₀/2), Band1
[x₀/2, x₀), Sidewall and the interior (≥ x₀) listed apart.  Every value is a participation: a share of the
model's electric energy ½ vᴴ C v, which the correction does not change.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from scgsim.palace.results.energy_regions import EnergyRegion, SurfaceSelection
from scgsim.refusal import Declared, found_text, internal
from scgsim.semantics.surface_correction import (
    INTERFACE_TYPES,
    SurfaceEprCorrection,
)

CORRECTED = "corrected"
"""A banded unit corrected with its type's factor."""

REPLACED = "replaced"
"""An MA side wall whose 3D value F_MA replaces, with its conductor's corrected MA units."""

KEPT_RAW = "kept_raw"
"""A unit that keeps its 3D value; its ``reason`` says why."""

_STATUSES = (CORRECTED, REPLACED, KEPT_RAW)
# Margins, films and thicknesses are written as decimal numbers in µm and metres; this tolerance absorbs their
# conversion only, never a physical difference.
_SAME = 1e-9
_WHERE_PAYLOAD = "the payload passed to PalaceElectrostaticResult.from_payload"
_WHERE_UNITS = "the region passed to the result: use a whole-surface region of its surface correction"


@dataclass(frozen=True)
class SurfaceUnit:
    """One whole-surface unit of a run and what the correction does with it.

    ``region`` is the whole-surface region, ``status`` one of ``corrected``, ``replaced`` and ``kept_raw``, and
    ``reason`` says why a unit is replaced or kept raw (None for a corrected unit).  A corrected unit has its
    type's ``factor`` and its margin rows at x₀/2 (``inner``) and x₀ (``outer``), and ``sidewalls`` are the MA side
    walls replaced with it.  ``narrowest_w_or_g_um`` is the narrowest conductor width or gap at the unit, below
    10 µm outside the paper's applicability; ``narrowest_w_or_g`` and ``junction_lead`` say what is known of
    either, ``"not evaluated: <why>"`` when SCGSim cannot tell from the run.  ``non_gap_faces`` are the faces of a
    replaced MA side wall that lie on no gap edge, and ``non_gap_length_um`` their length along the edge (None for
    a unit that is not an MA side wall).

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
    narrowest_w_or_g_um: float | None
    narrowest_w_or_g: str
    junction_lead: str
    non_gap_faces: tuple[str, ...] = ()
    non_gap_length_um: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "sidewalls", tuple(self.sidewalls))
        object.__setattr__(self, "non_gap_faces", tuple(self.non_gap_faces))
        corrected = self.status == CORRECTED
        fits = (
            self.status in _STATUSES
            and (self.reason is None) == corrected
            and (self.inner is not None and self.outer is not None) == corrected
            and (self.factor is not None) == (self.status != KEPT_RAW)
            and (not self.sidewalls or corrected)
            and (not self.non_gap_faces or self.status == REPLACED)
            and isinstance(self.narrowest_w_or_g, str)
            and isinstance(self.junction_lead, str)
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


@dataclass(frozen=True)
class AppliedSurfaceCorrection:
    """A correction record applied to one run: the record, how its conductor was checked, and every unit.

    ``units`` are the run's whole-surface units in region order, each with what the correction does with it.
    ``conductor_check`` says whether the run's conductors have the thickness of the record's 2D section:
    ``"matches: ..."``, ``"differs: ..."`` (the units on the others are kept raw), or ``"not evaluated: <why>"``.
    ``record_sha256`` names the record.
    """

    record: SurfaceEprCorrection
    conductor_check: str
    units: tuple[SurfaceUnit, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "units", tuple(self.units))
        problems = [
            problem
            for unit in self.units
            for problem in _unit_against_record(unit, self.record, self.units)
        ]
        if problems:
            raise ValueError(
                Declared("surface correction units", _WHERE_PAYLOAD).refusal(
                    "do not agree with their record and regions: " + "; ".join(problems)
                )
            )

    @property
    def record_sha256(self) -> str:
        """The SHA-256 of the record's canonical payload."""
        return self.record.sha256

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
        """The applied correction as JSON values, its units naming regions by their surface Index."""
        return {
            "record": self.record.to_payload(),
            "record_sha256": self.record_sha256,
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
                    "narrowest_w_or_g_um": unit.narrowest_w_or_g_um,
                    "narrowest_w_or_g": unit.narrowest_w_or_g,
                    "junction_lead": unit.junction_lead,
                    "non_gap_faces": list(unit.non_gap_faces),
                    "non_gap_length_um": unit.non_gap_length_um,
                }
                for unit in self.units
            ],
        }

    @classmethod
    def from_payload(
        cls, payload: Any, regions: Sequence[EnergyRegion]
    ) -> AppliedSurfaceCorrection:
        """Read what ``to_payload`` wrote, over the result's ``regions``, the record's hash checked.

        Raises:
            ValueError: a part is missing or malformed, the record's hash is not the one written, a unit names a
                region the result does not have, or a unit disagrees with the record: its factor is not its type's,
                or a margin row is not of its whole surface and type at the record's margin.
        """
        declared = Declared("payload surface_correction", _WHERE_PAYLOAD)
        part = _mapping(payload, declared)
        keys = {"record", "record_sha256", "conductor_check", "units"}
        if set(part) != keys:
            raise ValueError(declared.refusal(found_text(sorted(part), sorted(keys))))
        record = SurfaceEprCorrection.from_payload(part["record"])
        if record.sha256 != part["record_sha256"]:
            raise ValueError(
                declared.refusal(
                    "record_sha256 is not the hash of its record; "
                    + found_text(part["record_sha256"], record.sha256)
                )
            )
        surfaces = {
            region.index: region for region in regions if region.kind == "surface"
        }
        return cls(
            record=record,
            conductor_check=_text(part["conductor_check"], declared),
            units=tuple(
                _unit_from_payload(item, surfaces, declared)
                for item in _list(part["units"], declared)
            ),
        )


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
    those listed with a unit and those in the total only; ``kept_raw`` adds up the units kept raw.  Before and
    after are the type's whole participation, ``kept_raw`` in both.  Without a corrected unit the bands are 0.
    """

    interface_type: str
    corrected_units: tuple[str, ...]
    sidewalls: tuple[str, ...]
    kept_raw_units: tuple[str, ...]
    kept_raw: float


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


def same_number(first: float, second: float) -> bool:
    """Whether two margins, films or thicknesses written as decimals are the same number."""
    return math.isclose(first, second, rel_tol=_SAME)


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
    )


def _unit_against_record(
    unit: SurfaceUnit,
    record: SurfaceEprCorrection,
    units: Sequence[SurfaceUnit],
) -> list[str]:
    """Where a unit disagrees with the record it was decided from: its factor, its margin rows, its side walls.

    A payload repeats each unit's factor and names its margin rows by Index; a value that does not agree would
    give a plausible but wrong corrected participation, so it is refused rather than used.
    """
    problems: list[str] = []
    factor = record.factor(unit.interface_type)
    if unit.status != KEPT_RAW and (
        factor is None
        or unit.factor is None
        or not same_number(unit.factor, factor.factor)
    ):
        problems.append(
            f"{unit.name}: factor {found_text(unit.factor, None if factor is None else factor.factor)}, the "
            f"record's {unit.interface_type} factor"
        )
    if unit.status == CORRECTED and factor is not None:
        for row, margin in (
            (unit.inner, factor.inner_margin_um),
            (unit.outer, factor.outer_margin_um),
        ):
            selection = None if row is None else row.selection
            if not (
                isinstance(selection, SurfaceSelection)
                and selection.baseline_index == unit.region.index
                and selection.interface_type == unit.interface_type
                and selection.margin_um is not None
                and same_number(selection.margin_um, margin)
            ):
                problems.append(
                    f"{unit.name}: margin row {getattr(row, 'name', row)!r} is not its own row at {margin} µm"
                )
    replaced = {item.region for item in units if item.status == REPLACED}
    stray = [wall.name for wall in unit.sidewalls if wall not in replaced]
    if stray:
        problems.append(f"{unit.name}: side walls {stray} are not replaced side walls")
    return problems


def _unit_from_payload(
    value: Any, surfaces: Mapping[int, EnergyRegion], declared: Declared
) -> SurfaceUnit:
    """One unit of a payload, its regions found by surface Index among the result's regions."""
    keys = {
        "index",
        "status",
        "reason",
        "factor",
        "inner_index",
        "outer_index",
        "sidewall_indices",
        "narrowest_w_or_g_um",
        "narrowest_w_or_g",
        "junction_lead",
        "non_gap_faces",
        "non_gap_length_um",
    }
    item = _mapping(value, declared.part("unit"))
    if set(item) != keys:
        raise ValueError(
            declared.part("unit").refusal(found_text(sorted(item), sorted(keys)))
        )

    def region(index: Any) -> EnergyRegion:
        if type(index) is not int or index not in surfaces:
            raise ValueError(
                declared.part("unit").refusal(
                    f"names surface Index {index!r}, which is not a surface region of the result"
                )
            )
        return surfaces[index]

    return SurfaceUnit(
        region=region(item["index"]),
        status=item["status"],
        reason=None if item["reason"] is None else _text(item["reason"], declared),
        factor=None if item["factor"] is None else _number(item["factor"], declared),
        inner=None if item["inner_index"] is None else region(item["inner_index"]),
        outer=None if item["outer_index"] is None else region(item["outer_index"]),
        sidewalls=tuple(
            region(index) for index in _list(item["sidewall_indices"], declared)
        ),
        narrowest_w_or_g_um=None
        if item["narrowest_w_or_g_um"] is None
        else _number(item["narrowest_w_or_g_um"], declared),
        narrowest_w_or_g=_text(item["narrowest_w_or_g"], declared),
        junction_lead=_text(item["junction_lead"], declared),
        non_gap_faces=tuple(
            _text(face, declared) for face in _list(item["non_gap_faces"], declared)
        ),
        non_gap_length_um=None
        if item["non_gap_length_um"] is None
        else _number(item["non_gap_length_um"], declared),
    )


def _mapping(value: Any, declared: Declared) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(declared.refusal(f"must be a mapping; {found_text(value)}"))
    return value


def _list(value: Any, declared: Declared) -> list[Any]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(declared.refusal(f"must be a list; {found_text(value)}"))
    return list(value)


def _text(value: Any, declared: Declared) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(declared.refusal(found_text(value, "non-empty text")))
    return value


def _number(value: Any, declared: Declared) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(declared.refusal(found_text(value, "a finite number")))
    return float(value)
