"""Read an applied Surface-EPR correction back from a saved Electrostatic result: rebuilt, never trusted.

A saved result carries the correction record and where it came from (``origin``), the run folder's facts the
correction read (``SurfaceFacts``), and, as a readable view, the units and the conductor check.
``surface_correction_from_payload`` reads it back in steps:

1. the record, whose SHA-256 must be the one written;
2. the facts, which must name each whole surface of the result exactly once, give a thickness for every
   conductor an MA or MS surface lies on and every conductor a unit's facts name, and give an MA or MS unit
   exactly the conductors its region lies on, with the record sealed in the run folder, if any;
3. the units, their flags and the conductor check, derived again from the record and the facts by
   ``apply_surface_correction``, the rule a run is read with, so which units exist, their status, margin rows,
   factor and flags never come from the payload;
4. the written view, which must be what step 3 gives, unit for unit and once each: a payload that leaves a unit
   out, repeats one, or changes one is refused, naming each difference.

Only the facts cannot be derived: they come from the run folder's index map, geometry sidecar and sealed record,
which a saved result does not hold.  An MA or MS unit's conductors are the exception: they are the conductors its
region's entities name, so they are checked against the region.  An SA unit's conductors, those its bands are
measured from, come from the sidecar and are taken as written.  Whether an MA side wall lies on a gap edge is on
its region, which the result holds.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from scgsim.palace.results.energy_regions import EnergyRegion, SurfaceSelection
from scgsim.palace.results.surface_correction import (
    apply_surface_correction,
    whole_surfaces,
)
from scgsim.palace.results.surface_correction_flags import UnitFlags
from scgsim.palace.results.surface_correction_records import (
    AppliedSurfaceCorrection,
    SurfaceFacts,
    SurfaceUnit,
    UnitFacts,
)
from scgsim.refusal import Declared, found_text
from scgsim.semantics.surface_correction import SurfaceEprCorrection
from scgsim.semantics.surface_correction_seal import SealedSurfaceCorrection

_WHERE_PAYLOAD = "the payload passed to PalaceElectrostaticResult.from_payload"
_KEYS = {"record", "record_sha256", "origin", "facts", "conductor_check", "units"}
_UNIT_KEYS = {
    "index",
    "status",
    "reason",
    "factor",
    "inner_index",
    "outer_index",
    "sidewall_indices",
    "narrowest_w_um",
    "narrowest_g_um",
    "narrowest_w_or_g",
    "junction_lead",
}


def surface_correction_from_payload(
    payload: Any, regions: Sequence[EnergyRegion]
) -> AppliedSurfaceCorrection:
    """The correction a result's payload carries, rebuilt over the result's ``regions`` from its record and facts.

    Raises:
        ValueError: a part is missing or malformed; the record's hash is not the one written; the facts do not
            name each whole surface exactly once or leave out a conductor; the record does not fit the facts, or
            its origin is sealed while the facts seal another record; or the written units or conductor check
            are not what the record and facts give.
    """
    declared = Declared("payload surface_correction", _WHERE_PAYLOAD)
    part = _mapping(payload, declared)
    if set(part) != _KEYS:
        raise ValueError(declared.refusal(found_text(sorted(part), sorted(_KEYS))))
    record = _record(part, declared)
    facts = _facts(part["facts"], regions, declared.part("facts"))
    applied = apply_surface_correction(
        regions, facts, record, _text(part["origin"], declared)
    )
    surfaces = {
        region.index: region
        for region in regions
        if isinstance(region.selection, SurfaceSelection)
    }
    written = [
        _unit(item, surfaces, declared.part("unit"))
        for item in _list(part["units"], declared.part("units"))
    ]
    differences = _differences(written, applied, record)
    if part["conductor_check"] != applied.conductor_check:
        differences.append(
            "conductor_check "
            + found_text(part["conductor_check"], applied.conductor_check)
        )
    if differences:
        raise ValueError(
            declared.refusal(
                "is not what its record and the run's facts give: "
                + "; ".join(differences)
            )
        )
    return applied


def _record(part: Mapping[str, Any], declared: Declared) -> SurfaceEprCorrection:
    """The record, when its SHA-256 is the one written beside it."""
    record = SurfaceEprCorrection.from_payload(part["record"])
    if record.sha256 != part["record_sha256"]:
        raise ValueError(
            declared.refusal(
                "record_sha256 is not the hash of its record; "
                + found_text(part["record_sha256"], record.sha256)
            )
        )
    return record


def _facts(
    value: Any, regions: Sequence[EnergyRegion], declared: Declared
) -> SurfaceFacts:
    """The run folder's facts, each whole surface named exactly once."""
    part = _mapping(value, declared)
    keys = {"units", "conductors", "sealed"}
    if set(part) != keys:
        raise ValueError(declared.refusal(found_text(sorted(part), sorted(keys))))
    wholes = whole_surfaces(regions)
    units = {
        index: UnitFacts(
            banded=_boolean(item["banded"], declared),
            margins_um=tuple(
                _number(margin, declared)
                for margin in _list(item["margins_um"], declared)
            ),
            film_thickness_m=_number(item["film_thickness_m"], declared),
            relative_permittivity=_number(item["relative_permittivity"], declared),
            conductors=tuple(
                _text(entity, declared)
                for entity in _list(item["conductors"], declared)
            ),
        )
        for index, item in _exactly_once(
            part["units"],
            "index",
            {region.index for region in wholes},
            {
                "index",
                "banded",
                "margins_um",
                "film_thickness_m",
                "relative_permittivity",
                "conductors",
            },
            declared.part("units"),
        ).items()
    }
    # The thickness rule reads each unit's conductors: one without a thickness would pass it unchecked.
    named = {
        entity
        for region in wholes
        if isinstance(region.selection, SurfaceSelection)
        and region.selection.interface_type in {"MA", "MS"}
        for entity in region.selection.entities
    } | {entity for fact in units.values() for entity in fact.conductors}
    conductors = _exactly_once(
        part["conductors"],
        "entity",
        None,
        {"entity", "thickness_um"},
        declared.part("conductors"),
    )
    if missing := sorted(named - set(conductors)):
        raise ValueError(
            declared.part("conductors").refusal(
                "must give the thickness of every conductor an MA or MS surface lies on and every conductor a "
                f"unit's facts name; missing {missing}"
            )
        )
    _require_lying_conductors(wholes, units, set(conductors), declared.part("units"))
    return SurfaceFacts(
        units=units,
        conductors_um={
            entity: tuple(
                _number(value, declared)
                for value in _list(item["thickness_um"], declared)
            )
            for entity, item in conductors.items()
        },
        sealed=None
        if part["sealed"] is None
        else SealedSurfaceCorrection.from_payload(part["sealed"]),
    )


def _require_lying_conductors(
    wholes: Sequence[EnergyRegion],
    units: Mapping[int, UnitFacts],
    conductors: set[str],
    declared: Declared,
) -> None:
    """Refuse an MA or MS unit whose conductors are not those its region lies on, as ``unit_conductors`` gives them.

    The thickness rule reads a unit's conductors, so a list that left one out would correct a unit on a conductor
    of another thickness.
    """
    problems: list[str] = []
    for region in wholes:
        selection = region.selection
        if not isinstance(
            selection, SurfaceSelection
        ) or selection.interface_type not in {"MA", "MS"}:
            continue
        found = list(units[region.index].conductors)
        expected = sorted(set(selection.entities) & conductors)
        if found != expected:
            problems.append(f"{region.name}: conductors {found_text(found, expected)}")
    if problems:
        raise ValueError(
            declared.refusal(
                "must give an MA or MS unit the conductors its region lies on: "
                + "; ".join(problems)
            )
        )


def _exactly_once(
    value: Any,
    key: str,
    expected: set[Any] | None,
    keys: set[str],
    declared: Declared,
) -> dict[Any, Mapping[str, Any]]:
    """The entries of a list by ``key``, each named once, and exactly the ``expected`` ones when given."""
    items = [_mapping(item, declared) for item in _list(value, declared)]
    for item in items:
        if set(item) != keys:
            raise ValueError(declared.refusal(found_text(sorted(item), sorted(keys))))
    names = [item[key] for item in items]
    repeated = sorted(name for name, count in Counter(names).items() if count > 1)
    missing = [] if expected is None else sorted(expected - set(names))
    unknown = [] if expected is None else sorted(set(names) - expected)
    if repeated or missing or unknown:
        raise ValueError(
            declared.refusal(
                f"must name each once: repeated {repeated}, missing {missing}, unknown {unknown}"
            )
        )
    return {item[key]: item for item in items}


def _differences(
    written: Sequence[SurfaceUnit],
    applied: AppliedSurfaceCorrection,
    record: SurfaceEprCorrection,
) -> list[str]:
    """Where the written units are not the rebuilt ones: left out, repeated, unknown, out of order or changed."""
    names = [unit.name for unit in written]
    expected = [unit.name for unit in applied.units]
    counts = Counter(names)
    differences = [
        f"units {label} {found}"
        for label, found in (
            ("left out", [name for name in expected if name not in counts]),
            ("repeated", sorted(name for name, count in counts.items() if count > 1)),
            ("unknown", [name for name in names if name not in expected]),
        )
        if found
    ]
    if differences:
        return differences
    if names != expected:
        return [f"units out of order: {found_text(names, expected)}"]
    for found, unit in zip(written, applied.units, strict=True):
        differences.extend(_unit_differences(found, unit, record))
    return differences


def _unit_differences(
    found: SurfaceUnit, unit: SurfaceUnit, record: SurfaceEprCorrection
) -> list[str]:
    """Each field of a written unit that is not the rebuilt unit's, named."""
    differences: list[str] = []
    if found.factor != unit.factor:
        differences.append(
            f"{unit.name}: factor {found_text(found.factor, unit.factor)}, the record's "
            f"{unit.interface_type} factor"
        )
    factor = record.factor(unit.interface_type)
    for row, own, margin in (
        (found.inner, unit.inner, None if factor is None else factor.inner_margin_um),
        (found.outer, unit.outer, None if factor is None else factor.outer_margin_um),
    ):
        if row != own:
            differences.append(
                f"{unit.name}: margin row {getattr(row, 'name', row)!r} is not its own row at {margin} µm"
            )
    for field in ("status", "reason", "sidewalls", "flags"):
        if getattr(found, field) != getattr(unit, field):
            differences.append(
                f"{unit.name}: {field} {found_text(getattr(found, field), getattr(unit, field))}"
            )
    return differences


def _unit(
    value: Any, surfaces: Mapping[int, EnergyRegion], declared: Declared
) -> SurfaceUnit:
    """One written unit, its regions found by surface Index among the result's regions."""
    item = _mapping(value, declared)
    if set(item) != _UNIT_KEYS:
        raise ValueError(declared.refusal(found_text(sorted(item), sorted(_UNIT_KEYS))))

    def region(index: Any) -> EnergyRegion:
        if type(index) is not int or index not in surfaces:
            raise ValueError(
                declared.refusal(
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
        flags=UnitFlags(
            narrowest_w_um=_optional_number(item["narrowest_w_um"], declared),
            narrowest_g_um=_optional_number(item["narrowest_g_um"], declared),
            narrowest_w_or_g=_text(item["narrowest_w_or_g"], declared),
            junction_lead=_text(item["junction_lead"], declared),
        ),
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


def _boolean(value: Any, declared: Declared) -> bool:
    if not isinstance(value, bool):
        raise ValueError(declared.refusal(found_text(value, "true or false")))
    return value


def _optional_number(value: Any, declared: Declared) -> float | None:
    return None if value is None else _number(value, declared)


def _number(value: Any, declared: Declared) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(declared.refusal(found_text(value, "a finite number")))
    return float(value)
