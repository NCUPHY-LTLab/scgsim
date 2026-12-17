"""Apply a Surface-EPR edge correction record to the surface units of an Electrostatic run, when it is read.

``bind_surface_correction`` reads the run folder's facts (``SurfaceFacts``: each whole surface's bands, margins
and film from the index map and its conductors from the sidecar, each conductor's thickness from the sidecar, and
the correction record sealed with the run's plan) and hands them to ``apply_surface_correction``, the one rule a
saved result is read back with too.  It refuses a record that does not
fit the run, checks the run's conductors against the record's 2D section, and decides what the correction does
with each unit (``SurfaceUnit``, in ``surface_correction_records``):

- A banded unit whose margin rows at x₀/2 and x₀ exist is corrected with its type's factor.  Margin rows are found
  by their whole surface (``baseline_index``) and their margin (``margin_um``), never by name.
- An MA side wall on a gap edge is replaced when its conductor's banded MA units are all corrected: F_MA covers
  it.  It is kept raw when its conductor has no banded MA unit or one kept raw.  SGB writes the MA side walls of a
  conductor with a banded face as two rows, and the index map records which is which (``sidewall_edge``, on the
  region's selection): the row on no gap edge, such as the conductor's edge on the die edge with vacuum beyond
  it, is kept raw, since the paper's F_MA covers side walls at a gap only.  The side walls of a conductor with no
  banded face are one row, kept raw.
- Every other unit is kept raw, with the reason: the record has no factor for its type, one of its conductors is
  drawn thicker or thinner than the record's 2D section, it has no bands (the substrate underside, a face with no
  gap edge, a spec without margins), or it lacks a margin row because no part of it lies that far from a gap edge.

A unit's conductors are the conductors it lies on for MA and MS; for SA, those whose gap edges its bands are
measured from, which the sidecar records for each band family (an origin primitive of the family's support rings
names the source curves along it, and their Entities).  The record's F was computed in a 2D section with one
conductor thickness, so it does not fit a unit one of whose conductors has another.

Refused: a record whose film of a type differs from the run's Surface-EPR film of that type, a banded unit cut at
other margins than the record's, and a run whose geometry sidecar is missing or altered, so its conductors cannot
be checked.  A conductor of another thickness is not refused: the correction stays global, and only the units of
that conductor are kept raw and flagged (``conductor_check`` sums it up).  No unit is left out: a narrow structure
or a junction lead is corrected like any other unit and flagged (``surface_correction_flags``), from the facts of
its conductors that the plan sealed in the run folder.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import Any

from scgsim.geometry.source.surface_epr_specs import margins_of
from scgsim.palace.results.energy_regions import (
    EnergyRegion,
    SurfaceSelection,
    energy_regions,
)
from scgsim.palace.results.resolved_records import ResolvedRunData
from scgsim.palace.results.surface_contract import entry_rows, surface_epr_entries
from scgsim.palace.results.surface_correction_flags import unit_flags
from scgsim.palace.results.surface_correction_records import (
    ARGUMENT,
    CORRECTED,
    KEPT_RAW,
    REPLACED,
    AppliedSurfaceCorrection,
    SurfaceFacts,
    SurfaceUnit,
    UnitFacts,
    on_no_gap_edge,
    surface_type,
)
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared, found_text
from scgsim.semantics.surface_correction import (
    EdgeFactor,
    SurfaceEprCorrection,
    same_decimal,
)
from scgsim.semantics.surface_correction_seal import SealedSurfaceCorrection

SIDEWALL_ON_NO_GAP_EDGE = "side wall on no gap edge"
"""Why an MA side-wall row on no gap edge keeps its 3D value: F_MA covers side walls at a gap only."""

_WHERE_RECORD = (
    "the correction record passed to electrostatic_result(surface_correction=...): use one computed for "
    "this run's films and margins"
)


def bind_surface_correction(
    run: ResolvedRunData,
    regions: Sequence[EnergyRegion],
    record: SurfaceEprCorrection,
    *,
    origin: str,
    sealed: SealedSurfaceCorrection | None,
) -> AppliedSurfaceCorrection:
    """The correction ``record`` applied to the surface units of ``run``, whose regions are ``regions``.

    ``origin`` is ``"sealed"`` for the record the run folder holds and ``"argument"`` for one passed to
    ``electrostatic_result``; ``sealed`` is the run folder's sealed record, whose conductor facts flag the units
    whichever record is applied, or None.

    Raises:
        ValueError: the record's film of a type is not the run's, or a banded unit is cut at other margins than
            the record's; or the sidecar the run's mesh manifest seals is missing or altered.
    """
    index_map = run.provenance.index_map
    sidecar = run_sidecar(run)
    thicknesses = conductor_thicknesses_um(sidecar)
    conductors = unit_conductors(index_map, sidecar, set(thicknesses))
    facts = SurfaceFacts(
        units={
            index: fact._replace(conductors=conductors[index])
            for index, fact in unit_facts(index_map).items()
        },
        conductors_um=thicknesses,
        sealed=sealed,
    )
    return apply_surface_correction(regions, facts, record, origin)


def apply_surface_correction(
    regions: Sequence[EnergyRegion],
    facts: SurfaceFacts,
    record: SurfaceEprCorrection,
    origin: str = ARGUMENT,
) -> AppliedSurfaceCorrection:
    """``record`` applied to the units of ``regions``, from the run folder's ``facts``.

    The one rule for which units there are, what the correction does with each, how each is flagged, and the
    conductor check: the read-time binder calls it, and so does reading a saved result back, so neither trusts
    anything else.

    Raises:
        ValueError: the record's film of a type is not the run's, or a banded unit is cut at other margins than
            the record's; or ``origin`` is ``"sealed"`` for another record than the run folder's.
    """
    require_record_fits(regions, facts.units, record)
    units = surface_units(
        regions,
        facts,
        record,
        different_conductors(facts.conductors_um, record),
    )
    return AppliedSurfaceCorrection(
        record=record,
        facts=facts,
        conductor_check=conductor_check(facts.conductors_um, record, units),
        units=units,
        origin=origin,
    )


def require_record_fits_index_map(
    index_map: Mapping[str, Any], record: SurfaceEprCorrection, where: str
) -> None:
    """Refuse ``record`` for the run of ``index_map`` as its reading would (``require_record_fits``).

    A Palace Electrostatic config calls it before the run is handed off, so a run is never prepared with a
    record its reading refuses; ``where`` says where the record is changed.

    Raises:
        ValueError: the record's film of a type is not the run's, or a banded unit is cut at other margins.
    """
    require_record_fits(energy_regions(index_map), unit_facts(index_map), record, where)


def unit_facts(index_map: Mapping[str, Any]) -> dict[int, UnitFacts]:
    """The facts the index map gives of each whole-surface unit, by its surface Index; ``unit_conductors`` adds
    the conductors."""
    facts: dict[int, UnitFacts] = {}
    for entry in surface_epr_entries(index_map):
        if entry["baseline_index"] != entry["index"]:
            continue
        rows = entry_rows(entry)
        spec = entry["epr_spec"]
        facts[entry["index"]] = UnitFacts(
            banded=any(row["band"] is not None for row in rows),
            margins_um=tuple(
                float(margin)
                for margin in margins_of(
                    spec, {entity for row in rows for entity in row["entities"]}
                )
            ),
            film_thickness_m=float(spec["film_thickness_m"]),
            relative_permittivity=float(spec["permittivity"]),
        )
    return facts


def unit_conductors(
    index_map: Mapping[str, Any], sidecar: Mapping[str, Any], conductors: set[str]
) -> dict[int, tuple[str, ...]]:
    """The conductors of each whole-surface unit of the index map, by its surface Index.

    ``conductors`` are the run's conductor Entities.  A unit's are those it lies on, or for SA those whose gap
    edges its bands are measured from (``gap_edge_conductors``).
    """
    found: dict[int, tuple[str, ...]] = {}
    for entry in surface_epr_entries(index_map):
        if entry["baseline_index"] != entry["index"]:
            continue
        rows = entry_rows(entry)
        found[entry["index"]] = (
            gap_edge_conductors(sidecar, rows, conductors)
            if rows[0]["interface_type"] == "SA"
            else tuple(
                sorted({e for row in rows for e in row["entities"]} & conductors)
            )
        )
    return found


def gap_edge_conductors(
    sidecar: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], conductors: set[str]
) -> tuple[str, ...]:
    """The conductors whose gap edges the band rows ``rows`` are measured from, as the sidecar records them.

    A band row's group names its band family; the family's support rings list their primitives, a primitive whose
    bands are measured from it is a distance origin (``origin``), and it names the source curves drawn along it,
    one per Entity whose outline runs there.  An unbanded row has no family, so a unit of such rows has none.
    """
    families = {
        band["family"]
        for row in rows
        if (band := sidecar["group"][row["group"]].get("band")) is not None
    }
    found = {
        sidecar["source_curve"][source]["entity"]
        for ring in sidecar["support_ring"].values()
        if ring["family"] in families
        for primitive in ring["primitives"]
        if sidecar["support_primitive"][primitive]["origin"]
        for source in sidecar["support_primitive"][primitive]["sources"]
    }
    return tuple(sorted(found & conductors))


def require_record_fits(
    regions: Sequence[EnergyRegion],
    facts: Mapping[int, UnitFacts],
    record: SurfaceEprCorrection,
    where: str = _WHERE_RECORD,
) -> None:
    """Refuse a record whose film or margins differ from the run's for a type it has a factor for.

    F depends on the film it was computed with, and multiplies the strip between its own two margins: a run with
    another film, or banded at other margins, would take a factor that is not its own.

    Raises:
        ValueError: naming every unit whose film or margins differ.
    """
    problems: list[str] = []
    for whole in whole_surfaces(regions):
        interface_type = surface_type(whole)
        factor = record.factor(interface_type)
        if factor is None:
            continue
        fact = facts[whole.index]
        film = record.films[interface_type]
        if not film.matches(fact.film_thickness_m, fact.relative_permittivity):
            problems.append(
                f"{whole.name}: film {found_text((fact.film_thickness_m, fact.relative_permittivity), (film.thickness_m, film.relative_permittivity))} "
                "(thickness m, relative permittivity)"
            )
        margins = (factor.inner_margin_um, factor.outer_margin_um)
        if fact.banded and not factor.cut_at(fact.margins_um):
            problems.append(
                f"{whole.name}: margins {found_text(list(fact.margins_um), list(margins))} µm"
            )
    if problems:
        raise ValueError(
            Declared("Surface-EPR correction record", where).refusal(
                "does not fit the run: " + "; ".join(problems)
            )
        )


def run_sidecar(run: ResolvedRunData) -> Mapping[str, Any]:
    """The sidecar of the run's geometry, read only when its bytes are those the run's mesh manifest records.

    The mesh manifest, which the run's receipt seals, records the sidecar's path and SHA-256.

    Raises:
        ValueError: the sidecar is missing or its bytes are not the ones the mesh manifest records.
    """
    source = run.provenance.mesh_manifest.get("source")
    sidecar = source.get("sidecar") if isinstance(source, Mapping) else None
    recorded = sidecar if isinstance(sidecar, Mapping) else {}
    path = recorded.get("path")
    declared = Declared(f"geometry sidecar {path!r}", RETURNED_RUN_FOLDER)
    if not isinstance(path, str) or not (run.run_dir / path).is_file():
        raise ValueError(
            declared.refusal(
                "is not in the run folder where its mesh manifest records it, so the run's conductor "
                "thickness cannot be checked against the correction record"
            )
        )
    data = (run.run_dir / path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != recorded.get("sha256"):
        raise ValueError(
            declared.refusal(
                "is not the file the run's mesh manifest records: "
                + found_text(digest, recorded.get("sha256"))
            )
        )
    return json.loads(data)


def conductor_thicknesses_um(
    sidecar: Mapping[str, Any],
) -> dict[str, tuple[float, ...]]:
    """The thickness in µm of each conductor prism of the model, by Entity, from the run's sidecar.

    A sheet (Route A) has a thickness of 0 here: the sidecar draws it at one height.
    """
    thicknesses: dict[str, list[float]] = {}
    for entity_id, entity in sidecar["entity"].items():
        for prism in entity["prisms"]:
            if prism["kind"] == "conductor":
                bottom, top = prism["z_um"]
                thicknesses.setdefault(entity_id, []).append(float(top) - float(bottom))
    return {entity_id: tuple(values) for entity_id, values in thicknesses.items()}


def different_conductors(
    thicknesses_um: Mapping[str, tuple[float, ...]], record: SurfaceEprCorrection
) -> dict[str, tuple[float, ...]]:
    """The conductors drawn as a volume of another thickness than the record's section, with their thicknesses.

    F depends on the metal's thickness at the edge, so a unit on such a conductor would take a factor that is not
    its own.  A sheet, which a run draws at one height, is not compared.
    """
    expected_um = _section_thickness_um(record)
    return {
        entity_id: tuple(value for value in values if value > 0.0)
        for entity_id, values in sorted(thicknesses_um.items())
        if any(value > 0.0 and not same_decimal(value, expected_um) for value in values)
    }


def conductor_check(
    thicknesses_um: Mapping[str, tuple[float, ...]],
    record: SurfaceEprCorrection,
    units: Sequence[SurfaceUnit],
) -> str:
    """How the model's conductors compare with the record's 2D section, in words, after ``units`` were decided.

    ``"matches: ..."`` when every conductor drawn as a volume has the section's thickness, ``"differs: ..."``
    when some do not (their units, SA ones measured from them included, are kept raw, and it says when no unit
    is corrected at all), and
    ``"not evaluated: ..."`` when every conductor is a sheet.  Sheets beside volumes are named as not evaluated.
    """
    expected_um = _section_thickness_um(record)
    different = different_conductors(thicknesses_um, record)
    volumes = sorted(
        entity_id
        for entity_id, values in thicknesses_um.items()
        if any(value > 0.0 for value in values)
    )
    sheets = sorted(
        entity_id
        for entity_id, values in thicknesses_um.items()
        if any(value <= 0.0 for value in values)
    )
    if not volumes:
        return (
            f"not evaluated: the run draws its conductors {sheets} as sheets, whose thickness its records "
            "do not hold"
        )
    parts = (
        [
            f"differs: the conductors {different} (µm) are not {expected_um:g} µm thick, as the record's "
            "section, and their units are kept raw"
        ]
        if different
        else [
            f"matches: the conductors {volumes} are {expected_um:g} µm thick, as the record's section"
        ]
    )
    matching = [entity_id for entity_id in volumes if entity_id not in different]
    if different and matching:
        parts.append(f"matches for {matching}")
    if sheets:
        parts.append(f"not evaluated for the sheets {sheets}")
    if different and not any(unit.status == CORRECTED for unit in units):
        parts.append("no unit is corrected")
    return "; ".join(parts)


def surface_units(
    regions: Sequence[EnergyRegion],
    run_facts: SurfaceFacts,
    record: SurfaceEprCorrection,
    different: Mapping[str, tuple[float, ...]] = MappingProxyType({}),
) -> tuple[SurfaceUnit, ...]:
    """What the correction does with each whole-surface unit of ``regions``, and its flags, in region order.

    ``different`` are the conductors of another thickness than the record's section (``different_conductors``):
    a unit with one of them among its ``UnitFacts.conductors`` is kept raw.
    """
    facts = run_facts.units
    sealed = (
        None
        if run_facts.sealed is None
        else {item.entity: item for item in run_facts.sealed.conductors}
    )
    wholes = whole_surfaces(regions)
    margin_rows = [
        region
        for region in regions
        if isinstance(region.selection, SurfaceSelection)
        and region.selection.margin_um is not None
    ]
    faces = {
        whole: _on_other_thickness(whole, facts[whole.index], different, record)
        or _face_unit(whole, facts[whole.index], margin_rows, record)
        for whole in wholes
        if not is_ma_sidewall(whole)
    }
    walls = {
        whole: _on_other_thickness(whole, facts[whole.index], different, record)
        or _sidewall_unit(whole, faces, facts, record)
        for whole in wholes
        if is_ma_sidewall(whole)
    }
    # A side wall replaced with exactly one unit is listed with it.
    listed: dict[EnergyRegion, list[EnergyRegion]] = {}
    for wall, unit in walls.items():
        owner = _single_owner(wall, faces, facts)
        if unit.status == REPLACED and owner is not None:
            listed.setdefault(owner, []).append(wall)
    return tuple(
        replace(
            faces[whole] if whole in faces else walls[whole],
            sidewalls=tuple(listed.get(whole, ())),
            flags=unit_flags(facts[whole.index].conductors, sealed),
        )
        for whole in wholes
    )


def whole_surfaces(regions: Sequence[EnergyRegion]) -> list[EnergyRegion]:
    """The whole-surface regions of ``regions``: each its own baseline, with no margin."""
    return [
        region
        for region in regions
        if isinstance(region.selection, SurfaceSelection)
        and region.selection.baseline_index == region.index
    ]


def _on_other_thickness(
    whole: EnergyRegion,
    fact: UnitFacts,
    different: Mapping[str, tuple[float, ...]],
    record: SurfaceEprCorrection,
) -> SurfaceUnit | None:
    """A unit with a conductor of another thickness than the record's section, kept raw with the flag; else None.

    The unit's conductors are ``fact.conductors``: those it lies on, or for SA those its bands are measured from.
    A unit of a type the record has no factor for stays raw for that reason instead.
    """
    if record.factor(surface_type(whole)) is None:
        return None
    for entity_id in fact.conductors:
        if entity_id in different:
            thickness = ", ".join(f"{value:g}" for value in different[entity_id])
            return _kept_raw(
                whole,
                f"conductor {entity_id} is {thickness} µm thick, the record's factors are for "
                f"{_section_thickness_um(record):g} µm",
            )
    return None


def _section_thickness_um(record: SurfaceEprCorrection) -> float:
    """The thickness of the record's section conductor, in µm, as a run's sidecar gives thicknesses."""
    return record.conductor.thickness_m * 1e6


def _face_unit(
    whole: EnergyRegion,
    fact: UnitFacts,
    margin_rows: Sequence[EnergyRegion],
    record: SurfaceEprCorrection,
) -> SurfaceUnit:
    """A unit that is not an MA side wall: corrected when banded with both margin rows, else kept raw."""
    interface_type = surface_type(whole)
    factor = record.factor(interface_type)
    if factor is None:
        return _kept_raw(whole, f"the record has no {interface_type} factor")
    if not fact.banded:
        return _kept_raw(
            whole,
            f"no bands: the run's {interface_type} Surface-EPR spec asks for no inset margins"
            if not fact.margins_um
            else "no bands: no gap edge borders it, as on the substrate underside, and the correction is "
            "for surfaces at a gap",
        )
    inner = _margin_row(whole, factor.inner_margin_um, margin_rows)
    outer = _margin_row(whole, factor.outer_margin_um, margin_rows)
    if inner is None or outer is None:
        missing = [
            margin
            for margin, row in (
                (factor.inner_margin_um, inner),
                (factor.outer_margin_um, outer),
            )
            if row is None
        ]
        return _kept_raw(
            whole,
            f"no margin row at {missing} µm: no part of it lies that far from a gap edge",
        )
    return _unit(whole, CORRECTED, None, factor, (inner, outer))


def _sidewall_unit(
    wall: EnergyRegion,
    faces: Mapping[EnergyRegion, SurfaceUnit],
    facts: Mapping[int, UnitFacts],
    record: SurfaceEprCorrection,
) -> SurfaceUnit:
    """An MA side wall: on a gap edge, replaced when its conductor's banded MA units are all corrected; else raw."""
    factor = record.factor("MA")
    if factor is None:
        return _kept_raw(wall, "the record has no MA factor")
    if on_no_gap_edge(wall):
        return _kept_raw(wall, SIDEWALL_ON_NO_GAP_EDGE)
    owners = _owners(wall, faces, facts)
    if not owners:
        return _kept_raw(
            wall,
            "no MA face of its conductor is banded, so no corrected MA unit's F_MA × Band1 stands for this "
            "side wall",
        )
    raw = [faces[owner].name for owner in owners if faces[owner].status != CORRECTED]
    if raw:
        return _kept_raw(wall, f"its conductor's MA units {raw} are kept raw")
    names = [faces[owner].name for owner in owners]
    reason = (
        f"replaced by F_MA × Band1 of {names[0]}"
        if len(owners) == 1
        else f"replaced by F_MA × Band1 of {names}; in the MA total only, as it belongs to no single unit"
    )
    return _unit(wall, REPLACED, reason, factor)


def _owners(
    wall: EnergyRegion,
    faces: Mapping[EnergyRegion, SurfaceUnit],
    facts: Mapping[int, UnitFacts],
) -> list[EnergyRegion]:
    """The banded MA units on the same conductor Entities as side wall ``wall``."""
    return [
        face
        for face in faces
        if surface_type(face) == "MA"
        and facts[face.index].banded
        and _entities(face) == _entities(wall)
    ]


def _single_owner(
    wall: EnergyRegion,
    faces: Mapping[EnergyRegion, SurfaceUnit],
    facts: Mapping[int, UnitFacts],
) -> EnergyRegion | None:
    """The one banded MA unit of the side wall's conductor, or None when it has none or several."""
    owners = _owners(wall, faces, facts)
    return owners[0] if len(owners) == 1 else None


def is_ma_sidewall(region: EnergyRegion) -> bool:
    """Whether ``region`` is an MA side wall: an unbanded row of a conductor's side walls, on a gap edge or not."""
    selection = region.selection
    return (
        isinstance(selection, SurfaceSelection)
        and selection.interface_type == "MA"
        and selection.face_kinds == ("sidewall",)
    )


def _entities(region: EnergyRegion) -> tuple[str, ...]:
    selection = region.selection
    return selection.entities if isinstance(selection, SurfaceSelection) else ()


def _margin_row(
    whole: EnergyRegion, margin_um: float, margin_rows: Sequence[EnergyRegion]
) -> EnergyRegion | None:
    """The margin row of ``whole`` at ``margin_um``, found by its baseline and margin, or None."""
    for row in margin_rows:
        selection = row.selection
        if (
            isinstance(selection, SurfaceSelection)
            and selection.baseline_index == whole.index
            and selection.margin_um is not None
            and same_decimal(selection.margin_um, margin_um)
        ):
            return row
    return None


def _kept_raw(whole: EnergyRegion, reason: str) -> SurfaceUnit:
    return _unit(whole, KEPT_RAW, reason)


def _unit(
    whole: EnergyRegion,
    status: str,
    reason: str | None,
    factor: EdgeFactor | None = None,
    margin_rows: tuple[EnergyRegion, EnergyRegion] | None = None,
) -> SurfaceUnit:
    """A unit, its flags still to come; ``margin_rows`` are a corrected unit's at x₀/2 and x₀."""
    inner, outer = (None, None) if margin_rows is None else margin_rows
    return SurfaceUnit(
        region=whole,
        status=status,
        reason=reason,
        factor=None if factor is None else factor.factor,
        inner=inner,
        outer=outer,
        sidewalls=(),
    )
