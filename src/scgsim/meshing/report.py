"""The quality report: a JSON document and a short text summary of one meshing run.

Owns what a run says about itself: the recipe (name, version, parameters), the repair policy, the mesher
options and the budgets, the time budget of the model, the threshold, how the loop stopped, the counts
(with how many tetrahedra were below the threshold before the free-node moves, and how many nodes those
moved), and the bad elements that remain with their place, volume, groups and feature kinds.  A run that
stops without a clean mesh also says what the meshing-stage check finds in its model (``meshing_stage``:
every fine edge and face, wherever it is) and where its bad elements are (``stop_places``): each place in
micrometres with its worst element, and the findings there with their owner and fix.  The counts and the
minimum quality are measured on the linear mesh, before any elevation to a higher order; the report says
so.  All timings sit under one
``timing`` key, so two runs of the same input compare equal without it.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, TypedDict

from .findings import QUALITY_MEASURE, BadElement
from .fine_structure import FineFeature, FineStructureReport
from .mesher import MesherOptions
from .recipes import SizingRecipe
from .repair import Budgets, RepairOutcome, RepairPolicy, TimeBudget
from .stop_places import StopPlace

REPORT_VERSION = "scgsim.meshing.report/6"
MAX_LISTED_ELEMENTS = 200
# How many elements, and how many places, the text summary names.
_LISTED_IN_TEXT = 5
MEASURED_ON = "linear mesh before elevation"
_FOUND_AS = {"refuse": "refusal", "warn": "warning"}


class QualityReport(TypedDict):
    """Shape of the report; the nested records are plain JSON mappings."""

    report_version: str
    recipe: dict[str, Any]
    repair: dict[str, Any]
    mesher: dict[str, Any]
    quality_measure: str
    threshold: float
    stop: str
    rounds: int
    budgets: dict[str, Any]
    time_budget: dict[str, Any]
    mesh: dict[str, Any] | None
    history: list[dict[str, Any]]
    remaining_bad: dict[str, Any]
    # The meshing-stage check of the model (FineStructureReport.to_json); None for a delivered mesh.
    meshing_stage: dict[str, Any] | None
    stop_places: list[dict[str, Any]]  # empty for a clean stop
    timing: dict[str, Any]


@dataclass(frozen=True)
class RunSettings:
    """What the caller chose for a run, as the report records it."""

    threshold: float
    recipe: SizingRecipe
    repair: RepairPolicy
    mesher: MesherOptions
    budgets: Budgets
    time_budget: TimeBudget  # the limit and target for this model's footprint


def recipe_record(recipe: SizingRecipe) -> dict[str, Any]:
    """A recipe as the report and the Palace mesh manifest record it: name, version, and dataclass fields."""
    return {
        "name": recipe.name,
        "version": recipe.version,
        "parameters": asdict(recipe) if is_dataclass(recipe) else {},  # type: ignore[call-overload]
    }


def build_report(
    outcome: RepairOutcome,
    settings: RunSettings,
    total_seconds: float,
    places: Sequence[StopPlace] = (),
    meshing_stage: FineStructureReport | None = None,
) -> QualityReport:
    """The report of a finished loop.  ``mesh`` is ``None`` when no round produced a mesh.

    ``places`` are where the remaining bad elements are (see ``stop_places``); the most crowded are listed.
    ``meshing_stage`` is the meshing-stage check of the model, given for a stop; every finding is recorded.
    """
    audit = outcome.last_audit
    return QualityReport(
        report_version=REPORT_VERSION,
        recipe=recipe_record(settings.recipe),
        repair=asdict(settings.repair),
        mesher=asdict(settings.mesher),
        quality_measure=QUALITY_MEASURE,
        threshold=settings.threshold,
        stop=outcome.stop,
        rounds=outcome.rounds,
        budgets=asdict(settings.budgets),
        time_budget=asdict(settings.time_budget),
        mesh=None
        if audit is None
        else {
            "tetrahedra": audit.tetrahedra,
            "nodes": audit.nodes,
            "min_quality": audit.min_quality,
            "min_gamma": audit.min_gamma,
            "bad_count": audit.bad_count,
            "bad_before_moves": audit.bad_before_moves,
            "moved_nodes": audit.moved_nodes,
            "measured_on": MEASURED_ON,
            "geometry_order": outcome.geometry_order,
            "algorithm_3d": outcome.algorithm_3d,
            "fallback": outcome.fallback,
            "sized_curves": len(outcome.curve_sizes),
            "local_sizes": len(outcome.local_sizes),
            "smallest_local_size_um": min(
                (ball.size for ball in outcome.local_sizes), default=None
            ),
        },
        history=[asdict(record) for record in outcome.history],
        remaining_bad=_remaining_bad(
            audit.bad if audit else (), audit.bad_count if audit else 0
        ),
        meshing_stage=None if meshing_stage is None else meshing_stage.to_json(),
        stop_places=[place.to_json() for place in places[:MAX_LISTED_ELEMENTS]],
        timing={
            "total_seconds": total_seconds,
            "target_met": total_seconds <= settings.time_budget.target_seconds,
            "round_seconds": list(outcome.round_seconds),
            "mesh_seconds": audit.mesh_seconds if audit else None,
            "audit_seconds": audit.audit_seconds if audit else None,
        },
    )


def render_text(report: QualityReport) -> str:
    """A short human summary of ``report``."""
    mesh = report["mesh"]
    lines = [
        f"scgsim.meshing {report['recipe']['version']}: {_headline(report)}",
        f"  quality measure {report['quality_measure']}, threshold {report['threshold']:g}",
    ]
    if mesh is None:
        lines.append("  no round produced a mesh")
    else:
        fallback = f", fallback after {mesh['fallback']}" if mesh["fallback"] else ""
        lines.append(
            f"  {mesh['tetrahedra']} tetrahedra, min quality {mesh['min_quality']:.4g}, "
            f"{mesh['bad_count']} below the threshold ({mesh['measured_on']}); "
            f"algorithm {mesh['algorithm_3d']}{fallback}, geometry order {mesh['geometry_order']}"
        )
        lines.append(
            f"  {mesh['sized_curves']} sized curves, {mesh['local_sizes']} local sizes, smallest "
            f"{_size(mesh['smallest_local_size_um'])}"
        )
        if mesh["bad_before_moves"]:
            lines.append(
                f"  {mesh['bad_before_moves']} below the threshold before the free-node moves, "
                f"{mesh['moved_nodes']} node(s) moved"
            )
    remaining = report["remaining_bad"]
    for location, count in remaining["by_location"].items():
        lines.append(f"  remaining bad, {location}: {count}")
    for element in remaining["listed"][:_LISTED_IN_TEXT]:
        lines.append(f"    {_element_text(element)}")
    lines.extend(meshing_stage_lines(report))
    lines.extend(place_lines(report))
    budget = report["time_budget"]
    lines.append(
        f"  total {report['timing']['total_seconds']:.1f} s; limit {budget['limit_seconds']:.0f} s, "
        f"target {budget['target_seconds']:.0f} s for {_footprint(budget['footprint_mm2'])}"
    )
    return "\n".join(lines) + "\n"


def meshing_stage_lines(report: QualityReport) -> list[str]:
    """What the meshing-stage check found anywhere in the model of a stop, said before its places.

    A finding costs the repair loop rounds wherever it is, so a place with no finding of its own does not
    mean the layout has none.  Each class and measure gets its count, its smallest size, the count per owner
    and the smallest finding in full (:meth:`FineFeature.describe`, which states its owner and fix).
    """
    stage = report["meshing_stage"]
    if stage is None or not stage["findings"]:
        return []
    findings = [FineFeature.from_json(raw) for raw in stage["findings"]]
    classes: dict[tuple[bool, str, str], list[FineFeature]] = {}
    for finding in findings:
        classes.setdefault(
            (finding.action != "refuse", finding.rule, finding.measure), []
        ).append(finding)
    lines = [
        f"  the meshing-stage check of this model gave {len(findings)} finding(s); fine structure "
        "can cost the repair loop rounds wherever it is, so act on these as well as on the places below:"
    ]
    for group in (classes[key] for key in sorted(classes)):
        smallest = min(group, key=lambda f: (f.value, f.entity))
        owners = Counter(f.owner for f in group)
        lines.append(
            f"    {len(group)} class {smallest.rule} {_FOUND_AS[smallest.action]}(s), {smallest.measure} "
            f"down to {smallest.size}; by owner: "
            + ", ".join(f"{owner} {count}" for owner, count in sorted(owners.items()))
        )
        lines.append(f"      the smallest: {smallest.describe()}")
    lines.append(
        "    every finding is listed under meshing_stage.findings in the quality report (.quality.json)"
    )
    return lines


def place_lines(report: QualityReport) -> list[str]:
    """Where the bad elements of a stop are and who must act there, for the first few places."""
    lines = []
    for place in report["stop_places"][:_LISTED_IN_TEXT]:
        x, y, z = place["centre_um"]
        lines.append(
            f"  where: {place['bad_elements']} bad element(s) within {place['radius_um']:.4g} um of "
            f"({x:.4f}, {y:.4f}, {z:.4f}) um"
        )
        lines.append(f"    worst {_element_text(place['worst_element'])}")
        if not place["fine_structure"]:
            lines.append(
                "    no fine edge or face below the meshing-stage limits there: the mesher's to answer "
                "for; report it to SCGSim with this report"
            )
        for found in place["fine_structure"]:
            fx, fy, fz = found["location_um"]
            lines.append(
                f"    {found['owner']} must act: {found['rule']} {found['measure']} {found['size']} at "
                f"({fx:.4f}, {fy:.4f}, {fz:.4f}) um, {found['entity']}; fix: {found['fix']}"
            )
    return lines


def write_report(report: QualityReport, json_path: Path, text_path: Path) -> None:
    """Write the report as JSON to ``json_path`` and its text summary to ``text_path``."""
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    text_path.write_text(render_text(report), encoding="utf-8")


def _remaining_bad(bad: tuple[BadElement, ...], bad_count: int) -> dict[str, Any]:
    """Counts by location and the worst elements.  Elements the audit did not attribute are only counted."""
    by_location: dict[str, int] = {}
    for element in bad:
        by_location[element.location] = by_location.get(element.location, 0) + 1
    worst = sorted(bad, key=lambda e: (e.quality, e.element))[:MAX_LISTED_ELEMENTS]
    return {
        "count": bad_count,
        "by_location": dict(sorted(by_location.items())),
        "listed": [element.report_record() for element in worst],
    }


def _element_text(element: dict[str, Any]) -> str:
    """One listed bad element: its quality, where it is and in which volume, and what it touches."""
    x, y, z = element["centroid"]
    return (
        f"element {element['element']} quality {element['quality']:.3g} at ({x:.4f}, {y:.4f}, {z:.4f}) um "
        f"in {', '.join(element['volume_groups']) or '-'}, {element['location']} groups "
        f"{', '.join(element['groups']) or '-'} features {', '.join(element['feature_kinds']) or '-'}"
    )


def _headline(report: QualityReport) -> str:
    rounds = report["rounds"]
    plural = "" if rounds == 1 else "s"
    if report["stop"] == "clean":
        return f"clean after {rounds} refinement round{plural}"
    if report["stop"] == "report_only":
        return "delivered below the threshold, which this report-only recipe does not enforce"
    return f"stopped without a clean mesh ({report['stop']}) after {rounds} refinement round{plural}"


def _footprint(footprint_mm2: float | None) -> str:
    return (
        "an unread footprint" if footprint_mm2 is None else f"{footprint_mm2:.3g} mm2"
    )


def _size(size: float | None) -> str:
    return "-" if size is None else f"{size:.4g} um"
