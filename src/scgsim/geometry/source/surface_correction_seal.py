"""Seal a plan's Surface-EPR correction record with the facts of its conductors, when ``prepare()`` runs.

``sealed_surface_correction`` runs three steps on the prepared input:

1. it refuses a record that does not fit the plan's Surface-EPR specs, so a run is never handed off with a record
   its reading would refuse: for each type the record has a factor for and the plan bands, the film must be the
   spec's, and every list of inset margins the spec cuts must hold the factor's two margins;
2. it measures each conductor's narrowest width and gap (``conductor_spacing``);
3. it names, for each conductor, the junctions whose sheet lands on it: the lumped elements with an inductance.

What it does not refuse it leaves to the report, which flags it unit by unit: a conductor of another thickness
than the record's section, a narrow conductor or gap, a junction lead.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from scgsim.geometry.models.input import GeometryBuildInput
from scgsim.geometry.source.conductor_spacing import conductor_spacing
from scgsim.geometry.source.lumped_elements import LumpedElement, LumpedElementRecord
from scgsim.refusal import Declared, found_text
from scgsim.semantics.surface_correction import SurfaceEprCorrection
from scgsim.semantics.surface_correction_seal import (
    ConductorFacts,
    SealedSurfaceCorrection,
)

_WHERE_RECORD = (
    "the record given to GeometryPlan.set_surface_epr_correction, or the plan's Surface-EPR specs "
    "(GeometryPlan.set_surface_epr): use a record computed for the plan's films and margins"
)


def sealed_surface_correction(
    record: SurfaceEprCorrection,
    build_input: GeometryBuildInput,
    surface_epr_specs: Mapping[str, Mapping[str, Any]] | None,
    lumped_elements: Sequence[LumpedElementRecord],
) -> SealedSurfaceCorrection:
    """``record`` sealed with the facts of each conductor of ``build_input``, in Entity order.

    Raises:
        ValueError: the record's film of a type the plan bands is not the plan's, or a list of inset margins of
            that type lacks one of the factor's margins.
    """
    require_record_fits_specs(record, surface_epr_specs or {})
    spacing = conductor_spacing(build_input)
    junctions = junctions_by_conductor(lumped_elements)
    return SealedSurfaceCorrection(
        record=record,
        conductors=tuple(
            ConductorFacts(
                entity=entity,
                narrowest_width_um=facts.width_um,
                narrowest_gap_um=facts.gap_um,
                junctions=tuple(junctions.get(entity, ())),
            )
            for entity, facts in sorted(spacing.items())
        ),
    )


def require_record_fits_specs(
    record: SurfaceEprCorrection, specs: Mapping[str, Mapping[str, Any]]
) -> None:
    """Refuse a record whose film or margins differ from the plan's spec of a type it has a factor for.

    The film and margin rules are the record's own (``SectionFilm.matches``, ``EdgeFactor.cut_at``), which a run
    is read by too; a type the plan has no spec for has no unit to correct, and a spec without margins no banded
    unit.

    Raises:
        ValueError: naming each type whose film differs and each list of margins without the factor's.
    """
    problems: list[str] = []
    for factor in record.factors:
        spec = specs.get(factor.interface_type)
        if spec is None:
            continue
        film = record.films[factor.interface_type]
        found = (float(spec["film_thickness_m"]), float(spec["permittivity"]))
        if not film.matches(*found):
            problems.append(
                f"{factor.interface_type} film "
                f"{found_text(found, (film.thickness_m, film.relative_permittivity))} "
                "(thickness m, relative permittivity)"
            )
        margins = [factor.inner_margin_um, factor.outer_margin_um]
        for where, cut in _margin_lists(spec):
            if cut and not factor.cut_at(cut):
                problems.append(
                    f"{factor.interface_type} {where} {found_text(list(cut), margins)} µm"
                )
    if problems:
        raise ValueError(
            Declared("Surface-EPR correction record", _WHERE_RECORD).refusal(
                "does not fit the plan: " + "; ".join(problems)
            )
        )


def junctions_by_conductor(
    lumped_elements: Sequence[LumpedElementRecord],
) -> dict[str, list[str]]:
    """The names of the junctions whose sheet lands on each conductor, by Entity, in the plan's order.

    A junction is a ``LumpedElement`` with an inductance; its sheet lands on two conductors, its leads.
    """
    junctions: dict[str, list[str]] = defaultdict(list)
    for element in lumped_elements:
        declaration = element.declaration
        if (
            isinstance(declaration, LumpedElement)
            and declaration.inductance_h is not None
        ):
            for end in (element.start, element.end):
                junctions[end.source_entity_id].append(element.name)
    return dict(junctions)


def _margin_lists(
    spec: Mapping[str, Any],
) -> Sequence[tuple[str, Sequence[float]]]:
    """Each list of inset margins a spec cuts: its own, and each customised conductor's."""
    lists: list[tuple[str, Sequence[float]]] = [
        ("inset_margins_um", spec.get("inset_margins_um") or ())
    ]
    for entity, margins in sorted(
        (spec.get("inset_margins_by_entity_um") or {}).items()
    ):
        lists.append((f"inset_margins_by_entity_um[{entity!r}]", margins or ()))
    return lists
