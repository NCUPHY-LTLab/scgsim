"""Seal a plan's Surface-EPR correction record with the facts of its conductors, when ``prepare()`` runs.

``sealed_surface_correction`` runs two steps on the prepared input:

1. it measures each conductor's narrowest width and gap (``conductor_spacing``);
2. it names, for each conductor, the junctions whose sheet lands on it: the lumped elements with an inductance.

It refuses nothing.  Whether the record fits the run's films and margins can be decided only once the faces are
banded and the films are in metres: a Palace Electrostatic config checks it, by the rule the run is read with
(``scgsim.palace.results.surface_correction.require_record_fits``).  What the reading only flags is left to the
report, unit by unit: a conductor of another thickness than the record's section, a narrow conductor or gap, a
junction lead.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from scgsim.geometry.models.input import GeometryBuildInput
from scgsim.geometry.source.conductor_spacing import conductor_spacing
from scgsim.geometry.source.lumped_elements import LumpedElement, LumpedElementRecord
from scgsim.semantics.surface_correction import SurfaceEprCorrection
from scgsim.semantics.surface_correction_seal import (
    ConductorFacts,
    SealedSurfaceCorrection,
)


def sealed_surface_correction(
    record: SurfaceEprCorrection,
    build_input: GeometryBuildInput,
    lumped_elements: Sequence[LumpedElementRecord],
) -> SealedSurfaceCorrection:
    """``record`` sealed with the facts of each conductor of ``build_input``, in Entity order."""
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
