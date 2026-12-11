"""The two flags of a Surface-EPR correction unit: its narrowest width or gap, and whether it is a junction lead.

The correction stays global: every banded unit is corrected with its type's factor whatever its flags say, as the
Human decided for the first version.  The flags mark the units where the paper's 2D section may not stand for the
layout, for later work on them:

- **narrowest w or g**: Wang et al. 2015 validated their factors on pads and gaps of at least 10 µm
  (``WANG_2015_SMALLEST_FEATURE_UM``).  A unit whose conductors' narrowest width or gap is smaller is outside that
  range;
- **junction lead**: a unit on a conductor a junction's sheet lands on.  The paper corrects a lead by a local 3D
  model and Smirnov et al. (arXiv:2311.16794) give it its own factor F′; SCGSim applies neither yet.

A unit's conductors (``UnitFacts.conductors``) are the conductors it lies on for MA and MS, and for SA those whose
gap edges its bands are measured from.  What is known of them comes from the plan the run was prepared with
(``ConductorFacts``, sealed in the run folder); ``unit_flags`` words the flags from them, and says ``"not evaluated:
<why>"`` where they are not known, never a guess.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from scgsim.semantics.surface_correction import WANG_2015_SMALLEST_FEATURE_UM
from scgsim.semantics.surface_correction_seal import ConductorFacts

OUTSIDE_PAPER_RANGE = "outside the paper's validated range"
"""How the narrowest-width-or-gap flag of a unit narrower than 10 µm begins."""

WITHIN_PAPER_RANGE = "within the paper's validated range"
"""How the narrowest-width-or-gap flag of a unit whose width and gap are at least 10 µm begins."""

JUNCTION_LEAD = "junction lead"
"""How the junction flag of a unit on a junction's conductor begins."""

NO_JUNCTION_LEAD = "no junction lead"
"""How the junction flag of a unit no junction lands on begins."""

NOT_EVALUATED = "not evaluated"
"""How a flag SCGSim cannot evaluate begins; the reason follows."""

_NOT_SEALED = (
    f"{NOT_EVALUATED}: the run folder holds no correction record sealed with its plan, so the plan's conductors "
    "were not measured; set the record on the plan (GeometryPlan.set_surface_epr_correction) to have them"
)
_NO_CONDUCTOR = (
    f"{NOT_EVALUATED}: no conductor lies under it or borders it at a gap edge"
)


@dataclass(frozen=True)
class UnitFlags:
    """The flags of one unit: its conductors' narrowest width and gap in µm, and the two flags in words.

    ``narrowest_w_um`` and ``narrowest_g_um`` are the least of its conductors' narrowest widths and gaps, None
    when not known (or, for a gap, when no other conductor lies opposite them).  ``narrowest_w_or_g`` begins
    ``OUTSIDE_PAPER_RANGE``, ``WITHIN_PAPER_RANGE`` or ``NOT_EVALUATED``, and ``junction_lead`` ``JUNCTION_LEAD``,
    ``NO_JUNCTION_LEAD`` or ``NOT_EVALUATED``; the reason follows a colon.
    """

    narrowest_w_um: float | None
    narrowest_g_um: float | None
    narrowest_w_or_g: str
    junction_lead: str


NOT_SEALED = UnitFlags(None, None, _NOT_SEALED, _NOT_SEALED)
"""The flags of every unit of a run folder without a sealed correction record."""


def unit_flags(
    conductors: Sequence[str], sealed: Mapping[str, ConductorFacts] | None
) -> UnitFlags:
    """The flags of a unit on ``conductors``, from the plan's ``sealed`` facts by Entity (None without a seal)."""
    if sealed is None:
        return NOT_SEALED
    if not conductors:
        return UnitFlags(
            None,
            None,
            _NO_CONDUCTOR,
            f"{NO_JUNCTION_LEAD}: no conductor lies under it or borders it",
        )
    missing = [entity for entity in conductors if entity not in sealed]
    if missing:
        reason = f"{NOT_EVALUATED}: the plan the run was prepared with sealed no facts of its conductors {missing}"
        return UnitFlags(None, None, reason, reason)
    facts = [sealed[entity] for entity in conductors]
    widths = [item.narrowest_width_um for item in facts]
    gaps = [
        item.narrowest_gap_um for item in facts if item.narrowest_gap_um is not None
    ]
    width = min((value for value in widths if value is not None), default=None)
    gap = min(gaps, default=None)
    return UnitFlags(
        narrowest_w_um=width,
        narrowest_g_um=gap,
        narrowest_w_or_g=_narrowest_flag(width, gap, conductors, None in widths),
        junction_lead=_junction_flag(facts),
    )


def _narrowest_flag(
    width: float | None,
    gap: float | None,
    conductors: Sequence[str],
    unknown_width: bool,
) -> str:
    """The narrowest-width-or-gap flag: outside when either is below 10 µm, within when both are known and not."""
    smallest = WANG_2015_SMALLEST_FEATURE_UM
    below = [
        f"{name} {value:g} µm"
        for name, value in (("w", width), ("g", gap))
        if value is not None and value < smallest
    ]
    if below:
        return f"{OUTSIDE_PAPER_RANGE}: {' and '.join(below)} below the {smallest:g} µm of Wang et al. 2015"
    if unknown_width:
        return (
            f"{NOT_EVALUATED}: no two edges of the outline of a conductor of {list(conductors)} lie opposite "
            "each other, so its width is not known"
        )
    gap_text = (
        f"g {gap:g} µm" if gap is not None else "no other conductor lies opposite it"
    )
    return f"{WITHIN_PAPER_RANGE}: w {width:g} µm, {gap_text}; at least {smallest:g} µm"


def _junction_flag(facts: Sequence[ConductorFacts]) -> str:
    """The junction flag: the junctions on the unit's conductors, by conductor, or that there are none."""
    leads = {item.entity: list(item.junctions) for item in facts if item.junctions}
    if leads:
        return f"{JUNCTION_LEAD}: junctions land on its conductors {leads}; no lead correction (F′) is applied"
    return f"{NO_JUNCTION_LEAD}: no junction lands on its conductors {[item.entity for item in facts]}"
