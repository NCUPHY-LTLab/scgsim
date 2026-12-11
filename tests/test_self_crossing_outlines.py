"""A drawn outline that crosses itself is a located layout refusal (Issue #338).

A bowtie, or an outline that loops back over its own area, does not say which area is metal.
It used to reach GEOS (``TopologyException: side location conflict``) or an internal winding
error; a symmetric bowtie has zero area and would have been dropped as empty.  It is now refused
where the outline crosses, before anything is rounded or left out.
"""

from __future__ import annotations

import pytest
from test_simulation_drc import layout_plan, two_pads

BOWTIE = ((0, 0), (20, 20), (20, 0), (0, 20))
# A square outline that turns back inside itself, crossing its own left edge at (5, 15).
LOOPED = ((0, 0), (20, 0), (20, 20), (5, 20), (5, 5), (15, 5), (15, 15), (0, 15))
# An outline whose notch only touches the bottom edge at (5, 0): no crossing.
NOTCH_TOUCHING = ((0, 0), (10, 0), (10, 10), (6, 10), (5, 0), (4, 10), (0, 10))


def refusal(component, **plan_options) -> str:
    """The message ``prepare()`` refuses the plan of ``component`` with."""
    with pytest.raises(ValueError) as refused:
        layout_plan(component, **plan_options).prepare()
    return str(refused.value)


def test_a_bowtie_is_refused_where_it_crosses_not_dropped_as_empty(monkeypatch):
    """The symmetric bowtie has zero signed area; it is refused at its crossing, not left out."""
    message = refusal(two_pads(monkeypatch, gap_um=10, pad=BOWTIE))

    assert message.startswith(
        "drawn polygon outline crosses itself: chip/pad on layer 1/0"
    )
    assert "crosses itself at (10.000, 10.000) um" in message
    assert "#rules-conductors" in message


def test_an_outline_that_loops_over_itself_is_refused_where_it_crosses(monkeypatch):
    """An outline turning back inside its own area is refused at the crossing on its left edge."""
    message = refusal(two_pads(monkeypatch, gap_um=10, pad=LOOPED))

    assert "the outline within (0.000, 0.000)..(20.000, 20.000) um" in message
    assert "crosses itself at (5.000, 15.000) um" in message


def test_the_crossing_is_placed_in_the_assembled_layout(monkeypatch):
    """In an occurrence turned by 90 degrees and moved, the local crossing (10, 10) lies at (90, 60)."""
    import gdsfactory as gf  # noqa: PLC0415 -- optional layout stack, imported only by the tests that need it

    device = two_pads(monkeypatch, gap_um=10, pad=BOWTIE)
    chip = gf.Component()
    reference = chip << device
    reference.rotate(90)
    reference.move((100, 50))
    chip.info["component_semantics"] = {"schema_version": 2, "conductor_regions": []}

    message = refusal(chip, instances={"chip/device": reference})

    assert "chip/device/pad" in message
    assert "crosses itself at (90.000, 60.000) um" in message


def test_an_outline_that_only_touches_itself_keeps_its_own_refusal(monkeypatch):
    """Touching at a point is not crossing: it stays the refusal of a boundary that meets itself."""
    message = refusal(two_pads(monkeypatch, gap_um=10, pad=NOTCH_TOUCHING))

    assert "crosses itself" not in message
    assert "its boundary meets itself at (5.000, 0.000) um" in message
