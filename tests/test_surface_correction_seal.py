"""A Surface-EPR correction record sealed with its plan: the sealed record, and ``GeometryPlan.prepare()`` sealing it.

The layout is the two pads of ``test_simulation_drc``: a 20 µm square pad and a 30 µm by 20 µm electrode 10 µm to
its right, with the authored sheet ``chip/P1`` across the gap.  Its narrowest widths and gaps are worked from the
drawing: the pad 20 µm wide, the electrode 20 µm (its height), and 10 µm between them.  The factors are synthetic.
"""

from __future__ import annotations

import json

import pytest
from test_simulation_drc import MATERIALS, NO_VACUUM_STACK, two_pads

from scgsim.geometry import GeometryPlan, LumpedElement, LumpedPort
from scgsim.semantics import (
    ConductorFacts,
    EdgeFactor,
    SealedSurfaceCorrection,
    SectionConductor,
    SectionFilm,
    SurfaceEprCorrection,
)
from scgsim.semantics.surface_correction_seal import SEALED_SURFACE_CORRECTION_SCHEMA

NETS = {"pad": ("chip/pad",), "electrode": ("chip/electrode",)}
FILM = {"film_thickness_m": 2e-9, "permittivity": 4}


def record(margins=(0.5, 1.0), film=(2e-9, 4.0)) -> SurfaceEprCorrection:
    """A synthetic record for MA, with the plan's film and margins unless changed."""
    return SurfaceEprCorrection(
        factors=(EdgeFactor("MA", *margins, 2.5),),
        films={"MA": SectionFilm(*film)},
        conductor=SectionConductor(2e-7),
        cross_sections=({"name": "synthetic"},),
        producer={"name": "synthetic test"},
    )


def plan_of(monkeypatch, *, elements=(), margins=(0.5, 1.0)):
    """The two pads with their sheet, MA banded at ``margins``, and the lumped ``elements``."""
    plan = GeometryPlan(
        two_pads(monkeypatch, gap_um=10.0, port=True),
        root_id="chip",
        layer_stack=NO_VACUUM_STACK,
        material_records=MATERIALS,
        coupon_padding_um=0.0,
    )
    plan.set_vacuum_region((0.0, 0.0, 10.0))
    plan.set_nets(NETS)
    plan.set_surface_epr({"MA": {**FILM, "inset_margins_um": list(margins)}})
    plan.set_lumped_elements(elements)
    return plan


def test_the_sealed_record_reads_back_equal_and_refuses_what_it_cannot_hold():
    """Every value is checked: the schema, the keys, a length that is not positive, a conductor named twice."""
    sealed = SealedSurfaceCorrection(
        record(),
        (
            ConductorFacts("chip/pad_0000", 20.0, 10.0, ("chip/P1",)),
            ConductorFacts("chip/ground_0000", 30.0, None),
        ),
    )
    assert [item.entity for item in sealed.conductors] == [
        "chip/ground_0000",
        "chip/pad_0000",
    ]
    payload = json.loads(json.dumps(sealed.to_payload()))
    assert payload["schema_version"] == SEALED_SURFACE_CORRECTION_SCHEMA
    assert SealedSurfaceCorrection.from_payload(payload) == sealed
    assert sealed.conductor("chip/pad_0000").junctions == ("chip/P1",)
    assert sealed.conductor("chip/other") is None
    with pytest.raises(ValueError, match="schema_version must be"):
        SealedSurfaceCorrection.from_payload({**payload, "schema_version": "v0"})
    with pytest.raises(
        ValueError,
        match="found \\['conductors', 'extra', 'record', 'schema_version'\\]",
    ):
        SealedSurfaceCorrection.from_payload({**payload, "extra": 1})
    bad = {**payload["conductors"][0], "narrowest_gap_um": 0.0}
    with pytest.raises(ValueError, match="None or a positive length in µm"):
        SealedSurfaceCorrection.from_payload({**payload, "conductors": [bad]})
    with pytest.raises(
        ValueError, match="names conductors \\['chip/pad_0000'\\] more than once"
    ):
        SealedSurfaceCorrection(
            record(),
            (
                ConductorFacts("chip/pad_0000", 1.0, 1.0),
                ConductorFacts("chip/pad_0000", 2.0, 2.0),
            ),
        )


def test_prepare_seals_the_record_with_each_conductors_width_gap_and_junctions(
    monkeypatch,
):
    """The 1 nH element on P1 is a junction: both conductors its sheet lands on are its leads.

    A resistor on the sheet is no junction, and neither is an excitation port.
    """
    junction = LumpedElement("chip/P1", inductance_h=1e-9)
    sealed = _prepared(plan_of(monkeypatch, elements=[junction]), record())
    assert sealed.record == record()
    assert sealed.conductors == (
        ConductorFacts("chip/electrode_0000", 20.0, 10.0, ("chip/P1",)),
        ConductorFacts("chip/pad_0000", 20.0, 10.0, ("chip/P1",)),
    )
    for element in (
        LumpedElement("chip/P1", resistance_ohm=50.0),
        LumpedPort("chip/P1", reference_net="pad", impedance_ohm=50.0),
    ):
        sealed = _prepared(plan_of(monkeypatch, elements=[element]), record())
        assert {item.junctions for item in sealed.conductors} == {()}


def test_a_plan_without_a_record_seals_none_and_none_removes_it(monkeypatch):
    """Without a call, and after ``set_surface_epr_correction(None)``, the snapshot carries no record."""
    plan = plan_of(monkeypatch)
    assert plan.prepare().surface_epr_correction is None
    plan.set_surface_epr_correction(record())
    plan.set_surface_epr_correction(None)
    assert plan.prepare().surface_epr_correction is None


def test_a_record_that_is_not_one_is_refused_where_it_is_set(monkeypatch):
    """A mapping is not a record: the setter refuses it and names itself as the place to change."""
    plan = plan_of(monkeypatch)
    with pytest.raises(TypeError) as raised:
        plan.set_surface_epr_correction({"factors": []})
    assert str(raised.value).startswith(
        "record: record must be a SurfaceEprCorrection or None, not {'factors': []}"
    )
    assert str(raised.value).endswith(
        "Change it in the call to GeometryPlan.set_surface_epr_correction."
    )


def test_prepare_refuses_nothing_the_run_decides(monkeypatch):
    """What only the banded run can decide is checked when the Electrostatic config is written, not here.

    A spec that states its film in native units, whose metres need the run's length scale; per-conductor margins
    that match the record while the unused default does not; a type the plan does not band; another conductor
    thickness: each record is sealed as it is.
    """
    native = {
        "MA": {"thickness": 0.002, "permittivity": 4, "inset_margins_um": [0.5, 1.0]}
    }
    customised = {
        "MA": {
            **FILM,
            "inset_margins_um": [2.0, 4.0],
            "inset_margins_by_entity_um": {
                "chip/pad_0000": [0.5, 1.0],
                "chip/electrode_0000": [0.5, 1.0],
            },
        }
    }
    for specs in (native, customised):
        plan = plan_of(monkeypatch)
        plan.set_surface_epr(specs)
        assert _prepared(plan, record()).record == record()
    thick = SurfaceEprCorrection(
        factors=(EdgeFactor("MA", 0.5, 1.0, 2.5), EdgeFactor("SA", 0.5, 1.0, 3.0)),
        films={"MA": SectionFilm(2e-9, 4.0), "SA": SectionFilm(2e-9, 6.0)},
        conductor=SectionConductor(5e-7),
        cross_sections=({"name": "synthetic"},),
        producer={"name": "synthetic test"},
    )
    assert _prepared(plan_of(monkeypatch), thick).record == thick


def _prepared(
    plan: GeometryPlan, correction: SurfaceEprCorrection
) -> SealedSurfaceCorrection:
    plan.set_surface_epr_correction(correction)
    sealed = plan.prepare().surface_epr_correction
    assert sealed is not None
    return sealed
