"""The two flags of each Surface-EPR correction unit: its narrowest width or gap, and whether it is a junction lead.

The worked examples are those of ``scgsim.geometry.source.conductor_spacing``: a 7 µm line in 6 µm gaps, a 200 µm
pad in a 30 µm gap, the pad with a 2 µm lead.  The units are the synthetic ones of
``palace_surface_correction_support``, with facts of their conductors as a plan would seal them; the SA units'
conductors are traced on a real banded SGB sidecar of the pad in ground.
"""

from __future__ import annotations

import json

import pytest
from palace_sgb_support import sidecar_of, surface_epr_specs
from palace_surface_correction_support import FACTS, record, result
from sgb_inputs import gds_pad_in_ground

from scgsim.geometry.surface_epr.insets import inset_requests
from scgsim.palace import PalaceElectrostaticResult
from scgsim.palace.results.surface_correction import (
    apply_surface_correction,
    gap_edge_conductors,
)
from scgsim.palace.results.surface_correction_flags import NOT_SEALED, unit_flags
from scgsim.palace.results.surface_correction_records import SurfaceFacts
from scgsim.semantics import ConductorFacts, SealedSurfaceCorrection

LINE = ConductorFacts("line", 7.0, 6.0)
PAD = ConductorFacts("pad", 200.0, 30.0)
PAD_WITH_LEAD = ConductorFacts("pad", 2.0, 30.0, ("chip/JJ",))
EXACTLY_10 = ConductorFacts("pad", 20.0, 10.0)
ALONE = ConductorFacts("alone", 50.0, None)
TRIANGLE = ConductorFacts("triangle", None, 20.0)
WANG = "below the 10 µm of Wang et al. 2015"


def by_entity(*facts: ConductorFacts) -> dict[str, ConductorFacts]:
    """The facts by Entity, as a unit's flags read them."""
    return {item.entity: item for item in facts}


@pytest.mark.parametrize(
    ("facts", "conductors", "w", "g", "narrowest"),
    [
        (
            LINE,
            ("line",),
            7.0,
            6.0,
            f"outside the paper's validated range: w 7 µm and g 6 µm {WANG}",
        ),
        (
            PAD,
            ("pad",),
            200.0,
            30.0,
            "within the paper's validated range: w 200 µm, g 30 µm; at least 10 µm",
        ),
        (
            PAD_WITH_LEAD,
            ("pad",),
            2.0,
            30.0,
            f"outside the paper's validated range: w 2 µm {WANG}",
        ),
        (
            EXACTLY_10,
            ("pad",),
            20.0,
            10.0,
            "within the paper's validated range: w 20 µm, g 10 µm; at least 10 µm",
        ),
        (
            ALONE,
            ("alone",),
            50.0,
            None,
            "within the paper's validated range: w 50 µm, no other conductor lies opposite it; at least 10 µm",
        ),
        (
            TRIANGLE,
            ("triangle",),
            None,
            20.0,
            "not evaluated: no two edges of the outline of a conductor of ['triangle'] lie opposite each "
            "other, so its width is not known",
        ),
    ],
    ids=["7-um-line", "200-um-pad", "2-um-lead", "exactly-10", "alone", "triangle"],
)
def test_the_narrowest_flag_of_the_worked_examples(facts, conductors, w, g, narrowest):
    """Below 10 µm is outside the paper's range; exactly 10 µm is not below it."""
    flags = unit_flags(conductors, by_entity(facts))
    assert (flags.narrowest_w_um, flags.narrowest_g_um, flags.narrowest_w_or_g) == (
        w,
        g,
        narrowest,
    )


def test_a_unit_on_several_conductors_takes_the_least_width_and_gap():
    """An SA unit bordered by the line and the pad: w 7 µm of the line, g 6 µm, and the pad's junction."""
    flags = unit_flags(("line", "pad"), by_entity(LINE, PAD_WITH_LEAD))
    assert (flags.narrowest_w_um, flags.narrowest_g_um) == (2.0, 6.0)
    assert flags.junction_lead == (
        "junction lead: junctions land on its conductors {'pad': ['chip/JJ']}; no lead correction (F′) is applied"
    )


def test_the_junction_flag_and_what_is_not_evaluated():
    """No junction; a conductor the plan sealed no facts of; no conductor at all; no sealed record."""
    assert unit_flags(("pad",), by_entity(PAD)).junction_lead == (
        "no junction lead: no junction lands on its conductors ['pad']"
    )
    missing = unit_flags(("pad", "other"), by_entity(PAD))
    assert (
        missing.narrowest_w_or_g
        == missing.junction_lead
        == (
            "not evaluated: the plan the run was prepared with sealed no facts of its conductors ['other']"
        )
    )
    assert (missing.narrowest_w_um, missing.narrowest_g_um) == (None, None)
    nothing = unit_flags((), by_entity(PAD))
    assert nothing.narrowest_w_or_g == (
        "not evaluated: no conductor lies under it or borders it at a gap edge"
    )
    assert nothing.junction_lead.startswith("no junction lead:")
    assert unit_flags(("pad",), None) == NOT_SEALED
    assert NOT_SEALED.narrowest_w_or_g.startswith(
        "not evaluated: the run folder holds no correction record sealed with its plan"
    )


def sealed_run(facts=None):
    """The synthetic result with the plan's facts sealed: the pad a 2 µm lead, the ground 100 µm wide.

    Each unit's conductors are those of ``FACTS``: its own Entities, and for the SA gap the pad and the ground; the
    unbanded SA underside has none.
    """
    sealed = SealedSurfaceCorrection(
        record(),
        facts
        or (
            ConductorFacts("chip/PAD", 2.0, 6.0, ("chip/JJ",)),
            ConductorFacts("chip/GROUND", 100.0, 6.0),
        ),
    )
    es = result()
    regions = es.regions
    run_facts = SurfaceFacts(
        units=FACTS,
        conductors_um={"chip/PAD": (0.1,), "chip/GROUND": (0.1,)},
        sealed=sealed,
    )
    return regions, run_facts, sealed


def test_each_unit_is_flagged_from_its_conductors_and_the_correction_is_unchanged():
    """The flags mark units and change no status: the pad's top is still corrected, its 2 µm lead flagged."""
    regions, run_facts, sealed = sealed_run()
    applied = apply_surface_correction(regions, run_facts, sealed.record, "sealed")
    plain = apply_surface_correction(
        regions, SurfaceFacts(run_facts.units, run_facts.conductors_um), record()
    )
    assert [unit.status for unit in applied.units] == [
        unit.status for unit in plain.units
    ]
    flags = {unit.name: unit.flags for unit in applied.units}
    top = flags["MA::chip/PAD__top"]
    assert (top.narrowest_w_um, top.narrowest_g_um) == (2.0, 6.0)
    assert top.narrowest_w_or_g.startswith(
        "outside the paper's validated range: w 2 µm and g 6 µm"
    )
    assert top.junction_lead.startswith("junction lead:")
    ground = flags["MA::chip/GROUND__top"]
    assert (
        ground.narrowest_w_or_g == f"outside the paper's validated range: g 6 µm {WANG}"
    )
    assert (
        ground.junction_lead
        == "no junction lead: no junction lands on its conductors ['chip/GROUND']"
    )
    gap = flags["SA::gap"]
    assert (gap.narrowest_w_um, gap.narrowest_g_um) == (2.0, 6.0)
    assert gap.junction_lead.startswith("junction lead:")
    assert flags["SA::gap__unbanded"].narrowest_w_or_g.startswith(
        "not evaluated: no conductor"
    )
    assert applied.origin == "sealed"
    assert applied.sealed_record_sha256 == record().sha256


def test_the_flags_and_the_origin_read_back_from_a_saved_result():
    """A saved result carries the sealed record and each unit's conductors; the flags are derived again."""
    regions, run_facts, sealed = sealed_run()
    es = result()
    es = PalaceElectrostaticResult(
        terminals=es.terminals,
        reference=es.reference,
        capacitance=es.capacitance,
        regions=es.regions,
        cp_status=es.cp_status,
        region_capacitances=es.region_capacitances,
        provenance=es.provenance,
        surface_correction=apply_surface_correction(
            regions, run_facts, sealed.record, "sealed"
        ),
    )
    payload = json.loads(json.dumps(es.to_payload()))
    assert PalaceElectrostaticResult.from_payload(payload) == es
    part = payload["surface_correction"]
    assert part["origin"] == "sealed"
    unit = part["units"][1]
    assert (unit["narrowest_w_um"], unit["narrowest_g_um"]) == (2.0, 6.0)
    changed = {
        **part,
        "units": [
            part["units"][0],
            {**unit, "narrowest_g_um": 30.0},
            *part["units"][2:],
        ],
    }
    with pytest.raises(ValueError, match="MA::chip/PAD__top: flags found"):
        PalaceElectrostaticResult.from_payload(
            {**payload, "surface_correction": changed}
        )
    other = {**part, "origin": "sealed", "record": record({"MA": 3.0}).to_payload()}
    other["record_sha256"] = record({"MA": 3.0}).sha256
    with pytest.raises(
        ValueError, match="'sealed' only for the record the run folder holds"
    ):
        PalaceElectrostaticResult.from_payload({**payload, "surface_correction": other})


@pytest.mark.parametrize(
    "lumped_sheet", [False, True], ids=["unmarked", "lumped-sheet"]
)
def test_an_sa_units_conductors_are_those_its_bands_are_measured_from(
    tmp_path, lumped_sheet
):
    """On the banded sidecar of the pad in ground, the SA bands are measured from the pad's and the ground's edges.

    The unbanded SA rows, and a row of another family, have no conductor; an MA band row has its own.  When the port
    is a lumped sheet (a port's, a junction's or any R, L and C's), its long edges are origins of the SA bands too
    (#359, #361), but they are the sheet's edges, of no conductor: the unit keeps the same conductors and is
    corrected with the same factor, so band 0 beside the sheet is dropped and band 1 takes the same F.
    """
    effective = gds_pad_in_ground(tmp_path, lumped_sheet=lumped_sheet)
    unbanded = sidecar_of(effective, "B", tmp_path)
    specs = surface_epr_specs(MA=[0.5, 1.0], MS=[0.5, 1.0], SA=[0.5, 1.0])
    sidecar = sidecar_of(
        effective, "B", tmp_path / "banded", inset_requests(specs, unbanded)
    )
    rows = sidecar["surface_epr_row"]
    conductors = {"pad", "ground_0000"}
    bands = [
        {"group": row["group"]}
        for name, row in rows.items()
        if name.startswith("SA::") and row["band"] is not None
    ]
    assert bands
    (port,) = sidecar["port"]
    assert gap_edge_conductors(sidecar, bands, conductors | {port}) == tuple(
        sorted({"ground_0000", "pad"} | ({port} if lumped_sheet else set()))
    )
    assert gap_edge_conductors(sidecar, bands, conductors) == ("ground_0000", "pad")
    whole = [
        {"group": row["group"]}
        for name, row in rows.items()
        if name.startswith("SA::") and row["band"] is None
    ]
    assert gap_edge_conductors(sidecar, whole, conductors) == ()
    pad_top = [
        {"group": row["group"]}
        for name, row in rows.items()
        if name.startswith("MA::pad__top::band")
    ]
    assert gap_edge_conductors(sidecar, pad_top, conductors) == ("pad",)
