"""A Surface-EPR edge correction applied to an Electrostatic result: units, corrected Cp, values, report, refusals.

The result is the synthetic one of ``palace_surface_correction_support``: every Cp and factor is synthetic.
``test_palace_surface_correction_payload`` reads a saved result back, ``test_palace_surface_correction_run`` a
returned run.
"""

import json
import math

import numpy as np
import pytest
from palace_surface_correction_support import (
    DIFFERENTIAL,
    FACTS,
    FILM,
    GND,
    PAD,
    REGIONS,
    UNIT,
    close,
    named,
    random_matrices,
    record,
    result,
    surface,
)

from scgsim.palace import (
    PalaceElectrostaticResult,
)
from scgsim.palace.results.surface_correction import (
    conductor_check,
    require_record_fits,
)
from scgsim.palace.results.surface_correction_flags import NOT_SEALED
from scgsim.semantics import (
    EdgeFactor,
    SectionConductor,
    SectionFilm,
    SurfaceEprCorrection,
)


def test_each_unit_is_corrected_replaced_or_kept_raw_with_its_reason():
    """Banded units with both margin rows are corrected; the pad's side wall goes with its top; the rest stay raw."""
    es = result(record())
    units = {unit.name: unit for unit in es.surface_correction.units}
    assert list(units) == [r.name for r, _ in REGIONS if r.selection.margin_um is None]
    top = units["MA::chip/PAD__top"]
    assert (top.status, top.factor, top.inner.index, top.outer.index) == (
        "corrected",
        2.5,
        8,
        9,
    )
    assert [wall.name for wall in top.sidewalls] == ["MA::chip/PAD__sidewall"]
    wall = units["MA::chip/PAD__sidewall"]
    assert wall.status == "replaced"
    assert wall.reason == "replaced by F_MA × Band1 of MA::chip/PAD__top"
    assert units["MA::chip/GROUND__top"].status == "kept_raw"
    assert "no gap edge" in units["MA::chip/GROUND__top"].reason
    ground_wall = units["MA::chip/GROUND__sidewall"]
    assert ground_wall.status == "kept_raw"
    assert ground_wall.reason.startswith("no MA face of its conductor is banded")
    underside = units["SA::gap__unbanded"]
    assert (underside.status, "substrate underside" in underside.reason) == (
        "kept_raw",
        True,
    )
    # Without a record sealed with the run's plan, neither flag is evaluated.
    assert {unit.flags for unit in units.values()} == {NOT_SEALED}


def test_the_two_terminal_case_worked_by_hand():
    """v = (1, -1): every value below is worked by hand from the k of each region, in units of 1e-5.

    MA pad top: Band0 = 10 − 6 = 4, Band1 = 6 − 4 = 2, interior 4, Sidewall 3; before 10 + 3 = 13, after
    4 + 2.5 × 2 = 9.  MS: before 20, after 11 + 2 × 3 = 17.  SA gap: before 30, after 12 + 3 × 6 = 30.
    """
    es = result(record())
    ev = es.energies(DIFFERENTIAL)
    close(ev.total_energy_j, 150e-15)
    top = ev.surface_correction.units[named(es, "MA::chip/PAD__top")]
    for column, expected in {
        "band0": 4,
        "band1": 2,
        "interior": 4,
        "sidewall": 3,
        "sidewall_plus_band0": 7,
        "factor_times_band1": 5,
        "before": 13,
        "after": 9,
        "absolute_difference": -4,
    }.items():
        close(getattr(top, column), expected * UNIT)
    close(top.relative_difference, -4 / 13)
    close(top.run_ratio, (4 + 2 + 3) / 2)
    ms = ev.surface_correction.units[named(es, "MS::chip/PAD__bottom")]
    close(ms.before, 20 * UNIT)
    close(ms.after, 17 * UNIT)
    kept = ev.surface_correction.units[named(es, "MA::chip/GROUND__top")]
    assert (kept.band0, kept.band1, kept.sidewall, kept.factor) == (None,) * 4
    close(kept.before, 5 * UNIT)
    close(kept.after, 5 * UNIT)
    # The participation as solved is unchanged beside the corrected values.
    close(ev.participation[named(es, "MA::chip/PAD__top")], 10 * UNIT)
    ma = ev.surface_correction.by_type["MA"]
    assert ma.corrected_units == ("MA::chip/PAD__top",)
    assert ma.sidewalls == ("MA::chip/PAD__sidewall",)
    assert ma.kept_raw_units == ("MA::chip/GROUND__sidewall", "MA::chip/GROUND__top")
    close(ma.kept_raw, 6 * UNIT)
    close(ma.sidewall_no_gap, 0.0)
    close(ma.before, 19 * UNIT)
    close(ma.after, 15 * UNIT)
    sa = ev.surface_correction.by_type["SA"]
    close(sa.before, 32 * UNIT)
    close(sa.after, 32 * UNIT)


def test_a_factor_of_1_is_not_the_uncorrected_value():
    """F = 1 still replaces Band0 and Sidewall, by Band1: after is the margin row at x₀/2, not the 3D value."""
    es = result(record({"MA": 1.0, "MS": 1.0, "SA": 1.0}))
    ev = es.energies(DIFFERENTIAL)
    top = ev.surface_correction.units[named(es, "MA::chip/PAD__top")]
    close(top.after, 6 * UNIT)
    assert not math.isclose(top.after, top.before)
    for interface_type in ("MA", "MS", "SA"):
        total = ev.surface_correction.by_type[interface_type]
        assert total.after < total.before


def test_the_runs_own_ratio_gives_back_the_uncorrected_value():
    """F_τ = (Band0 + Band1 + Sidewall) ÷ Band1 of the run's own type totals leaves each total as solved."""
    matrices = random_matrices(7)
    probe = result(record({"MA": 1.0, "MS": 1.0, "SA": 1.0}), matrices)
    for voltages in ({"pad": 1.0, "ground": 0.0}, {"pad": 0.3, "ground": -2.0}):
        totals = probe.energies(voltages).surface_correction.by_type
        ratios = {t: totals[t].run_ratio for t in ("MA", "MS", "SA")}
        es = result(record(ratios), matrices)
        corrected = es.energies(voltages).surface_correction.by_type
        for interface_type in ratios:
            close(corrected[interface_type].after, corrected[interface_type].before)
            close(corrected[interface_type].run_ratio, ratios[interface_type])


def test_the_corrected_value_is_one_quadratic_form_over_every_voltage_set():
    """For any voltages, after × the total energy is ½ vᴴ Cp^corr v of one matrix: the parallelogram law holds."""
    es = result(record(), random_matrices(11))
    top = named(es, "MA::chip/PAD__top")
    corrected = es.corrected_capacitance(top).matrix_f()
    rng = np.random.default_rng(3)
    for _ in range(4):
        a = rng.normal(size=2) + 1j * rng.normal(size=2)
        b = rng.normal(size=2)

        def energy(v):
            ev = es.energies({"pad": complex(v[0]), "ground": complex(v[1])})
            return ev.surface_correction.units[top].after * ev.total_energy_j

        close(energy(a), 0.5 * float(np.real(np.conj(a) @ corrected @ a)))
        close(energy(a + b) + energy(a - b), 2 * energy(a) + 2 * energy(b))
        close(energy(3 * a), 9 * energy(a))


def test_the_corrected_cp_is_the_weighted_sum_of_the_solved_cp():
    """Cp(≥ x₀) + F [Cp(≥ x₀/2) − Cp(≥ x₀)] for a corrected unit, its own Cp kept raw; the solved Cp is unchanged."""
    matrices = random_matrices(5)
    es = result(record(), matrices)
    top, inner, outer = (
        named(es, n)
        for n in (
            "MA::chip/PAD__top",
            "MA::chip/PAD__top__inset_0",
            "MA::chip/PAD__top__inset_1",
        )
    )
    np.testing.assert_allclose(
        es.corrected_capacitance(top).matrix_f(),
        matrices[outer] + 2.5 * (matrices[inner] - matrices[outer]),
        rtol=1e-12,
    )
    kept = named(es, "SA::gap__unbanded")
    np.testing.assert_allclose(
        es.corrected_capacitance(kept).matrix_f(), matrices[kept]
    )
    np.testing.assert_allclose(es.region_capacitance(top).matrix_f(), matrices[top])


def test_each_type_total_adds_up_its_units_and_its_side_walls():
    """Bands and interior over the corrected units, Sidewall over every replaced side wall, kept raw apart."""
    es = result(record(), random_matrices(13))
    ev = es.energies({"pad": 0.7, "ground": -1.3})
    units = ev.surface_correction.units
    for interface_type, total in ev.surface_correction.by_type.items():
        of_type = [
            item
            for item in units.values()
            if item.unit.interface_type == interface_type
        ]
        corrected = [item for item in of_type if item.unit.status == "corrected"]
        kept = [item for item in of_type if item.unit.status == "kept_raw"]
        for column in ("band0", "band1", "interior", "sidewall"):
            close(
                getattr(total, column), sum(getattr(item, column) for item in corrected)
            )
        close(total.kept_raw, sum(item.before for item in kept))
        close(total.before, sum(item.before for item in of_type))
        close(total.after, sum(item.after for item in of_type))
        close(total.sidewall_plus_band0, total.sidewall + total.band0)


def test_a_side_wall_of_a_conductor_with_two_ma_units_is_in_the_type_total_only():
    """The side wall belongs to no single unit: replaced, listed with none, counted once in the MA total."""
    second = surface(14, "MA::chip/PAD__bottom", "MA", kinds=("bottom",), entities=PAD)
    regions = (
        *REGIONS,
        (second, 8.0),
        (
            surface(
                15,
                "MA::chip/PAD__bottom__inset_0",
                "MA",
                kinds=("bottom",),
                entities=PAD,
                baseline=14,
                margin=0.5,
            ),
            5.0,
        ),
        (
            surface(
                16,
                "MA::chip/PAD__bottom__inset_1",
                "MA",
                kinds=("bottom",),
                entities=PAD,
                baseline=14,
                margin=1.0,
            ),
            3.0,
        ),
    )
    facts = {**FACTS, 14: FACTS[2]}
    es = result(record(), regions=regions, facts=facts)
    wall = es.surface_correction.unit(named(es, "MA::chip/PAD__sidewall"))
    assert wall.status == "replaced"
    assert "in the MA total only" in wall.reason
    assert all(not unit.sidewalls for unit in es.surface_correction.units)
    ma = es.energies(DIFFERENTIAL).surface_correction.by_type["MA"]
    close(ma.sidewall, 3 * UNIT)
    # Before: pad top 10, pad bottom 8, side wall 3, kept raw 6; after: 4 + 2.5 × 2 and 3 + 2.5 × 2, kept raw 6.
    close(ma.before, 27 * UNIT)
    close(ma.after, 23 * UNIT)


def test_a_side_wall_on_no_gap_edge_is_kept_raw_and_listed_apart():
    """The pad's side walls are two rows, as SGB writes them for a conductor that reaches the die edge.

    The row on a gap edge (k 3) goes with the pad's top; the row on no gap edge (k 1.5) keeps its 3D value, with
    its reason, and the MA total gives it apart.  It is in before and after alike, so the correction leaves it.
    The edge is read from the saved region: a region turned into a gap row would make the wall replaced, which the
    saved view does not say.
    """
    no_gap = surface(
        14,
        "MA::chip/PAD__sidewall__no_gap",
        "MA",
        kinds=("sidewall",),
        entities=PAD,
        sidewall_edge="no_gap",
    )
    facts = {**FACTS, 14: FACTS[1]}
    es = result(record(), regions=(*REGIONS, (no_gap, 1.5)), facts=facts)
    wall = es.surface_correction.unit(no_gap)
    assert (wall.status, wall.reason, wall.factor) == (
        "kept_raw",
        "side wall on no gap edge",
        None,
    )
    top = es.surface_correction.unit(named(es, "MA::chip/PAD__top"))
    assert [item.name for item in top.sidewalls] == ["MA::chip/PAD__sidewall"]
    ev = es.energies(DIFFERENTIAL)
    close(ev.surface_correction.units[no_gap].before, 1.5 * UNIT)
    close(ev.surface_correction.units[no_gap].after, 1.5 * UNIT)
    ma = ev.surface_correction.by_type["MA"]
    assert ma.sidewalls == ("MA::chip/PAD__sidewall",)
    assert "MA::chip/PAD__sidewall__no_gap" in ma.kept_raw_units
    close(ma.sidewall, 3 * UNIT)
    close(ma.sidewall_no_gap, 1.5 * UNIT)
    # Kept raw: the ground's side wall 1 and top 5, the pad's side wall on no gap edge 1.5.
    close(ma.kept_raw, 7.5 * UNIT)
    close(ma.before, 20.5 * UNIT)
    close(ma.after, 16.5 * UNIT)
    rows = es.surface_correction_report({"m": DIFFERENTIAL}).rows()
    total = next(
        row for row in rows if row["row"] == "type" and row["interface_type"] == "MA"
    )
    close(total["sidewall_no_gap"], 1.5 * UNIT)
    listed = next(row for row in rows if row.get("unit") == no_gap.name)
    assert (listed["status"], listed["reason"]) == (
        "kept_raw",
        "side wall on no gap edge",
    )
    payload = json.loads(json.dumps(es.to_payload()))
    assert PalaceElectrostaticResult.from_payload(payload) == es
    turned = [
        {**item, "selection": {**item["selection"], "sidewall_edge": "gap"}}
        if item["name"] == no_gap.name
        else item
        for item in payload["regions"]
    ]
    with pytest.raises(
        ValueError,
        match="MA::chip/PAD__sidewall__no_gap: status found 'kept_raw', expected 'replaced'",
    ):
        PalaceElectrostaticResult.from_payload({**payload, "regions": turned})


def test_units_without_a_factor_or_a_margin_row_stay_raw():
    """A type the record has no factor for, a side wall whose top stays raw, and a unit lacking a margin row."""
    es = result(record({"MA": 2.5, "MS": 2.0}))
    assert (
        es.surface_correction.unit(named(es, "SA::gap")).reason
        == "the record has no SA factor"
    )
    without_inner = tuple(item for item in REGIONS if item[0].index != 8)
    es = result(record(), regions=without_inner)
    top = es.surface_correction.unit(named(es, "MA::chip/PAD__top"))
    assert (top.status, top.reason) == (
        "kept_raw",
        "no margin row at [0.5] µm: no part of it lies that far from a gap edge",
    )
    wall = es.surface_correction.unit(named(es, "MA::chip/PAD__sidewall"))
    assert wall.reason == "its conductor's MA units ['MA::chip/PAD__top'] are kept raw"
    ev = es.energies(DIFFERENTIAL)
    close(
        ev.surface_correction.by_type["MA"].after,
        ev.surface_correction.by_type["MA"].before,
    )


def test_a_record_that_does_not_fit_the_run_is_refused():
    """Another film of a corrected type, or margins the run's banded units were not cut at."""
    regions = tuple(region for region, _ in REGIONS)
    other_film = record(
        films={
            **{t: SectionFilm(*FILM[t]) for t in FILM},
            "MS": SectionFilm(3e-9, 11.4),
        }
    )
    with pytest.raises(
        ValueError,
        match=r"MS::chip/PAD__bottom: film found \(2e-09, 11.4\), expected \(3e-09, 11.4\)",
    ):
        require_record_fits(regions, FACTS, other_film)
    other_margins = SurfaceEprCorrection(
        factors=(EdgeFactor("MA", 0.25, 0.5, 2.0),),
        films={"MA": SectionFilm(*FILM["MA"])},
        conductor=SectionConductor(1e-7),
        cross_sections=({"name": "synthetic"},),
        producer={"name": "synthetic test"},
    )
    with pytest.raises(
        ValueError,
        match=r"MA::chip/PAD__top: margins found \[0.5, 1.0\], expected \[0.25, 0.5\]",
    ):
        require_record_fits(regions, FACTS, other_margins)
    require_record_fits(regions, FACTS, record())


def test_the_conductor_is_checked_against_the_section():
    """Every conductor matching says so; sheets are not evaluated, and are named beside volumes."""
    synthetic = record()
    es = result(synthetic)
    assert es.surface_correction.conductor_check == (
        "matches: the conductors ['chip/GROUND', 'chip/PAD'] are 0.1 µm thick, as the record's section"
    )
    units = es.surface_correction.units
    assert conductor_check({"chip/PAD": (0.0,)}, synthetic, units).startswith(
        "not evaluated: the run draws its conductors ['chip/PAD'] as sheets"
    )
    assert conductor_check(
        {"chip/PAD": (0.1,), "chip/GROUND": (0.0,)}, synthetic, units
    ).endswith("; not evaluated for the sheets ['chip/GROUND']")


def test_units_on_a_conductor_of_another_thickness_stay_raw_and_the_rest_are_corrected():
    """Two conductor thicknesses: the pad's units (0.2 µm) stay raw with the flag, the ground's (0.1 µm) are corrected.

    The SA gap, whose bands are measured from the pad's edges too, stays raw with the same flag.  Nothing is
    refused: the correction stays global, and only what does not fit the record's section is flagged.
    """
    ground_bottom = surface(
        14, "MS::chip/GROUND__bottom", "MS", kinds=("bottom",), entities=GND
    )
    regions = (
        *REGIONS,
        (ground_bottom, 16.0),
        (
            surface(
                15,
                "MS::chip/GROUND__bottom__inset_0",
                "MS",
                kinds=("bottom",),
                entities=GND,
                baseline=14,
                margin=0.5,
            ),
            9.0,
        ),
        (
            surface(
                16,
                "MS::chip/GROUND__bottom__inset_1",
                "MS",
                kinds=("bottom",),
                entities=GND,
                baseline=14,
                margin=1.0,
            ),
            7.0,
        ),
    )
    facts = {**FACTS, 14: FACTS[5]._replace(conductors=GND)}
    es = result(
        record(),
        regions=regions,
        facts=facts,
        thicknesses={"chip/PAD": (0.2,), "chip/GROUND": (0.1,)},
    )
    applied = es.surface_correction
    flag = "conductor chip/PAD is 0.2 µm thick, the record's factors are for 0.1 µm"
    for name in (
        "MA::chip/PAD__top",
        "MA::chip/PAD__sidewall",
        "MS::chip/PAD__bottom",
        "SA::gap",
    ):
        unit = applied.unit(named(es, name))
        assert (unit.status, unit.reason) == ("kept_raw", flag), name
    assert applied.unit(ground_bottom).status == "corrected"
    assert applied.conductor_check == (
        "differs: the conductors {'chip/PAD': (0.2,)} (µm) are not 0.1 µm thick, as the record's section, and "
        "their units are kept raw; matches for ['chip/GROUND']"
    )
    ev = es.energies(DIFFERENTIAL)
    pad = ev.surface_correction.units[named(es, "MS::chip/PAD__bottom")]
    close(pad.after, pad.before)
    ground = ev.surface_correction.units[ground_bottom]
    # 16 − 9 = 7 in Band0, 9 − 7 = 2 in Band1, 7 inside: after 7 + 2.0 × 2 = 11 (× 1e-5).
    close(ground.before, 16 * UNIT)
    close(ground.after, 11 * UNIT)
    ms = ev.surface_correction.by_type["MS"]
    assert (ms.corrected_units, ms.kept_raw_units) == (
        ("MS::chip/GROUND__bottom",),
        ("MS::chip/PAD__bottom",),
    )
    rows = es.surface_correction_report({"m": DIFFERENTIAL}).rows()
    assert {row["unit"]: row["reason"] for row in rows if row["row"] == "unit"}[
        "MS::chip/PAD__bottom"
    ] == flag


def test_an_sa_unit_is_checked_against_the_conductors_its_bands_are_measured_from():
    """The SA gap is kept raw, flagged, when a conductor whose gap edges its bands are measured from has another
    thickness than the record's section; measured from the ground alone, of the record's thickness, it is corrected.

    The pad is 0.2 µm and the ground 0.1 µm, as the record's section; F_SA is 2.  Corrected, the gap's 30 becomes
    12 + 2 × 6 = 24 (× 1e-5); kept raw, it stays 30.
    """
    factors = {"MA": 2.5, "MS": 2.0, "SA": 2.0}
    thicknesses = {"chip/PAD": (0.2,), "chip/GROUND": (0.1,)}
    both = result(record(factors), thicknesses=thicknesses)
    gap = both.surface_correction.unit(named(both, "SA::gap"))
    assert (gap.status, gap.reason, gap.factor) == (
        "kept_raw",
        "conductor chip/PAD is 0.2 µm thick, the record's factors are for 0.1 µm",
        None,
    )
    kept = both.energies(DIFFERENTIAL).surface_correction.units[gap.region]
    close(kept.after, 30 * UNIT)
    ground_only = {**FACTS, 6: FACTS[6]._replace(conductors=GND)}
    es = result(record(factors), facts=ground_only, thicknesses=thicknesses)
    gap = es.surface_correction.unit(named(es, "SA::gap"))
    assert (gap.status, gap.reason, gap.factor) == ("corrected", None, 2.0)
    corrected = es.energies(DIFFERENTIAL).surface_correction.units[gap.region]
    close(corrected.before, 30 * UNIT)
    close(corrected.after, 24 * UNIT)


def test_when_no_unit_can_be_corrected_the_check_says_so():
    """Every conductor of another thickness and no SA factor: nothing is corrected, nothing is refused."""
    es = result(
        record({"MA": 2.5, "MS": 2.0}),
        thicknesses={"chip/PAD": (0.2,), "chip/GROUND": (0.2,)},
    )
    assert es.surface_correction.conductor_check.endswith("; no unit is corrected")
    assert all(unit.status == "kept_raw" for unit in es.surface_correction.units)
    for total in es.energies(DIFFERENTIAL).surface_correction.by_type.values():
        close(total.after, total.before)


def test_the_correction_needs_cp_and_a_record():
    """No correction without Cp; no corrected Cp or report without a record; a replaced side wall has no Cp."""
    es = result(record())
    with pytest.raises(ValueError, match="participation-weighted capacitance"):
        PalaceElectrostaticResult(
            terminals=es.terminals,
            reference=es.reference,
            capacitance=es.capacitance,
            regions=es.regions,
            cp_status="absent: synthetic",
            region_capacitances=(),
            provenance=es.provenance,
            surface_correction=es.surface_correction,
        )
    plain = result()
    with pytest.raises(
        ValueError, match="read without a Surface-EPR correction record"
    ):
        plain.corrected_capacitance(named(plain, "MA::chip/PAD__top"))
    with pytest.raises(ValueError, match="needs a result read with"):
        plain.surface_correction_report({"m": DIFFERENTIAL})
    assert plain.energies(DIFFERENTIAL).surface_correction is None
    with pytest.raises(ValueError, match="is not a matrix of its own"):
        es.corrected_capacitance(named(es, "MA::chip/PAD__sidewall"))
    with pytest.raises(KeyError, match="no whole-surface unit"):
        es.corrected_capacitance(named(es, "MA::chip/PAD__top__inset_0"))
    with pytest.raises(ValueError, match="at least one mode"):
        es.surface_correction_report({})


def test_the_report_lists_mode_by_unit_and_by_type():
    """One row per mode and unit, then per mode and type; Sidewall and Band0 stay separate columns."""
    es = result(record(), random_matrices(17))
    modes = {"mode_1": {"pad": 1.0, "ground": 0.2}, "mode_2": DIFFERENTIAL}
    report = es.surface_correction_report(modes)
    rows = report.rows()
    units = [row for row in rows if row["row"] == "unit"]
    types = [row for row in rows if row["row"] == "type"]
    assert len(units) == 2 * 6 and len(types) == 2 * 3
    top = next(
        row
        for row in units
        if row["mode"] == "mode_2" and row["unit"] == "MA::chip/PAD__top"
    )
    item = es.energies(DIFFERENTIAL).surface_correction.units[
        named(es, "MA::chip/PAD__top")
    ]
    for column in (
        "band0",
        "sidewall",
        "sidewall_plus_band0",
        "band1",
        "factor_times_band1",
        "before",
        "after",
    ):
        close(top[column], getattr(item, column))
    assert top["sidewalls"] == ["MA::chip/PAD__sidewall"]
    payload = json.loads(json.dumps(report.to_payload()))
    assert payload["schema_version"] == "scgsim.palace.surface-correction-report.v3"
    assert payload["correction"]["record_sha256"] == es.surface_correction.record_sha256
    assert [mode["mode"] for mode in payload["modes"]] == ["mode_1", "mode_2"]
    assert payload["rows"] == json.loads(json.dumps(rows))
