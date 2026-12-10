"""A Surface-EPR edge correction applied to an Electrostatic result: units, corrected Cp, values, report, refusals.

This module builds a result directly, with surface regions laid out as SGB and the index map lay them out and a
synthetic Cp for each region: every Cp here is a made-up matrix in farads, chosen so the values can be worked by
hand, and none is Palace output or says anything about physics.  The factors are synthetic too; no physical F
exists in SCGSim yet.

``test_palace_surface_correction_run`` reads a returned run with the correction.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from scgsim.palace import (
    AppliedSurfaceCorrection,
    CapacitanceMatrix,
    EnergyRegion,
    GroundReference,
    PalaceElectrostaticResult,
    RegionCapacitance,
    SurfaceSelection,
    Terminal,
    TerminalBasis,
)
from scgsim.palace.results.surface_correction import (
    JUNCTION_NOT_EVALUATED,
    NARROWEST_NOT_EVALUATED,
    UnitFacts,
    conductor_check,
    different_conductors,
    require_record_fits,
    surface_units,
)
from scgsim.semantics import (
    EdgeFactor,
    SectionConductor,
    SectionFilm,
    SurfaceEprCorrection,
)

_TERMINALS = TerminalBasis((Terminal(1, "pad", "P"), Terminal(2, "ground", "G")))
_MAXWELL_F = ((100e-15, -40e-15), (-40e-15, 120e-15))
# With v = (1, -1), vᵀ P v = 3 and vᵀ C v = 300e-15: a region whose Cp is k × 1e-18 × P has participation k × 1e-5.
_SHAPE = np.array([[1.0, -0.5], [-0.5, 1.0]])
_DIFFERENTIAL = {"pad": 1.0, "ground": -1.0}
_FILM = {"MA": (2e-9, 10.0), "MS": (2e-9, 11.4), "SA": (2e-9, 6.635)}
_UNIT = 1e-5


def _surface(  # noqa: PLR0913 -- one region record, each field independent
    index, name, interface_type, *, kinds, entities, baseline=None, margin=None
):
    """A surface region as the index map records it: whole when ``margin`` is None."""
    return EnergyRegion(
        kind="surface",
        index=index,
        name=name,
        selection=SurfaceSelection(
            interface_type=interface_type,
            rows=(name,),
            face_kinds=kinds,
            sides=(),
            entities=entities,
            nets=(),
            attributes=(index,),
            baseline_index=index if baseline is None else baseline,
            margin_um=margin,
            margin_index=None if margin is None else (0 if margin == 0.5 else 1),
            bands=() if margin is None else ((1, 2) if margin == 0.5 else (2,)),
        ),
    )


# The pad's MA top is banded and has a side wall; the ground's MA top has no gap edge, so neither it nor its side
# wall is banded.  MS under the pad and the SA gap are banded; the SA underside is not.  Each entry: the region and
# its synthetic k, its participation in units of 1e-5 for v = (1, -1).
_PAD, _GND, _SUB = ("chip/PAD",), ("chip/GROUND",), ("D0_SUBSTRATE", "VACUUM_REGION")
_REGIONS = (
    (
        _surface(1, "MA::chip/PAD__sidewall", "MA", kinds=("sidewall",), entities=_PAD),
        3.0,
    ),
    (_surface(2, "MA::chip/PAD__top", "MA", kinds=("top",), entities=_PAD), 10.0),
    (
        _surface(
            3, "MA::chip/GROUND__sidewall", "MA", kinds=("sidewall",), entities=_GND
        ),
        1.0,
    ),
    (_surface(4, "MA::chip/GROUND__top", "MA", kinds=("top",), entities=_GND), 5.0),
    (_surface(5, "MS::chip/PAD__bottom", "MS", kinds=("bottom",), entities=_PAD), 20.0),
    (_surface(6, "SA::gap", "SA", kinds=("interface",), entities=_SUB), 30.0),
    (_surface(7, "SA::gap__unbanded", "SA", kinds=("interface",), entities=_SUB), 2.0),
    (
        _surface(
            8,
            "MA::chip/PAD__top__inset_0",
            "MA",
            kinds=("top",),
            entities=_PAD,
            baseline=2,
            margin=0.5,
        ),
        6.0,
    ),
    (
        _surface(
            9,
            "MA::chip/PAD__top__inset_1",
            "MA",
            kinds=("top",),
            entities=_PAD,
            baseline=2,
            margin=1.0,
        ),
        4.0,
    ),
    (
        _surface(
            10,
            "MS::chip/PAD__bottom__inset_0",
            "MS",
            kinds=("bottom",),
            entities=_PAD,
            baseline=5,
            margin=0.5,
        ),
        14.0,
    ),
    (
        _surface(
            11,
            "MS::chip/PAD__bottom__inset_1",
            "MS",
            kinds=("bottom",),
            entities=_PAD,
            baseline=5,
            margin=1.0,
        ),
        11.0,
    ),
    (
        _surface(
            12,
            "SA::gap__inset_0",
            "SA",
            kinds=("interface",),
            entities=_SUB,
            baseline=6,
            margin=0.5,
        ),
        18.0,
    ),
    (
        _surface(
            13,
            "SA::gap__inset_1",
            "SA",
            kinds=("interface",),
            entities=_SUB,
            baseline=6,
            margin=1.0,
        ),
        12.0,
    ),
)
_BANDED = {2, 5, 6}
_FACTS = {
    region.index: UnitFacts(
        banded=region.index in _BANDED,
        margins_um=(0.5, 1.0),
        film_thickness_m=_FILM[region.selection.interface_type][0],
        relative_permittivity=_FILM[region.selection.interface_type][1],
    )
    for region, _ in _REGIONS
    if region.selection.margin_um is None
}


def _record(factors=None, **changes) -> SurfaceEprCorrection:
    factors = factors or {"MA": 2.5, "MS": 2.0, "SA": 3.0}
    values = {
        "factors": tuple(EdgeFactor(t, 0.5, 1.0, f) for t, f in factors.items()),
        "films": {t: SectionFilm(*_FILM[t]) for t in factors},
        "conductor": SectionConductor(1e-7),
        "cross_sections": ({"name": "synthetic"},),
        "producer": {"name": "synthetic test"},
        **changes,
    }
    return SurfaceEprCorrection(**values)


def _result(
    record=None, matrices=None, regions=_REGIONS, facts=_FACTS, thicknesses=None
) -> PalaceElectrostaticResult:
    """A result over the synthetic regions, each with its synthetic Cp, with ``record`` applied.

    ``thicknesses`` are the conductors' thicknesses in µm, by Entity, as a run's sidecar gives them; by default
    every conductor has the record's.
    """
    regions_only = tuple(region for region, _ in regions)
    matrices = matrices or {region: k * 1e-18 * _SHAPE for region, k in regions}
    applied = None
    if record is not None:
        thicknesses = thicknesses or {"chip/PAD": (0.1,), "chip/GROUND": (0.1,)}
        units = surface_units(
            regions_only, facts, record, different_conductors(thicknesses, record)
        )
        applied = AppliedSurfaceCorrection(
            record=record,
            conductor_check=conductor_check(thicknesses, record, units),
            units=units,
        )
    return PalaceElectrostaticResult(
        terminals=_TERMINALS,
        reference=GroundReference((), (), (), True),
        capacitance=CapacitanceMatrix(_TERMINALS, _MAXWELL_F),
        regions=regions_only,
        cp_status="available",
        region_capacitances=tuple(
            RegionCapacitance(_TERMINALS, tuple(map(tuple, matrices[region])), region)
            for region in regions_only
        ),
        provenance={"handoff_id": "synthetic"},
        surface_correction=applied,
    )


def _named(es, name) -> EnergyRegion:
    return next(region for region in es.regions if region.name == name)


def _close(found, expected):
    assert math.isclose(found, expected, rel_tol=1e-12, abs_tol=1e-24), (
        found,
        expected,
    )


def test_each_unit_is_corrected_replaced_or_kept_raw_with_its_reason():
    """Banded units with both margin rows are corrected; the pad's side wall goes with its top; the rest stay raw."""
    es = _result(_record())
    units = {unit.name: unit for unit in es.surface_correction.units}
    assert list(units) == [r.name for r, _ in _REGIONS if r.selection.margin_um is None]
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
    assert ground_wall.reason.startswith("at no gap")
    underside = units["SA::gap__unbanded"]
    assert (underside.status, "substrate underside" in underside.reason) == (
        "kept_raw",
        True,
    )
    for unit in units.values():
        assert unit.narrowest_w_or_g_um is None
        assert unit.narrowest_w_or_g == NARROWEST_NOT_EVALUATED
        assert unit.junction_lead == JUNCTION_NOT_EVALUATED


def test_the_two_terminal_case_worked_by_hand():
    """v = (1, -1): every value below is worked by hand from the k of each region, in units of 1e-5.

    MA pad top: Band0 = 10 − 6 = 4, Band1 = 6 − 4 = 2, interior 4, Sidewall 3; before 10 + 3 = 13, after
    4 + 2.5 × 2 = 9.  MS: before 20, after 11 + 2 × 3 = 17.  SA gap: before 30, after 12 + 3 × 6 = 30.
    """
    es = _result(_record())
    ev = es.energies(_DIFFERENTIAL)
    _close(ev.total_energy_j, 150e-15)
    top = ev.surface_correction.units[_named(es, "MA::chip/PAD__top")]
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
        _close(getattr(top, column), expected * _UNIT)
    _close(top.relative_difference, -4 / 13)
    _close(top.run_ratio, (4 + 2 + 3) / 2)
    ms = ev.surface_correction.units[_named(es, "MS::chip/PAD__bottom")]
    _close(ms.before, 20 * _UNIT)
    _close(ms.after, 17 * _UNIT)
    kept = ev.surface_correction.units[_named(es, "MA::chip/GROUND__top")]
    assert (kept.band0, kept.band1, kept.sidewall, kept.factor) == (None,) * 4
    _close(kept.before, 5 * _UNIT)
    _close(kept.after, 5 * _UNIT)
    # The participation as solved is unchanged beside the corrected values.
    _close(ev.participation[_named(es, "MA::chip/PAD__top")], 10 * _UNIT)
    ma = ev.surface_correction.by_type["MA"]
    assert ma.corrected_units == ("MA::chip/PAD__top",)
    assert ma.sidewalls == ("MA::chip/PAD__sidewall",)
    assert ma.kept_raw_units == ("MA::chip/GROUND__sidewall", "MA::chip/GROUND__top")
    _close(ma.kept_raw, 6 * _UNIT)
    _close(ma.before, 19 * _UNIT)
    _close(ma.after, 15 * _UNIT)
    sa = ev.surface_correction.by_type["SA"]
    _close(sa.before, 32 * _UNIT)
    _close(sa.after, 32 * _UNIT)


def test_a_factor_of_1_is_not_the_uncorrected_value():
    """F = 1 still replaces Band0 and Sidewall, by Band1: after is the margin row at x₀/2, not the 3D value."""
    es = _result(_record({"MA": 1.0, "MS": 1.0, "SA": 1.0}))
    ev = es.energies(_DIFFERENTIAL)
    top = ev.surface_correction.units[_named(es, "MA::chip/PAD__top")]
    _close(top.after, 6 * _UNIT)
    assert not math.isclose(top.after, top.before)
    for interface_type in ("MA", "MS", "SA"):
        total = ev.surface_correction.by_type[interface_type]
        assert total.after < total.before


def test_the_runs_own_ratio_gives_back_the_uncorrected_value():
    """F_τ = (Band0 + Band1 + Sidewall) ÷ Band1 of the run's own type totals leaves each total as solved."""
    matrices = _random_matrices(7)
    probe = _result(_record({"MA": 1.0, "MS": 1.0, "SA": 1.0}), matrices)
    for voltages in ({"pad": 1.0, "ground": 0.0}, {"pad": 0.3, "ground": -2.0}):
        totals = probe.energies(voltages).surface_correction.by_type
        ratios = {t: totals[t].run_ratio for t in ("MA", "MS", "SA")}
        es = _result(_record(ratios), matrices)
        corrected = es.energies(voltages).surface_correction.by_type
        for interface_type in ratios:
            _close(corrected[interface_type].after, corrected[interface_type].before)
            _close(corrected[interface_type].run_ratio, ratios[interface_type])


def test_the_corrected_value_is_one_quadratic_form_over_every_voltage_set():
    """For any voltages, after × the total energy is ½ vᴴ Cp^corr v of one matrix: the parallelogram law holds."""
    es = _result(_record(), _random_matrices(11))
    top = _named(es, "MA::chip/PAD__top")
    corrected = es.corrected_capacitance(top).matrix_f()
    rng = np.random.default_rng(3)
    for _ in range(4):
        a = rng.normal(size=2) + 1j * rng.normal(size=2)
        b = rng.normal(size=2)

        def energy(v):
            ev = es.energies({"pad": complex(v[0]), "ground": complex(v[1])})
            return ev.surface_correction.units[top].after * ev.total_energy_j

        _close(energy(a), 0.5 * float(np.real(np.conj(a) @ corrected @ a)))
        _close(energy(a + b) + energy(a - b), 2 * energy(a) + 2 * energy(b))
        _close(energy(3 * a), 9 * energy(a))


def test_the_corrected_cp_is_the_weighted_sum_of_the_solved_cp():
    """Cp(≥ x₀) + F [Cp(≥ x₀/2) − Cp(≥ x₀)] for a corrected unit, its own Cp kept raw; the solved Cp is unchanged."""
    matrices = _random_matrices(5)
    es = _result(_record(), matrices)
    top, inner, outer = (
        _named(es, n)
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
    kept = _named(es, "SA::gap__unbanded")
    np.testing.assert_allclose(
        es.corrected_capacitance(kept).matrix_f(), matrices[kept]
    )
    np.testing.assert_allclose(es.region_capacitance(top).matrix_f(), matrices[top])


def test_each_type_total_adds_up_its_units_and_its_side_walls():
    """Bands and interior over the corrected units, Sidewall over every replaced side wall, kept raw apart."""
    es = _result(_record(), _random_matrices(13))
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
            _close(
                getattr(total, column), sum(getattr(item, column) for item in corrected)
            )
        _close(total.kept_raw, sum(item.before for item in kept))
        _close(total.before, sum(item.before for item in of_type))
        _close(total.after, sum(item.after for item in of_type))
        _close(total.sidewall_plus_band0, total.sidewall + total.band0)


def test_a_side_wall_of_a_conductor_with_two_ma_units_is_in_the_type_total_only():
    """The side wall belongs to no single unit: replaced, listed with none, counted once in the MA total."""
    second = _surface(
        14, "MA::chip/PAD__bottom", "MA", kinds=("bottom",), entities=_PAD
    )
    regions = (
        *_REGIONS,
        (second, 8.0),
        (
            _surface(
                15,
                "MA::chip/PAD__bottom__inset_0",
                "MA",
                kinds=("bottom",),
                entities=_PAD,
                baseline=14,
                margin=0.5,
            ),
            5.0,
        ),
        (
            _surface(
                16,
                "MA::chip/PAD__bottom__inset_1",
                "MA",
                kinds=("bottom",),
                entities=_PAD,
                baseline=14,
                margin=1.0,
            ),
            3.0,
        ),
    )
    facts = {**_FACTS, 14: _FACTS[2]}
    es = _result(_record(), regions=regions, facts=facts)
    wall = es.surface_correction.unit(_named(es, "MA::chip/PAD__sidewall"))
    assert wall.status == "replaced"
    assert "in the MA total only" in wall.reason
    assert all(not unit.sidewalls for unit in es.surface_correction.units)
    ma = es.energies(_DIFFERENTIAL).surface_correction.by_type["MA"]
    _close(ma.sidewall, 3 * _UNIT)
    # Before: pad top 10, pad bottom 8, side wall 3, kept raw 6; after: 4 + 2.5 × 2 and 3 + 2.5 × 2, kept raw 6.
    _close(ma.before, 27 * _UNIT)
    _close(ma.after, 23 * _UNIT)


def test_units_without_a_factor_or_a_margin_row_stay_raw():
    """A type the record has no factor for, a side wall whose top stays raw, and a unit lacking a margin row."""
    es = _result(_record({"MA": 2.5, "MS": 2.0}))
    assert (
        es.surface_correction.unit(_named(es, "SA::gap")).reason
        == "the record has no SA factor"
    )
    without_inner = tuple(item for item in _REGIONS if item[0].index != 8)
    es = _result(_record(), regions=without_inner)
    top = es.surface_correction.unit(_named(es, "MA::chip/PAD__top"))
    assert (top.status, top.reason) == (
        "kept_raw",
        "no margin row at [0.5] µm: no part of it lies that far from a gap edge",
    )
    wall = es.surface_correction.unit(_named(es, "MA::chip/PAD__sidewall"))
    assert wall.reason == "its conductor's MA units ['MA::chip/PAD__top'] are kept raw"
    ev = es.energies(_DIFFERENTIAL)
    _close(
        ev.surface_correction.by_type["MA"].after,
        ev.surface_correction.by_type["MA"].before,
    )


def test_a_record_that_does_not_fit_the_run_is_refused():
    """Another film of a corrected type, or margins the run's banded units were not cut at."""
    regions = tuple(region for region, _ in _REGIONS)
    other_film = _record(
        films={
            **{t: SectionFilm(*_FILM[t]) for t in _FILM},
            "MS": SectionFilm(3e-9, 11.4),
        }
    )
    with pytest.raises(
        ValueError,
        match=r"MS::chip/PAD__bottom: film found \(2e-09, 11.4\), expected \(3e-09, 11.4\)",
    ):
        require_record_fits(regions, _FACTS, other_film)
    other_margins = SurfaceEprCorrection(
        factors=(EdgeFactor("MA", 0.25, 0.5, 2.0),),
        films={"MA": SectionFilm(*_FILM["MA"])},
        conductor=SectionConductor(1e-7),
        cross_sections=({"name": "synthetic"},),
        producer={"name": "synthetic test"},
    )
    with pytest.raises(
        ValueError,
        match=r"MA::chip/PAD__top: margins found \[0.5, 1.0\], expected \[0.25, 0.5\]",
    ):
        require_record_fits(regions, _FACTS, other_margins)
    require_record_fits(regions, _FACTS, _record())


def test_the_conductor_is_checked_against_the_section():
    """Every conductor matching says so; sheets are not evaluated, and are named beside volumes."""
    record = _record()
    es = _result(record)
    assert es.surface_correction.conductor_check == (
        "matches: the conductors ['chip/GROUND', 'chip/PAD'] are 0.1 µm thick, as the record's section"
    )
    units = es.surface_correction.units
    assert conductor_check({"chip/PAD": (0.0,)}, record, units).startswith(
        "not evaluated: the run draws its conductors ['chip/PAD'] as sheets"
    )
    assert conductor_check(
        {"chip/PAD": (0.1,), "chip/GROUND": (0.0,)}, record, units
    ).endswith("; not evaluated for the sheets ['chip/GROUND']")


def test_units_on_a_conductor_of_another_thickness_stay_raw_and_the_rest_are_corrected():
    """Two conductor thicknesses: the pad's units (0.2 µm) stay raw with the flag, the ground's (0.1 µm) are corrected.

    Nothing is refused: the correction stays global, and only what does not fit the record's section is flagged.
    """
    ground_bottom = _surface(
        14, "MS::chip/GROUND__bottom", "MS", kinds=("bottom",), entities=_GND
    )
    regions = (
        *_REGIONS,
        (ground_bottom, 16.0),
        (
            _surface(
                15,
                "MS::chip/GROUND__bottom__inset_0",
                "MS",
                kinds=("bottom",),
                entities=_GND,
                baseline=14,
                margin=0.5,
            ),
            9.0,
        ),
        (
            _surface(
                16,
                "MS::chip/GROUND__bottom__inset_1",
                "MS",
                kinds=("bottom",),
                entities=_GND,
                baseline=14,
                margin=1.0,
            ),
            7.0,
        ),
    )
    facts = {**_FACTS, 14: _FACTS[5]}
    es = _result(
        _record(),
        regions=regions,
        facts=facts,
        thicknesses={"chip/PAD": (0.2,), "chip/GROUND": (0.1,)},
    )
    applied = es.surface_correction
    flag = "conductor chip/PAD is 0.2 µm thick, the record's factors are for 0.1 µm"
    for name in ("MA::chip/PAD__top", "MA::chip/PAD__sidewall", "MS::chip/PAD__bottom"):
        unit = applied.unit(_named(es, name))
        assert (unit.status, unit.reason) == ("kept_raw", flag), name
    assert applied.unit(ground_bottom).status == "corrected"
    assert applied.unit(_named(es, "SA::gap")).status == "corrected"
    assert applied.conductor_check == (
        "differs: the conductors {'chip/PAD': (0.2,)} (µm) are not 0.1 µm thick, as the record's section, and "
        "their units are kept raw; matches for ['chip/GROUND']; SA units are corrected: the run's records do not "
        "say which conductors border an SA face"
    )
    ev = es.energies(_DIFFERENTIAL)
    pad = ev.surface_correction.units[_named(es, "MS::chip/PAD__bottom")]
    _close(pad.after, pad.before)
    ground = ev.surface_correction.units[ground_bottom]
    # 16 − 9 = 7 in Band0, 9 − 7 = 2 in Band1, 7 inside: after 7 + 2.0 × 2 = 11 (× 1e-5).
    _close(ground.before, 16 * _UNIT)
    _close(ground.after, 11 * _UNIT)
    ms = ev.surface_correction.by_type["MS"]
    assert (ms.corrected_units, ms.kept_raw_units) == (
        ("MS::chip/GROUND__bottom",),
        ("MS::chip/PAD__bottom",),
    )
    rows = es.surface_correction_report({"m": _DIFFERENTIAL}).rows()
    assert {row["unit"]: row["reason"] for row in rows if row["row"] == "unit"}[
        "MS::chip/PAD__bottom"
    ] == flag


def test_when_no_unit_can_be_corrected_the_check_says_so():
    """Every conductor of another thickness and no SA factor: nothing is corrected, nothing is refused."""
    es = _result(
        _record({"MA": 2.5, "MS": 2.0}),
        thicknesses={"chip/PAD": (0.2,), "chip/GROUND": (0.2,)},
    )
    assert es.surface_correction.conductor_check.endswith("; no unit is corrected")
    assert all(unit.status == "kept_raw" for unit in es.surface_correction.units)
    for total in es.energies(_DIFFERENTIAL).surface_correction.by_type.values():
        _close(total.after, total.before)


def test_the_correction_needs_cp_and_a_record():
    """No correction without Cp; no corrected Cp or report without a record; a replaced side wall has no Cp."""
    es = _result(_record())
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
    plain = _result()
    with pytest.raises(
        ValueError, match="read without a Surface-EPR correction record"
    ):
        plain.corrected_capacitance(_named(plain, "MA::chip/PAD__top"))
    with pytest.raises(ValueError, match="needs a result read with"):
        plain.surface_correction_report({"m": _DIFFERENTIAL})
    assert plain.energies(_DIFFERENTIAL).surface_correction is None
    with pytest.raises(ValueError, match="is not a matrix of its own"):
        es.corrected_capacitance(_named(es, "MA::chip/PAD__sidewall"))
    with pytest.raises(KeyError, match="no whole-surface unit"):
        es.corrected_capacitance(_named(es, "MA::chip/PAD__top__inset_0"))
    with pytest.raises(ValueError, match="at least one mode"):
        es.surface_correction_report({})


def test_the_report_lists_mode_by_unit_and_by_type():
    """One row per mode and unit, then per mode and type; Sidewall and Band0 stay separate columns."""
    es = _result(_record(), _random_matrices(17))
    modes = {"mode_1": {"pad": 1.0, "ground": 0.2}, "mode_2": _DIFFERENTIAL}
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
    item = es.energies(_DIFFERENTIAL).surface_correction.units[
        _named(es, "MA::chip/PAD__top")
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
        _close(top[column], getattr(item, column))
    assert top["sidewalls"] == ["MA::chip/PAD__sidewall"]
    payload = json.loads(json.dumps(report.to_payload()))
    assert payload["schema_version"] == "scgsim.palace.surface-correction-report.v1"
    assert payload["correction"]["record_sha256"] == es.surface_correction.record_sha256
    assert [mode["mode"] for mode in payload["modes"]] == ["mode_1", "mode_2"]
    assert payload["rows"] == json.loads(json.dumps(rows))


def test_the_result_payload_carries_the_applied_correction():
    """Version 3 holds the record, its hash and every unit; it reads back equal, and a changed record is refused."""
    es = _result(_record())
    payload = json.loads(json.dumps(es.to_payload()))
    assert payload["schema_version"] == "scgsim.palace.electrostatic-result.v3"
    part = payload["surface_correction"]
    assert part["record_sha256"] == _record().sha256
    copy = PalaceElectrostaticResult.from_payload(payload)
    assert copy == es
    assert copy.energies(_DIFFERENTIAL) == es.energies(_DIFFERENTIAL)
    changed = {**part, "record": {**part["record"], "conductor": {"thickness_m": 2e-7}}}
    with pytest.raises(ValueError, match="record_sha256 is not the hash of its record"):
        PalaceElectrostaticResult.from_payload(
            {**payload, "surface_correction": changed}
        )
    unknown = {**part, "units": [{**part["units"][0], "index": 99}]}
    with pytest.raises(ValueError, match="surface Index 99"):
        PalaceElectrostaticResult.from_payload(
            {**payload, "surface_correction": unknown}
        )
    with pytest.raises(
        ValueError, match="only 'scgsim.palace.electrostatic-result.v3' is read"
    ):
        PalaceElectrostaticResult.from_payload(
            {**payload, "schema_version": "scgsim.palace.electrostatic-result.v2"}
        )


def _with_unit(payload, name, **changes):
    """``payload`` with the unit whose region is named ``name`` changed by ``changes``."""
    index = next(item["index"] for item in payload["regions"] if item["name"] == name)
    part = payload["surface_correction"]
    units = [
        {**unit, **changes} if unit["index"] == index else unit
        for unit in part["units"]
    ]
    return {**payload, "surface_correction": {**part, "units": units}}


def test_a_payload_whose_unit_factor_is_not_the_records_is_refused():
    """Record F_MA = 2.5 and the MA pad top's unit F = 5: the hash still holds, so the factor is checked itself.

    Taking the unit's 5 would give a corrected value the type row, which reads the record's 2.5, contradicts.
    """
    payload = json.loads(json.dumps(_result(_record()).to_payload()))
    changed = _with_unit(payload, "MA::chip/PAD__top", factor=5.0)
    with pytest.raises(
        ValueError,
        match=r"MA::chip/PAD__top: factor found 5\.0, expected 2\.5, the record's MA factor",
    ):
        PalaceElectrostaticResult.from_payload(changed)
    kept = _with_unit(payload, "MA::chip/GROUND__top", factor=2.5)
    with pytest.raises(ValueError, match="a unit kept raw a reason alone"):
        PalaceElectrostaticResult.from_payload(kept)


def test_a_payload_whose_margin_row_is_another_units_is_refused():
    """The MA pad top's inner row (Index 8) swapped for the MS pad bottom's (Index 10): refused, not combined."""
    payload = json.loads(json.dumps(_result(_record()).to_payload()))
    swapped = _with_unit(payload, "MA::chip/PAD__top", inner_index=10)
    with pytest.raises(
        ValueError,
        match=r"MA::chip/PAD__top: margin row 'MS::chip/PAD__bottom__inset_0' is not its own row at 0\.5 µm",
    ):
        PalaceElectrostaticResult.from_payload(swapped)
    crossed = _with_unit(payload, "MA::chip/PAD__top", inner_index=9, outer_index=8)
    with pytest.raises(ValueError, match="is not its own row at 0.5 µm"):
        PalaceElectrostaticResult.from_payload(crossed)


def _random_matrices(seed: int) -> dict[EnergyRegion, np.ndarray]:
    """Synthetic symmetric positive-definite Cp per region, so different voltages weigh regions differently.

    Margin rows are made a part of their whole surface: each region's Cp is the sum of its own band matrices.
    """
    rng = np.random.default_rng(seed)

    def spd() -> np.ndarray:
        a = rng.normal(size=(2, 2))
        return (a @ a.T + 0.1 * np.eye(2)) * 1e-18

    matrices: dict[EnergyRegion, np.ndarray] = {}
    wholes = [r for r, _ in _REGIONS if r.selection.margin_um is None]
    for whole in wholes:
        bands = [spd(), spd(), spd()]
        matrices[whole] = sum(bands)
        for region, _ in _REGIONS:
            if (
                region.selection.baseline_index == whole.index
                and region.selection.margin_um is not None
            ):
                matrices[region] = (
                    sum(bands[1:]) if region.selection.margin_um == 0.5 else bands[2]
                )
    return matrices
