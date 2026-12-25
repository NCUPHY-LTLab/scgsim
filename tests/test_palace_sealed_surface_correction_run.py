"""A Surface-EPR correction record sealed with the plan: written by the Electrostatic config, sealed by the handoff,
applied when the returned run is read.

The run is the real Route B SGB build of ``test_palace_surface_correction_run`` (the pad in ground, MA and MS banded
at 0.5 and 1.0 µm, SA whole) with the stand-in ``palace`` and synthetic Cp tables, which say nothing about physics.
The sealed facts are the plan's for that layout, measured by ``conductor_spacing``: the 20 µm pad sits in a 40 µm
cutout of the 100 µm ground, so the pad is 20 µm wide, the ground 30 µm, and the gap between them 10 µm, exactly
the paper's least; the junction on the sheet ``P1`` lands on both.  The factors are synthetic.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from palace_convergence_support import electrostatic
from palace_sgb_support import effective_input
from palace_stop_support import prepared_run, run_script
from test_palace_surface_correction_run import run_record, write_cp

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    HANDOFF_METADATA,
    INDEX_MAP,
    SURFACE_EPR_CORRECTION,
    read_json,
)
from scgsim.geometry.source.conductor_spacing import conductor_spacing
from scgsim.palace import PalaceElectrostaticResult, resolve_palace_result
from scgsim.palace.results.tables import count_index_entries
from scgsim.semantics import (
    ConductorFacts,
    EdgeFactor,
    SealedSurfaceCorrection,
    SectionFilm,
)

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)


def _sealed(tmp_path) -> SealedSurfaceCorrection:
    """The run's record sealed with the facts of the pad in ground, and a junction on the sheet P1."""
    spacing = conductor_spacing(effective_input("B", tmp_path).build_input)
    return SealedSurfaceCorrection(
        run_record(),
        tuple(
            ConductorFacts(entity, facts.width_um, facts.gap_um, ("P1",))
            for entity, facts in spacing.items()
        ),
    )


def _returned(root, sealed, *, cp: bool = True):
    """A returned run prepared with ``sealed``, with Cp tables in every pass when ``cp``."""
    run = prepared_run(root, declare=False, correction=sealed)
    counts = count_index_entries(read_json(run.root / INDEX_MAP))
    for number in range(1, 7) if cp else ():
        folder = root / "solve" / f"pass{number}"
        write_cp(folder, "domain-Cp", "Cp_elec", counts["domain"])
        write_cp(folder, "surface-Cp", "Cp_surf", counts["surface"])
    assert run_script(run) == 0
    return run, resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)


@pytest.fixture(scope="module")
def sealed(tmp_path_factory):
    """The record sealed with the facts of the pad in ground, once for the module."""
    return _sealed(tmp_path_factory.mktemp("plan"))


@pytest.fixture(scope="module")
def returned(tmp_path_factory, sealed):
    """The run prepared with the sealed record and returned with Cp, once for the module."""
    return _returned(tmp_path_factory.mktemp("sealed"), sealed)


def test_the_config_writes_the_sealed_record_and_the_handoff_seals_it(returned, sealed):
    """The file is the sealed record's payload, and the handoff hashes it with the inputs it seals."""
    run, _ = returned
    assert read_json(run.root / SURFACE_EPR_CORRECTION) == json.loads(
        json.dumps(sealed.to_payload())
    )
    hashed = [
        entry["path"] for entry in read_json(run.root / HANDOFF_METADATA)["hashes"]
    ]
    assert SURFACE_EPR_CORRECTION in hashed


def test_the_result_applies_the_sealed_record_and_flags_each_unit(returned, sealed):
    """With no argument the sealed record is applied, its origin ``sealed``; the flags come from the plan's facts.

    The pad's and the ground's MA tops are corrected as before; the pad is 20 µm wide and 10 µm from the ground,
    within the paper's range, and both are junction leads.  The whole SA face, unbanded here, borders no
    conductor at a gap edge.
    """
    _, result = returned
    es = result.electrostatic_result()
    applied = es.surface_correction
    assert (applied.origin, applied.record, applied.sealed_record_sha256) == (
        "sealed",
        sealed.record,
        sealed.record.sha256,
    )
    units = {unit.name: unit for unit in applied.units}
    assert units["MA::pad__top"].status == "corrected"
    pad = units["MA::pad__top"].flags
    assert (pad.narrowest_w_um, pad.narrowest_g_um) == (20.0, 10.0)
    assert (
        pad.narrowest_w_or_g
        == "within the paper's validated range: w 20 µm, g 10 µm; at least 10 µm"
    )
    assert pad.junction_lead.startswith(
        "junction lead: junctions land on its conductors {'pad': ['P1']}"
    )
    ground = units["MA::ground_0000__top"].flags
    assert (ground.narrowest_w_um, ground.narrowest_g_um) == (30.0, 10.0)
    assert units[
        "SA::substrate|VACUUM_REGION__interface"
    ].flags.narrowest_w_or_g.startswith("not evaluated: no conductor lies under it")
    report = es.surface_correction_report({"differential": {"pad": 1.0, "plane": -1.0}})
    payload = report.to_payload()
    assert (
        payload["correction"]["origin"],
        payload["correction"]["sealed_record_sha256"],
    ) == (
        "sealed",
        sealed.record.sha256,
    )
    row = next(row for row in payload["rows"] if row.get("unit") == "MA::pad__top")
    assert (row["narrowest_w_um"], row["narrowest_g_um"]) == (20.0, 10.0)
    copy = PalaceElectrostaticResult.from_payload(
        json.loads(json.dumps(es.to_payload()))
    )
    assert copy == es


def test_another_record_cannot_be_applied_as_the_sealed_one(
    returned, sealed, monkeypatch
):
    """A record with other factors takes the file's place once the file was opened and compared."""
    run, result = returned
    path = run.root / SURFACE_EPR_CORRECTION
    kept = path.read_bytes()
    other = replace(
        sealed,
        record=run_record(
            factors=(EdgeFactor("MA", 0.5, 1.0, 3.0), EdgeFactor("MS", 0.5, 1.0, 2.0))
        ),
    )
    opened = []
    open_file = Path.open

    def replaced_after_the_first(self, *args, **options):
        if self == path:
            opened.append(self)
            if len(opened) == 2:
                path.write_bytes(json.dumps(other.to_payload()).encode())
        return open_file(self, *args, **options)

    monkeypatch.setattr(Path, "open", replaced_after_the_first)
    try:
        applied = result.electrostatic_result().surface_correction
    finally:
        monkeypatch.undo()
        path.write_bytes(kept)
    assert opened and applied.record == sealed.record


def test_a_record_given_takes_the_place_of_the_sealed_one(returned, sealed):
    """The argument is applied, its origin ``argument``; the sealed record is named, and its facts still flag."""
    _, result = returned
    other = run_record(
        factors=(EdgeFactor("MA", 0.5, 1.0, 3.0), EdgeFactor("MS", 0.5, 1.0, 2.0))
    )
    applied = result.electrostatic_result(surface_correction=other).surface_correction
    assert (applied.origin, applied.record, applied.sealed_record_sha256) == (
        "argument",
        other,
        sealed.record.sha256,
    )
    pad = next(unit for unit in applied.units if unit.name == "MA::pad__top")
    assert (pad.factor, pad.flags.narrowest_w_um) == (3.0, 20.0)


def test_a_sealed_record_of_a_run_without_cp_is_not_applied_and_says_why(
    tmp_path, sealed
):
    """The Maxwell matrix still reads; the result has no correction, and its provenance says why."""
    _, result = _returned(tmp_path, sealed, cp=False)
    es = result.electrostatic_result()
    assert es.surface_correction is None
    assert es.provenance["surface_correction"].startswith(
        f"the sealed record {sealed.record.sha256} is not applied: the correction is a sum of the run's Cp, "
        "and its Cp is absent: "
    )
    assert es.capacitance["pad", "pad"] != 0.0


def test_a_correction_file_the_handoff_did_not_seal_is_refused(tmp_path, sealed):
    """A file written into a run folder after its handoff is not the record the run was handed off with."""
    run, result = _returned(tmp_path, None)
    assert result.electrostatic_result().surface_correction is None
    (run.root / SURFACE_EPR_CORRECTION).write_text(
        json.dumps(sealed.to_payload()), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="is not among the inputs .* sealed"):
        result.electrostatic_result()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"films": {"MA": SectionFilm(3e-9, 4.0), "MS": SectionFilm(2e-9, 4.0)}},
            "MA::ground_0000__sidewall: film found (2e-09, 4.0), expected (3e-09, 4.0)",
        ),
        (
            {
                "factors": (
                    EdgeFactor("MA", 1.0, 2.0, 2.5),
                    EdgeFactor("MS", 0.5, 1.0, 2.0),
                )
            },
            "MA::ground_0000__top: margins found [0.5, 1.0], expected [1.0, 2.0] µm",
        ),
    ],
    ids=["film", "margins"],
)
def test_the_config_refuses_a_record_the_reading_would_refuse(
    tmp_path, sealed, changes, message
):
    """The film and the margins of the banded faces are checked by the reading's rule before anything is written.

    The run's films are 2 nm thick with a relative permittivity of 4, and its MA and MS faces are banded at 0.5 and
    1 µm: a record for another film or other margins is refused, naming where it is changed.
    """
    misfit = SealedSurfaceCorrection(run_record(**changes), sealed.conductors)
    sim = electrostatic(tmp_path, correction=misfit)
    with pytest.raises(ValueError) as raised:
        sim.write_config()
    assert message in str(raised.value)
    assert str(raised.value).endswith(
        "Change it in the record given to GeometryPlan.set_surface_epr_correction, or the plan's Surface-EPR "
        "specs (GeometryPlan.set_surface_epr): use a record computed for the plan's films and margins."
    )
    assert not (sim.output_dir / SURFACE_EPR_CORRECTION).exists()
    assert not (sim.output_dir / CONFIG).exists()
