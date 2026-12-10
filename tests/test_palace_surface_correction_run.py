"""A Surface-EPR edge correction applied when a returned Electrostatic run is read.

The run is a real Route B SGB build (the pad in ground of ``palace_convergence_support``, MA and MS banded at 0.5
and 1.0 um, SA whole) whose ``palace`` is the stand-in of ``palace_stand_in_solver``; its ``surface-Cp.csv`` and
``domain-Cp.csv`` are synthetic, in the format of Palace pull request 1123, and say nothing about physics.  The
factors are synthetic too; no physical F exists in SCGSim yet.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from palace_stop_support import prepared_run, run_script

from scgsim.contracts.palace_run_folder import INDEX_MAP, read_json
from scgsim.palace import PalaceElectrostaticResult, resolve_palace_result
from scgsim.palace.results.tables import count_index_entries
from scgsim.semantics import (
    EdgeFactor,
    SectionConductor,
    SectionFilm,
    SurfaceEprCorrection,
)

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)


def _write_cp(folder: Path, table: str, column: str, regions: int) -> None:
    """A synthetic Cp table in Palace's CSV format: region k's matrix is k × 1e-18 × [[2, -1], [-1, 3]]."""
    shape = ((2.0, -1.0), (-1.0, 3.0))
    headers = [
        "i",
        *(f"{column}[{k}][i][{j}] (F)" for k in range(1, regions + 1) for j in (1, 2)),
    ]
    rows = [
        [
            f"{float(i):.2e}",
            *(
                f"{k * 1e-18 * shape[i - 1][j - 1]:+.12e}"
                for k in range(1, regions + 1)
                for j in (1, 2)
            ),
        ]
        for i in (1, 2)
    ]
    (folder / f"{table}.csv").write_text(
        "\n".join(",".join(row) for row in [headers, *rows]) + "\n", encoding="utf-8"
    )


@pytest.fixture(scope="module")
def returned(tmp_path_factory):
    """The run with synthetic Cp tables in every pass."""
    root = tmp_path_factory.mktemp("correction")
    run = prepared_run(root, declare=False)
    counts = count_index_entries(read_json(run.root / INDEX_MAP))
    for number in range(1, 7):
        folder = root / "solve" / f"pass{number}"
        _write_cp(folder, "domain-Cp", "Cp_elec", counts["domain"])
        _write_cp(folder, "surface-Cp", "Cp_surf", counts["surface"])
    assert run_script(run) == 0
    return resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)


def _run_record(**changes) -> SurfaceEprCorrection:
    """A record for the run's films (2 nm, relative permittivity 4) and margins; the factors are synthetic."""
    values = {
        "factors": (EdgeFactor("MA", 0.5, 1.0, 2.5), EdgeFactor("MS", 0.5, 1.0, 2.0)),
        "films": {"MA": SectionFilm(2e-9, 4.0), "MS": SectionFilm(2e-9, 4.0)},
        "conductor": SectionConductor(_layout_thickness_m()),
        "cross_sections": ({"name": "synthetic"},),
        "producer": {"name": "synthetic test"},
        **changes,
    }
    return SurfaceEprCorrection(**values)


def _layout_thickness_m() -> float:
    """The thickness of the pad-in-ground conductors: ``sgb_inputs.gds_pad_in_ground`` draws them 0.2 µm thick."""
    return 0.2e-6


def test_a_returned_run_is_read_with_the_correction_applied(returned):
    """Units come from the run's index map; the conductor from the sidecar its mesh manifest seals."""
    es = returned.electrostatic_result(surface_correction=_run_record())
    applied = es.surface_correction
    assert applied.conductor_check == (
        "matches: the conductors ['ground_0000', 'pad'] are 0.2 µm thick, as the record's section"
    )
    assert {unit.name: unit.status for unit in applied.units} == {
        "MA::ground_0000__sidewall": "replaced",
        "MA::ground_0000__sidewall__no_gap": "kept_raw",
        "MA::ground_0000__top": "corrected",
        "MA::pad__sidewall": "replaced",
        "MA::pad__top": "corrected",
        "MS::ground_0000__bottom": "corrected",
        "MS::pad__bottom": "corrected",
        "SA::substrate|VACUUM_REGION__interface": "kept_raw",
        "SA::substrate|VACUUM_REGION__sidewall": "kept_raw",
    }
    pad = applied.unit(next(r for r in es.regions if r.name == "MA::pad__top"))
    assert [wall.name for wall in pad.sidewalls] == ["MA::pad__sidewall"]
    assert (pad.inner.selection.margin_um, pad.outer.selection.margin_um) == (0.5, 1.0)
    assert {unit.reason for unit in applied.units if unit.interface_type == "SA"} == {
        "the record has no SA factor"
    }
    ev = es.energies({"pad": 1.0, "plane": 0.0})
    for interface_type, total in ev.surface_correction.by_type.items():
        assert total.before > 0.0, interface_type
    copy = PalaceElectrostaticResult.from_payload(
        json.loads(json.dumps(es.to_payload()))
    )
    assert copy == es
    assert returned.electrostatic_result().surface_correction is None


def test_a_type_whose_spec_asks_for_no_margins_stays_raw(returned):
    """The run's SA spec has no inset margins, so SGB cut no SA bands: an SA factor leaves SA as solved."""
    record = _run_record(
        factors=(EdgeFactor("MA", 0.5, 1.0, 2.5), EdgeFactor("SA", 0.5, 1.0, 3.0)),
        films={"MA": SectionFilm(2e-9, 4.0), "SA": SectionFilm(2e-9, 4.0)},
    )
    applied = returned.electrostatic_result(
        surface_correction=record
    ).surface_correction
    assert {unit.reason for unit in applied.units if unit.interface_type == "SA"} == {
        "no bands: the run's SA Surface-EPR spec asks for no inset margins"
    }


def test_a_returned_run_refuses_a_record_that_does_not_fit(returned):
    """Another film, other margins, or something that is not a record."""
    with pytest.raises(ValueError, match="film found"):
        returned.electrostatic_result(
            surface_correction=_run_record(
                films={"MA": SectionFilm(2e-9, 10.0), "MS": SectionFilm(2e-9, 4.0)}
            )
        )
    with pytest.raises(ValueError, match="margins found"):
        returned.electrostatic_result(
            surface_correction=_run_record(
                factors=(
                    EdgeFactor("MA", 1.0, 2.0, 2.5),
                    EdgeFactor("MS", 0.5, 1.0, 2.0),
                )
            )
        )
    with pytest.raises(TypeError, match="must be a SurfaceEprCorrection"):
        returned.electrostatic_result(surface_correction=_run_record().to_payload())


def test_the_side_walls_on_the_die_edge_are_a_row_of_their_own_kept_raw(returned):
    """The ground reaches the die edge with vacuum beyond it, so SGB writes its side walls as two rows.

    In ``gds_pad_in_ground`` the ground's outer perimeter (400 um) lies on the die edge, which is no gap edge, and
    its inner perimeter (160 um) around the pad's cutout is.  The row on a gap edge holds the six cutout faces and
    is replaced with the ground's top; the row on no gap edge holds the five die-edge faces and keeps its 3D value,
    listed apart in the MA total.  The pad's side walls are one row, on a gap edge.  The index map says which row
    is which; the names only follow.
    """
    es = returned.electrostatic_result(surface_correction=_run_record())
    applied = es.surface_correction
    regions = {region.name: region for region in es.regions}
    walls = {
        name: region.selection.sidewall_edge
        for name, region in regions.items()
        if region.kind == "surface"
        and region.selection.face_kinds == ("sidewall",)
        and region.selection.interface_type == "MA"
    }
    assert walls == {
        "MA::ground_0000__sidewall": "gap",
        "MA::ground_0000__sidewall__no_gap": "no_gap",
        "MA::pad__sidewall": "gap",
    }
    faces = _faces_and_edge_um(returned)
    assert faces["MA::ground_0000__sidewall"] == (6, pytest.approx(160.0))
    assert faces["MA::ground_0000__sidewall__no_gap"] == (5, pytest.approx(400.0))
    assert faces["MA::pad__sidewall"] == (6, pytest.approx(80.0))
    gap = applied.unit(regions["MA::ground_0000__sidewall"])
    assert (gap.status, gap.reason) == (
        "replaced",
        "replaced by F_MA × Band1 of MA::ground_0000__top",
    )
    no_gap = applied.unit(regions["MA::ground_0000__sidewall__no_gap"])
    assert (no_gap.status, no_gap.reason) == ("kept_raw", "side wall on no gap edge")
    top = applied.unit(regions["MA::ground_0000__top"])
    assert [wall.name for wall in top.sidewalls] == ["MA::ground_0000__sidewall"]
    voltages = {"pad": 1.0, "plane": 0.0}
    ev = es.energies(voltages)
    ma = ev.surface_correction.by_type["MA"]
    assert ma.sidewall_no_gap == pytest.approx(
        ev.participation[regions["MA::ground_0000__sidewall__no_gap"]]
    )
    rows = es.surface_correction_report({"m": voltages}).rows()
    total = next(
        row for row in rows if row["row"] == "type" and row["interface_type"] == "MA"
    )
    assert total["sidewall_no_gap"] == pytest.approx(ma.sidewall_no_gap)
    assert "sidewall_non_gap_faces" not in total
    copy = PalaceElectrostaticResult.from_payload(
        json.loads(json.dumps(es.to_payload()))
    )
    assert copy == es


def _faces_and_edge_um(result) -> dict[str, tuple[int, float]]:
    """The number of faces of each MA side-wall group of the run's sidecar, and their length along the edge."""
    recorded = result.provenance.mesh_manifest["source"]["sidecar"]["path"]
    sidecar = read_json(result.run_dir / recorded)
    out: dict[str, tuple[int, float]] = {}
    for face in sidecar["face"].values():
        group = sidecar["group"][face["group"]]
        if group["face_kind"] != "sidewall" or group["interface_type"] != "MA":
            continue
        bottom, top = face["z_um"]
        count, length = out.get(face["group"], (0, 0.0))
        out[face["group"]] = (count + 1, length + face["area_um2"] / (top - bottom))
    return out


def test_conductors_of_another_thickness_keep_their_units_raw(returned):
    """The run's conductors are 0.2 µm and the record's section 0.1 µm: every MA and MS unit stays raw, flagged.

    Nothing is refused, and the conductor check says that no unit is corrected.
    """
    es = returned.electrostatic_result(
        surface_correction=_run_record(conductor=SectionConductor(1e-7))
    )
    applied = es.surface_correction
    assert applied.conductor_check.startswith(
        "differs: the conductors {'ground_0000': (0.2,), 'pad': (0.2,)} (µm) are not 0.1 µm thick"
    )
    assert applied.conductor_check.endswith("; no unit is corrected")
    pad = applied.unit(next(r for r in es.regions if r.name == "MA::pad__top"))
    assert (pad.status, pad.reason) == (
        "kept_raw",
        "conductor pad is 0.2 µm thick, the record's factors are for 0.1 µm",
    )
    assert all(unit.status == "kept_raw" for unit in applied.units)


def test_an_altered_sidecar_is_refused(returned):
    """The sidecar is read only when its bytes are those the sealed mesh manifest records."""
    path = (
        returned.run_dir
        / returned.provenance.mesh_manifest["source"]["sidecar"]["path"]
    )
    original = path.read_bytes()
    try:
        path.write_bytes(original + b" ")
        with pytest.raises(
            ValueError, match="is not the file the run's mesh manifest records"
        ):
            returned.electrostatic_result(surface_correction=_run_record())
    finally:
        path.write_bytes(original)


def test_a_run_without_cp_refuses_the_correction(tmp_path):
    """A Palace that writes no Cp leaves nothing to correct; the reason says so."""
    run = prepared_run(tmp_path, declare=False)
    assert run_script(run) == 0
    result = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    with pytest.raises(
        ValueError, match="needs each region's participation-weighted capacitance"
    ):
        result.electrostatic_result(surface_correction=_run_record())
