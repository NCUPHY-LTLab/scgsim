"""The regions and participation-weighted matrices (Cp) of a returned Electrostatic run, and terminal energies.

The run folders are those ``write_config()`` and ``prepare_handoff()`` write for a real Route B SGB build with
two terminals, ``pad`` (Index 1) and ``plane`` (Index 2), and the Surface-EPR rows of ``meshed`` (see
``palace_convergence_support``).  The run script, the convergence runner and the recorder run for real; the
``palace`` they start is the stand-in of ``palace_stand_in_solver``.  Every ``domain-Cp.csv`` and
``surface-Cp.csv`` here is synthetic, written by ``_write_cp`` in the format of Palace pull request 1123: it is
not Palace output and says nothing about physics.  Each region's synthetic matrix differs by region, kind and
pass, has signed off-diagonal entries, and has Cp[1][2] and Cp[2][1] different, which Palace never writes, so a
region, a row or a column read in the wrong place shows.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from palace_stop_support import LONG_S, prepared_run, run_script

from scgsim.contracts.palace_index_map import DIELECTRIC_SECTION, ENERGY_SECTION
from scgsim.contracts.palace_run_folder import INDEX_MAP, RETURNED_RECEIPT, read_json
from scgsim.palace import (
    EnergyRegion,
    PalaceElectrostaticResult,
    resolve_palace_result,
)
from scgsim.palace.results.tables import count_index_entries

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)

_PASSES = 6
_COLUMNS = {"domain": ("domain-Cp", "Cp_elec"), "surface": ("surface-Cp", "Cp_surf")}


def _synthetic_cp(kind: str, index: int, number: int) -> np.ndarray:
    """The synthetic 2 × 2 matrix of region ``index`` of ``kind`` at pass ``number``, in farads."""
    scale = (index + (100 if kind == "surface" else 0)) * number * 1e-17
    cross = -1.0 if index % 2 else 1.0
    return np.array([[3.0, cross], [cross + 0.25, 7.0]]) * scale


def _write_cp(folder: Path, kind: str, regions: int, number: int) -> None:
    """A synthetic Cp table of ``regions`` regions in Palace's padded CSV format; not Palace output."""
    table, name = _COLUMNS[kind]
    headers = [
        f"{'i':>9}",
        *(
            f"{f'{name}[{k}][i][{j}] (F)':>27}"
            for k in range(1, regions + 1)
            for j in (1, 2)
        ),
    ]
    rows = [
        ",".join(
            [
                f"{float(i):9.2e}",
                *(
                    f"{_synthetic_cp(kind, k, number)[i - 1][j - 1]:+27.12e}"
                    for k in range(1, regions + 1)
                    for j in (1, 2)
                ),
            ]
        )
        for i in (1, 2)
    ]
    (folder / f"{table}.csv").write_text(
        "\n".join([",".join(headers), *rows]) + "\n", encoding="utf-8"
    )


def _csv_rows(path: Path) -> dict[int, dict[str, float]]:
    """The rows of a returned CSV table by their ``i``, read without SCGSim."""
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.reader(handle, skipinitialspace=True))
    headers = [cell.strip() for cell in rows[0]]
    return {
        int(float(row[0])): {
            header: float(cell)
            for header, cell in zip(headers[1:], row[1:], strict=True)
        }
        for row in rows[1:]
        if row
    }


def _run(root: Path, *, with_cp: bool, **settings):
    """A six-pass run, returned and resolved, with synthetic Cp tables in every pass or none.

    Undeclared unless ``settings`` say otherwise; they are passed to ``prepared_run``.
    """
    run = prepared_run(root, **{"declare": False, **settings})
    counts = count_index_entries(read_json(run.root / INDEX_MAP))
    if with_cp:
        for number in range(1, _PASSES + 1):
            for kind in ("domain", "surface"):
                _write_cp(root / "solve" / f"pass{number}", kind, counts[kind], number)
    assert run_script(run) == 0
    return resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)


@pytest.fixture(scope="module")
def returned(tmp_path_factory):
    """The run with synthetic Cp tables, and its detached result."""
    result = _run(tmp_path_factory.mktemp("cp"), with_cp=True)
    return result, result.electrostatic_result()


@pytest.fixture(scope="module")
def without_cp(tmp_path_factory):
    """The same run with no Cp table, as Palace 0.18.1 writes it, and its detached result."""
    result = _run(tmp_path_factory.mktemp("no_cp"), with_cp=False)
    return result, result.electrostatic_result()


def _region(es, kind: str, index: int) -> EnergyRegion:
    return next(r for r in es.regions if (r.kind, r.index) == (kind, index))


def test_the_regions_are_the_index_map_rows_by_kind_and_index(returned):
    """Domains then surfaces, each by ascending Index, named and selected as the index map records them."""
    result, es = returned
    entries = result.provenance.index_map["entries"]
    for kind, section in (("domain", ENERGY_SECTION), ("surface", DIELECTRIC_SECTION)):
        rows = sorted(
            (e for e in entries if e["section"] == section), key=lambda e: e["index"]
        )
        regions = [r for r in es.regions if r.kind == kind]
        assert [(r.index, r.name) for r in regions] == [
            (e["index"], e["entry_name"]) for e in rows
        ]
        for region, entry in zip(regions, rows, strict=True):
            assert region.selection.attributes == tuple(entry["attributes"])
    surfaces = [r for r in es.regions if r.kind == "surface"]
    assert {r.selection.interface_type for r in surfaces} <= {"MA", "MS", "SA"}
    whole = [r for r in surfaces if r.selection.margin_um is None]
    margins = [r for r in surfaces if r.selection.margin_um is not None]
    assert whole and margins
    assert all(r.selection.baseline_index == r.index for r in whole)
    assert all(
        _region(es, "surface", r.selection.baseline_index).selection.interface_type
        == r.selection.interface_type
        for r in margins
    )
    domains = [r for r in es.regions if r.kind == "domain"]
    assert all(r.selection.material_id for r in domains)
    assert es.cp_status == "available"


def test_each_region_matrix_is_its_columns_bound_by_index(returned):
    """Entry [i][j] of region k is row ``i``, column ``<name>[k][i][j] (F)`` of its table, signs kept."""
    result, es = returned
    raw = {
        kind: _csv_rows(result.run_dir / f"results/palace/{table}.csv")
        for kind, (table, _) in _COLUMNS.items()
    }
    for region in es.regions:
        matrix = es.region_capacitance(region)
        assert matrix.region == region
        assert matrix.terminals == es.terminals
        _, name = _COLUMNS[region.kind]
        for row in es.terminals:
            for column in es.terminals:
                assert (
                    matrix[row.name, column.name]
                    == raw[region.kind][row.index][
                        f"{name}[{region.index}][i][{column.index}] (F)"
                    ]
                )
        expected = _synthetic_cp(region.kind, region.index, _PASSES)
        assert np.allclose(matrix.matrix_f(), expected, rtol=1e-11, atol=0.0)
    assert es.region_capacitance(_region(es, "domain", 1))["pad", "plane"] < 0
    assert es.region_capacitance(_region(es, "domain", 2))["pad", "plane"] > 0


def test_a_region_matrix_in_another_order_moves_rows_and_columns_together(returned):
    """``matrix_f(order=...)`` of a region matrix permutes by name, as for the Maxwell matrix."""
    _, es = returned
    matrix = es.region_capacitance(_region(es, "surface", 1))
    values = matrix.matrix_f()
    assert matrix.matrix_f(order=["plane", "pad"]).tolist() == [
        [values[1][1], values[1][0]],
        [values[0][1], values[0][0]],
    ]


def _half_form(matrix: np.ndarray, v1: complex, v2: complex) -> float:
    """½ Re(Σ conj(v_i) M_ij v_j) written out term by term, independent of the code under test."""
    v = (v1, v2)
    return 0.5 * sum(
        (v[i].conjugate() * matrix[i][j] * v[j]).real
        for i in range(2)
        for j in range(2)
    )


@pytest.mark.parametrize(
    "voltages", [(1.0, -1.0), (1.0, 1.0), (0.0, 2.5), (1.0, 0.5j), (1 + 1j, -0.25)]
)
def test_energies_are_the_quadratic_forms_of_c_and_cp(returned, voltages):
    """Total ½ vᴴ C v, each region ½ vᴴ Cp v with its cross terms, and their ratio; complex by the conjugate form."""
    _, es = returned
    v1, v2 = (complex(value) for value in voltages)
    energies = es.energies({"pad": voltages[0], "plane": voltages[1]})
    total = _half_form(es.capacitance.matrix_f(), v1, v2)
    assert energies.total_energy_j == pytest.approx(total, rel=1e-12)
    assert list(energies.voltages_v) == ["pad", "plane"]
    assert set(energies.region_energy_j) == set(es.regions)
    for region in es.regions:
        energy = _half_form(_synthetic_cp(region.kind, region.index, _PASSES), v1, v2)
        assert energies.region_energy_j[region] == pytest.approx(energy, rel=1e-10)
        assert energies.participation[region] == pytest.approx(
            energy / total, rel=1e-10
        )


def test_the_cross_terms_change_sign_with_the_voltages(returned):
    """Equal and opposite voltages differ by the cross terms alone: 2 (Cp[1][2] + Cp[2][1]) / 2."""
    _, es = returned
    same = es.energies({"pad": 1.0, "plane": 1.0})
    opposite = es.energies({"pad": 1.0, "plane": -1.0})
    for region in es.regions:
        cp = _synthetic_cp(region.kind, region.index, _PASSES)
        difference = same.region_energy_j[region] - opposite.region_energy_j[region]
        assert difference == pytest.approx(cp[0][1] + cp[1][0], rel=1e-10)


@pytest.mark.parametrize(
    ("voltages", "message"),
    [
        ({"pad": 1.0}, r"missing \['plane'\]"),
        ({"pad": 1.0, "plane": 0.0, "ground": 0.0}, r"unknown \['ground'\]"),
        ({"island": 1.0, "plane": 0.0}, r"unknown \['island'\], missing \['pad'\]"),
        ({"pad": True, "plane": 0.0}, "finite real or complex"),
        ({"pad": math.nan, "plane": 0.0}, "finite real or complex"),
        ({"pad": complex(1, math.inf), "plane": 0.0}, "finite real or complex"),
        ({"pad": "1", "plane": 0.0}, "finite real or complex"),
        ({"pad": 0.0, "plane": 0.0}, "not positive"),
        ([("pad", 1.0), ("plane", 0.0)], "must map each terminal"),
    ],
)
def test_voltages_that_are_not_one_finite_number_per_terminal_are_refused(
    returned, voltages, message
):
    """No terminal is taken as 0 V, and zero total energy gives no participation rather than 0."""
    _, es = returned
    with pytest.raises(ValueError, match=message):
        es.energies(voltages)


def test_a_run_stopped_at_convergence_reads_the_cp_of_its_last_pass(tmp_path):
    """The runner stops a declared run after pass 4: its Cp is that pass's, from its sealed folder."""
    result = _run(
        tmp_path,
        with_cp=True,
        declare=True,
        refine_s=[0.05, 0.05, 0.05, LONG_S, 0.05, 0.05],
    )
    stopped_after = result.solver_end.stopped_after
    assert stopped_after is not None
    es = result.electrostatic_result()
    folder = f"results/palace/iteration{stopped_after}"
    assert es.provenance["result_folder"] == folder
    assert es.cp_status == "available"
    assert f"{folder}/surface-Cp.csv" in {
        item["path"] for item in es.provenance["output_files"]
    }
    for region in es.regions:
        assert np.allclose(
            es.region_capacitance(region).matrix_f(),
            _synthetic_cp(region.kind, region.index, stopped_after),
            rtol=1e-11,
            atol=0.0,
        )


def test_a_chosen_pass_reads_its_own_region_matrices(returned):
    """``palace_iteration=2`` reads the Cp tables the receipt seals in ``iteration2``."""
    result, _ = returned
    es = result.electrostatic_result(palace_iteration=2)
    assert es.cp_status == "available"
    for region in es.regions:
        assert np.allclose(
            es.region_capacitance(region).matrix_f(),
            _synthetic_cp(region.kind, region.index, 2),
            rtol=1e-11,
            atol=0.0,
        )
    assert [item["path"] for item in es.provenance["output_files"]] == [
        "results/palace/iteration2/terminal-C.csv",
        "results/palace/iteration2/domain-Cp.csv",
        "results/palace/iteration2/surface-Cp.csv",
        "results/palace/iteration2/palace.json",
    ]


def test_the_provenance_lists_every_table_read(returned):
    """The receipt's record of the Maxwell table, both Cp tables and ``palace.json``."""
    result, es = returned
    receipt = {
        item["path"]: item
        for item in read_json(result.run_dir / RETURNED_RECEIPT)["output_files"]
    }
    paths = [item["path"] for item in es.provenance["output_files"]]
    assert paths == [
        "results/palace/terminal-C.csv",
        "results/palace/domain-Cp.csv",
        "results/palace/surface-Cp.csv",
        "results/palace/palace.json",
    ]
    for item in es.provenance["output_files"]:
        assert dict(item) == receipt[item["path"]]


def test_the_payload_round_trip_keeps_regions_and_matrices(returned):
    """``from_payload(to_payload())`` is equal, regions, status and matrices included."""
    _, es = returned
    payload = json.loads(json.dumps(es.to_payload()))
    assert payload["schema_version"] == "scgsim.palace.electrostatic-result.v4"
    assert payload["region_capacitance"]["status"] == "available"
    copy = PalaceElectrostaticResult.from_payload(payload)
    assert copy == es
    region = _region(copy, "surface", 2)
    assert copy.region_capacitance(region) == es.region_capacitance(region)


def test_a_payload_whose_status_and_matrices_disagree_is_refused(returned):
    """Version 1, a matrix count that is not one per region, or matrices under an absent status are refused."""
    _, es = returned
    payload = es.to_payload()
    part = payload["region_capacitance"]
    with pytest.raises(ValueError, match="electrostatic-result.v1"):
        PalaceElectrostaticResult.from_payload(
            {**payload, "schema_version": "scgsim.palace.electrostatic-result.v1"}
        )
    with pytest.raises(ValueError, match="one matrix per region or none"):
        PalaceElectrostaticResult.from_payload(
            {**payload, "region_capacitance": {**part, "values": part["values"][1:]}}
        )
    with pytest.raises(ValueError, match="status 'available'"):
        PalaceElectrostaticResult.from_payload(
            {**payload, "region_capacitance": {**part, "values": []}}
        )
    with pytest.raises(ValueError, match="status 'absent: none'"):
        PalaceElectrostaticResult.from_payload(
            {**payload, "region_capacitance": {**part, "status": "absent: none"}}
        )
    with pytest.raises(ValueError, match="status ''"):
        PalaceElectrostaticResult.from_payload(
            {**payload, "region_capacitance": {**part, "status": "", "values": []}}
        )


# ---- Cp absent ---------------------------------------------------------------------------------------


def test_a_run_without_cp_tables_reads_as_absent(without_cp):
    """The Maxwell matrix and the regions are read; the status names the Palace and the tables it did not write."""
    _, es = without_cp
    assert es.cp_status == (
        "absent: Palace v0.18.1 wrote no domain-Cp.csv or surface-Cp.csv in results/palace"
    )
    assert es.region_capacitances == ()
    assert es.regions
    assert es.capacitance["pad", "pad"] > 0
    copy = PalaceElectrostaticResult.from_payload(
        json.loads(json.dumps(es.to_payload()))
    )
    assert copy == es


def test_absent_cp_is_refused_rather_than_estimated(without_cp):
    """``region_capacitance`` and ``energies`` say why there is no Cp; nothing is filled with zeros."""
    _, es = without_cp
    with pytest.raises(ValueError, match="Cp.*absent: Palace v0.18.1 wrote no"):
        es.region_capacitance(es.regions[0])
    with pytest.raises(ValueError, match="Cp.*absent: Palace v0.18.1 wrote no"):
        es.energies({"pad": 1.0, "plane": 0.0})


def test_an_unknown_region_is_refused(returned, without_cp):
    """A region of another run is not one of this result's regions."""
    _, es = returned
    other = replace(es.regions[0], index=99)
    with pytest.raises(KeyError, match="is not a region of this run"):
        es.region_capacitance(other)
    _, absent = without_cp
    with pytest.raises(KeyError, match="is not a region of this run"):
        absent.region_capacitance(other)


def _copied_run(result, tmp_path: Path) -> Path:
    """A copy of the returned run folder, with the archive beside it."""
    copy = tmp_path / "run"
    shutil.copytree(result.run_dir, copy, symlinks=True)
    shutil.copyfile(
        result.run_dir.parent / f"{result.run_dir.name}.tar.gz",
        tmp_path / "run.tar.gz",
    )
    return copy


def _copy_without(result, tmp_path: Path, *, drop: tuple[str, ...], delete: bool):
    """A copy of the run folder whose receipt no longer records ``drop``; the files deleted too if ``delete``."""
    copy = _copied_run(result, tmp_path)
    receipt = read_json(copy / RETURNED_RECEIPT)
    receipt["output_files"] = [
        item for item in receipt["output_files"] if item["path"] not in drop
    ]
    (copy / RETURNED_RECEIPT).write_text(json.dumps(receipt), encoding="utf-8")
    if delete:
        for path in drop:
            (copy / path).unlink()
    return resolve_palace_result(
        copy, expected_handoff_id=result.returned_receipt.handoff_id
    )


def test_a_cp_table_the_receipt_does_not_record_is_never_read(returned, tmp_path):
    """Cp tables in the folder that the receipt does not record, as an older recorder leaves them, read as absent."""
    result, _ = returned
    copy = _copy_without(
        result,
        tmp_path,
        drop=("results/palace/domain-Cp.csv", "results/palace/surface-Cp.csv"),
        delete=False,
    )
    assert "domain-Cp" not in copy.tables
    status = copy.electrostatic_result().cp_status
    assert status.startswith(
        "absent: domain-Cp.csv and surface-Cp.csv in results/palace are not among the files the run's "
        "receipt records"
    )


def test_one_cp_table_without_the_other_reads_as_absent(returned, tmp_path):
    """A run with domain regions and surface regions has both tables or no Cp: one alone is named, not used."""
    result, _ = returned
    copy = _copy_without(
        result, tmp_path, drop=("results/palace/surface-Cp.csv",), delete=True
    )
    es = copy.electrostatic_result()
    assert es.cp_status == (
        "absent: Palace v0.18.1 wrote no surface-Cp.csv in results/palace, beside its domain-Cp.csv"
    )
    assert es.region_capacitances == ()


# ---- Binding by Index --------------------------------------------------------------------------------


def test_a_region_the_table_has_no_column_for_is_refused(returned):
    """An index map with one more domain row than the table's columns is refused, not read by position."""
    result, _ = returned
    index_map = result.provenance.index_map
    domains = [e for e in index_map["entries"] if e["section"] == ENERGY_SECTION]
    extra = {**domains[-1], "index": len(domains) + 1}
    changed = replace(
        result,
        provenance=replace(
            result.provenance,
            index_map={**index_map, "entries": [*index_map["entries"], extra]},
        ),
    )
    with pytest.raises(
        ValueError,
        match=rf"domain-Cp.csv.*by Index.*Cp_elec\[{len(domains) + 1}\]\[i\]\[1\] \(F\)",
    ):
        changed.electrostatic_result()


def test_a_cp_table_whose_header_names_other_regions_is_refused(returned, tmp_path):
    """A receipt-bound Cp table numbering its regions from 2 is refused when the run is resolved."""
    result, _ = returned
    copy = _copied_run(result, tmp_path)
    path = copy / "results/palace/domain-Cp.csv"
    text = path.read_text(encoding="utf-8")
    header, rest = text.split("\n", 1)
    path.write_text(header.replace("Cp_elec[1]", "Cp_elec[9]") + "\n" + rest)
    receipt = read_json(copy / RETURNED_RECEIPT)
    for item in receipt["output_files"]:
        if item["path"] == "results/palace/domain-Cp.csv":
            item["bytes"] = path.stat().st_size
            item["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (copy / RETURNED_RECEIPT).write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match=r"domain-Cp headers.*Cp_elec\[k\]\[i\]\[j\]"):
        resolve_palace_result(
            copy, expected_handoff_id=result.returned_receipt.handoff_id
        )
