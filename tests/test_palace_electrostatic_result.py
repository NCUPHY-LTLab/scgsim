"""The named Maxwell capacitance matrix of a returned Electrostatic run: ``result.electrostatic_result()``.

The run folders are those ``write_config()`` and ``prepare_handoff()`` write for a real Route B SGB build with
two terminals, ``pad`` (Net P, Index 1) and ``plane`` (Net G, Index 2) (``palace_convergence_support``).  The run
script, the convergence runner and the recorder run for real; the ``palace`` they start is the stand-in of
``palace_stand_in_solver``, which writes synthetic tables in Palace's formats.  The values below are those
synthetic tables, not Palace output; the final pass's ``terminal-C`` is written with C[1][2] and C[2][1]
different, which Palace never writes, so a row read as a column shows.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from palace_stop_support import LONG_S, SETTLES_AT_4, prepared_run, run_script

from scgsim.contracts.palace_run_folder import RETURNED_RECEIPT, read_json
from scgsim.palace import (
    CapacitanceMatrix,
    GroundReference,
    PalaceElectrostaticResult,
    Terminal,
    TerminalBasis,
    resolve_palace_result,
)

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)

# The synthetic final pass (pass 6) of the undeclared run, in farads: C[pad][plane] and C[plane][pad] differ.
_FINAL_F = ((101.06e-15, -5.0e-15), (-5.5e-15, 300.07e-15))


def _write_matrix(path: Path, matrix: tuple[tuple[float, ...], ...]) -> None:
    """A synthetic ``terminal-C.csv`` in Palace's header and number format."""
    columns = ",".join(f"C[i][{j}] (F)" for j in range(1, len(matrix) + 1))
    rows = "".join(
        f"{i},{','.join(f'{value:+.12e}' for value in row)}\n"
        for i, row in enumerate(matrix, start=1)
    )
    path.write_text(f"i,{columns}\n{rows}", encoding="utf-8")


def _csv_matrix(path: Path) -> dict[int, dict[str, float]]:
    """The rows of a returned ``terminal-C.csv`` by their ``i``, read without SCGSim."""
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


@pytest.fixture(scope="module")
def returned(tmp_path_factory):
    """An undeclared six-pass run, returned: passes 1 to 5 in ``iteration<N>``, pass 6 the final result."""
    root = tmp_path_factory.mktemp("electrostatic")
    run = prepared_run(root, declare=False)
    _write_matrix(root / "solve" / "pass6" / "terminal-C.csv", _FINAL_F)
    assert run_script(run) == 0
    result = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    return result, result.electrostatic_result()


def test_the_matrix_is_named_by_the_index_map_and_bound_by_index(returned):
    """Each entry is the CSV's row ``i`` and column ``C[i][j] (F)`` of the terminals with Index i and j."""
    result, es = returned
    assert [(t.index, t.name, t.net_id) for t in es.terminals] == [
        (1, "pad", "P"),
        (2, "plane", "G"),
    ]
    assert es.terminals.names == ("pad", "plane")
    assert es.terminals["plane"].index == 2
    raw = _csv_matrix(result.run_dir / "results/palace/terminal-C.csv")
    for row in es.terminals:
        for column in es.terminals:
            assert (
                es.capacitance[row.name, column.name]
                == raw[row.index][f"C[i][{column.index}] (F)"]
            )
    assert es.capacitance["pad", "plane"] == _FINAL_F[0][1]
    assert es.capacitance["plane", "pad"] == _FINAL_F[1][0]
    assert (es.capacitance.convention, es.capacitance.unit) == ("maxwell", "F")


def test_the_reference_is_the_index_map_ground_record(returned):
    """Both Nets are terminals and nothing else is grounded: no Net and no outer boundary is at 0 V."""
    result, es = returned
    ground = result.provenance.index_map["ground_boundary"]
    assert es.reference == GroundReference(
        net_ids=tuple(ground["physical_net_ids"]),
        requested_net_ids=tuple(ground["requested_net_ids"]),
        conductor_component_ids=tuple(ground["conductor_component_ids"]),
        exterior_boundary=bool(ground["exterior_attributes"]),
    )
    assert es.reference.net_ids == ()
    assert es.reference.exterior_boundary is False


def test_a_matrix_in_another_order_moves_rows_and_columns_together(returned):
    """``matrix_f(order=...)`` permutes rows and columns by name; the basis order is the default."""
    _, es = returned
    assert np.array_equal(es.capacitance.matrix_f(), np.array(_FINAL_F))
    swapped = es.capacitance.matrix_f(order=["plane", "pad"])
    assert swapped.tolist() == [
        [_FINAL_F[1][1], _FINAL_F[1][0]],
        [_FINAL_F[0][1], _FINAL_F[0][0]],
    ]
    # Each call gives a new array, so changing one changes no result.
    swapped[0, 0] = 0.0
    assert es.capacitance["plane", "plane"] == _FINAL_F[1][1]


def test_the_payload_round_trip_gives_the_same_result(returned):
    """``to_payload`` is JSON; ``from_payload`` of it is equal, with the run's provenance."""
    _, es = returned
    payload = json.loads(json.dumps(es.to_payload()))
    assert payload["schema_version"] == "scgsim.palace.electrostatic-result.v1"
    assert payload["capacitance"]["values"] == [list(row) for row in _FINAL_F]
    copy = PalaceElectrostaticResult.from_payload(payload)
    assert copy == es
    assert copy.capacitance["plane", "pad"] == _FINAL_F[1][0]
    assert copy.provenance["handoff_id"] == es.provenance["handoff_id"]


def test_the_provenance_names_the_folder_and_the_files_read(returned):
    """The final result's folder, Palace's tag, and the receipt's record of each file read."""
    result, es = returned
    provenance = es.provenance
    assert provenance["source"] == "verified_final_palace_tables"
    assert provenance["result_folder"] == "results/palace"
    assert provenance["palace_native_iteration"] == 6
    assert provenance["route"] == result.route
    assert provenance["handoff_id"] == result.returned_receipt.handoff_id
    receipt = {
        item["path"]: item
        for item in read_json(result.run_dir / RETURNED_RECEIPT)["output_files"]
    }
    assert [item["path"] for item in provenance["output_files"]] == [
        "results/palace/terminal-C.csv",
        "results/palace/palace.json",
    ]
    for item in provenance["output_files"]:
        assert dict(item) == receipt[item["path"]]
    assert (
        provenance["palace_json_sha256"]
        == receipt["results/palace/palace.json"]["sha256"]
    )
    assert [item["path"] for item in provenance["input_files"]] == [
        item["path"] for item in result.returned_receipt.input_hashes
    ]


def test_a_chosen_pass_reads_that_pass_and_says_so(returned):
    """``palace_iteration=2`` reads the sealed ``iteration2`` folder: its own matrix, its own provenance."""
    result, _ = returned
    es = result.electrostatic_result(palace_iteration=2)
    pad, plane = (value * 1e-15 for value in SETTLES_AT_4[1])
    assert es.capacitance["pad", "pad"] == pytest.approx(pad, rel=1e-12)
    assert es.capacitance["plane", "plane"] == pytest.approx(plane, rel=1e-12)
    assert es.provenance["source"] == "verified_iteration_palace_tables"
    assert es.provenance["result_folder"] == "results/palace/iteration2"
    assert es.provenance["palace_native_iteration"] == 2


def test_a_run_stopped_at_convergence_reads_its_last_pass(tmp_path):
    """A run the runner stopped has no final solve: the matrix is that of the pass it stopped after.

    The run converges at pass 4 and the refinement after it takes long, so the runner stops Palace there.
    """
    run = prepared_run(tmp_path, refine_s=[0.05, 0.05, 0.05, LONG_S, 0.05, 0.05])
    assert run_script(run) == 0
    result = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    stopped_after = result.solver_end.stopped_after
    assert stopped_after is not None
    es = result.electrostatic_result()
    assert es.provenance["result_folder"] == f"results/palace/iteration{stopped_after}"
    assert es.provenance["palace_native_iteration"] == stopped_after
    assert es.provenance["source"] == "verified_final_palace_tables"
    assert es.capacitance["pad", "pad"] == pytest.approx(
        SETTLES_AT_4[stopped_after - 1][0] * 1e-15, rel=1e-12
    )


# ---- Refusals ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("problem", ["Eigenmode", "Driven"])
def test_another_problem_is_refused(returned, problem):
    """Only an Electrostatic run has a capacitance matrix; the refusal names the call for the others."""
    result, _ = returned
    with pytest.raises(TypeError, match="epr_result.*driven_result"):
        replace(result, problem=problem).electrostatic_result()


def test_a_terminal_without_a_row_is_refused(returned):
    """An index map with a terminal the table has no row and column for is refused, not padded."""
    result, _ = returned
    index_map = result.provenance.index_map
    third = {
        **next(
            e for e in index_map["entries"] if e["section"] == "Boundaries.Terminal"
        ),
        "index": 3,
        "terminal_name": "third",
        "net_id": "T",
    }
    changed = replace(
        result,
        provenance=replace(
            result.provenance,
            index_map={**index_map, "entries": [*index_map["entries"], third]},
        ),
    )
    with pytest.raises(
        ValueError, match=r"terminal-C.csv.*by Index.*C\[i\]\[3\] \(F\)"
    ):
        changed.electrostatic_result()


def test_a_missing_table_is_refused(returned):
    """Without a receipt-bound ``terminal-C`` there is no matrix, and none is made up."""
    result, _ = returned
    tables = {
        name: table for name, table in result.tables.items() if name != "terminal-C"
    }
    with pytest.raises(
        ValueError, match="terminal-C.csv: is not among the result's tables"
    ):
        replace(result, tables=tables).electrostatic_result()


def test_a_table_the_receipt_does_not_bind_is_never_read(returned, tmp_path):
    """A run folder whose receipt does not list ``terminal-C`` is refused before any value is read."""
    result, _ = returned
    copy = tmp_path / "run"
    shutil.copytree(result.run_dir, copy, symlinks=True)
    receipt = read_json(copy / RETURNED_RECEIPT)
    receipt["output_files"] = [
        item
        for item in receipt["output_files"]
        if item["path"] != "results/palace/terminal-C.csv"
    ]
    (copy / RETURNED_RECEIPT).write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="results/palace/terminal-C.csv"):
        resolve_palace_result(
            copy, expected_handoff_id=result.returned_receipt.handoff_id
        )


@pytest.mark.parametrize(
    ("iteration", "message"),
    [(0, "positive integer"), (9, "lacks one receipt-bound directory")],
)
def test_a_pass_the_receipt_does_not_seal_is_refused(returned, iteration, message):
    """Pass 0 is no pass, and pass 9 is not among the passes the receipt seals."""
    result, _ = returned
    with pytest.raises(ValueError, match=message):
        result.electrostatic_result(palace_iteration=iteration)


@pytest.mark.parametrize(
    "order",
    [("pad",), ("pad", "pad"), ("pad", "plane", "ground"), "pad"],
)
def test_an_order_that_is_not_every_terminal_once_is_refused(returned, order):
    """A left-out terminal is refused rather than dropped: its row and column are part of the matrix."""
    _, es = returned
    with pytest.raises(ValueError, match="terminal order"):
        es.capacitance.matrix_f(order=order)


def test_an_unknown_name_is_refused(returned):
    """A name that is not a terminal of the run is refused, naming the run's terminals."""
    _, es = returned
    with pytest.raises(KeyError, match="ground.*is not a terminal of this run"):
        es.capacitance["ground", "pad"]


def test_a_payload_of_another_schema_or_shape_is_refused(returned):
    """Another schema, another convention or a matrix of another shape is refused, never read as this one."""
    _, es = returned
    payload = es.to_payload()
    with pytest.raises(ValueError, match="schema"):
        PalaceElectrostaticResult.from_payload({**payload, "schema_version": "v0"})
    with pytest.raises(ValueError, match="convention and unit"):
        PalaceElectrostaticResult.from_payload(
            {
                **payload,
                "capacitance": {**payload["capacitance"], "convention": "mutual"},
            }
        )
    with pytest.raises(ValueError, match="2 rows of 2 finite numbers"):
        PalaceElectrostaticResult.from_payload(
            {
                **payload,
                "capacitance": {**payload["capacitance"], "values": [[1.0, 2.0]]},
            }
        )


def test_a_matrix_over_another_basis_is_refused(returned):
    """The matrix must be over the result's own terminals, names and indices both."""
    _, es = returned
    other = TerminalBasis((Terminal(1, "island", "P"), Terminal(2, "reservoir", "G")))
    with pytest.raises(ValueError, match="is over terminals"):
        PalaceElectrostaticResult(
            es.terminals,
            es.reference,
            CapacitanceMatrix(other, es.capacitance.values_f),
            es.provenance,
        )
