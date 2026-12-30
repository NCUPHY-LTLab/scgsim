"""``amr_max_dofs`` and ``column_ordering``: what is written, what is refused, and how a run ends at the limit
or with a Palace that lacks the ordering.

The runs are SCGSim's own script on a stand-in Palace, which compares the DOFs of each pass it solved with
``Model.Refinement.MaxSize`` as Palace 0.18.1 does.  Each of its passes has 1000 DOFs more than the one before.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest
from palace_convergence_support import driven, eigenmode, electrostatic
from palace_result_summary_support import summary_of
from palace_stop_support import NEVER_SETTLES, prepared_run, run_of, run_script

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    NUMERICAL_CONTROLS,
    RETURNED_RECEIPT,
    RUNTIME_COMPATIBILITY,
    read_json,
)
from scgsim.palace import (
    DrivenSim,
    EigenmodeSim,
    ElectrostaticSim,
    inspect_run_trustworthiness,
    resolve_palace_result,
)
from scgsim.palace.config.controls_fit import check_controls_fit
from scgsim.palace.config.numerical import NumericalControls
from scgsim.palace.reports.convergence import verdict_sentence

SIMULATIONS = {
    "Electrostatic": electrostatic,
    "Eigenmode": eigenmode,
    "Driven": driven,
}
NEVER_SETTLING = {
    "Electrostatic": NEVER_SETTLES,
    "Eigenmode": [(5.0 + 0.1 * number,) for number in range(6)],
    "Driven": [(-10.0 - 2 * number, 30.0 + 5 * number) for number in range(6)],
}
"""What each of six passes gives: no change criterion of ``prepared_run`` holds at any."""
needs_proc = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the runner's stop is checked through /proc",
)


# ---- What is written -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("problem", SIMULATIONS)
def test_both_settings_add_their_two_keys_and_change_nothing_else(problem, tmp_path):
    """The config and the record with them are those without them and one key each."""
    sim = SIMULATIONS[problem](tmp_path)
    controls = {
        "solver_type": "SuperLU",
        "amr_max_passes": 3,
        "amr_tolerance": 1e-3,
        "amr_update_fraction": 0.7,
    }
    written = []
    for more in ({}, {"amr_max_dofs": 65_000_000, "column_ordering": "ParMETIS"}):
        sim.set_numerical(**controls, **more)
        sim.write_config()
        written.append(
            [read_json(sim.output_dir / path) for path in (CONFIG, NUMERICAL_CONTROLS)]
        )
    (config, record), (config_with, record_with) = written
    assert config_with["Model"]["Refinement"].pop("MaxSize") == 65_000_000
    assert config_with["Solver"]["Linear"].pop("ColumnOrdering") == "ParMETIS"
    assert record_with.pop("amr_max_dofs") == 65_000_000
    assert record_with.pop("column_ordering") == "ParMETIS"
    assert (config_with, record_with) == (config, record)


@pytest.mark.parametrize(
    ("simulation", "kept"),
    [(EigenmodeSim, 1000), (DrivenSim, 1000), (ElectrostaticSim, None)],
)
def test_a_later_call_treats_them_as_the_controls_they_belong_to(simulation, kept):
    """The limit as the other AMR limits of the problem; the ordering as the solver, which every call sets anew."""
    sim = simulation()
    sim.set_numerical(solver_type="MUMPS", column_ordering="PORD", amr_max_dofs=1000)
    sim.set_numerical(order=2)
    assert sim.numerical.amr_max_dofs == kept
    assert sim.numerical.column_ordering is None
    sim.set_numerical(amr_max_dofs=0)
    assert sim.numerical.amr_max_dofs == 0


def test_a_reused_mesh_takes_a_limit_as_it_takes_the_other_controls_of_a_refinement():
    """No refinement is made there, so only ``amr_max_passes`` is checked."""
    sim = EigenmodeSim()
    sim.set_numerical(amr_max_passes=0, amr_nc_levels=1, amr_max_dofs=1000)
    check_controls_fit(
        sim.numerical,
        sim.problem,
        convergence=None,
        amr_tolerance_stated=False,
        reuses_mesh=True,
    )


def test_a_record_made_by_position_keeps_its_meaning():
    """``NumericalControls`` can be called by position, so both controls stand after those it had before."""
    built = NumericalControls(2, 1e-6, 400, "Default", "Default", "CPU", None, 3)
    controls = EigenmodeSim(numerical=built).numerical
    assert (controls.order, controls.amr_max_passes) == (2, 3)
    assert controls.column_ordering is controls.amr_max_dofs is None


# ---- What is refused -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        (6.5e7, TypeError, "must be an integer or None"),
        ("65000000", TypeError, "must be an integer or None"),
        (True, TypeError, "must be an integer or None"),
        (-1, ValueError, "must be >= 0"),
        (2**31, ValueError, "must be at most 2147483647"),
    ],
)
def test_a_limit_palace_would_not_read_as_given_is_refused(value, error, message):
    """Palace reads a 32-bit integer: a larger number would turn negative there and be no limit."""
    with pytest.raises(error, match=message) as refusal:
        EigenmodeSim().set_numerical(amr_max_dofs=value)
    assert "call set_numerical(amr_max_dofs=...)" in str(refusal.value)


def test_the_largest_limit_is_taken():
    """The largest number of a 32-bit integer."""
    assert NumericalControls(amr_max_dofs=2**31 - 1).amr_max_dofs == 2**31 - 1


@pytest.mark.parametrize(
    ("solver", "taken"),
    [
        ("Default", {"METIS", "ParMETIS", "AMD"}),
        ("SuperLU", {"METIS", "ParMETIS", "AMD"}),
        ("STRUMPACK", {"METIS", "ParMETIS", "AMD", "RCM"}),
        ("MUMPS", {"METIS", "ParMETIS", "AMD", "PORD"}),
    ],
)
def test_each_solver_takes_the_orderings_palace_gives_it_as_named(solver, taken):
    """Every other name of Palace's list, another spelling and another type are refused with those to choose from."""
    for ordering in taken:
        controls = NumericalControls(solver_type=solver, column_ordering=ordering)
        assert controls.column_ordering == ordering
    names = {"METIS", "ParMETIS", "AMD", "RCM", "PORD", "Scotch", "PTScotch", "Default"}
    for ordering in (*(names - taken), "PARMETIS", 5, ["METIS"]):
        with pytest.raises(ValueError, match="unsupported column_ordering") as refusal:
            NumericalControls(solver_type=solver, column_ordering=ordering)
        assert all(repr(name) in str(refusal.value) for name in taken)


@pytest.mark.parametrize("ordering", [np.array(["METIS"]), ["METIS"], ("METIS",)])
def test_an_ordering_that_is_no_text_changes_nothing(tmp_path, ordering):
    """An array of one name is equal to the name; it is refused at the setter, and the config written before stays."""
    sim = eigenmode(tmp_path)
    sim.set_numerical(amr_max_passes=0, column_ordering="AMD")
    config = sim.write_config()
    before = config.read_bytes()
    with pytest.raises(ValueError, match="unsupported column_ordering"):
        sim.set_numerical(column_ordering=ordering)
    assert sim.numerical.column_ordering == "AMD"
    assert config.read_bytes() == before


def test_an_ordering_without_a_direct_solver_is_refused(tmp_path):
    """AMS and BoomerAMG order nothing, and BoomerAMG is what Electrostatic uses when no solver is named."""
    with pytest.raises(ValueError, match="without column_ordering, or without precond"):
        NumericalControls(preconditioner="AMS", column_ordering="METIS")
    sim = electrostatic(tmp_path)
    sim.set_numerical(column_ordering="METIS")
    with pytest.raises(ValueError, match="solver_type='SuperLU'"):
        sim.write_config()
    assert not (sim.output_dir / CONFIG).exists()


# ---- A run that ends at the limit ----------------------------------------------------------------------------


@needs_proc
@pytest.mark.parametrize("declare", [True, False])
@pytest.mark.parametrize(
    ("problem", "limit", "solved"),
    [
        ("Eigenmode", 3000, 4),
        ("Eigenmode", 2999, 3),
        ("Eigenmode", 500, 1),
        ("Eigenmode", 5500, 6),
        ("Electrostatic", 2999, 3),
        ("Driven", 2999, 3),
    ],
)
def test_a_run_ends_after_the_first_pass_above_the_limit(
    tmp_path, declare, problem, limit, solved
):
    """It is completed and its passes are read; it neither converged nor used up its passes, unless it had none left."""
    run = prepared_run(
        tmp_path,
        problem=problem,
        values=NEVER_SETTLING[problem],
        declare=declare,
        amr_max_dofs=limit,
    )
    assert run_script(run) == 0, run.log

    result = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    assert result.status == "completed"
    assert result.solver_end.ending == "solver_ended"
    summary = summary_of(run, tmp_path)["convergence"]
    assert summary["verdict"] == ("not_converged" if declare else "not_declared")
    reason = "pass_limit_reached" if solved == 6 else "ended_before_pass_limit"
    assert summary["stop_reason"] == reason
    assert summary["passes_allowed"] == 6
    dofs = [item["degrees_of_freedom"] for item in summary["passes"]]
    assert dofs == [1000 * number for number in range(1, solved + 1)]

    assert inspect_run_trustworthiness(run.root).completeness == "complete"
    sentence = verdict_sentence(result.convergence, result.solver_end)
    if declare:
        assert sentence.startswith("Not converged")
        assert sentence.endswith(
            "Palace ended by itself at its limit of 6 passes."
            if solved == 6
            else f"Palace ended by itself after pass {solved}."
        )


# ---- A Palace built without ParMETIS -------------------------------------------------------------------------


@needs_proc
@pytest.mark.parametrize("style", ["binary", "wrapper"])
@pytest.mark.parametrize(
    ("ordering", "without_parmetis", "exit_code"),
    [("ParMETIS", True, 78), ("ParMETIS", False, 0), ("METIS", True, 0)],
)
def test_a_palace_that_would_replace_the_ordering_solves_nothing(
    tmp_path, style, ordering, without_parmetis, exit_code
):
    """Its dry run only warns and exits with 0; the run script ends there, and says why and what to do."""
    run = prepared_run(
        tmp_path, problem="Eigenmode", style=style, column_ordering=ordering
    )
    schedule = tmp_path / "bin" / "palace.json"
    entries = json.loads(schedule.read_text())
    entries |= {"version": "0.20.0", "without_parmetis": without_parmetis}
    schedule.write_text(json.dumps(entries))

    assert run_script(run) == exit_code, run.log
    refused = exit_code != 0
    assert run.pids_path.exists() is not refused
    told = "built without ParMETIS and would use METIS instead, so nothing was solved"
    assert (told in run.log) is refused
    receipt = read_json(run.root / RETURNED_RECEIPT)
    stage = "config_compatibility" if refused else "solver"
    assert (receipt["execution_stage"], receipt["solver_invoked"]) == (
        stage,
        not refused,
    )


@needs_proc
@pytest.mark.parametrize(
    ("ordering", "exit_code"), [("ParMETIS", 0), ("METIS", 9), (None, 9)]
)
def test_the_palace_checked_for_parmetis_is_the_one_that_solves(
    tmp_path, ordering, exit_code
):
    """A launcher with another ``PATH`` would find another ``palace``, which the check has not seen.

    A run that does not ask for ParMETIS has no such check, so its launcher finds the other one, which exits with 9.
    """
    run = prepared_run(tmp_path, problem="Eigenmode", column_ordering=ordering)
    other = tmp_path / "other" / "palace"
    other.parent.mkdir()
    other.write_text("#!/bin/sh\nexit 9\n")
    srun = tmp_path / "bin" / "srun"
    srun.write_text(f'#!/bin/sh\nPATH="{other.parent}:$PATH" exec env "$@"\n')
    for file in (other, srun):
        file.chmod(0o755)
    plan = run.sim.prepare_handoff(
        profile="slurm-single-node",
        executable="palace",
        resources={"nodes": 1, "ntasks": 1, "cpus_per_task": 1},
        node_check=False,
    )
    job = run_of(run, plan)
    code = run_script(job)
    receipt = read_json(job.root / RETURNED_RECEIPT)
    assert (receipt["execution_stage"], receipt["solver_exit_code"]) == (
        "solver",
        exit_code,
    )
    assert (code == 0) is (exit_code == 0), job.log
    record = read_json(job.root / RUNTIME_COMPATIBILITY)
    assert record["command"]["executable_identity"] == "palace"
