"""The summary of a run that did not complete, or did not converge: how it ended, and no results of a failed one.

Each run folder is prepared, run and recorded by SCGSim's own script; only Palace is a stand-in, which fails, is
killed, or ends early.  ``write_result_summary`` takes the folder in the state the run left it.
"""

from __future__ import annotations

import json
import os
import signal
import sys
from pathlib import Path

import pytest
from palace_node_check_support import rank, write_srun
from palace_result_summary_support import read_summary
from palace_stand_in_solver import read_pids
from palace_stop_support import (
    LONG_S,
    NEVER_SETTLES,
    SETTLES_AT_4,
    finish_script,
    prepared_run,
    rewrite_json,
    run_script,
    start_script,
    wait_for,
)

from scgsim.contracts.palace_run_folder import (
    CONVERGENCE_RUNNER,
    HANDOFF_METADATA,
    NATIVE_METADATA,
    OUTPUT_DIR,
    RETURNED_RECEIPT,
    RUN_METADATA,
    output_table,
)
from scgsim.palace import resolve_palace_result, write_result_summary

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the runner's stop is checked through /proc",
)

NO_RECORD = (
    "the run folder has no record of an end: the run was not started, has not ended, or was ended before its "
    "script could record it"
)


def summary_of(run, tmp_path: Path, *hidden: Path) -> dict:
    """The checked summary of the run's folder."""
    path = write_result_summary(
        run.root, tmp_path / "summary.json", expected_handoff_id=run.handoff_id
    )
    return read_summary(path, tmp_path, *hidden)


def no_results(summary: dict, reason: str) -> None:
    """Neither physics nor resources, for one reason."""
    assert summary["physics"] is None and summary["resources"] is None
    assert summary["null_reasons"] == {"physics": reason, "resources": reason}


def outcome(summary: dict) -> tuple:
    """What a page shows first: the state of the run, the verdict and why it stopped."""
    convergence = summary["convergence"]
    return (
        summary["run"]["status"],
        convergence["verdict"],
        convergence["stop_reason"],
    )


# ---- Completed runs: the verdict and the reason are two things -----------------------------------------------


@pytest.mark.parametrize(
    ("declare", "values", "verdict"),
    [
        (True, NEVER_SETTLES, "not_converged"),
        (False, NEVER_SETTLES, "not_declared"),
        (True, SETTLES_AT_4, "converged"),
    ],
)
def test_the_pass_limit_is_a_reason_and_not_a_verdict(
    tmp_path, declare, values, verdict
):
    """All six passes solved: the reason is the same, and what it means for the numbers is the verdict."""
    run = prepared_run(tmp_path, declare=declare, values=values)
    assert run_script(run) == 0, run.log
    summary = summary_of(run, tmp_path)
    assert outcome(summary) == ("completed", verdict, "pass_limit_reached")
    assert summary["physics"]["capacitance_farad"]


def test_a_run_stopped_at_convergence_says_so(tmp_path):
    """SCGSim ends Palace after pass 4: the reason is the convergence, and passes 5 and 6 are not there."""
    run = prepared_run(tmp_path, refine_s=[0.05, 0.05, 0.05, LONG_S, 0.05, 0.05])
    assert run_script(run) == 0, run.log
    summary = summary_of(run, tmp_path)
    assert outcome(summary) == ("completed", "converged", "converged")
    convergence = summary["convergence"]
    assert (convergence["converged_at_pass"], convergence["passes_allowed"]) == (4, 6)
    assert len(convergence["passes"]) == 4


def test_a_palace_that_ends_before_the_limit_is_told_apart(tmp_path):
    """Palace ends by itself after 3 of 6 passes, as it does when its own tolerance is met."""
    run = prepared_run(tmp_path, declare=False)
    rewrite_json(
        tmp_path / "bin" / "palace.json",
        lambda schedule: schedule.update(passes=schedule["passes"][:3]),
    )
    assert run_script(run) == 0, run.log
    summary = summary_of(run, tmp_path)
    assert outcome(summary) == ("completed", "not_declared", "ended_before_pass_limit")
    assert len(summary["convergence"]["passes"]) == 3


# ---- Failed runs ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("problem", ["Electrostatic", "Eigenmode", "Driven"])
def test_a_solver_that_fails_gives_its_exit_code_and_no_results(tmp_path, problem):
    """Palace exits 2 in pass 2: the passes it solved are listed by size, and no number of theirs is given."""
    run = prepared_run(tmp_path, problem=problem, fail_after=2)
    assert run_script(run) == 2
    summary = summary_of(run, tmp_path)
    assert outcome(summary) == ("failed", "not_converged", "run_failed")
    assert summary["run"] == {
        "status": "failed",
        "exit_code": 2,
        "stage": "solver",
        "solve_started": True,
        "solver_exit_code": 2,
        "failure": {
            "cause": "solver_error",
            "explanation": summary["run"]["failure"]["explanation"],
        },
    }
    no_results(summary, "the run failed")
    passes = summary["convergence"]["passes"]
    assert [(item["number"], item["tracked"]) for item in passes] == [
        (1, None),
        (2, None),
    ]
    assert passes[0]["element_count"] == 500


def test_a_solver_killed_from_outside_is_failed(tmp_path):
    """SIGKILL, as a system out of memory sends: exit code 137."""
    run = prepared_run(tmp_path, refine_s=[LONG_S] * 6)
    process = start_script(run)
    pids = read_pids(run.pids_path)
    wait_for(run.root / OUTPUT_DIR / "iteration1")
    os.kill(pids["solver"], signal.SIGKILL)
    assert finish_script(run, process) == 137
    summary = summary_of(run, tmp_path)
    assert outcome(summary) == ("failed", "not_converged", "run_failed")
    assert summary["run"]["solver_exit_code"] == 137
    assert summary["run"]["failure"]["cause"] in ("signal_killed", "out_of_memory")
    no_results(summary, "the run failed")


def test_a_configuration_palace_refuses_never_started_the_solve(tmp_path):
    """The dry run fails: the stage is that check, the solve was not started, and there is no pass."""
    run = prepared_run(tmp_path)
    palace = tmp_path / "bin" / "palace"
    accepts = 'if arguments[:1] == ["--dry-run"]:\n        return 0'
    text = palace.read_text(encoding="utf-8")
    assert accepts in text
    palace.write_text(
        text.replace(accepts, accepts.replace("return 0", "return 1")), encoding="utf-8"
    )
    exit_code = run_script(run)
    summary = summary_of(run, tmp_path)
    assert outcome(summary) == ("failed", "not_converged", "not_started")
    ended = summary["run"]
    assert (ended["exit_code"], ended["stage"], ended["solve_started"]) == (
        exit_code,
        "config_compatibility",
        False,
    )
    assert ended["solver_exit_code"] is None
    assert ended["null_reasons"] == {"solver_exit_code": "the solve was not started"}
    assert ended["failure"]["cause"] == "config_compatibility"
    assert summary["convergence"]["passes"] == []


def test_a_node_that_failed_its_check_is_not_named(tmp_path):
    """The run folder names the node that gave no core; the summary says the check failed and names no computer."""
    run = prepared_run(tmp_path, profile="slurm-single-node", node_check=True)
    write_srun(tmp_path / "bin", [rank(0, "node17", [])])
    assert run_script(run) == 3
    assert "node17" in run.log
    summary = summary_of(run, tmp_path)
    assert outcome(summary) == ("failed", "not_converged", "not_started")
    assert (summary["run"]["exit_code"], summary["run"]["stage"]) == (3, "node_check")
    assert summary["run"]["failure"]["cause"] == "node_check"
    assert "node17" not in (tmp_path / "summary.json").read_text(encoding="utf-8")


def test_a_solver_that_ignores_the_stop_is_escalated(tmp_path):
    """The run had converged and Palace had to be killed: the verdict stays, the run failed."""
    run = prepared_run(
        tmp_path, ignore_sigterm=True, refine_s=[0.05, 0.05, 0.05, LONG_S, 0.05, 0.05]
    )
    runner = run.root / CONVERGENCE_RUNNER
    # The real runner with its wait shortened, so the test does not wait the minute out.
    runner.write_text(
        runner.read_text().replace("\nSTOP_WAIT_S = 60.0\n", "\nSTOP_WAIT_S = 1.0\n"),
        encoding="utf-8",
    )
    assert run_script(run) != 0
    # The script the handoff sealed is the original's; its change is the test's, not the run's.
    runner.write_text(
        runner.read_text().replace("\nSTOP_WAIT_S = 1.0\n", "\nSTOP_WAIT_S = 60.0\n"),
        encoding="utf-8",
    )
    summary = summary_of(run, tmp_path)
    assert outcome(summary) == ("failed", "converged", "stop_escalated")
    assert summary["run"]["failure"]["cause"] == "convergence_stop"
    no_results(summary, "the run failed")


def test_a_run_told_to_end_says_who_ended_it(tmp_path):
    """SIGTERM during a solve, as ``scancel`` or a time limit gives time for: ``runner_terminated``."""
    run = prepared_run(tmp_path, refine_s=[LONG_S] * 6)
    process = start_script(run)
    pids = read_pids(run.pids_path)
    wait_for(run.root / OUTPUT_DIR / "iteration1")
    os.kill(pids["runner"], signal.SIGTERM)
    assert finish_script(run, process) != 0
    summary = summary_of(run, tmp_path)
    assert outcome(summary) == ("failed", "not_converged", "runner_terminated")


def test_a_runner_that_left_no_record_of_the_end_is_said(tmp_path):
    """The runner is killed: the run failed, and why Palace stopped is not recorded."""
    run = prepared_run(tmp_path, refine_s=[LONG_S] * 6)
    process = start_script(run)
    pids = read_pids(run.pids_path)
    wait_for(run.root / OUTPUT_DIR / "iteration1")
    os.kill(pids["runner"], signal.SIGKILL)
    assert finish_script(run, process) != 0
    summary = summary_of(run, tmp_path)
    assert outcome(summary) == ("failed", "not_converged", "reason_not_recorded")


# ---- Folders without a record of an end ------------------------------------------------------------------------


@pytest.mark.parametrize("declare", [True, False])
def test_a_cancelled_job_that_recorded_nothing_is_not_recorded(tmp_path, declare):
    """The whole job is killed at once: the folder has passes and no receipt, so nothing vouches for them."""
    run = prepared_run(tmp_path, declare=declare, refine_s=[LONG_S] * 6)
    process = start_script(run)
    wait_for(run.root / OUTPUT_DIR / "iteration1")
    os.killpg(process.pid, signal.SIGKILL)
    finish_script(run, process)
    assert not (run.root / RETURNED_RECEIPT).exists()
    summary = summary_of(run, tmp_path)
    assert outcome(summary) == (
        "not_recorded",
        None if declare else "not_declared",
        None,
    )
    assert set(summary["run"]["null_reasons"].values()) == {NO_RECORD}
    assert set(summary["palace"]["null_reasons"].values()) == {NO_RECORD}
    assert summary["convergence"]["passes"] == []
    assert len(summary["convergence"]["criteria"]) == (4 if declare else 0)
    no_results(summary, NO_RECORD)


def test_a_prepared_folder_that_never_ran_is_not_recorded(tmp_path):
    """A job still in the queue looks the same; the file does not guess which it is."""
    run = prepared_run(tmp_path)
    assert outcome(summary_of(run, tmp_path)) == ("not_recorded", None, None)


# ---- Damaged folders are refused -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def completed(tmp_path_factory):
    """A completed run's folder, which each test changes one file of and puts back."""
    root = tmp_path_factory.mktemp("completed")
    run = prepared_run(root)
    assert run_script(run) == 0, run.log
    return run


@pytest.fixture(scope="module")
def failed(tmp_path_factory):
    """A failed run's folder, likewise."""
    root = tmp_path_factory.mktemp("failed")
    run = prepared_run(root, fail_after=2)
    assert run_script(run) == 2
    return run


@pytest.mark.parametrize(
    "changed",
    [
        output_table("terminal-C"),
        NATIVE_METADATA,
        "config.json",
        "logs/palace-manual.log",
    ],
)
def test_a_changed_file_is_refused_as_the_result_refuses_it(
    completed, tmp_path, changed
):
    """The refusal of ``resolve_palace_result``, word for word, and no file is written."""
    path = completed.root / changed
    original = path.read_bytes()
    path.write_bytes(original + b"\n")
    try:
        with pytest.raises(ValueError) as expected:
            resolve_palace_result(
                completed.root, expected_handoff_id=completed.handoff_id
            )
        with pytest.raises(ValueError) as refusal:
            write_result_summary(
                completed.root,
                tmp_path / "s.json",
                expected_handoff_id=completed.handoff_id,
            )
    finally:
        path.write_bytes(original)
    assert str(refusal.value) == str(expected.value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "changed",
    [NATIVE_METADATA, "config.json", "logs/palace-manual.log", HANDOFF_METADATA],
)
def test_a_changed_file_of_a_failed_run_is_refused_too(failed, tmp_path, changed):
    """A failed run's folder is held to its records: a changed file is named, and nothing is written."""
    path = failed.root / changed
    original = path.read_bytes()
    path.write_bytes(original.replace(b"1", b"2"))
    try:
        with pytest.raises(ValueError):
            write_result_summary(
                failed.root, tmp_path / "s.json", expected_handoff_id=failed.handoff_id
            )
    finally:
        path.write_bytes(original)
    assert list(tmp_path.iterdir()) == []


def test_another_handoff_s_folder_is_refused(failed, tmp_path):
    """The id is the caller's note, not the folder's own word."""
    with pytest.raises(ValueError, match="handoff"):
        write_result_summary(
            failed.root, tmp_path / "s.json", expected_handoff_id="0" * 64
        )


def test_a_pass_the_receipt_does_not_record_is_refused(failed, tmp_path):
    """A pass folder put into the results of a failed run is not listed as one of its passes."""
    results = failed.root / OUTPUT_DIR
    added = results / "iteration2"
    added.mkdir()
    payload = json.loads((results / "iteration1" / "palace.json").read_text())
    payload["Problem"]["Iteration"] = 2
    (added / "palace.json").write_text(json.dumps(payload), encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="iteration2/palace.json"):
            write_result_summary(
                failed.root, tmp_path / "s.json", expected_handoff_id=failed.handoff_id
            )
    finally:
        (added / "palace.json").unlink()
        added.rmdir()


def test_a_folder_that_lost_its_receipt_is_not_taken_for_one_that_never_ended(
    completed, tmp_path
):
    """The run record says the run completed: the missing receipt is named instead of ``not_recorded``."""
    receipt = completed.root / RETURNED_RECEIPT
    kept = receipt.rename(tmp_path / "receipt.json")
    try:
        assert (
            json.loads((completed.root / RUN_METADATA).read_text())["status"]
            == "completed"
        )
        with pytest.raises(FileNotFoundError, match="palace_returned_run_receipt.json"):
            write_result_summary(
                completed.root,
                tmp_path / "s.json",
                expected_handoff_id=completed.handoff_id,
            )
    finally:
        kept.rename(receipt)
