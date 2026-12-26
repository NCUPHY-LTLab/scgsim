"""The summary of a run that did not complete, or did not converge: how it ended, and no results of a failed one.

Each run folder is prepared, run and recorded by SCGSim's own script; only Palace is a stand-in, which fails, is
killed, or ends early.  ``write_result_summary`` takes the folder in the state the run left it.
"""

from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

import pytest
from palace_node_check_support import rank, write_srun
from palace_result_summary_support import summary_of
from palace_stand_in_solver import read_pids
from palace_stop_support import (
    LONG_S,
    NEVER_SETTLES,
    SETTLES_AT_4,
    STOPPED_AFTER_4,
    decision_of,
    finish_script,
    log_name,
    prepared_run,
    rewrite_json,
    run_script,
    shorten_the_stop_wait,
    start_script,
    wait_for,
    write_failing_tee,
)
from test_palace_pinned_palace import palace_on, pin_of, prepared
from test_palace_unfinished_run import TIME_LIMIT, slurm_run

from scgsim.contracts.palace_run_folder import (
    CONVERGENCE_DECISION,
    CONVERGENCE_RUNNER,
    MESH,
    OUTPUT_DIR,
    RETURNED_RECEIPT,
    read_json,
)
from scgsim.palace import inspect_run_trustworthiness

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the runner's stop is checked through /proc",
)

NO_RECORD = (
    "the run folder has no record of an end: the run was not started, has not ended, or was ended before its "
    "script could record it"
)


def no_results(summary: dict, reason: str) -> None:
    """Neither physics nor benchmark, for one reason."""
    assert summary["physics"] is None and summary["benchmark"] is None
    assert summary["null_reasons"]["physics"] == reason
    assert summary["null_reasons"]["benchmark"] == reason


def outcome(summary: dict) -> tuple:
    """What a page shows first: the state of the run, the verdict and why it stopped."""
    convergence = summary["convergence"]
    return (
        summary["run"]["status"],
        convergence["verdict"],
        convergence["stop_reason"],
    )


def failure_of(summary: dict) -> tuple:
    """Why the run failed and the exit code of the step that did."""
    failure = summary["run"]["failure"]
    return (failure["cause"], failure["exit_code"])


def no_code_reason(summary: dict) -> str:
    """Why the failure has no exit code."""
    return summary["run"]["failure"]["null_reasons"]["exit_code"]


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
    run = prepared_run(tmp_path, refine_s=STOPPED_AFTER_4)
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


def test_a_pass_palace_did_not_keep_is_listed_without_its_numbers(tmp_path):
    """Palace without ``SaveAdaptIterations`` leaves the last of six passes: the other five are there, and say why."""
    run = prepared_run(tmp_path, declare=False, save_adapt_iterations=False)
    assert run_script(run) == 0, run.log
    passes = summary_of(run, tmp_path)["convergence"]["passes"]
    assert [item["number"] for item in passes] == [1, 2, 3, 4, 5, 6]
    assert passes[-1]["mesh_elements"] > 0
    for item in passes[:-1]:
        assert item["mesh_elements"] is item["degrees_of_freedom"] is None
        assert "save_adapt_iterations=False" in item["null_reasons"]["mesh_elements"]


@pytest.mark.parametrize(
    ("printed", "written"),
    [
        ("v0.18.1-78-g0dc74cdf-dirty", "v0.18.1-78-g0dc74cdf-dirty"),
        ("/home/alice/build/palace", None),
        ("alice-workstation", None),
    ],
)
def test_a_version_that_is_no_release_or_commit_is_not_repeated(
    tmp_path, printed, written
):
    """A Palace someone built can print anything, a folder or a name too, and the file must hold neither."""
    run = prepared_run(tmp_path)
    rewrite_json(
        tmp_path / "bin" / "palace.json",
        lambda schedule: schedule.update(version=printed),
    )
    assert run_script(run) == 0, run.log
    palace = summary_of(run, tmp_path)["palace"]
    assert palace["version"] == written
    assert ("version" in palace["null_reasons"]) == (written is None)


# ---- Failed runs ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("problem", ["Electrostatic", "Eigenmode", "Driven"])
def test_a_solver_that_fails_gives_its_exit_code_and_no_results(tmp_path, problem):
    """Palace exits 2 in pass 2: what the criteria read at the passes it solved is given, and no result."""
    run = prepared_run(tmp_path, problem=problem, fail_after=2)
    assert run_script(run) == 2
    summary = summary_of(run, tmp_path)
    assert outcome(summary) == ("failed", "not_converged", "run_failed")
    assert summary["run"] == {
        "status": "failed",
        "stage": "solver",
        "solve_started": True,
        "failure": {
            "cause": "solver_error",
            "exit_code": 2,
            "explanation": summary["run"]["failure"]["explanation"],
        },
    }
    no_results(summary, "the run failed")
    convergence = summary["convergence"]
    assert [item["number"] for item in convergence["passes"]] == [1, 2]
    names = [item["name"] for item in convergence["criteria"]]
    for item in convergence["passes"]:
        assert [read["criterion"] for read in item["tracked"]] == names
        assert all(
            value["value"] is not None
            for read in item["tracked"]
            for value in read["values"]
        )
    if problem == "Electrostatic":
        first = convergence["passes"][0]["tracked"][0]["values"][0]
        assert (first["name"], first["value"]) == ("C[pad][pad]", 1e-13)
    assert convergence["passes"][0]["mesh_elements"] == 500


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
    assert failure_of(summary) == ("signal_killed", 137)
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
    assert run_script(run) == 78
    summary = summary_of(run, tmp_path)
    assert outcome(summary) == ("failed", "not_converged", "not_started")
    ended = summary["run"]
    assert (ended["stage"], ended["solve_started"]) == ("config_compatibility", False)
    assert failure_of(summary) == ("config_compatibility", 78)
    assert summary["convergence"]["passes"] == []


def test_a_node_that_failed_its_check_is_not_named(tmp_path):
    """The run folder names the node that gave no core; the summary says the check failed and names no computer."""
    run = prepared_run(tmp_path, profile="slurm-single-node", node_check=True)
    write_srun(tmp_path / "bin", [rank(0, "node17", [])])
    assert run_script(run) == 3
    assert "node17" in run.log
    summary = summary_of(run, tmp_path)
    assert outcome(summary) == ("failed", "not_converged", "not_started")
    assert summary["run"]["stage"] == "node_check"
    assert failure_of(summary) == ("node_check", 3)
    assert "node17" not in (tmp_path / "summary.json").read_text(encoding="utf-8")


def test_a_solver_that_ignores_the_stop_is_escalated(tmp_path, monkeypatch):
    """The run had converged and Palace had to be killed: the verdict stays, the run failed."""
    shorten_the_stop_wait(monkeypatch)
    run = prepared_run(tmp_path, ignore_sigterm=True, refine_s=STOPPED_AFTER_4)
    assert run_script(run) != 0
    summary = summary_of(run, tmp_path)
    assert outcome(summary) == ("failed", "converged", "stop_escalated")
    assert failure_of(summary) == ("convergence_stop", 137)
    no_results(summary, "the run failed")


def test_a_run_told_to_end_says_who_ended_it(tmp_path):
    """SIGTERM to the runner alone, as a person sends it; Palace's wrapper then ends with 143."""
    run = prepared_run(tmp_path, refine_s=[LONG_S] * 6, behind_wrapper=True)
    process = start_script(run)
    pids = read_pids(run.pids_path)
    wait_for(run.root / OUTPUT_DIR / "iteration1")
    os.kill(pids["runner"], signal.SIGTERM)
    assert finish_script(run, process) != 0
    summary = summary_of(run, tmp_path)
    assert outcome(summary) == ("failed", "not_converged", "cancelled")
    assert failure_of(summary) == ("cancelled", 143)


def test_a_runner_that_left_no_record_of_the_end_is_said(tmp_path):
    """The runner is killed: why Palace stopped is not recorded, and the 137 in the receipt is the runner's."""
    run = prepared_run(tmp_path, refine_s=[LONG_S] * 6)
    process = start_script(run)
    pids = read_pids(run.pids_path)
    wait_for(run.root / OUTPUT_DIR / "iteration1")
    os.kill(pids["runner"], signal.SIGKILL)
    assert finish_script(run, process) != 0
    summary = summary_of(run, tmp_path)
    assert read_json(run.root / RETURNED_RECEIPT)["solver_exit_code"] == 137
    assert outcome(summary) == ("failed", "not_converged", "reason_not_recorded")
    assert failure_of(summary) == ("convergence_stop", None)
    assert "watches the convergence" in no_code_reason(summary)


@pytest.mark.parametrize("stopping", [False, True])
def test_a_time_limit_that_costs_the_runner_s_record_is_still_the_time_limit(
    tmp_path, monkeypatch, stopping
):
    """The runner has no time to record how Palace ended, once also after it began to stop it at convergence."""
    shorten_the_stop_wait(monkeypatch)
    run = slurm_run(
        tmp_path,
        declare=True,
        refine_s=STOPPED_AFTER_4 if stopping else [LONG_S] * 6,
        ignore_sigterm=stopping,
    )
    process = start_script(run)
    pids = read_pids(run.pids_path)
    wait_for(
        run.root
        / (
            CONVERGENCE_DECISION
            if stopping
            else "results/palace/iteration1/palace.json"
        )
    )
    with (run.root / log_name(run)).open("a", encoding="utf-8") as log:
        log.write(f"{TIME_LIMIT}\n")
    process.terminate()
    os.kill(pids["runner"], signal.SIGKILL)
    assert finish_script(run, process) != 0
    receipt = read_json(run.root / RETURNED_RECEIPT)
    assert (receipt["ending"], receipt["solver_exit_code"]) == ("job_terminated", 137)
    assert receipt["convergence_decision"]["present"] is stopping
    summary = summary_of(run, tmp_path)
    assert summary["convergence"]["stop_reason"] == "time_limit"
    assert failure_of(summary) == ("time_limit", None)
    assert "watches the convergence" in no_code_reason(summary)
    assert summary["last_finished_pass"]["number"] == (4 if stopping else 1)
    assert inspect_run_trustworthiness(run.root).failure.category == "time_limit"


@pytest.mark.parametrize(
    ("palace", "failure"),
    [(0, ("convergence_stop", None)), (2, ("solver_error", 2))],
)
def test_a_runner_killed_after_its_record_is_not_a_palace_that_was_killed(
    tmp_path, palace, failure
):
    """The script sees the runner's 137, and the record beside it has the code Palace ended with."""
    run = prepared_run(tmp_path, fail_after=2 if palace else None)
    python = tmp_path / "bin" / "python3"
    started = python.read_text(encoding="utf-8").replace("exec ", "")
    python.write_text(
        f'{started}code=$?\ncase "$*" in *{Path(CONVERGENCE_RUNNER).name}*) exit 137;; esac\n'
        "exit $code\n",
        encoding="utf-8",
    )
    assert run_script(run) == 137
    assert decision_of(run).solver.exit_code == palace
    summary = summary_of(run, tmp_path)
    # A Palace that ended well had solved every pass by then.
    reason = "run_failed" if palace else "pass_limit_reached"
    assert outcome(summary)[::2] == ("failed", reason)
    assert failure_of(summary) == failure
    assert ("itself with status 137" in summary["run"]["failure"]["explanation"]) is (
        palace == 0
    )


def test_a_palace_that_is_not_the_expected_one_gives_the_code_of_that_check(tmp_path):
    """The script exits 4 for another Palace than the one the handoff pins."""
    host = palace_on(tmp_path)
    other = pin_of(host, "binary", binary_sha256="0" * 64, executable_sha256="0" * 64)
    run = prepared(host, "pinned", "binary", other)
    assert run_script(run) == 4
    assert failure_of(summary_of(run, tmp_path)) == ("config_compatibility", 4)


def test_a_job_out_of_memory_gives_the_solver_s_code(tmp_path):
    """Slurm's own line in the log names the cause; the code is what the solve ended with."""
    killed = "slurmstepd: error: Detected 1 oom_kill event in StepId=4242.0"
    run = prepared_run(
        tmp_path,
        profile="slurm-single-node",
        node_check=False,
        fail_after=2,
        logs=[killed] * 6,
    )
    assert run_script(run) == 2
    assert failure_of(summary_of(run, tmp_path)) == ("out_of_memory", 2)


@pytest.mark.parametrize(
    ("step", "refine_s"),
    [("dry run", None), ("solve", None), ("solve", STOPPED_AFTER_4)],
    ids=["dry run", "solve", "solve stopped at convergence"],
)
@pytest.mark.parametrize("code", [1, 137])
def test_a_log_that_could_not_be_written_gives_the_code_of_its_writer(
    tmp_path, step, refine_s, code
):
    """Palace ended well, or was stopped by SCGSim: the failure and its code are those of ``tee``, killed or not."""
    run = prepared_run(tmp_path, refine_s=refine_s)
    write_failing_tee(tmp_path / "bin", call=1 if step == "dry run" else 2, code=code)
    assert run_script(run) != 0
    summary = summary_of(run, tmp_path)
    assert summary["run"]["solve_started"] is (step == "solve")
    assert failure_of(summary) == ("output_capture_error", code)
    # Palace had solved what it was to solve, which stays true.
    reason = "converged" if refine_s else "pass_limit_reached"
    assert summary["convergence"]["stop_reason"] == (
        reason if step == "solve" else "not_started"
    )


@pytest.mark.parametrize(
    ("solved", "lines", "listed", "reason"),
    [
        (3, None, 3, "ended_before_pass_limit"),
        (3, 1, 2, "run_failed"),
        (3, 2, 3, "run_failed"),
        (1, 0, 1, "run_failed"),
    ],
    ids=["whole", "a header only", "a row missing", "no table"],
)
def test_a_log_that_could_not_be_written_keeps_an_early_end_of_palace(
    tmp_path, solved, lines, listed, reason
):
    """Palace met its own tolerance before pass 6.  A full disk may cut its last table short, or leave none."""
    run = prepared_run(tmp_path, declare=False)
    schedule = tmp_path / "bin" / "palace.json"
    rewrite_json(schedule, lambda plan: plan.update(passes=plan["passes"][:solved]))
    table = tmp_path / "solve" / f"pass{solved}" / "terminal-C.csv"
    if lines == 0:
        table.unlink()
    elif lines is not None:
        kept = table.read_text(encoding="utf-8").splitlines(keepends=True)[:lines]
        table.write_text("".join(kept), encoding="utf-8")
    write_failing_tee(tmp_path / "bin", call=2, code=1)
    assert run_script(run) != 0
    summary = summary_of(run, tmp_path)
    assert failure_of(summary) == ("output_capture_error", 1)
    assert len(summary["convergence"]["passes"]) == listed
    assert summary["convergence"]["stop_reason"] == reason
    # The trust report selects the pass that is given as the last finished one, and no pass whose table is cut short.
    whole = solved if lines is None else solved - 1
    finished = summary["last_finished_pass"]
    assert (finished and finished["number"]) == (whole or None)
    selection = inspect_run_trustworthiness(run.root).selection
    assert selection.selected_pass_index == (whole - 1 if whole else None)
    assert selection.integrity == ("receipt_bound" if whole else "unavailable")


@pytest.mark.parametrize("refine_s", [[0.3] * 6, STOPPED_AFTER_4])
def test_a_run_whose_input_changed_has_no_failed_step(tmp_path, refine_s):
    """The mesh changed on the other computer: Palace made no error, also when SCGSim stopped it at convergence.

    The folder is read with the prepared mesh in it, as when the results are laid over the prepared folder.
    """
    run = prepared_run(tmp_path, refine_s=refine_s)
    mesh = run.root / MESH
    prepared_mesh = mesh.read_bytes()
    process = start_script(run)
    wait_for(run.root / OUTPUT_DIR / "iteration2")
    mesh.write_bytes(prepared_mesh + b"\n")
    assert finish_script(run, process) != 0
    mesh.write_bytes(prepared_mesh)
    summary = summary_of(run, tmp_path)
    assert summary["run"]["status"] == "failed"
    assert failure_of(summary) == ("unknown", None)
    assert "an input changed" in no_code_reason(summary)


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
    assert summary["null_reasons"]["last_finished_pass"] == NO_RECORD


def test_a_prepared_folder_that_never_ran_is_not_recorded(tmp_path):
    """A job still in the queue looks the same; the file does not guess which it is."""
    run = prepared_run(tmp_path)
    assert outcome(summary_of(run, tmp_path)) == ("not_recorded", None, None)
