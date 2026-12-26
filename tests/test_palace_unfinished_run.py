"""A run that ended before it was complete keeps its finished passes, which ``read_unfinished_run`` reads.

Each run folder is prepared, run and recorded by SCGSim's own script; only Palace and ``srun`` are stand-ins.
``slurm_ends`` does what Slurm 23.11 was seen to do at a job's time limit and for ``scancel`` (issue 399): it writes its
line to the job's log, then sends SIGTERM to every process of the job, the script too.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from palace_result_summary_support import summary_of
from palace_stand_in_solver import alive, end_left_over, read_pids
from palace_stop_support import (
    LONG_S,
    NEVER_SETTLES,
    SETTLES_AT_4,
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

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    FIELD_MANIFEST,
    MESH,
    OUTPUT_DIR,
    RETURNED_RECEIPT,
    read_json,
)
from scgsim.palace import (
    UnfinishedPalaceRun,
    inspect_run_trustworthiness,
    read_unfinished_run,
    resolve_palace_result,
)

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="the stand-in solver reads /proc"
)

TIME_LIMIT = (
    "slurmstepd: error: *** JOB 4242 ON node1 CANCELLED AT 2026-12-24T06:07:32 "
    "DUE TO TIME LIMIT ***"
)
CANCELLED = (
    "slurmstepd: error: *** JOB 4242 ON node1 CANCELLED AT 2026-12-24T06:09:10 ***"
)
OUT_OF_MEMORY = "slurmstepd: error: Detected 1 oom_kill event in StepId=4242.0"
AFTER_PASS_2 = [0.05, LONG_S, 0.05, 0.05, 0.05, 0.05]
"""The pauses of a run that has solved two of its six passes and refines the mesh for a minute."""


def slurm_run(tmp_path: Path, **options) -> SimpleNamespace:
    """A job of six passes that is refining after the second one, without a declared convergence."""
    return prepared_run(
        tmp_path,
        **{
            "profile": "slurm-single-node",
            "node_check": False,
            "declare": False,
            "refine_s": AFTER_PASS_2,
            **options,
        },
    )


def schedule_change(tmp_path: Path, **changes) -> None:
    """Change what the stand-in Palace of ``tmp_path`` does; ``slow_after=2`` makes it refine for long after pass 2."""
    slow_after = changes.pop("slow_after", None)

    def change(schedule: dict) -> None:
        schedule.update(changes)
        if slow_after is not None:
            schedule["passes"][slow_after - 1]["refine_s"] = LONG_S

    rewrite_json(tmp_path / "bin" / "palace.json", change)


def slurm_ends(run: SimpleNamespace, process: subprocess.Popen, *lines: str) -> int:
    """End the job as Slurm does, once its second pass is there; return the script's exit code."""
    pids = read_pids(run.pids_path)
    wait_for(run.root / OUTPUT_DIR / "iteration2/palace.json")
    with (run.root / log_name(run)).open("a", encoding="utf-8") as log:
        log.writelines(f"{line}\n" for line in lines)
    # With a declared convergence the solver is in a session of its own, and still a process of the job.
    if os.getpgid(pids["solver"]) != process.pid:
        os.kill(pids["solver"], signal.SIGTERM)
    os.killpg(process.pid, signal.SIGTERM)
    return finish_script(run, process)


def ended_by_slurm(run: SimpleNamespace, *lines: str) -> SimpleNamespace:
    """``run``, started and ended as Slurm ends a job, with ``lines`` as Slurm's in its log."""
    assert slurm_ends(run, start_script(run), *lines) != 0
    return run


def read(run: SimpleNamespace) -> UnfinishedPalaceRun:
    """The run folder, read as a user reads it."""
    return read_unfinished_run(run.root, expected_handoff_id=run.handoff_id)


def assert_last_finished(summary: dict, number: int, stopped_by: str) -> dict:
    """The summary is of a failed run, and has pass ``number`` beside its results, not as them; return its physics."""
    assert summary["run"]["status"] == "failed"
    assert summary["run"]["failure"]["cause"] == stopped_by
    assert summary["physics"] is None and summary["benchmark"] is None
    assert summary["last_finished_pass"]["number"] == number
    return summary["last_finished_pass"]["physics"]


# ---- A job that reaches its time limit, or is cancelled ------------------------------------------------------


@pytest.mark.parametrize("declare", [False, True])
@pytest.mark.parametrize(
    ("line", "stopped_by"), [(TIME_LIMIT, "time_limit"), (CANCELLED, "cancelled")]
)
def test_the_finished_passes_of_a_job_slurm_ended_are_read(
    tmp_path, declare, line, stopped_by
):
    """Two passes were solved: both are there with their values, and why the job ended, with the receipt's hashes."""
    run = ended_by_slurm(slurm_run(tmp_path, declare=declare), line)
    receipt = read_json(run.root / RETURNED_RECEIPT)
    assert receipt["status"] == "failed"
    # Which of the two comes first with a declared convergence: the solver's own end, or the runner's.
    assert receipt["ending"] in ("job_terminated", *["runner_terminated"] * declare)

    unfinished = read(run)
    assert unfinished.finished_passes == (1, 2)
    assert unfinished.stopped_by == stopped_by
    for number in unfinished.finished_passes:
        es = unfinished.electrostatic_result(palace_iteration=number)
        assert es.capacitance["pad", "pad"] == pytest.approx(
            SETTLES_AT_4[number - 1][0] * 1e-15, rel=1e-12
        )
        assert es.provenance["result_folder"] == f"{OUTPUT_DIR}/iteration{number}"
        assert es.provenance["run_status"] == "failed"

    summary = summary_of(run, tmp_path)
    assert summary["convergence"]["stop_reason"] == stopped_by
    physics = assert_last_finished(summary, 2, stopped_by)
    assert physics["capacitance_farad"][0][0] == pytest.approx(
        SETTLES_AT_4[1][0] * 1e-15
    )


@pytest.mark.parametrize(
    ("line", "stopped_by"), [(TIME_LIMIT, "time_limit"), (CANCELLED, "cancelled")]
)
def test_a_palace_that_had_to_be_killed_does_not_change_why_the_job_ended(
    tmp_path, monkeypatch, line, stopped_by
):
    """Palace ignores SIGTERM and the runner kills it, on a cluster that waits long enough: no stop at convergence."""
    shorten_the_stop_wait(monkeypatch)
    run = ended_by_slurm(
        slurm_run(tmp_path, declare=True, ignore_sigterm=True, save_fields=2), line
    )
    assert "sending SIGKILL to its session" in run.log
    assert not (run.root / FIELD_MANIFEST).exists()
    unfinished = read(run)
    assert (unfinished.finished_passes, unfinished.stopped_by) == ((1, 2), stopped_by)
    summary = summary_of(run, tmp_path)
    assert summary["convergence"]["stop_reason"] == stopped_by
    assert_last_finished(summary, 2, stopped_by)

    # SCGSim 4.5 or earlier called this ending a stop that had to be escalated; its folders are still read.
    rewrite_json(
        run.root / RETURNED_RECEIPT,
        lambda receipt: receipt.update(ending="stop_escalated"),
    )
    assert read(run).stopped_by == "convergence_stop"


def test_the_modes_of_a_finished_pass_are_read(tmp_path):
    """An Eigenmode run: each pass has its own frequency."""
    run = ended_by_slurm(slurm_run(tmp_path, problem="Eigenmode"), TIME_LIMIT)
    epr = read(run).epr_result(palace_iteration=1)
    assert epr.rows[0]["frequency_hz"] == 5e9
    assert epr.provenance["source"] == "verified_iteration_palace_tables"
    assert epr.provenance["run_status"] == "failed"
    physics = assert_last_finished(summary_of(run, tmp_path), 2, "time_limit")
    assert physics["modes"][0]["frequency_hertz"] == 5.2e9


def sampling_log(status: str) -> str:
    """What Palace prints of the adaptive sampling of a sweep."""
    return (
        f"Adaptive sampling {status} 3 frequency samples:\n"
        " n = 3, error = 1.000e-04, tol = 1.000e-03, memory = 3/3\n"
        " Sampled frequencies (GHz): 2.000e+00, 6.000e+00, 4.000e+00\n"
    )


def test_the_s_parameters_of_a_finished_pass_are_read(tmp_path):
    """A Driven run: a pass has the whole sweep, and one whose adaptive sweep did not converge is no result."""
    logs = [sampling_log("converged with"), sampling_log("reached maximum"), *[""] * 4]
    run = ended_by_slurm(
        slurm_run(tmp_path, problem="Driven", adaptive=True, logs=logs), TIME_LIMIT
    )
    unfinished = read(run)
    assert unfinished.finished_passes == (1, 2)
    driven = unfinished.driven_result(palace_iteration=1)
    assert driven.magnitude_db[0][0][0] == -10.0
    assert len(driven.magnitude_db) == len(driven.frequencies_hz) > 1
    with pytest.raises(ValueError, match="reached its maximum of 3 frequency samples"):
        unfinished.driven_result(palace_iteration=2)
    summary = summary_of(run, tmp_path)
    assert assert_last_finished(summary, 2, "time_limit") is None
    reason = summary["last_finished_pass"]["null_reasons"]["physics"]
    assert "reached its maximum of 3 frequency samples" in reason


@pytest.mark.parametrize("cut", ["2.000e+00, 6.000e+00, 4.0e-", "2.000e+00,", ""])
def test_a_line_cut_short_in_a_later_pass_does_not_cost_the_pass_before(tmp_path, cut):
    """The run was ended while Palace printed the sampled frequencies of pass 3; pass 2 is whole."""
    whole = [sampling_log("converged with")] * 2 + [""] * 4
    run = ended_by_slurm(
        slurm_run(tmp_path, problem="Driven", adaptive=True, logs=whole),
        "Proceeding with solve/estimate iteration 3...",
        "Adaptive sampling converged with 3 frequency samples:",
        " n = 3, error = 1.000e-04, tol = 1.000e-03, memory = 3/3",
        f" Sampled frequencies (GHz): {cut}",
        TIME_LIMIT,
    )
    sampling = read(run).driven_result(palace_iteration=2).adaptive_sampling
    assert sampling[0].sampled_frequencies_hz == (2e9, 6e9, 4e9)
    physics = assert_last_finished(summary_of(run, tmp_path), 2, "time_limit")
    assert physics["frequencies_hertz"]


@pytest.mark.parametrize(
    "line", ["", " Sampled frequencies (GHz): 2.000e+00, 6.000e+00, 4.000e+0\n"]
)
def test_a_pass_whose_sampling_the_log_does_not_tell_has_no_s_parameters(
    tmp_path, line
):
    """A log that could not be written whole: the pass is refused, and the run's summary is written all the same."""
    told = sampling_log("converged with").splitlines(keepends=True)[:2]
    logs = [sampling_log("converged with"), "".join([*told, line]), *[""] * 4]
    run = ended_by_slurm(
        slurm_run(tmp_path, problem="Driven", adaptive=True, logs=logs), TIME_LIMIT
    )
    assert_no_sampling(run, tmp_path, "time_limit")


def test_a_run_without_its_log_is_summarized(tmp_path):
    """The log is gone: what only it says is not there, and that is why."""
    run = slurm_run(tmp_path, problem="Driven", adaptive=True)
    process = start_script(run)
    read_pids(run.pids_path)
    wait_for(run.root / OUTPUT_DIR / "iteration2/palace.json")
    log = run.root / log_name(run)
    log.unlink()
    os.killpg(process.pid, signal.SIGTERM)
    process.wait(timeout=30)
    end_left_over(read_pids(run.pids_path))
    assert not log.exists()
    assert_no_sampling(run, tmp_path, "unknown")


def assert_no_sampling(run: SimpleNamespace, tmp_path: Path, stopped_by: str) -> None:
    """Pass 2 is finished, and neither the reader nor the summary gives its S-parameters."""
    unfinished = read(run)
    assert unfinished.finished_passes == (1, 2)
    with pytest.raises(ValueError, match="does not record how the adaptive sweep"):
        unfinished.driven_result(palace_iteration=2)
    summary = summary_of(run, tmp_path)
    assert assert_last_finished(summary, 2, stopped_by) is None
    reason = summary["last_finished_pass"]["null_reasons"]["physics"]
    assert "does not record how the adaptive sweep converged" in reason


@pytest.mark.parametrize("earlier", [TIME_LIMIT, OUT_OF_MEMORY])
def test_a_job_that_is_started_again_is_judged_by_its_last_end(tmp_path, earlier):
    """Slurm goes on in the log of a job it starts again, so how the earlier run ended is not why this one did."""
    run = ended_by_slurm(slurm_run(tmp_path), earlier)
    # The earlier run was killed while it wrote a line.
    with (run.root / log_name(run)).open("a", encoding="utf-8") as log:
        log.write("Residual norms for")
    run.pids_path.unlink()
    ended_by_slurm(run, CANCELLED)
    assert earlier in run.log and CANCELLED in run.log
    assert read(run).stopped_by == "cancelled"
    assert summary_of(run, tmp_path)["convergence"]["stop_reason"] == "cancelled"


def test_the_sampling_of_an_earlier_run_of_the_job_is_not_this_runs(tmp_path):
    """The first run's sweep converged in pass 1; the second's did not, so its pass 1 has no S-parameters."""
    converged = [sampling_log("converged with")] * 2 + [""] * 4
    run = ended_by_slurm(
        slurm_run(tmp_path, problem="Driven", adaptive=True, logs=converged),
        TIME_LIMIT,
    )
    assert read(run).driven_result(palace_iteration=1).adaptive_sampling
    # The first run was killed in the middle of a character.
    with (run.root / log_name(run)).open("ab") as log:
        log.write("Elapsed │".encode()[:-1])
    run.pids_path.unlink()
    rewrite_json(
        tmp_path / "bin" / "palace.json",
        lambda schedule: schedule["passes"][0].update(
            log=sampling_log("reached maximum")
        ),
    )
    ended_by_slurm(run, TIME_LIMIT)
    unfinished = read(run)
    with pytest.raises(ValueError, match="reached its maximum of 3 frequency samples"):
        unfinished.driven_result(palace_iteration=1)
    assert unfinished.driven_result(palace_iteration=2).adaptive_sampling


@pytest.mark.parametrize("declare", [False, True])
@pytest.mark.parametrize(
    ("cut_short", "finished"),
    [
        (["palace.json"], (1, 2)),
        (["palace.json", "iteration2/palace.json"], (1,)),
    ],
)
def test_a_record_palace_was_writing_does_not_cost_the_passes_before(
    tmp_path, declare, cut_short, finished
):
    """``palace.json`` is half written, and with ``save_adapt_mesh`` it is also read for the mesh it declares."""
    run = slurm_run(tmp_path, save_adapt_mesh=True, declare=declare)
    assert read_json(run.root / CONFIG)["Model"]["Refinement"]["SaveAdaptMesh"] is True
    schedule_change(tmp_path, cut_short=cut_short)
    ended_by_slurm(run, TIME_LIMIT)
    assert read_json(run.root / RETURNED_RECEIPT)["solver_identity"] == {}
    unfinished = read(run)
    assert unfinished.finished_passes == finished
    assert unfinished.stopped_by == "time_limit"
    assert_last_finished(summary_of(run, tmp_path), finished[-1], "time_limit")
    assert inspect_run_trustworthiness(run.root).passes


def test_a_rank_out_of_memory_is_the_cause_also_when_the_job_ends_later(tmp_path):
    """The other ranks can wait for the killed one until the time limit; more time would not have helped."""
    run = ended_by_slurm(slurm_run(tmp_path), OUT_OF_MEMORY, TIME_LIMIT)
    assert read(run).stopped_by == "out_of_memory"
    assert summary_of(run, tmp_path)["convergence"]["stop_reason"] == "run_failed"


def test_the_saved_fields_are_not_read_in_the_time_slurm_leaves(tmp_path):
    """Slurm kills the job half a minute after it told it to end, and many fields take longer to hash than that."""
    run = ended_by_slurm(slurm_run(tmp_path, save_fields=2), TIME_LIMIT)
    outputs = {
        entry["path"]: entry
        for entry in read_json(run.root / RETURNED_RECEIPT)["output_files"]
    }
    assert FIELD_MANIFEST not in outputs
    assert not (run.root / FIELD_MANIFEST).exists()
    assert read(run).finished_passes == (1, 2)


def test_the_fields_of_an_earlier_run_are_not_this_runs(tmp_path):
    """A complete run saved fields; the folder's next run is cancelled, and nothing of the first is recorded."""
    run = slurm_run(tmp_path, save_fields=2, values=NEVER_SETTLES, refine_s=[0.05] * 6)
    assert run_script(run) == 0
    assert (run.root / FIELD_MANIFEST).exists()
    run.pids_path.unlink()
    schedule_change(tmp_path, slow_after=2)
    ended_by_slurm(run, CANCELLED)
    receipt = read_json(run.root / RETURNED_RECEIPT)
    assert FIELD_MANIFEST not in {entry["path"] for entry in receipt["output_files"]}
    assert not (run.root / FIELD_MANIFEST).exists()
    assert (read(run).finished_passes, read(run).stopped_by) == ((1, 2), "cancelled")


@pytest.mark.parametrize("declare", [False, True])
@pytest.mark.parametrize("exit_code", [0, 1])
@pytest.mark.parametrize("next_tables", [False, True])
def test_the_last_finished_pass_survives_the_solve_after_it(
    tmp_path, declare, exit_code, next_tables
):
    """Palace refines after pass 2, or has written the tables of pass 3 and not yet its ``palace.json``.

    Whatever its launcher exits with when it is told to end, the run is not complete and pass 2 is finished.
    """
    run = slurm_run(tmp_path, declare=declare)
    tables = str(tmp_path / "solve" / "pass3") if next_tables else None
    schedule_change(tmp_path, next_tables=tables, told_to_end_exit=exit_code)
    ended_by_slurm(run, TIME_LIMIT)
    top_level = run.root / OUTPUT_DIR / "terminal-C.csv"
    assert top_level.is_symlink() is not next_tables
    unfinished = read(run)
    assert unfinished.finished_passes == (1, 2)
    assert unfinished.stopped_by == "time_limit"
    es = unfinished.electrostatic_result(palace_iteration=2)
    assert es.capacitance["pad", "pad"] == pytest.approx(SETTLES_AT_4[1][0] * 1e-15)
    summary = summary_of(run, tmp_path)
    assert_last_finished(summary, 2, "time_limit")
    assert [item["number"] for item in summary["convergence"]["passes"]] == [1, 2]
    assert summary["convergence"]["passes"][1]["mesh_elements"]


def test_the_criteria_of_a_recovered_pass_are_read_from_its_own_folder(tmp_path):
    """The tables of pass 3 beside the ``palace.json`` of pass 2 take nothing from what pass 2 fulfilled."""
    settled = [(100.0, 300.0), *[(100.01, 300.01)] * 5]
    run = slurm_run(tmp_path, declare=True, values=settled)
    schedule_change(tmp_path, next_tables=str(tmp_path / "solve" / "pass3"))
    ended_by_slurm(run, TIME_LIMIT)
    convergence = summary_of(run, tmp_path)["convergence"]
    assert convergence["verdict"] == "not_converged"
    first, second = convergence["passes"]
    assert not any(item["holds"] for item in first["tracked"])
    assert all(item["holds"] for item in second["tracked"])


@pytest.mark.parametrize(
    "left", [{}, {"next_tables": "pass3"}, {"cut_short": ["palace.json"]}]
)
def test_a_solver_ended_alone_with_exit_code_0_is_not_complete(tmp_path, left):
    """Only Palace's step was told to end, so the script knows of nothing; the log lacks Palace's closing line."""
    run = slurm_run(tmp_path)
    if "next_tables" in left:
        left = {"next_tables": str(tmp_path / "solve" / left["next_tables"])}
    schedule_change(tmp_path, told_to_end_exit=0, **left)
    process = start_script(run)
    pids = read_pids(run.pids_path)
    wait_for(run.root / OUTPUT_DIR / "iteration2/palace.json")
    os.kill(pids["solver"], signal.SIGTERM)
    assert finish_script(run, process) != 0
    assert read_json(run.root / RETURNED_RECEIPT)["status"] == "failed"
    unfinished = read(run)
    assert (unfinished.finished_passes, unfinished.stopped_by) == (
        (1, 2),
        "solver_error",
    )
    summary = summary_of(run, tmp_path)
    assert summary["convergence"]["stop_reason"] == "run_failed"
    assert_last_finished(summary, 2, "solver_error")
    failure = summary["run"]["failure"]
    assert "before it had solved its last pass" in failure["explanation"]
    assert failure["exit_code"] is None


@pytest.mark.parametrize("declare", [False, True])
def test_a_palace_that_finishes_although_the_job_was_told_to_end_has_all_its_passes(
    tmp_path, declare
):
    """The job was told to end while Palace ran, so the run is no completed one, and every pass can be read."""
    run = slurm_run(
        tmp_path,
        declare=declare,
        values=NEVER_SETTLES,
        refine_s=[0.05, 0.5, 0.05, 0.05, 0.05, 0.05],
    )
    schedule_change(tmp_path, finishes_anyway=True)
    process = start_script(run)
    pids = read_pids(run.pids_path)
    wait_for(run.root / OUTPUT_DIR / "iteration2")
    process.terminate()
    if declare:
        os.kill(pids["runner"], signal.SIGTERM)
    assert finish_script(run, process) != 0
    assert read_json(run.root / RETURNED_RECEIPT)["ending"] == "job_terminated"
    with pytest.raises(ValueError, match="read_unfinished_run"):
        resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    assert read(run).finished_passes == (1, 2, 3, 4, 5, 6)


def test_a_second_sigterm_does_not_end_the_recorder(tmp_path):
    """A person may cancel a job that is ending at its limit: the receipt is still written."""
    run = slurm_run(tmp_path)
    recording = tmp_path / "recording"
    python = tmp_path / "bin" / "python3"
    started = python.read_text(encoding="utf-8")
    python.write_text(
        started.replace(
            "exec ",
            f'case "$*" in *"--execution-stage solver"*) touch "{recording}"; sleep 1;; esac\nexec ',
        ),
        encoding="utf-8",
    )
    process = start_script(run)
    wait_for(run.root / OUTPUT_DIR / "iteration2/palace.json")
    os.killpg(process.pid, signal.SIGTERM)
    wait_for(recording)
    os.killpg(process.pid, signal.SIGTERM)
    assert finish_script(run, process) != 0
    assert read(run).finished_passes == (1, 2)


# ---- What the script does with SIGTERM otherwise --------------------------------------------------------------


@pytest.mark.parametrize("signal_option", ["B:TERM@60", "RB:15@120", "'b:USR1'"])
def test_a_signal_to_the_script_before_the_end_is_refused(tmp_path, signal_option):
    """Slurm's line in the log is the same for it as for ``scancel``, so a later failure would read as cancelled."""
    run = slurm_run(tmp_path)
    prepare = {
        "profile": "slurm-single-node",
        "executable": "palace",
        "node_check": False,
    }
    resources = {"ntasks": 1, "cpus_per_task": 1, "nodes": 1}
    with pytest.raises(ValueError, match="resources.signal: must not have B:"):
        run.sim.prepare_handoff(
            **prepare, resources={**resources, "signal": signal_option}
        )
    plan = run.sim.prepare_handoff(
        **prepare, resources={**resources, "signal": "R:TERM@120"}
    )
    assert "#SBATCH --signal=R:TERM@120\n" in plan.script_path.read_text("utf-8")


def test_a_job_told_to_end_before_the_solve_ends_at_once(tmp_path):
    """During the dry run there is nothing to keep: the script does not go on to start Palace."""
    run = slurm_run(tmp_path)
    checking = tmp_path / "checking"
    palace = tmp_path / "bin" / "palace"
    text = palace.read_text(encoding="utf-8")
    accepts = 'if arguments[:1] == ["--dry-run"]:\n        return 0'
    assert accepts in text
    palace.write_text(
        text.replace(
            accepts,
            accepts.replace(
                "return 0", f"Path({str(checking)!r}).touch(); time.sleep(60)"
            ),
        ),
        encoding="utf-8",
    )
    process = start_script(run)
    wait_for(checking)
    os.killpg(process.pid, signal.SIGTERM)
    assert process.wait(timeout=20) == -signal.SIGTERM
    assert not run.pids_path.exists()
    assert not (run.root / RETURNED_RECEIPT).exists()


def test_a_script_without_slurm_ends_when_it_is_told_to(tmp_path):
    """``kill`` on a script a person started: it does not wait for Palace, which runs on, and leaves no receipt."""
    run = slurm_run(tmp_path, profile="direct-local", node_check=None)
    process = start_script(run)
    pids = read_pids(run.pids_path)
    wait_for(run.root / OUTPUT_DIR / "iteration2/palace.json")
    process.terminate()
    try:
        assert process.wait(timeout=20) == -signal.SIGTERM
        assert alive(pids["solver"])
    finally:
        end_left_over(pids)
    with pytest.raises(FileNotFoundError, match="inspect_run_trustworthiness"):
        read(run)


# ---- Other runs that did not complete -------------------------------------------------------------------------


def test_a_killed_job_leaves_what_it_left_before(tmp_path):
    """No receipt, so no hashes: the reader refuses, and the trust report shows the passes as unchecked."""
    run = slurm_run(tmp_path)
    process = start_script(run)
    pids = read_pids(run.pids_path)
    wait_for(run.root / OUTPUT_DIR / "iteration2/palace.json")
    os.killpg(process.pid, signal.SIGKILL)
    process.wait()
    end_left_over(pids)
    with pytest.raises(FileNotFoundError, match="inspect_run_trustworthiness"):
        read(run)
    report = inspect_run_trustworthiness(run.root)
    assert [item.pass_number for item in report.passes] == [1, 2]
    assert report.selection.integrity == "observed_unsealed"


@pytest.mark.parametrize(
    ("keeps_passes", "read_back"), [(None, (1, 2, 3)), (False, ())]
)
def test_the_passes_of_a_palace_that_fails_are_read(tmp_path, keeps_passes, read_back):
    """Palace exits 2 after pass 3, which is in a folder of its own when Palace keeps the passes."""
    run = slurm_run(
        tmp_path, fail_after=3, refine_s=None, save_adapt_iterations=keeps_passes
    )
    assert run_script(run) == 2
    unfinished = read(run)
    assert unfinished.finished_passes == read_back
    assert unfinished.stopped_by == "solver_error"
    if read_back:
        es = unfinished.electrostatic_result(palace_iteration=3)
        assert es.capacitance["pad", "pad"] == pytest.approx(SETTLES_AT_4[2][0] * 1e-15)
        assert_last_finished(summary_of(run, tmp_path), 3, "solver_error")


@pytest.mark.parametrize("lost", [None, "Completed"])
def test_the_last_pass_of_a_run_whose_log_failed_is_there_when_the_log_says_so(
    tmp_path, lost
):
    """Palace ended well.  Only its log tells that from a solve that was cut off, and it can lack the closing line."""
    run = slurm_run(tmp_path, profile="direct-local", node_check=None, refine_s=None)
    write_failing_tee(tmp_path / "bin", call=2, code=1, loses=lost)
    assert run_script(run) != 0
    assert ("Completed 5 iterations" in run.log) is (lost is None)
    unfinished = read(run)
    assert unfinished.stopped_by == "output_capture_error"
    last = 6 if lost is None else 5
    assert unfinished.finished_passes == tuple(range(1, last + 1))
    es = unfinished.electrostatic_result(palace_iteration=last)
    assert es.capacitance["pad", "pad"] == pytest.approx(
        SETTLES_AT_4[last - 1][0] * 1e-15
    )
    folder = OUTPUT_DIR if lost is None else f"{OUTPUT_DIR}/iteration5"
    assert es.provenance["result_folder"] == folder
    summary = summary_of(run, tmp_path)
    assert summary["last_finished_pass"]["number"] == last
    assert summary["convergence"]["stop_reason"] == (
        "pass_limit_reached" if lost is None else "run_failed"
    )


def ended_in_solve_3(
    run: SimpleNamespace, tmp_path: Path, *, alone: bool, **changes
) -> None:
    """End the run while it solves pass 3, with its ``changes`` of the schedule: the solver ``alone``, or the job."""
    schedule_change(tmp_path, **changes)
    rewrite_json(
        tmp_path / "bin" / "palace.json",
        lambda schedule: schedule["passes"][2].update(solve_s=LONG_S),
    )
    process = start_script(run)
    pids = read_pids(run.pids_path)
    log = run.root / log_name(run)
    while "solve/estimate iteration 3..." not in log.read_text(encoding="utf-8"):
        assert alive(pids["solver"])
    if alone:
        os.kill(pids["solver"], signal.SIGTERM)
    else:
        os.killpg(process.pid, signal.SIGTERM)
    assert finish_script(run, process) != 0


@pytest.mark.parametrize(("keeps_passes", "read_back"), [(True, (1, 2)), (False, ())])
def test_a_launcher_that_exits_0_is_not_believed_when_the_log_is_lost_too(
    tmp_path, keeps_passes, read_back
):
    """Every table of pass 3 is there beside the ``palace.json`` of pass 2, and the log could not be written."""
    run = slurm_run(
        tmp_path,
        profile="direct-local",
        node_check=None,
        refine_s=None,
        save_adapt_iterations=keeps_passes,
    )
    write_failing_tee(tmp_path / "bin", call=2, code=1)
    tables = str(tmp_path / "solve" / "pass3")
    ended_in_solve_3(run, tmp_path, alone=True, next_tables=tables, told_to_end_exit=0)
    assert read(run).finished_passes == read_back
    summary = summary_of(run, tmp_path)
    assert summary["convergence"]["stop_reason"] == "run_failed"


def test_without_the_earlier_passes_there_is_nothing_to_read(tmp_path):
    """With ``save_adapt_iterations=False`` Palace writes each solve over the one before, so none is known whole."""
    run = slurm_run(tmp_path, refine_s=None, save_adapt_iterations=False)
    ended_in_solve_3(run, tmp_path, alone=False)
    assert read(run).finished_passes == ()
    summary = summary_of(run, tmp_path)
    assert summary["last_finished_pass"] is None
    reason = summary["null_reasons"]["last_finished_pass"]
    assert reason == "the files the run returned show no finished pass"


@pytest.mark.parametrize("alone", [False, True])
def test_a_mix_of_two_solves_is_never_a_complete_run(tmp_path, alone):
    """Every table of pass 3 is there beside the ``palace.json`` of pass 2, no folder tells, and the launcher exits 0."""
    run = slurm_run(tmp_path, refine_s=None, save_adapt_iterations=False)
    tables = str(tmp_path / "solve" / "pass3")
    ended_in_solve_3(run, tmp_path, alone=alone, next_tables=tables, told_to_end_exit=0)
    ending = read_json(run.root / RETURNED_RECEIPT)["ending"]
    assert ending == ("solver_ended" if alone else "job_terminated")
    assert read(run).finished_passes == ()
    assert summary_of(run, tmp_path)["convergence"]["stop_reason"] == (
        "run_failed" if alone else "reason_not_recorded"
    )
    with pytest.raises(ValueError, match="failed"):
        resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)


def test_a_pass_whose_table_is_not_whole_is_not_finished(tmp_path):
    """A table of pass 1 has lost its last row: pass 2 is read all the same."""
    run = slurm_run(tmp_path)
    table = tmp_path / "solve/pass1/terminal-C.csv"
    kept = table.read_text(encoding="utf-8").splitlines(keepends=True)[:-1]
    table.write_text("".join(kept), encoding="utf-8")
    assert read(ended_by_slurm(run, TIME_LIMIT)).finished_passes == (2,)


# ---- What is refused --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ended(tmp_path_factory) -> SimpleNamespace:
    """A job that Slurm ended at its time limit after two passes; a test that changes it puts it back."""
    return ended_by_slurm(slurm_run(tmp_path_factory.mktemp("ended")), TIME_LIMIT)


def test_it_is_no_completed_run(ended):
    """The reader of a completed run refuses it and says what reads it."""
    with pytest.raises(ValueError, match="read_unfinished_run reads the passes"):
        resolve_palace_result(ended.root, expected_handoff_id=ended.handoff_id)


@pytest.mark.parametrize("number", [0, 3, True, None, "2"])
def test_a_pass_that_was_not_finished_is_refused(ended, number):
    """The message says which ones were."""
    with pytest.raises(ValueError, match=r"it finished \[1, 2\]"):
        read(ended).electrostatic_result(palace_iteration=number)


def test_the_result_of_another_problem_is_refused(ended):
    """An Electrostatic run has no modes and no S-parameters."""
    with pytest.raises(TypeError, match="electrostatic_result"):
        read(ended).epr_result(palace_iteration=1)
    with pytest.raises(TypeError, match="electrostatic_result"):
        read(ended).driven_result(palace_iteration=1)


def test_a_table_changed_since_the_run_is_refused(ended):
    """The receipt has the SHA-256 of every pass's tables."""
    table = ended.root / OUTPUT_DIR / "iteration1/terminal-C.csv"
    whole = table.read_bytes()
    table.write_bytes(whole + b"\n")
    try:
        with pytest.raises(ValueError, match="hash: mismatch for .*iteration1"):
            read(ended)
    finally:
        table.write_bytes(whole)


def test_another_handoff_is_refused(ended):
    """As for a completed run, the caller says which run it expects."""
    with pytest.raises(ValueError, match="handoff"):
        read_unfinished_run(ended.root, expected_handoff_id="0" * 64)


@pytest.mark.parametrize("declare", [False, True])
def test_passes_of_a_run_whose_input_changed_are_refused(tmp_path, declare):
    """The mesh changed while Palace ran, and the folder is read with the prepared mesh in it again."""
    run = slurm_run(tmp_path, declare=declare)
    mesh = run.root / MESH
    prepared_mesh = mesh.read_bytes()
    process = start_script(run)
    wait_for(run.root / OUTPUT_DIR / "iteration1")
    mesh.write_bytes(prepared_mesh + b"\n")
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    mesh.write_bytes(prepared_mesh)
    with pytest.raises(ValueError, match=f"changed while the run ran.*: {MESH}"):
        read(run)
    summary = summary_of(run, tmp_path)
    assert summary["last_finished_pass"] is None
    reason = summary["null_reasons"]["last_finished_pass"]
    assert MESH in reason and MESH in summary["run"]["failure"]["explanation"]
    convergence = summary["convergence"]
    assert convergence["verdict"] == (None if declare else "not_declared")
    assert (convergence.get("null_reasons", {}).get("verdict") == reason) == declare
    assert [item["number"] for item in convergence["passes"]] == [1, 2]
    for item in convergence["passes"]:
        assert item["tracked"] is None and item["null_reasons"]["tracked"] == reason


@pytest.mark.parametrize("recorded", [False, 0, "", {}, None])
def test_a_record_of_changed_inputs_that_is_no_list_is_refused(tmp_path, recorded):
    """Only the recorder's empty list says that no input changed."""
    run = ended_by_slurm(slurm_run(tmp_path), TIME_LIMIT)
    rewrite_json(
        run.root / RETURNED_RECEIPT,
        lambda receipt: receipt.update(changed_inputs=recorded),
    )
    with pytest.raises(ValueError, match="not the list the recorder writes"):
        read(run)
    reason = summary_of(run, tmp_path)["null_reasons"]["last_finished_pass"]
    assert "not the list the recorder writes" in reason


def test_a_receipt_that_does_not_say_whether_an_input_changed_is_refused(tmp_path):
    """The recorder of an earlier SCGSim did not record it, so nothing holds the passes to the prepared model."""
    run = ended_by_slurm(slurm_run(tmp_path), TIME_LIMIT)
    rewrite_json(
        run.root / RETURNED_RECEIPT, lambda receipt: receipt.pop("changed_inputs")
    )
    with pytest.raises(ValueError, match="SCGSim 4.5 or earlier"):
        read(run)
    reason = summary_of(run, tmp_path)["null_reasons"]["last_finished_pass"]
    assert "SCGSim 4.5 or earlier" in reason
