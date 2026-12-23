"""The summary of a run that did not complete, or did not converge: how it ended, and no results of a failed one.

Each run folder is prepared, run and recorded by SCGSim's own script; only Palace is a stand-in, which fails, is
killed, or ends early.  ``write_result_summary`` takes the folder in the state the run left it.
"""

from __future__ import annotations

import json
import os
import shutil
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
    decision_of,
    finish_script,
    prepared_run,
    rewrite_json,
    run_script,
    shorten_the_stop_wait,
    start_script,
    wait_for,
)
from test_palace_pinned_palace import palace_on, pin_of, prepared

from scgsim.contracts.palace_run_folder import (
    CONVERGENCE_DECISION,
    CONVERGENCE_RUNNER,
    HANDOFF_METADATA,
    MESH,
    NATIVE_METADATA,
    OUTPUT_DIR,
    RETURNED_RECEIPT,
    RUN_METADATA,
    RUNTIME_COMPATIBILITY,
    output_table,
    read_json,
    sha256,
)
from scgsim.palace import resolve_palace_result, write_result_summary

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the runner's stop is checked through /proc",
)

STOPPED_AFTER_4 = [0.05, 0.05, 0.05, LONG_S, 0.05, 0.05]
"""The passes of a run SCGSim stops at convergence: it has converged at pass 4 and would refine for a minute."""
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
    """Neither physics nor benchmark, for one reason."""
    assert summary["physics"] is None and summary["benchmark"] is None
    assert summary["null_reasons"] == {"physics": reason, "benchmark": reason}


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
    run = prepared_run(tmp_path, declare=False)
    rewrite_json(
        tmp_path / "bin" / "palace.json",
        lambda schedule: schedule.update(keep_iterations=False),
    )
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
    """SIGTERM during a solve, as ``scancel`` or a time limit gives time for; Palace's wrapper then ends with 143."""
    run = prepared_run(tmp_path, refine_s=[LONG_S] * 6, behind_wrapper=True)
    process = start_script(run)
    pids = read_pids(run.pids_path)
    wait_for(run.root / OUTPUT_DIR / "iteration1")
    os.kill(pids["runner"], signal.SIGTERM)
    assert finish_script(run, process) != 0
    summary = summary_of(run, tmp_path)
    assert outcome(summary) == ("failed", "not_converged", "runner_terminated")
    assert failure_of(summary) == ("convergence_stop", 143)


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
        tmp_path, profile="slurm-single-node", fail_after=2, logs=[killed] * 6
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


def write_failing_tee(folder: Path, *, call: int, code: int) -> None:
    """A ``tee`` that copies as the real one and ends its ``call``-th use, 1 the dry run and 2 the solve, with ``code``."""
    calls = folder / "tee.calls"
    tee = folder / "tee"
    tee.write_text(
        f'#!/bin/sh\necho >> "{calls}"\ncall=$(wc -l < "{calls}")\n{shutil.which("tee")} "$@"\n'
        f'if [ "$call" -eq {call} ]; then exit {code}; fi\n',
        encoding="utf-8",
    )
    tee.chmod(0o755)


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


def test_a_changed_decision_of_a_failed_run_is_refused(failed, tmp_path):
    """The receipt records the runner's decision apart from the outputs; it is held to its hash all the same."""
    path = failed.root / CONVERGENCE_DECISION
    original = path.read_bytes()
    path.write_bytes(original + b"\n")
    try:
        with pytest.raises(ValueError, match="palace_convergence_decision.json"):
            write_result_summary(
                failed.root, tmp_path / "s.json", expected_handoff_id=failed.handoff_id
            )
    finally:
        path.write_bytes(original)
    assert list(tmp_path.iterdir()) == []


def test_a_digest_that_is_no_sha256_is_refused(failed, tmp_path):
    """The receipt and the record agree, and the summary would not be of its own schema."""
    receipt, probe = failed.root / RETURNED_RECEIPT, failed.root / RUNTIME_COMPATIBILITY
    originals = {path: path.read_bytes() for path in (receipt, probe)}

    def spoil(record: dict) -> None:
        record["observed_identity"]["executable_sha256"] = "bad-digest"

    def record_again(payload: dict) -> None:
        spoil(payload["runtime_compatibility"])
        (entry,) = (
            entry
            for entry in payload["output_files"]
            if entry["path"] == RUNTIME_COMPATIBILITY
        )
        entry.update(sha256=sha256(probe), bytes=probe.stat().st_size)

    rewrite_json(probe, spoil)
    rewrite_json(receipt, record_again)
    try:
        with pytest.raises(ValueError, match="executable_sha256 .* is not 64 hex"):
            write_result_summary(
                failed.root, tmp_path / "s.json", expected_handoff_id=failed.handoff_id
            )
    finally:
        for path, content in originals.items():
            path.write_bytes(content)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("field", "contradiction", "record"),
    [
        ("ending", "runner_terminated", CONVERGENCE_DECISION),
        ("runtime_compatibility", {"observed_identity": {}}, RUNTIME_COMPATIBILITY),
        ("runtime_compatibility", {}, RUNTIME_COMPATIBILITY),
    ],
)
def test_a_receipt_that_contradicts_a_record_beside_it_is_refused(
    failed, tmp_path, field, contradiction, record
):
    """The receipt repeats how the solver ended and which Palace was found; the summary would state either."""
    path = failed.root / RETURNED_RECEIPT
    original = path.read_bytes()
    rewrite_json(path, lambda receipt: receipt.update({field: contradiction}))
    try:
        with pytest.raises(ValueError, match=Path(record).name):
            write_result_summary(
                failed.root, tmp_path / "s.json", expected_handoff_id=failed.handoff_id
            )
    finally:
        path.write_bytes(original)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("relative", "same", "declare", "refused"),
    [
        (output_table("terminal-C"), "same", False, True),
        (output_table("terminal-C"), "iteration5/terminal-C.csv", False, True),
        (NATIVE_METADATA, "same", False, False),
        (
            f"{OUTPUT_DIR}/iteration5/terminal-C.csv",
            "../iteration4/terminal-C.csv",
            False,
            False,
        ),
        (
            f"{OUTPUT_DIR}/iteration5/terminal-C.csv",
            "../iteration4/terminal-C.csv",
            True,
            True,
        ),
    ],
)
def test_a_file_replaced_by_a_link_never_hides_a_pass(
    tmp_path, relative, same, declare, refused
):
    """A tool that saves space makes such links; Palace has links of its own, so the run is refused or the same."""
    run = prepared_run(tmp_path, declare=declare)
    assert run_script(run) == 0, run.log
    result = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    before = result.write_summary(tmp_path / "before.json").read_bytes()
    file, after = run.root / relative, tmp_path / "after.json"
    if same == "same":
        shutil.copyfile(file, file.with_name(same))
    assert (file.parent / same).read_bytes() == file.read_bytes()
    file.unlink()
    file.symlink_to(same)
    if refused:
        with pytest.raises(ValueError, match="results/palace"):
            result.write_summary(after)
        assert not after.exists()
    else:
        assert result.write_summary(after).read_bytes() == before


def test_a_link_that_hides_the_last_pass_of_a_failed_run_is_refused(tmp_path):
    """Passes 4 and 5 have the same matrix.  Palace leaves such links during a solve; the runner recorded pass 5."""
    run = prepared_run(tmp_path, fail_after=5)
    assert run_script(run) == 2
    assert len(summary_of(run, tmp_path)["convergence"]["passes"]) == 5
    table = run.root / output_table("terminal-C")
    same = table.parent / "iteration4" / table.name
    assert table.read_bytes() == same.read_bytes()
    table.unlink()
    table.symlink_to(same.relative_to(table.parent))
    with pytest.raises(ValueError, match="recorded .*pass 5, read .*pass 4"):
        write_result_summary(
            run.root, tmp_path / "after.json", expected_handoff_id=run.handoff_id
        )
    assert not (tmp_path / "after.json").exists()


def test_a_table_added_to_a_returned_pass_is_not_read(tmp_path):
    """Pass 1 returned no error indicator; one brought in from another run would let a criterion hold."""
    run = prepared_run(tmp_path, fail_after=2)
    table = "error-indicators.csv"
    (tmp_path / "solve" / "pass1" / table).rename(tmp_path / table)
    assert run_script(run) == 2
    before = summary_of(run, tmp_path)
    shutil.copyfile(tmp_path / table, run.root / OUTPUT_DIR / "iteration1" / table)
    (tmp_path / "summary.json").unlink()
    assert summary_of(run, tmp_path) == before
    indicator = before["convergence"]["passes"][0]["tracked"][-1]
    assert indicator["holds"] is False
    assert indicator["values"][0]["value"] is None


def test_a_table_of_the_user_s_own_leaves_the_passes_as_they_are(completed, tmp_path):
    """The receipt does not have it.  One with only a header is how a solve under way looks, which is refused."""
    result = resolve_palace_result(
        completed.root, expected_handoff_id=completed.handoff_id
    )
    result.write_summary(tmp_path / "before.json")
    own = completed.root / OUTPUT_DIR / "unrelated.csv"
    own.write_text("my notes\n1\n", encoding="utf-8")
    try:
        result.write_summary(tmp_path / "after.json")
    finally:
        own.unlink()
    assert (tmp_path / "after.json").read_bytes() == (
        tmp_path / "before.json"
    ).read_bytes()
    passes = json.loads((tmp_path / "after.json").read_text())["convergence"]["passes"]
    assert [item["number"] for item in passes] == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize(
    ("relative", "named"),
    [
        (f"{OUTPUT_DIR}/iteration2/palace.json", "iteration2/palace.json"),
        ("logs/palace-manual.log", "palace-manual.log"),
        (RETURNED_RECEIPT, "receipt"),
    ],
)
@pytest.mark.parametrize("change", ["changed", "removed"])
def test_a_file_that_changed_after_the_run_was_read_is_refused(
    completed, tmp_path, relative, named, change
):
    """The result was read before the change; its summary reads the folder again and does not mix the two."""
    result = resolve_palace_result(
        completed.root, expected_handoff_id=completed.handoff_id
    )
    path = completed.root / relative
    original = path.read_bytes()
    if change == "removed":
        path.unlink()
    else:
        path.write_bytes(original.replace(b"1", b"2"))
    try:
        with pytest.raises((FileNotFoundError, ValueError), match=named):
            result.write_summary(tmp_path / "s.json")
    finally:
        path.write_bytes(original)
    assert list(tmp_path.iterdir()) == []
    result.write_summary(tmp_path / "s.json")


def test_the_result_of_a_run_that_was_repeated_in_its_folder_is_refused(tmp_path):
    """The handoff is the same one and the folder is whole, but its numbers are of the second run."""
    run = prepared_run(tmp_path, declare=False)
    assert run_script(run) == 0, run.log
    first = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    assert run_script(run) == 0, run.log
    second = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    with pytest.raises(ValueError, match="another run than the one"):
        first.write_summary(tmp_path / "s.json")
    second.write_summary(tmp_path / "s.json")


def test_another_handoff_s_folder_is_refused(failed, tmp_path):
    """The id is the caller's note, not the folder's own word."""
    with pytest.raises(ValueError, match="handoff"):
        write_result_summary(
            failed.root, tmp_path / "s.json", expected_handoff_id="0" * 64
        )


def test_a_pass_the_receipt_does_not_record_is_not_listed(failed, tmp_path):
    """A pass folder put into the results of a failed run is not one of its passes."""
    results = failed.root / OUTPUT_DIR
    added = results / "iteration3"
    added.mkdir()
    payload = json.loads((results / "iteration1" / "palace.json").read_text())
    payload["Problem"]["Iteration"] = 3
    (added / "palace.json").write_text(json.dumps(payload), encoding="utf-8")
    try:
        passes = summary_of(failed, tmp_path)["convergence"]["passes"]
    finally:
        (added / "palace.json").unlink()
        added.rmdir()
    assert [item["number"] for item in passes] == [1, 2]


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
