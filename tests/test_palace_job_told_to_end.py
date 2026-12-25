"""A Slurm job that was told to end: what Palace writes after the receipt, and a log that does not tell why it ended.

The reading of such a run is in ``test_palace_unfinished_run``, whose jobs these are.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from palace_result_summary_support import summary_of
from palace_stand_in_solver import alive, end_left_over, read_pids, wait_until_gone
from palace_stop_support import (
    LONG_S,
    SETTLES_AT_4,
    log_name,
    rewrite_json,
    start_script,
    wait_for,
)
from test_palace_unfinished_run import (
    CANCELLED,
    OUT_OF_MEMORY,
    TIME_LIMIT,
    ended_by_slurm,
    read,
    sampling_log,
    schedule_change,
    slurm_run,
)

from scgsim.contracts.palace_run_folder import OUTPUT_DIR, RETURNED_RECEIPT, read_json
from scgsim.palace import inspect_run_trustworthiness

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="the stand-in solver reads /proc"
)

_CHILD = '"$@"\nexit $?'
"""A launcher that is a shell script: SIGTERM ends it at once, and its Palace later."""
_ELSEWHERE = 'setsid "$@" &\nwait $!'
"""One whose Palace neither the run script nor the convergence runner sees, as when it runs on another node."""


def _wait_for_pass_3(log: Path) -> None:
    """Wait until the third pass is solved, which its line in the ``log`` says."""
    deadline = time.monotonic() + 20.0
    while log.read_text().count("Indicator norm") < 3:
        assert time.monotonic() < deadline, "pass 3 was not solved"
        time.sleep(0.05)


def _palace_ends_after_its_receipt(
    tmp_path: Path,
    launcher: str,
    *,
    declare: bool = False,
    in_pass_3: bool = False,
    script_told: bool = True,
) -> SimpleNamespace:
    """A job whose Palace goes on for three seconds after its launcher has ended, and then still writes.

    What it writes is the tables of pass 3, or with ``in_pass_3`` the ``palace.json`` for the mesh after pass 3, which
    was whole at the top level when the receipt was written.  Without ``script_told`` the launcher and Palace get their
    SIGTERM so early that the launcher has ended before the script, or the convergence runner, gets one.
    """
    run = slurm_run(tmp_path, declare=declare, shutdown_s=3.0)
    (tmp_path / "bin" / "srun").write_text(f"#!/bin/sh\n{launcher}\n")
    late = {"next_tables": str(tmp_path / "solve" / "pass3")}
    if in_pass_3:
        late = {"cut_short": ["palace.json"]}

        def stay_in_pass_3(schedule: dict) -> None:
            schedule["passes"][1]["refine_s"] = 0.05
            schedule["passes"][2]["archive_s"] = LONG_S

        rewrite_json(tmp_path / "bin" / "palace.json", stay_in_pass_3)
    schedule_change(tmp_path, last_words="Palace has ended\n", **late)

    process = start_script(run)
    pids = read_pids(run.pids_path)
    log = run.root / log_name(run)
    try:
        wait_for(run.root / OUTPUT_DIR / "iteration2/palace.json")
        if in_pass_3:
            _wait_for_pass_3(log)
        with log.open("a", encoding="utf-8") as lines:
            lines.write(f"{TIME_LIMIT}\n")
        if script_told:
            for group in {process.pid, *map(os.getpgid, pids.values())}:
                os.killpg(group, signal.SIGTERM)
        else:
            os.kill(pids["runner"], signal.SIGTERM)  # the launcher, Palace's parent
            os.kill(pids["solver"], signal.SIGTERM)
        assert process.wait(timeout=30) != 0
        run.receipt = (run.root / RETURNED_RECEIPT).read_bytes()
        assert alive(pids["solver"])
        assert not wait_until_gone({"solver": pids["solver"]})
    finally:
        end_left_over({**pids, "script": process.pid})
    assert log.read_text().endswith("Palace has ended\n")
    assert (run.root / RETURNED_RECEIPT).read_bytes() == run.receipt
    return run


@pytest.mark.parametrize(
    ("launcher", "options"),
    [
        (_CHILD, {}),
        (_CHILD, {"in_pass_3": True}),
        (_CHILD, {"script_told": False}),
        (_ELSEWHERE, {}),
        (_ELSEWHERE, {"in_pass_3": True}),
        (_ELSEWHERE, {"declare": True}),
        (_ELSEWHERE, {"declare": True, "in_pass_3": True}),
        (_ELSEWHERE, {"declare": True, "script_told": False}),
    ],
)
def test_what_palace_writes_after_the_receipt_does_not_cost_the_passes_before(
    tmp_path, launcher, options
):
    """The receipt is there while Palace still ends, once, and the passes in folders of their own are read by it."""
    run = _palace_ends_after_its_receipt(tmp_path, launcher, **options)
    assert json.loads(run.receipt)["ending"] in ("job_terminated", "runner_terminated")
    unfinished = read(run)
    assert (unfinished.finished_passes, unfinished.stopped_by) == ((1, 2), "time_limit")
    es = unfinished.electrostatic_result(palace_iteration=2)
    assert es.capacitance["pad", "pad"] == pytest.approx(SETTLES_AT_4[1][0] * 1e-15)
    summary = summary_of(run, tmp_path)
    assert summary["convergence"]["stop_reason"] == "time_limit"
    assert summary["last_finished_pass"]["number"] == 2
    report = inspect_run_trustworthiness(run.root)
    assert report.failure.category == "time_limit"
    assert [item.source for item in report.passes] == ["iteration1", "iteration2"]
    assert report.selection.selected_source == "iteration2"
    assert report.selection.integrity == "receipt_bound"


def test_the_report_of_a_sweep_leaves_out_what_palace_wrote_after_the_receipt(tmp_path):
    """The tables of pass 3 came to the top level later, where ``palace.json`` is still that of pass 2."""
    run = ended_by_slurm(
        slurm_run(tmp_path, problem="Driven", declare=True), TIME_LIMIT
    )
    for table in (tmp_path / "solve" / "pass3").glob("*.csv"):
        late = run.root / OUTPUT_DIR / table.name
        late.unlink()
        late.write_bytes(table.read_bytes())
    report = inspect_run_trustworthiness(run.root)
    assert report.passes_recorded == 2
    folders = [run.root / OUTPUT_DIR / f"iteration{number}" for number in (1, 2)]
    assert [item.folder for item in report.convergence.passes] == folders
    assert not any(item.identity_problem for item in report.convergence.passes)


def test_a_file_that_palace_no_longer_writes_has_to_be_as_recorded(tmp_path):
    """A file of a pass before, and what the log held already, may not change after the receipt."""
    run = _palace_ends_after_its_receipt(tmp_path, _CHILD)
    table = run.root / OUTPUT_DIR / "iteration1/terminal-C.csv"
    for changed in (table, run.root / log_name(run)):
        whole = changed.read_bytes()
        changed.write_bytes(whole.replace(b"1", b"2", 1))
        with pytest.raises(ValueError, match="hash|changed after"):
            read(run)
        changed.write_bytes(whole)
    assert read(run).finished_passes == (1, 2)


def test_the_s_parameters_are_read_with_a_log_that_grew(tmp_path):
    """The adaptive sampling is read from what the log held when the receipt was written."""
    logs = [sampling_log("converged with")] * 2 + [""] * 4
    run = ended_by_slurm(
        slurm_run(tmp_path, problem="Driven", adaptive=True, logs=logs), TIME_LIMIT
    )
    with (run.root / log_name(run)).open("a", encoding="utf-8") as log:
        log.write(sampling_log("reached maximum"))
    driven = read(run).driven_result(palace_iteration=2)
    assert driven.adaptive_sampling[0].sampled_frequencies_hz == (2e9, 6e9, 4e9)


def test_what_a_log_got_after_the_receipt_is_not_read(tmp_path):
    """A program that goes on writing can make it long: what the receipt does not record costs no time."""
    run = ended_by_slurm(slurm_run(tmp_path), TIME_LIMIT)
    log, longer = run.root / log_name(run), 2**28
    os.truncate(log, log.stat().st_size + longer)
    before = _bytes_read()
    assert read(run).stopped_by == "time_limit"
    assert _bytes_read() - before < longer


def _bytes_read() -> int:
    """How many bytes this process has read so far, as Linux counts them."""
    return int(Path("/proc/self/io").read_text().split()[1])


_CUT_OFF = TIME_LIMIT.removesuffix("MIT ***")
_ANOTHER_JOB = CANCELLED.replace("JOB 4242", "JOB 99")


def test_the_line_of_another_job_does_not_say_why_this_one_ended(tmp_path):
    """A launcher of the user's own can bring what Slurm says of another job into this one's log."""
    out_of_memory = OUT_OF_MEMORY.replace("StepId=4242", "StepId=99")
    run = ended_by_slurm(slurm_run(tmp_path), out_of_memory, TIME_LIMIT, _ANOTHER_JOB)
    assert read(run).stopped_by == "time_limit"


@pytest.mark.parametrize("lines", [(), (_CUT_OFF,), (_ANOTHER_JOB,)])
@pytest.mark.parametrize("exit_code", [0, 1])
def test_a_job_whose_log_does_not_say_why_it_ended(tmp_path, exit_code, lines):
    """Slurm's line was lost, or its end, or is of another job: the passes are read, and neither of the two reasons is given, nor an error of Palace."""
    run = slurm_run(tmp_path)
    schedule_change(tmp_path, told_to_end_exit=exit_code)
    ended_by_slurm(run, *lines)
    assert read_json(run.root / RETURNED_RECEIPT)["ending"] == "job_terminated"
    unfinished = read(run)
    assert (unfinished.finished_passes, unfinished.stopped_by) == ((1, 2), "unknown")
    summary = summary_of(run, tmp_path)
    assert summary["convergence"]["stop_reason"] == "reason_not_recorded"
    assert summary["last_finished_pass"]["number"] == 2
    failure = summary["run"]["failure"]
    assert (failure["cause"], failure["exit_code"]) == ("unknown", exit_code or None)
    assert "does not say whether" in failure["explanation"]
