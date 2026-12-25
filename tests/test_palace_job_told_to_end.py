"""A Slurm job that was told to end: what Palace writes after the receipt, and a log that does not tell why it ended.

The reading of such a run is in ``test_palace_unfinished_run``, whose jobs these are.
"""

from __future__ import annotations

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
    tmp_path: Path, launcher: str, *, declare: bool, in_pass_3: bool
) -> SimpleNamespace:
    """A job whose Palace goes on for three seconds after its launcher has ended, and then still writes.

    What it writes is the tables of pass 3, or with ``in_pass_3`` the ``palace.json`` for the mesh after pass 3, which
    was whole at the top level when the receipt was written.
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
        for group in {process.pid, *map(os.getpgid, pids.values())}:
            os.killpg(group, signal.SIGTERM)
        assert process.wait(timeout=30) != 0
        run.receipt = (run.root / RETURNED_RECEIPT).read_bytes()
        assert alive(pids["solver"])
        assert not wait_until_gone({"solver": pids["solver"]})
    finally:
        end_left_over({**pids, "script": process.pid})
    assert log.read_text().endswith("Palace has ended\n")
    assert (run.root / RETURNED_RECEIPT).read_bytes() == run.receipt
    return run


@pytest.mark.parametrize("in_pass_3", [False, True])
@pytest.mark.parametrize(
    ("launcher", "declare"), [(_CHILD, False), (_ELSEWHERE, False), (_ELSEWHERE, True)]
)
def test_what_palace_writes_after_the_receipt_does_not_cost_the_passes_before(
    tmp_path, launcher, declare, in_pass_3
):
    """The receipt is there while Palace still ends, once, and the passes in folders of their own are read by it."""
    run = _palace_ends_after_its_receipt(
        tmp_path, launcher, declare=declare, in_pass_3=in_pass_3
    )
    unfinished = read(run)
    assert (unfinished.finished_passes, unfinished.stopped_by) == ((1, 2), "time_limit")
    es = unfinished.electrostatic_result(palace_iteration=2)
    assert es.capacitance["pad", "pad"] == pytest.approx(SETTLES_AT_4[1][0] * 1e-15)
    summary = summary_of(run, tmp_path)
    assert summary["convergence"]["stop_reason"] == "time_limit"
    assert summary["last_finished_pass"]["number"] == 2
    assert inspect_run_trustworthiness(run.root).failure.category == "time_limit"


def test_a_file_that_palace_no_longer_writes_has_to_be_as_recorded(tmp_path):
    """A file of a pass before, and what the log held already, may not change after the receipt."""
    run = _palace_ends_after_its_receipt(
        tmp_path, _CHILD, declare=False, in_pass_3=False
    )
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


_CUT_OFF = TIME_LIMIT.removesuffix("MIT ***")


@pytest.mark.parametrize("lines", [(), (_CUT_OFF,)])
@pytest.mark.parametrize("exit_code", [0, 1])
def test_a_job_whose_log_does_not_say_why_it_ended(tmp_path, exit_code, lines):
    """Slurm's line was lost, or its end: the passes are read, and neither of the two reasons is given, nor an error of Palace."""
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
