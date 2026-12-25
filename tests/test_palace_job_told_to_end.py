"""A Slurm job that was told to end: when its receipt is written, and what is said when its log does not tell why.

The reading of such a run is in ``test_palace_unfinished_run``, whose jobs these are.
"""

from __future__ import annotations

import os
import signal
import sys
from pathlib import Path

import pytest
from palace_result_summary_support import summary_of
from palace_stand_in_solver import alive, read_pids
from palace_stop_support import (
    SETTLES_AT_4,
    change_a_program,
    start_script,
    wait_for,
)
from test_palace_unfinished_run import (
    TIME_LIMIT,
    ended_by_slurm,
    read,
    schedule_change,
    slurm_ends,
    slurm_run,
)

from scgsim.contracts.palace_run_folder import OUTPUT_DIR, RETURNED_RECEIPT, read_json
from scgsim.palace.run import returned_receipt

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)

_CHILD = '"$@"\nexit $?'
_CHILD_IN_ITS_OWN_SESSION = 'setsid "$@" &\nwait $!'


def _launch_with(tmp_path: Path, script: str) -> None:
    """Give the job a launcher of the user's own, a shell script: SIGTERM ends it at once, and its Palace later."""
    (tmp_path / "bin" / "srun").write_text(f"#!/bin/sh\n{script}\n", encoding="utf-8")


def _shorten_the_wait(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    """Prepare runs whose recorder waits ``seconds`` and not 15 before it writes a first receipt."""
    wait = "\n_RECEIPT_WAIT_S = "
    change_a_program(
        monkeypatch, returned_receipt, f"{wait}15.0\n", f"{wait}{seconds}\n"
    )


@pytest.mark.parametrize("launcher", [_CHILD, _CHILD_IN_ITS_OWN_SESSION])
@pytest.mark.parametrize("wait_s", [15.0, 0.2])
def test_the_receipt_waits_for_a_palace_whose_launcher_has_ended(
    tmp_path, monkeypatch, launcher, wait_s
):
    """Palace writes the tables of pass 3 a second after its launcher ended: the receipt has them as they are then.

    When that is longer than the first wait, a receipt is written before it too, and then again.
    """
    _shorten_the_wait(monkeypatch, wait_s)
    run = slurm_run(tmp_path, shutdown_s=1.0)
    _launch_with(tmp_path, launcher)
    schedule_change(tmp_path, next_tables=str(tmp_path / "solve" / "pass3"))
    process = start_script(run)
    solver = read_pids(run.pids_path)["solver"]
    slurm_ends(run, process, TIME_LIMIT)
    assert (tmp_path / "launcher_ended").is_file()
    assert not alive(solver)
    assert ("the receipt is written now, and again" in run.log) == (wait_s < 1)
    unfinished = read(run)
    assert (unfinished.finished_passes, unfinished.stopped_by) == ((1, 2), "time_limit")
    es = unfinished.electrostatic_result(palace_iteration=2)
    assert es.capacitance["pad", "pad"] == pytest.approx(SETTLES_AT_4[1][0] * 1e-15)


def test_a_process_that_does_not_end_does_not_cost_the_receipt(tmp_path, monkeypatch):
    """The user's launcher leaves a process that ignores SIGTERM: the receipt is there before Slurm kills the job."""
    _shorten_the_wait(monkeypatch, 0.2)
    run = slurm_run(tmp_path)
    left = tmp_path / "left"
    _launch_with(
        tmp_path,
        f'if [ ! -e "{left}" ]; then (trap "" TERM; exec sleep 60) & echo $! > "{left}"; fi\n'
        'exec "$@"',
    )
    process = start_script(run)
    pids = read_pids(run.pids_path)
    wait_for(run.root / OUTPUT_DIR / "iteration2/palace.json")
    os.killpg(process.pid, signal.SIGTERM)
    wait_for(run.root / RETURNED_RECEIPT)
    assert alive(int(left.read_text())) and not alive(pids["solver"])
    os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=20)
    assert read(run).finished_passes == (1, 2)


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
