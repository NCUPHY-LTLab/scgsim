"""A Slurm job that was told to end: when its receipt is written, and what is said when its log does not tell why.

The reading of such a run is in ``test_palace_unfinished_run``, whose jobs these are.
"""

from __future__ import annotations

import os
import signal
import sys

import pytest
from palace_result_summary_support import summary_of
from palace_stand_in_solver import alive, read_pids
from palace_stop_support import SETTLES_AT_4, change_a_program, start_script
from test_palace_unfinished_run import (
    TIME_LIMIT,
    ended_by_slurm,
    read,
    schedule_change,
    slurm_ends,
    slurm_run,
)

from scgsim.contracts.palace_run_folder import RETURNED_RECEIPT, read_json
from scgsim.palace.run import returned_receipt

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)

_LAUNCHER_THAT_STAYS = '#!/bin/sh\n"$@"\nexit $?\n'
"""A launcher of the user's own that starts Palace as a child: SIGTERM ends it at once, and Palace a moment later."""


def test_the_receipt_waits_for_a_palace_whose_launcher_has_ended(tmp_path):
    """Palace writes the tables of pass 3 while it ends, a second after its launcher: the receipt has them as they are."""
    run = slurm_run(tmp_path, shutdown_s=1.0)
    (tmp_path / "bin" / "srun").write_text(_LAUNCHER_THAT_STAYS, encoding="utf-8")
    schedule_change(tmp_path, next_tables=str(tmp_path / "solve" / "pass3"))
    process = start_script(run)
    solver = read_pids(run.pids_path)["solver"]
    slurm_ends(run, process, TIME_LIMIT)
    assert (tmp_path / "launcher_ended").is_file()
    assert not alive(solver)
    unfinished = read(run)
    assert (unfinished.finished_passes, unfinished.stopped_by) == ((1, 2), "time_limit")
    es = unfinished.electrostatic_result(palace_iteration=2)
    assert es.capacitance["pad", "pad"] == pytest.approx(SETTLES_AT_4[1][0] * 1e-15)


def test_the_receipt_does_not_wait_for_ever(tmp_path, monkeypatch):
    """The user's launcher leaves a process running that ignores SIGTERM: the receipt is written all the same."""
    wait = "\n_SOLVER_END_WAIT_S = "
    change_a_program(monkeypatch, returned_receipt, f"{wait}15.0\n", f"{wait}1.0\n")
    run = slurm_run(tmp_path)
    left = tmp_path / "left"
    (tmp_path / "bin" / "srun").write_text(
        "#!/bin/sh\n"
        f'if [ ! -e "{left}" ]; then (trap "" TERM; exec sleep 60) & echo $! > "{left}"; fi\n'
        'exec "$@"\n',
        encoding="utf-8",
    )
    process = start_script(run)
    try:
        slurm_ends(run, process, TIME_LIMIT)
    finally:
        os.kill(int(left.read_text()), signal.SIGKILL)
    assert "still run 1 s after the job was told to end" in run.log
    assert read(run).finished_passes == (1, 2)


@pytest.mark.parametrize("exit_code", [0, 1])
def test_a_job_whose_log_does_not_say_why_it_ended(tmp_path, exit_code):
    """Slurm's line was lost: the passes are read, and neither of the two reasons is given, nor an error of Palace."""
    run = slurm_run(tmp_path)
    schedule_change(tmp_path, told_to_end_exit=exit_code)
    ended_by_slurm(run)
    assert read_json(run.root / RETURNED_RECEIPT)["ending"] == "job_terminated"
    unfinished = read(run)
    assert (unfinished.finished_passes, unfinished.stopped_by) == ((1, 2), "unknown")
    summary = summary_of(run, tmp_path)
    assert summary["convergence"]["stop_reason"] == "reason_not_recorded"
    assert summary["last_finished_pass"]["number"] == 2
    failure = summary["run"]["failure"]
    assert (failure["cause"], failure["exit_code"]) == ("unknown", exit_code or None)
    assert "does not say whether" in failure["explanation"]
