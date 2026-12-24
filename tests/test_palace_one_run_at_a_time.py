"""A run folder takes one run at a time: its script refuses to start while another run of the folder is going on.

The scripts are those ``prepare_handoff()`` writes and run for real, with the stand-in Palace of
``palace_stand_in_solver``; ``flock`` is the computer's own unless a test replaces it.  No solver runs.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys

import pytest
from palace_stand_in_solver import end_left_over, read_pids
from palace_stop_support import (
    LONG_S,
    prepared_run,
    run_script,
    start_script,
    wait_for,
)

from scgsim.contracts.palace_run_folder import HANDOFF_METADATA, LOGS_DIR, RUN_LOCK

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="flock, which holds the run folder, comes with Linux",
)


def files_of(run) -> dict[str, tuple[int, bytes]]:
    """Each file of the run folder but the logs, with when it was written and what it holds."""
    return {
        path.relative_to(run.root).as_posix(): (
            path.stat().st_mtime_ns,
            path.read_bytes(),
        )
        for path in run.root.rglob("*")
        if path.is_file() and path.parent != run.root / LOGS_DIR
    }


def kill(run, process: subprocess.Popen) -> None:
    """End the script and every process it started at once, as Slurm ends a job past its limit."""
    os.killpg(process.pid, signal.SIGKILL)
    process.wait()
    end_left_over(read_pids(run.pids_path))
    run.pids_path.unlink()


@pytest.mark.parametrize("profile", ["direct-local", "slurm-single-node"])
def test_a_second_run_of_the_folder_is_refused_until_the_first_is_gone(
    tmp_path, profile
):
    """The first run is solving: the second changes no file and starts nothing.  Killed, the first leaves no lock.

    The handoff's record is read-only, as after a copy that keeps it so: the lock does not need to write it.
    """
    run = prepared_run(
        tmp_path,
        profile=profile,
        node_check=False,
        solve_s=[0.05, LONG_S, 0.05, 0.05, 0.05, 0.05],
    )
    (run.root / HANDOFF_METADATA).chmod(0o444)
    first = start_script(run)
    try:
        wait_for(run.root / "results/palace/iteration1/terminal-C.csv")
        before = files_of(run)
        second = subprocess.run(
            ["bash", str(run.plan.script_path)],
            env={
                **os.environ,
                "PATH": f"{run.python}{os.pathsep}{os.environ['PATH']}",
                "SLURM_SUBMIT_DIR": str(run.root),
                "SLURM_JOB_ID": "4243",
            },
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert second.returncode == 2
        assert "another run" in second.stderr and str(run.root) in second.stderr
        assert files_of(run) == before
        assert first.poll() is None
    finally:
        kill(run, first)
    again = start_script(run)
    try:
        wait_for(run.pids_path)
    finally:
        kill(run, again)


def test_a_run_folder_whose_lock_cannot_be_written_is_refused(tmp_path):
    """Without the lock the script could not tell whether another run is going on, so it starts nothing."""
    run = prepared_run(tmp_path, profile="slurm-single-node", node_check=False)
    (run.root / RUN_LOCK).mkdir()
    assert run_script(run) == 2
    assert f"cannot write {RUN_LOCK}" in run.log
    assert not run.pids_path.exists()


def test_a_run_says_that_it_has_no_lock_and_goes_on_where_there_are_none(tmp_path):
    """``flock`` fails there with a code of its own, which does not say that another run is going on."""
    run = prepared_run(tmp_path, profile="slurm-single-node", node_check=False)
    flock = run.python / "flock"
    flock.write_text("#!/bin/sh\nexit 65\n")
    flock.chmod(0o755)
    assert run_script(run) == 0, run.log
    assert "has no flock, so another run of" in run.log
