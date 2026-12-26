"""A run folder takes one run at a time: its script refuses to start while another run of the folder is going on.

The scripts are those ``prepare_handoff()`` writes and run for real, with the stand-in Palace of
``palace_stand_in_solver``.  The locks are the file system's own, except where a test lets one fail.  No solver runs.
"""

from __future__ import annotations

import errno
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest
from palace_stand_in_solver import alive, end_left_over, read_pids
from palace_stop_support import (
    LONG_S,
    log_name,
    prepared_run,
    runner_processes_left,
    start_script,
    wait_for,
)

from scgsim.contracts.palace_run_folder import (
    HANDOFF_METADATA,
    LOGS_DIR,
    NODE_CHECK_PROBES,
    NODE_CHECK_RECORD,
    OUTPUT_DIR,
    RESOURCE_RECORD,
    RUN_LOCK,
    read_json,
    solver_log,
)

fcntl = pytest.importorskip("fcntl", reason="Windows runs no run script")
pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the stand-in solver reads /proc, and the Bash of macOS cannot hold the lock",
)


def content_of(run) -> dict[str, tuple[int, bytes | None]]:
    """Each folder and file of the run folder but the logs, with when it changed and what a file holds."""
    return {
        path.relative_to(run.root).as_posix(): (
            path.stat().st_mtime_ns,
            path.read_bytes() if path.is_file() else None,
        )
        for path in run.root.rglob("*")
        if run.root / LOGS_DIR not in (path, path.parent)
    }


def run_once_more(
    run, before_it: str = ":", *, output: Path | None = None, errors: Path | None = None
) -> subprocess.CompletedProcess:
    """Run the script as another job of the folder, after the shell command ``before_it``.

    Slurm sends what it writes into the log of the run folder, or into the files ``output`` and ``errors``; a
    ``direct-local`` script writes to the terminal.  The ``stderr`` of the returned process is what the file or terminal
    that its errors go to got from it.
    """
    terminal = run.root.parent / "terminal.txt"
    log = run.root / solver_log("4243") if "slurm" in run.profile else terminal
    with (output or log).open("ab") as written, (errors or log).open("ab") as said:
        before = said.tell()
        done = subprocess.run(
            ["bash", "-c", f'{before_it}; exec bash "$0"', str(run.plan.script_path)],
            env={
                **os.environ,
                "PATH": f"{run.python}{os.pathsep}{os.environ['PATH']}",
                "SLURM_SUBMIT_DIR": str(run.root),
                "SLURM_JOB_ID": "4243",
            },
            stdout=written,
            stderr=said,
            check=False,
            timeout=60,
        )
        done.stderr = Path(said.name).read_bytes()[before:].decode()
        return done


def wait_for_the_second_solve(run, timeout_s: float = 20.0) -> None:
    """Wait until the first pass is written whole: the stand-in says so as it starts the next solve, and pauses."""
    log = run.root / log_name(run)
    deadline = time.monotonic() + timeout_s
    while not log.exists() or "solve/estimate iteration 2..." not in log.read_text():
        assert time.monotonic() < deadline, "the second solve did not start"
        time.sleep(0.05)


def kill(run, process: subprocess.Popen) -> None:
    """End the script and every process it started at once, as Slurm ends a job past its limit."""
    os.killpg(process.pid, signal.SIGKILL)
    process.wait()
    end_left_over(read_pids(run.pids_path))
    run.pids_path.unlink()
    # The guard of a declared run holds the lock until it has seen the solver end.
    assert not runner_processes_left(run)


@pytest.mark.parametrize("profile", ["direct-local", "slurm-single-node"])
def test_a_second_run_of_the_folder_is_refused_until_the_first_is_gone(
    tmp_path, profile
):
    """The first run is solving: the second changes nothing and starts nothing.  Killed, the first leaves no lock.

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
        wait_for_the_second_solve(run)
        before = content_of(run)
        second = run_once_more(run)
        assert second.returncode == 2
        assert "another run" in second.stderr and str(run.root) in second.stderr
        assert content_of(run) == before
        assert first.poll() is None
    finally:
        kill(run, first)
    again = start_script(run)
    try:
        wait_for(run.pids_path)
    finally:
        kill(run, again)


@pytest.mark.parametrize("stale_log", [False, True])
@pytest.mark.parametrize(
    "elsewhere", [("output",), ("errors",), ("output", "errors")], ids="+".join
)
def test_a_job_whose_output_goes_elsewhere_starts_no_palace(
    tmp_path, elsewhere, stale_log
):
    """``sbatch`` with ``--output``, ``--error`` or ``--chdir``: the log lacks what Palace or Slurm says at the end.

    One of an earlier job could be read in its place.
    """
    run = prepared_run(tmp_path, profile="slurm-single-node", node_check=False)
    table = run.root / OUTPUT_DIR / "terminal-C.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text("of the run before")
    log = run.root / solver_log("4243")
    if stale_log:
        log.write_text("of the run before")
    before = content_of(run)
    done = run_once_more(run, **dict.fromkeys(elsewhere, tmp_path / "elsewhere.log"))
    assert done.returncode == 2
    assert "do not both go into logs/palace-4243.log" in done.stderr
    assert content_of(run) == before
    if len(elsewhere) == 2:
        assert log.exists() is stale_log
    assert not run.pids_path.exists()


def test_the_folder_of_the_run_may_be_given_to_slurm(tmp_path):
    """The log is then where the script looks for it, as without the option."""
    run = prepared_run(tmp_path)
    plan = run.sim.prepare_handoff(
        profile="slurm-single-node",
        executable="palace",
        resources={
            "nodes": 1,
            "ntasks": 1,
            "cpus_per_task": 1,
            "chdir": str(run.root),
        },
    )
    assert f"#SBATCH --chdir={run.root}\n" in plan.script_path.read_text("utf-8")


def test_a_run_is_refused_while_the_solver_of_a_killed_one_is_still_ending(tmp_path):
    """The script and its runner are gone at once; the solver, told to end by the runner's guard, takes its time."""
    run = prepared_run(
        tmp_path, solve_s=[0.05, LONG_S, 0.05, 0.05, 0.05, 0.05], shutdown_s=3.0
    )
    first = start_script(run)
    wait_for_the_second_solve(run)
    os.killpg(first.pid, signal.SIGKILL)
    first.wait()
    before = content_of(run)
    refused = run_once_more(run)
    solver_was_ending = alive(read_pids(run.pids_path)["solver"])
    assert (refused.returncode, solver_was_ending) == (2, True), refused.stderr
    assert content_of(run) == before
    wait_for(run.pids_path.with_name("launcher_ended"))
    assert not runner_processes_left(run)
    # What the wait below looks for must be the new run's.
    run.pids_path.unlink()
    (run.root / log_name(run)).unlink()
    again = start_script(run)
    try:
        wait_for_the_second_solve(run)
    finally:
        kill(run, again)


def test_a_second_run_makes_no_folder_the_first_has_just_removed(tmp_path):
    """The first run is between removing the old results and making their folder again."""
    run = prepared_run(tmp_path)
    with (run.root / RUN_LOCK).open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        shutil.rmtree(run.root / "results")
        before = content_of(run)
        assert run_once_more(run).returncode == 2
        assert content_of(run) == before


def test_a_run_has_the_lock_where_few_files_may_be_open(tmp_path):
    """Bash picks a descriptor within the limit."""
    completed = run_once_more(prepared_run(tmp_path), "ulimit -Sn 128")
    assert completed.returncode == 0, completed.stderr
    assert "cannot hold a lock" not in completed.stderr


def test_a_run_whose_bash_can_pick_no_descriptor_is_not_refused_for_it(tmp_path):
    """So it is before Bash 4.1, and here with ten open files: the run says that it has no lock and goes on.

    How far it comes under this limit is up to the programs it starts: ``/bin/sh`` runs no script file, for example.
    """
    run = prepared_run(tmp_path)
    (run.python / "python3").write_text(
        f"#!{sys.executable} -IS\n"
        "import os, sys\n"
        "os.execv(sys.executable, [sys.executable, '-I', '-S', *sys.argv[1:]])\n"
    )
    completed = run_once_more(run, "ulimit -Sn 10")
    assert "cannot hold a lock" in completed.stderr
    assert RUN_LOCK not in completed.stderr


def test_a_python3_that_starts_another_one_takes_the_lock_too(tmp_path):
    """Such a launcher closes the files it was given, except the standard ones."""
    run = prepared_run(tmp_path)
    (run.python / "python3").write_text(
        f"#!{sys.executable} -IS\n"
        "import subprocess, sys\n"
        "command = [sys.executable, '-I', '-S', *sys.argv[1:]]\n"
        "sys.exit(subprocess.call(command))\n"
    )
    completed = run_once_more(run)
    assert completed.returncode == 0, completed.stderr
    assert "cannot hold a lock" not in completed.stderr
    with (run.root / RUN_LOCK).open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert run_once_more(run).returncode == 2


@pytest.mark.parametrize("options", ["", "posix"])
def test_a_run_folder_whose_lock_cannot_be_written_is_refused(tmp_path, options):
    """Without the lock the script could not tell whether another run is going on, so it starts nothing.

    In its POSIX mode, which the environment can set, Bash would end at the failure with a code of its own.
    """
    run = prepared_run(tmp_path)
    (run.root / RUN_LOCK).mkdir()
    refused = run_once_more(run, f'exec env SHELLOPTS={options} bash "$0"')
    assert refused.returncode == 2
    assert f"cannot write {RUN_LOCK}" in refused.stderr
    assert not run.pids_path.exists()


@pytest.mark.parametrize(
    ("call", "error", "exit_code", "said"),
    [
        ("fcntl.flock", errno.ENOSYS, 0, "the file system has no locks"),
        ("fcntl.flock", errno.ENOLCK, 0, "the file system has no locks"),
        ("fcntl.flock", errno.EIO, 2, "could not be locked"),
        ("fcntl.flock", errno.EBADF, 2, "could not be locked"),
        ("os.stat", errno.ESTALE, 2, "could not be locked"),
        ("os.stat", errno.ENOENT, 2, "could not be locked"),
        ("os.stat", errno.EOPNOTSUPP, 2, "could not be locked"),
        ("os.fstat", errno.EIO, 2, "could not be locked"),
    ],
)
def test_only_a_file_system_without_locks_lets_a_run_go_on_without_one(
    tmp_path, call, error, exit_code, said
):
    """Any other failure may hide a run that is going on, so nothing is removed or started."""
    run = prepared_run(tmp_path)
    python = run.python / "python3"
    failing = (
        "import fcntl, os, runpy, sys\n"
        f"real = {call}\n"
        "def fails(file, *rest, **options):\n"
        f"    if file == 0 or str(file).endswith('{RUN_LOCK}'):\n"
        f"        raise OSError({error}, 'the call failed')\n"
        "    return real(file, *rest, **options)\n"
        f"{call} = fails\n"
        "sys.argv = sys.argv[1:]\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
    )
    (tmp_path / "failing.py").write_text(failing)
    python.write_text(
        "#!/bin/sh\n"
        f'[ "$2" = check-record-and-inputs ] && set -- "{tmp_path / "failing.py"}" "$@"\n'
        f'exec "{sys.executable}" -I -S "$@"\n'
    )
    earlier = run.root / "results/palace/earlier.csv"
    earlier.write_text("m")
    completed = run_once_more(run)
    assert completed.returncode == exit_code, completed.stderr
    assert said in completed.stderr
    started = exit_code == 0
    assert run.pids_path.exists() == started
    assert earlier.exists() == (not started)


@pytest.mark.skipif(os.geteuid() == 0, reason="root removes every file")
def test_measurements_of_an_earlier_job_that_cannot_be_removed_are_not_judged(tmp_path):
    """Its complete and healthy set would pass the check of a job whose own ranks never started."""
    run = prepared_run(tmp_path, profile="slurm-single-node", node_check=True)
    probes = run.root / NODE_CHECK_PROBES
    probes.mkdir()
    (probes / "node0-1.json").write_text("{}")
    probes.chmod(0o555)
    try:
        refused = run_once_more(run)
    finally:
        probes.chmod(0o755)
    assert refused.returncode == 2
    assert "could not be removed" in refused.stderr
    assert not run.pids_path.exists()
    assert not (run.root / NODE_CHECK_RECORD).exists()


@pytest.mark.parametrize("left_there", ["file", "folder"])
def test_a_folder_prepared_again_after_a_run_does_not_pack_its_lock(
    tmp_path, left_there
):
    """The archive would carry it, with its owner and mode, to where another run makes its own file."""
    run = prepared_run(tmp_path)
    lock = run.root / RUN_LOCK
    if left_there == "file":
        lock.touch(mode=0o600)
    else:
        lock.mkdir()
        (lock / "leftover.txt").touch()
    again = run.sim.prepare_handoff(
        profile="direct-local",
        executable=str(tmp_path / "bin" / "palace"),
        resources={"processes": 1, "threads": 1},
    )
    with tarfile.open(again.archive_path) as archive:
        packed = archive.getnames()
    manifest = read_json(again.manifest_path)
    listed = [entry["path"] for entry in manifest["members"]]
    assert not [name for name in (*packed, *listed) if RUN_LOCK in name]
    assert manifest["archive_members_excluded"] == [RESOURCE_RECORD, RUN_LOCK]
    assert lock.exists()
