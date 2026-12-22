"""``bash <run folder>/run_palace.sbatch`` in a Slurm job that is already running, beside ``sbatch``.

The run folders, the convergence runner, the recorder and the script are the real ones; Palace is the stand-in of
``palace_stop_support`` and ``srun`` the one of ``palace_slurm_support``, a job with the CPUs each test gives it.
What only a real Slurm shows is not claimed: that its ``srun`` starts such a step, and on which CPUs.
"""

from __future__ import annotations

import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from palace_slurm_support import (
    JOB_ID,
    job_environment,
    launches,
    write_job,
)
from palace_stop_support import (
    LONG_S,
    finish_script,
    prepared_run,
    run_of,
    run_script,
    runner_processes_left,
    wait_for,
)

from scgsim.contracts.palace_job_allocation import job_problems, run_layout
from scgsim.contracts.palace_run_folder import (
    CONVERGENCE_DECISION,
    NODE_CHECK_SCRIPT,
    OUTPUT_DIR,
    RETURNED_RECEIPT,
    read_json,
    sha256,
    solver_log,
)
from scgsim.palace import resolve_palace_result
from scgsim.palace.results.inspection import failure_diagnosis

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the run script runs under bash on Linux",
)

LAYOUT_1 = ["--nodes=1", "--ntasks=1", "--cpus-per-task=1", "--mem=0"]
SMALL = {"nodes": 1, "ntasks": 4, "cpus_per_task": 2}
TWO_NODES = {"nodes": 2, "ntasks": 4, "cpus_per_task": 2, "mem": "8G"}


def handoff(run: SimpleNamespace, resources: dict, **options) -> SimpleNamespace:
    """``run`` prepared again for ``resources``, on the profile of their number of nodes."""
    profile = "slurm-single-node" if resources["nodes"] == 1 else "slurm-multi-node"
    plan = run.sim.prepare_handoff(
        profile=profile,
        executable=str(run.python / "palace"),
        resources=resources,
        **options,
    )
    return run_of(run, plan)


@pytest.fixture
def run(tmp_path) -> SimpleNamespace:
    """A run folder for one process of one CPU, with a Palace that solves its six passes at once."""
    return prepared_run(tmp_path, profile="slurm-single-node", declare=False)


def in_job(  # noqa: PLR0913 -- one start of a script, each fact of the job independent
    run: SimpleNamespace,
    cpus: list[int],
    *,
    command: list[str] | None = None,
    cwd: Path | None = None,
    busy: bool = False,
    environment: dict[str, str] | None = None,
    stdin: str = "",
    **variables: str,
) -> SimpleNamespace:
    """Start the run's script with ``bash`` in a job whose nodes have ``cpus``, and wait for its end.

    ``environment`` replaces the job's whole environment, ``variables`` add to it.
    """
    calls = write_job(run.python, cpus, busy=busy)
    calls.unlink(missing_ok=True)
    finished = subprocess.run(
        command or ["bash", str(run.plan.script_path)],
        cwd=cwd,
        input=stdin,
        env=environment
        or job_environment(
            run.python,
            ",".join(map(str, cpus)),
            SLURM_JOB_NUM_NODES=str(len(cpus)),
            **variables,
        ),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    log = run.root / solver_log(JOB_ID)
    receipt = run.root / RETURNED_RECEIPT
    return SimpleNamespace(
        exit_code=finished.returncode,
        output=finished.stdout,
        errors=finished.stderr,
        log=log.read_text() if log.is_file() else None,
        launches=launches(calls),
        receipt=read_json(receipt) if receipt.is_file() else None,
    )


def files_of(folder: Path) -> dict[str, str]:
    """The SHA-256 of every file below ``folder``."""
    return {
        str(path.relative_to(folder)): sha256(path)
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def commands(started: SimpleNamespace) -> list[str]:
    """The program of each launch, in order."""
    return [
        NODE_CHECK_SCRIPT
        if NODE_CHECK_SCRIPT in launch["command"]
        else Path(launch["command"][0]).name
        for launch in started.launches
    ]


# ---- The same run either way ------------------------------------------------------------------------------


def comparable(receipt: dict) -> dict:
    """``receipt`` without its time, and without the size and hash of the two files that hold times or the log."""
    timed = {solver_log(JOB_ID), CONVERGENCE_DECISION}
    return {
        **{key: value for key, value in receipt.items() if key != "timestamp_utc"},
        "log": receipt["log"]["path"],
        "convergence_decision": receipt["convergence_decision"]["path"],
        "output_files": [
            entry["path"] if entry["path"] in timed else entry
            for entry in receipt["output_files"]
        ],
    }


def test_a_direct_run_gives_the_results_and_the_receipt_of_sbatch(tmp_path):
    """The run settles at pass 4 and is stopped there: the same tables and the same receipt, but for the time."""
    run = prepared_run(
        tmp_path,
        profile="slurm-single-node",
        refine_s=[0.05, 0.05, 0.05, LONG_S, 0.05, 0.05],
    )
    write_job(run.python, [1])
    assert run_script(run) == 0, run.log
    submitted = read_json(run.root / RETURNED_RECEIPT)
    submitted_tables = files_of(run.root / OUTPUT_DIR)
    started = in_job(run, [1], SLURM_JOB_NAME="stop")
    assert started.exit_code == 0, started.output + started.errors
    assert files_of(run.root / OUTPUT_DIR) == submitted_tables
    assert started.receipt is not None
    assert comparable(started.receipt) == comparable(submitted)
    assert submitted["ending"] == "stopped_at_convergence"
    result = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    assert result.solver_end.stopped_after == 4


@pytest.mark.parametrize("way", ["absolute", "relative", "symlink"])
def test_the_run_folder_is_the_scripts_wherever_it_is_started_from(tmp_path, run, way):
    """The job was submitted from another run folder, whose files are left as they are."""
    other = tmp_path / "other-run"
    shutil.copytree(run.root, other)
    before = files_of(other)
    script = run.plan.script_path
    if way == "relative":
        script = Path("..") / script.relative_to(tmp_path)
    elif way == "symlink":
        script = tmp_path / "shortcut"
        script.symlink_to(run.plan.script_path)
    started = in_job(
        run,
        [1],
        command=["bash", str(script)],
        cwd=other,
        SLURM_SUBMIT_DIR=str(other),
    )
    assert started.exit_code == 0, started.output + started.errors
    assert {launch["folder"] for launch in started.launches} == {str(run.root)}
    assert started.receipt is not None and started.receipt["status"] == "completed"
    assert files_of(other) == before


def test_several_folders_can_be_run_by_a_loop_that_reads_their_names(tmp_path, run):
    """``srun`` reads its input: the script gives it none, so the loop's list is still there for the next run."""
    second = tmp_path / "second"
    shutil.copytree(run.root, second)
    loop = f'while read -r folder; do bash "$folder/{run.plan.script_path.name}"; done'
    started = in_job(
        run, [1], command=["bash", "-c", loop], stdin=f"{run.root}\n{second}\n"
    )
    assert started.exit_code == 0, started.output + started.errors
    assert [launch["folder"] for launch in started.launches] == [
        *[str(run.root)] * 2,
        *[str(second)] * 2,
    ]


# ---- Where the script refuses to start --------------------------------------------------------------------


def refused(run: SimpleNamespace, *args, **options) -> str:
    """Start the script where it must not run: exit code 2 and no file changed; return what it says."""
    before = files_of(run.root)
    started = in_job(run, *args, **options)
    assert started.exit_code == 2, started.output + started.errors
    assert files_of(run.root) == before and started.launches == []
    return started.errors


def test_outside_a_slurm_job_it_is_refused(run):
    """No ``SLURM_JOB_ID``: the reason, and what to do instead."""
    environment = job_environment(run.python, "1")
    del environment["SLURM_JOB_ID"]
    message = refused(run, [1], environment=environment)
    assert "this is not a Slurm job (SLURM_JOB_ID is not set)" in message
    assert "submit it with sbatch from inside the run folder" in message


@pytest.mark.parametrize("copied", ["file", "stdin", "missing folder"])
def test_a_copy_of_the_script_is_refused(tmp_path, run, copied):
    """A copy cannot say which run it is, and the folder the job was submitted from may be another run's."""
    copy = tmp_path / "copies" / run.plan.script_path.name
    copy.parent.mkdir()
    shutil.copyfile(run.plan.script_path, copy)
    text = run.plan.script_path.read_text()
    command = ["bash", "-s"] if copied == "stdin" else ["bash", str(copy)]
    submitted_from = "" if copied == "missing folder" else str(run.root)
    message = refused(
        run, [1], command=command, stdin=text, SLURM_SUBMIT_DIR=submitted_from
    )
    assert "this script is not in its run folder" in message


def test_the_copy_sbatch_runs_starts_the_solver_with_the_jobs_own_settings(run):
    """``sbatch``'s copy runs in the folder it was submitted from, with no job check and nothing added to ``srun``."""
    calls = write_job(run.python, [1])
    assert run_script(run) == 0, run.log
    (launch,) = launches(calls)
    assert launch["folder"] == str(run.root)
    assert launch["options"] == []
    assert Path(launch["command"][0]).name == "palace"


def test_the_copy_in_a_container_job_is_sbatchs_too(tmp_path, run):
    """``sbatch --container`` runs the copy at one path in the container, here moved below the test's folder."""
    text = run.plan.script_path.read_text()
    assert text.count('"/tmp/slurm/startup"') == 1
    copy = tmp_path / "startup"
    copy.write_text(text.replace('"/tmp/slurm/startup"', f'"{copy}"'))
    started = in_job(
        run, [1], command=["bash", str(copy)], SLURM_SUBMIT_DIR=str(run.root)
    )
    assert commands(started) == ["palace"]
    assert started.launches[0]["folder"] == str(run.root)


def test_a_script_started_by_srun_is_refused_and_one_in_sallocs_shell_is_not(run):
    """The step of ``srun`` holds the CPUs; the interactive step ``salloc`` opens (0xfffffffa) holds none."""
    message = refused(run, [1], SLURM_STEP_ID="0")
    assert "started by srun" in message and "unset it first" in message
    started = in_job(run, [1], SLURM_STEP_ID=str(0xFFFFFFFA))
    assert started.exit_code == 0, started.output + started.errors


def test_a_job_that_writes_its_output_to_the_runs_log_is_refused(run):
    """The ``--output`` line of the script, copied to the outer job's, would give the log every line twice."""
    log = run.root / solver_log(JOB_ID)
    log.parent.mkdir(exist_ok=True)
    log.touch()
    script = shlex.quote(str(run.plan.script_path))
    message = refused(
        run, [1], command=["bash", "-c", f"bash {script} >> {shlex.quote(str(log))}"]
    )
    assert "give the job another --output" in message


# ---- A job that is too small, or cannot start the run now -------------------------------------------------


def stopped_before_the_solve(run: SimpleNamespace, started: SimpleNamespace) -> str:
    """Check that ``started`` stopped at the job check with its receipt; return the log's last line."""
    assert started.exit_code == 5, started.output + started.errors
    assert "palace" not in commands(started)
    receipt = started.receipt
    assert receipt is not None
    assert {
        key: receipt[key]
        for key in (
            "status",
            "exit_code",
            "execution_stage",
            "solver_invoked",
            "preflight_exit_code",
            "solver_exit_code",
            "ending",
        )
    } == {
        "status": "failed",
        "exit_code": 5,
        "execution_stage": "job_allocation",
        "solver_invoked": False,
        "preflight_exit_code": 5,
        "solver_exit_code": None,
        "ending": "not_started",
    }
    assert receipt["log"]["sha256"] == sha256(run.root / solver_log(JOB_ID))
    diagnosis = failure_diagnosis(run.root, receipt, frozenset())
    assert diagnosis is not None
    assert diagnosis.category == diagnosis.execution_stage == "job_allocation"
    assert started.log is not None
    return started.log.splitlines()[-1]


@pytest.mark.parametrize(
    ("resources", "cpus", "stated", "reason"),
    [
        (TWO_NODES, [16], {}, "it has 1 of the 2 nodes"),
        (SMALL, [6], {}, "it has 6 CPUs on a node, which is room for 3 of the 4 processes"),
        (
            {**SMALL, "mem": "8G"},
            [16],
            {"SLURM_MEM_PER_NODE": "4096"},
            "it has 4096 MiB of memory on a node, and the run needs 8192 MiB",
        ),
    ],
    ids=["nodes", "cpus", "memory"],
)  # fmt: skip
def test_too_little_of_a_resource_stops_before_the_solve(
    run, resources, cpus, stated, reason
):
    """Each resource alone too small: exit 5, a receipt, no process started, and the log says what is short."""
    small = handoff(run, resources, node_check=False)
    started = in_job(small, cpus, **stated)
    said = stopped_before_the_solve(small, started)
    assert reason in said and "Palace was not started" in said
    assert started.launches == []


def test_a_job_whose_cpus_slurm_does_not_state_stops_before_the_solve(run):
    """A heterogeneous job states each component apart: what it has is not known, so it is not taken as enough."""
    environment = job_environment(run.python, "1")
    del environment["SLURM_JOB_CPUS_PER_NODE"]
    said = stopped_before_the_solve(run, in_job(run, [1], environment=environment))
    assert "Slurm does not state the CPUs of its nodes" in said


def test_cpus_that_another_step_holds_stop_before_the_solve(run):
    """``srun`` would wait for them, silently, until the job's time limit; the script says so, waits a time, and stops."""
    started = in_job(run, [1], busy=True)
    said = stopped_before_the_solve(run, started)
    assert "another srun of this job probably holds the CPUs" in said
    assert "Start the script again when that srun has ended" in said
    assert started.log is not None
    announced = started.log.splitlines()[0]
    assert "Starting its processes once, for at most 120 s" in announced


def test_a_step_slurm_refuses_stops_before_the_solve(run):
    """The job's variables say 8 CPUs, and Slurm has fewer: its message is in the log."""
    small = handoff(run, SMALL)
    environment = job_environment(run.python, "8", SLURM_JOB_NUM_NODES="1")
    started = in_job(small, [4], environment=environment)
    assert "could not start the run's processes in this job: exit code 1" in (
        stopped_before_the_solve(small, started)
    )
    assert started.log is not None
    assert "More processors requested than permitted" in started.log


# ---- A larger job, with options of its own ----------------------------------------------------------------


def test_a_larger_job_starts_exactly_the_layout_of_the_resources(run):
    """3 nodes of 64 CPUs, submitted for 96 processes of 2: every launch has the 2 nodes, 4 processes and 2 CPUs."""
    multi = handoff(
        run, {**TWO_NODES, "ntasks_per_node": 2, "launcher": ["srun", "--mpi=pmix"]}
    )
    outer = {
        "SLURM_NTASKS": "96",
        "SLURM_NPROCS": "96",
        "SLURM_CPUS_PER_TASK": "2",
        "SRUN_CPUS_PER_TASK": "7",
        "SLURM_TRES_PER_TASK": "cpu=7",
        "SLURM_NTASKS_PER_NODE": "32",
        "SLURM_OVERCOMMIT": "1",
        "SLURM_HOSTFILE": "/nowhere",
        "SLURM_CPU_BIND": "quiet,mask_cpu:0x1",
        "SLURM_DISTRIBUTION": "cyclic",
        "SRUN_OUTPUT": "elsewhere.out",
    }
    started = in_job(
        multi, [64, 64, 64], SLURM_MPI_TYPE="pmix", SLURM_HINT="nomultithread", **outer
    )
    assert started.exit_code == 0, started.output + started.errors
    assert commands(started) == ["true", NODE_CHECK_SCRIPT, "palace"]
    options = ["--nodes=2", "--ntasks=4", "--cpus-per-task=2", "--mem=0", "--mpi=pmix"]
    for launch in started.launches:
        assert launch["options"] == options
        assert launch["layout"] == [2, 4, 2]
        seen = launch["variables"]
        assert {name: seen[name] for name in outer if name in seen} == {
            "SLURM_NTASKS": "4",
            "SLURM_NPROCS": "4",
            "SLURM_CPUS_PER_TASK": "2",
            "SLURM_NTASKS_PER_NODE": "2",
        }
        # What the site needs for any step, and what the job counts as a CPU, stay.
        assert seen["SLURM_MPI_TYPE"] == "pmix"
        assert seen["SLURM_HINT"] == "nomultithread"


def test_a_job_of_one_process_with_many_cpus_holds_several(run):
    """What counts is what the job has: submitted as 1 process of 8 CPUs, it runs the 4 processes of 2.

    Slurm 23.11 states ``--cpus-per-task=8`` twice, also in ``SLURM_TRES_PER_TASK``.
    """
    small = handoff(run, SMALL)
    started = in_job(
        small,
        [8],
        SLURM_NTASKS="1",
        SLURM_CPUS_PER_TASK="8",
        SLURM_TRES_PER_TASK="cpu:8",
    )
    assert started.exit_code == 0, started.output + started.errors
    assert [launch["layout"] for launch in started.launches] == [[1, 4, 2]] * 2


def test_what_sbatch_passes_on_and_a_setup_command_sets_reaches_srun(run):
    """The options of ``resources`` that ``sbatch`` gives ``srun``, and one the handoff's setup chooses itself."""
    chosen = handoff(
        run,
        {**SMALL, "hint": "nomultithread", "distribution": "block:block"},
        setup_commands=("export SLURM_CPU_BIND=cores",),
    )
    started = in_job(chosen, [8], SLURM_CPU_BIND="none")
    assert started.exit_code == 0, started.output + started.errors
    seen = started.launches[-1]["variables"]
    assert seen["SLURM_HINT"] == "nomultithread"
    assert seen["SLURM_DISTRIBUTION"] == "block:block"
    assert seen["SLURM_CPU_BIND"] == "cores"


def test_another_launcher_needs_a_job_of_exactly_the_layout(run):
    """``mpirun`` starts what the job states: the same numbers run, a larger job stops before the solve."""
    mpirun = run.python / "mpirun"
    mpirun.write_text('#!/bin/sh\nexec "$@"\n')
    mpirun.chmod(0o755)
    other = handoff(run, {**SMALL, "launcher": ["mpirun"]})
    started = in_job(other, [8], SLURM_NTASKS="4", SLURM_CPUS_PER_TASK="2")
    assert started.exit_code == 0, started.output + started.errors
    assert "$STEP_LAYOUT mpirun" not in other.plan.script_path.read_text()
    larger = in_job(other, [16], SLURM_NTASKS="8", SLURM_CPUS_PER_TASK="2")
    assert (
        "a launcher other than srun starts the processes a job was submitted for"
        in (stopped_before_the_solve(other, larger))
    )


# ---- The log and the exit code ----------------------------------------------------------------------------


def test_the_log_is_complete_before_the_receipt_and_the_job_shows_it(tmp_path):
    """Palace prints 20 000 lines in its last pass: the receipt has the hash of the whole log."""
    lines = "\n".join(f"line {number}" for number in range(20_000))
    run = prepared_run(
        tmp_path,
        profile="slurm-single-node",
        declare=False,
        logs=[*[""] * 5, lines],
    )
    started = in_job(run, [1])
    assert started.exit_code == 0, started.output + started.errors
    assert started.log is not None and started.receipt is not None
    assert "line 19998\nline 19999" in started.log
    assert started.log in started.output
    log = started.receipt["log"]
    assert log["path"] == solver_log(JOB_ID)
    assert log["sha256"] == sha256(run.root / solver_log(JOB_ID))


def test_the_exit_code_is_palaces_and_a_log_that_failed_is_not_a_success(tmp_path):
    """Palace fails after pass 2: its code, not ``tee``'s 0.  ``tee`` fails during a good solve: not 0 either."""
    failing = prepared_run(
        tmp_path / "failing", profile="slurm-single-node", declare=False, fail_after=2
    )
    started = in_job(failing, [1])
    assert started.receipt is not None
    assert started.exit_code == started.receipt["solver_exit_code"] != 0
    assert started.receipt["execution_stage"] == "solver"
    good = prepared_run(tmp_path / "good", profile="slurm-single-node", declare=False)
    tee = good.python / "tee"
    tee.write_text(
        f'#!/bin/sh\n{shutil.which("tee")} "$@"\n! grep -q "Indicator norm" "$2"\n'
    )
    tee.chmod(0o755)
    started = in_job(good, [1])
    assert started.exit_code == 1
    assert started.receipt is not None and started.receipt["status"] == "failed"
    assert started.receipt["execution_stage"] == "solver"
    assert started.receipt["solver_exit_code"] == 0


def test_a_signal_to_the_job_leaves_the_runners_last_line_in_the_log(tmp_path):
    """Slurm signals every process of the job at its time limit: ``tee`` stays until the runner has written."""
    run = prepared_run(
        tmp_path,
        profile="slurm-single-node",
        solve_s=[0.05, 0.05, LONG_S, 0.05, 0.05, 0.05],
    )
    write_job(run.python, [1])
    with subprocess.Popen(
        ["bash", str(run.plan.script_path)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=job_environment(run.python, "1"),
        start_new_session=True,
    ) as process:
        try:
            wait_for(run.root / OUTPUT_DIR / "iteration2")
            os.killpg(process.pid, signal.SIGTERM)
            # The shell ends at the signal; the runner first ends Palace and records it.
            assert process.wait(timeout=20) == -signal.SIGTERM
            assert runner_processes_left(run) == []
            time.sleep(0.5)  # ``tee`` writes what the runner left in the pipe.
        finally:
            finish_script(run, process)
    assert "the solver ended (runner_terminated" in run.log.splitlines()[-1]


def test_a_second_run_in_the_same_job_has_a_log_of_its_own(run):
    """The same job ID is the same log: it holds the second run alone, and an earlier job's log stays."""
    earlier = run.root / solver_log("17")
    earlier.parent.mkdir(exist_ok=True)
    earlier.write_text("an earlier job\n")
    log = run.root / solver_log(JOB_ID)
    log.write_text("slurmstepd: error: Detected 1 oom_kill event in StepId=4242.0\n")
    for _ in range(2):
        started = in_job(run, [1])
        assert started.exit_code == 0, started.output + started.errors
        assert started.log is not None and "oom_kill" not in started.log
        assert started.log.count("This Slurm job is large enough for the run") == 1
        resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    assert earlier.read_text() == "an earlier job\n"


# ---- The comparison ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("resources", "environment", "enough"),
    [
        (TWO_NODES, {"SLURM_JOB_CPUS_PER_NODE": "4(x2)"}, True),
        (TWO_NODES, {"SLURM_JOB_CPUS_PER_NODE": "2,6,2"}, True),
        (TWO_NODES, {"SLURM_JOB_CPUS_PER_NODE": "2,2,2,2"}, False),
        (SMALL, {"SLURM_JOB_CPUS_PER_NODE": "seven"}, False),
        ({**SMALL, "mem": "8G"}, {"SLURM_JOB_CPUS_PER_NODE": "8"}, True),
        ({**SMALL, "mem": "8G"}, {"SLURM_JOB_CPUS_PER_NODE": "8", "SLURM_MEM_PER_NODE": "8192"}, True),
        ({**SMALL, "mem": "8G"}, {"SLURM_JOB_CPUS_PER_NODE": "8", "SLURM_MEM_PER_CPU": "1023"}, False),
        ({**SMALL, "mem": "8G"}, {"SLURM_JOB_CPUS_PER_NODE": "8", "SLURM_MEM_PER_CPU": "1024"}, True),
        ({**SMALL, "mem": 0}, {"SLURM_JOB_CPUS_PER_NODE": "8", "SLURM_MEM_PER_NODE": "1"}, True),
        ({**SMALL, "mem_per_cpu": "2G"}, {"SLURM_JOB_CPUS_PER_NODE": "8", "SLURM_MEM_PER_NODE": "16383"}, False),
        ({**SMALL, "mem_per_cpu": "2G"}, {"SLURM_JOB_CPUS_PER_NODE": "8", "SLURM_MEM_PER_NODE": "16384"}, True),
    ],
)  # fmt: skip
def test_the_job_is_compared_as_slurm_states_it(resources, environment, enough):
    """The CPUs and memory of each node in Slurm's own notation; a size it does not state is not compared."""
    problems = job_problems(environment, run_layout(resources), submitted_as=None)
    assert (not problems) is enough
