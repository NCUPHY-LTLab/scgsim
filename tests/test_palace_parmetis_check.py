"""A run that asks for the ParMETIS ordering is solved only by a Palace that has it.

A Palace built without ParMETIS, possible from 0.20, says in its dry run that it uses METIS instead, and exits with 0.
Under Slurm the launcher may start another Palace than the job's shell finds, so the dry run goes through it.  The
receipt then says which ordering the log of the solve shows.  The run script, the recorder and the runner are the real ones; Palace and ``srun`` are stand-ins.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from palace_result_summary_support import summary_of
from palace_stop_support import prepared_run, run_of, run_script

from scgsim.contracts.palace_run_folder import (
    RETURNED_RECEIPT,
    RUNTIME_COMPATIBILITY,
    read_json,
)
from scgsim.palace import resolve_palace_result
from scgsim.palace.run import script

needs_proc = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the runner's stop is checked through /proc",
)
TOLD = "built without ParMETIS and would use METIS instead, so nothing was solved"


def change_build(palace: Path, **changes) -> None:
    """Change what the stand-in ``palace`` is, in the schedule beside it; its version is one that can lack ParMETIS."""
    schedule = palace.with_suffix(".json")
    entries = json.loads(schedule.read_text()) | {"version": "0.20.0"} | changes
    schedule.write_text(json.dumps(entries))


@needs_proc
@pytest.mark.parametrize("style", ["binary", "wrapper"])
@pytest.mark.parametrize(
    ("ordering", "without_parmetis", "exit_code"),
    [("ParMETIS", True, 78), ("ParMETIS", False, 0), ("METIS", True, 0)],
)
def test_a_palace_that_would_replace_the_ordering_solves_nothing(
    tmp_path, style, ordering, without_parmetis, exit_code
):
    """Its dry run only warns and exits with 0; the run script ends there, and says why and what to do."""
    run = prepared_run(
        tmp_path, problem="Eigenmode", style=style, column_ordering=ordering
    )
    change_build(tmp_path / "bin" / "palace", without_parmetis=without_parmetis)

    assert run_script(run) == exit_code, run.log
    refused = exit_code != 0
    assert run.pids_path.exists() is not refused
    told = "built without ParMETIS and would use METIS instead, so nothing was solved"
    assert (told in run.log) is refused
    receipt = read_json(run.root / RETURNED_RECEIPT)
    stage = "config_compatibility" if refused else "solver"
    assert (receipt["execution_stage"], receipt["solver_invoked"]) == (
        stage,
        not refused,
    )


# ---- Behind a launcher ---------------------------------------------------------------------------------------


@pytest.fixture
def cluster(tmp_path):
    """A Slurm job whose shell finds the ``palace`` in ``bin`` and whose ``srun`` finds the one in ``inside``.

    Each writes its process ids when it solves, so ``solved_by`` tells which one did.  ``srun`` writes its words to
    ``calls``.
    """
    outside, inside = tmp_path / "bin" / "palace", tmp_path / "inside" / "palace"

    def prepare(ordering="ParMETIS", executable="palace", launcher=None, declare=True):
        run = prepared_run(
            tmp_path, problem="Eigenmode", column_ordering=ordering, declare=declare
        )
        inside.parent.mkdir()
        for file in (outside, outside.with_suffix(".json")):
            shutil.copy(file, inside.parent)
        change_build(outside)
        change_build(inside, pids=str(tmp_path / "inside" / "pids.json"))
        plan = run.sim.prepare_handoff(
            profile="slurm-single-node",
            executable=executable,
            resources={
                "nodes": 1,
                "ntasks": 1,
                "cpus_per_task": 1,
                **({} if launcher is None else {"launcher": launcher}),
            },
            node_check=False,
        )
        write_srun(f'PATH="{inside.parent}:$PATH" exec env "$@"')
        return run_of(run, plan)

    def write_srun(body: str) -> None:
        srun = tmp_path / "bin" / "srun"
        srun.write_text(f'#!/bin/sh\necho "$*" >> "{tmp_path}/calls"\n{body}\n')
        srun.chmod(0o755)

    def solved_by() -> list[str]:
        started = {
            "outside": tmp_path / "pids.json",
            "inside": inside.parent / "pids.json",
        }
        return [name for name, pids in started.items() if pids.exists()]

    return SimpleNamespace(
        outside=outside,
        inside=inside,
        prepare=prepare,
        write_srun=write_srun,
        solved_by=solved_by,
        calls=lambda: (tmp_path / "calls").read_text().splitlines(),
    )


def assert_refused(job: SimpleNamespace, cluster: SimpleNamespace) -> None:
    """The run ends with 78 before the solve, and its records say so."""
    assert run_script(job) == 78, job.log
    assert cluster.solved_by() == []
    receipt = read_json(job.root / RETURNED_RECEIPT)
    assert receipt["execution_stage"] == "config_compatibility"
    assert receipt["solver_invoked"] is False
    assert receipt["column_ordering"] == {"requested": "ParMETIS", "used": "unknown"}
    record = read_json(job.root / RUNTIME_COMPATIBILITY)
    assert record["compatibility"]["verified"] is False


def assert_solved_inside(job: SimpleNamespace, cluster: SimpleNamespace) -> None:
    """The Palace behind the launcher solved, and the result can be read."""
    assert run_script(job) == 0, job.log
    assert cluster.solved_by() == ["inside"]
    result = resolve_palace_result(job.root, expected_handoff_id=job.handoff_id)
    assert result.status == "completed"
    record = read_json(job.root / RUNTIME_COMPATIBILITY)
    assert record["command"]["executable_identity"] == "palace"


@needs_proc
def test_another_palace_behind_the_launcher_without_parmetis_solves_nothing(cluster):
    """The launcher finds its ``palace`` on another ``PATH``; the shell's has ParMETIS and is not the one to ask."""
    job = cluster.prepare()
    change_build(cluster.inside, without_parmetis=True)
    assert_refused(job, cluster)
    assert TOLD in job.log


@needs_proc
@pytest.mark.parametrize("labels", [False, True])
def test_another_build_at_the_same_path_solves_nothing(cluster, labels):
    """As in a container: the path is the same and the file is not.  ``srun -l`` puts the rank before each line."""
    job = cluster.prepare(executable=str(cluster.outside))
    change_build(cluster.inside, without_parmetis=True)
    enter = f'[ "$1" = "{cluster.outside}" ] && shift && set -- "{cluster.inside}" "$@"'
    label = 'said="$("$@" 2>&1)"; code=$?; echo "$said" | sed "s/^/0: /"; exit $code'
    cluster.write_srun(f"{enter}\n{label if labels else 'exec "$@"'}")
    assert_refused(job, cluster)
    assert TOLD in job.log


@needs_proc
def test_a_palace_at_another_path_behind_the_launcher_solves(cluster):
    """The path that the shell finds does not exist behind the launcher, so only the name can be given to it."""
    job = cluster.prepare()
    cluster.write_srun(
        f'case "$1" in {cluster.outside.parent}/*) echo "no such file: $1"; exit 127;; esac\n'
        f'PATH="{cluster.inside.parent}:$PATH" exec env "$@"'
    )
    assert_solved_inside(job, cluster)


@needs_proc
@pytest.mark.parametrize("outside", ["without ParMETIS", "missing"])
def test_the_palace_of_the_shell_does_not_decide(cluster, outside):
    """Only the Palace behind the launcher solves, so what the shell finds, if anything, may lack ParMETIS."""
    job = cluster.prepare()
    if outside == "missing":
        cluster.outside.unlink()
    else:
        change_build(cluster.outside, without_parmetis=True)
    assert_solved_inside(job, cluster)


@needs_proc
def test_the_words_of_the_launcher_reach_it_as_given(cluster, tmp_path):
    """Options, spaces and characters of the shell are words, for the dry run as for the solve."""
    note = "two words; $HOME 'quoted'"
    job = cluster.prepare(launcher=["env", f"NOTE={note}", "srun", "--label"])
    cluster.write_srun(
        f'echo "$NOTE" >> "{tmp_path}/notes"\nshift\nPATH="{cluster.inside.parent}:$PATH" exec env "$@"'
    )
    assert_solved_inside(job, cluster)
    assert (tmp_path / "notes").read_text().splitlines() == [note, note]
    assert cluster.calls() == [
        "--label palace --dry-run config.json",
        "--label palace config.json",
    ]


@needs_proc
@pytest.mark.parametrize(
    ("launcher", "code", "printed"),
    [("srun", 5, "srun: error: no such option"), ("no-such-srun", 127, "no-such-srun")],
)
def test_a_launcher_that_fails_solves_nothing(cluster, launcher, code, printed):
    """The log has the command and what it printed, which tells a broken launcher from a refused config.

    Its text need not be UTF-8, as in another locale.
    """
    job = cluster.prepare(launcher=launcher)
    cluster.write_srun('printf "srun: error: no such option \\\\351\\n" >&2; exit 5')
    assert_refused(job, cluster)
    assert f"ended with exit code {code}, so nothing was solved" in job.log
    command = f"timeout --kill-after=10 120 {launcher} palace --dry-run config.json\nIt printed:\n"
    assert printed in job.log.split(command)[1]
    assert TOLD not in job.log


@needs_proc
@pytest.mark.parametrize("ordering", ["METIS", None])
def test_without_parmetis_the_dry_run_does_not_use_the_launcher(cluster, ordering):
    """There is nothing that only the solving Palace could tell, so the launcher starts the solve alone."""
    job = cluster.prepare(ordering)
    assert_solved_inside(job, cluster)
    assert cluster.calls() == ["palace config.json"]
    assert "column_ordering" not in read_json(job.root / RETURNED_RECEIPT)


UNKNOWN = "cannot tell whether this Palace has ParMETIS, so nothing was solved"


@needs_proc
def test_a_dry_run_whose_output_goes_elsewhere_solves_nothing(cluster, tmp_path):
    """It exits with 0 and the warning is in the other file: that Palace lacks ParMETIS is not known here."""
    job = cluster.prepare()
    change_build(cluster.inside, without_parmetis=True)
    cluster.write_srun(
        f'PATH="{cluster.inside.parent}:$PATH" exec env "$@" > "{tmp_path}/ranks" 2>&1'
    )
    assert_refused(job, cluster)
    assert "using METIS instead" in (tmp_path / "ranks").read_text()
    assert UNKNOWN in job.log


@needs_proc
def test_a_silent_dry_run_without_a_launcher_solves_nothing(tmp_path):
    """The same holds for ``direct-local``, where the executable may be a script of the user's own."""
    run = prepared_run(tmp_path, problem="Eigenmode", column_ordering="ParMETIS")
    palace = tmp_path / "bin" / "palace"
    palace.rename(palace.with_name("real"))
    palace.with_suffix(".json").rename(palace.with_name("real.json"))
    palace.write_text(
        f'#!/bin/sh\n[ "$1" = --dry-run ] && exec >/dev/null\nexec "{palace.parent}/real" "$@"\n'
    )
    palace.chmod(0o755)
    assert run_script(run) == 78, run.log
    assert not run.pids_path.exists()
    assert UNKNOWN in run.log


@needs_proc
def test_a_launcher_that_ignores_the_end_of_its_time_is_killed(cluster, monkeypatch):
    """The job would otherwise wait for it until its own time limit, and leave no receipt."""
    monkeypatch.setattr(script, "LAUNCH_TIMEOUT_S", 1)
    monkeypatch.setattr(script, "_KILL_AFTER_S", 1, raising=False)
    job = cluster.prepare()
    cluster.write_srun("trap '' TERM\necho waiting\nsleep 30")
    began = time.monotonic()
    assert_refused(job, cluster)
    assert time.monotonic() - began < 20
    assert "was ended by signal 9, so nothing was solved" in job.log


# ---- What the solve used -------------------------------------------------------------------------------------


def ordering_used(job: SimpleNamespace) -> str:
    """The ordering that the receipt says the solve used."""
    found = read_json(job.root / RETURNED_RECEIPT)["column_ordering"]
    assert found.keys() == {"requested", "used"}
    assert found["requested"] == "ParMETIS"
    return found["used"]


@needs_proc
@pytest.mark.parametrize("declare", [True, False])
@pytest.mark.parametrize("used", ["ParMETIS", "METIS"])
def test_the_receipt_says_which_ordering_the_solve_used(
    cluster, tmp_path, declare, used
):
    """The dry run met a Palace with ParMETIS; the solve may still meet another, and its log says so.

    The result is right with either, so the run is completed.  A declared run is stopped at convergence and has no
    closing line; the line of a pass it had written says that its output is in the log.
    """
    job = cluster.prepare(declare=declare)
    change_build(cluster.inside, without_parmetis=used == "METIS")
    cluster.write_srun(
        f'case "$*" in *--dry-run*) exec "{cluster.outside}" --dry-run config.json;; esac\n'
        f'PATH="{cluster.inside.parent}:$PATH" exec env "$@"'
    )
    assert_solved_inside(job, cluster)
    assert ordering_used(job) == used
    assert summary_of(job, tmp_path)["run"]["status"] == "completed"
    told = "Palace solved with the METIS column ordering, not with ParMETIS"
    assert (told in job.log) is (used == "METIS")


@needs_proc
@pytest.mark.parametrize("arrives", ["nothing", "its first lines", "no text"])
def test_a_log_that_does_not_show_the_ordering_leaves_it_unknown(cluster, arrives):
    """Without a line that Palace prints after a pass, the missing warning says nothing."""
    job = cluster.prepare(declare=False)
    change = {
        "nothing": "cat >/dev/null",
        "its first lines": "sed -n 1,4p",
        "no text": "tr '\\000-\\177' '\\200-\\377'",
    }[arrives]
    cluster.write_srun(
        f'PATH="{cluster.inside.parent}:$PATH"\n'
        f'case "$*" in *--dry-run*) exec "$@";; esac\n"$@" 2>&1 | {change}'
    )
    assert run_script(job) == 3, job.log
    assert cluster.solved_by() == ["inside"]
    assert ordering_used(job) == "unknown"
