"""A stand-in for Palace's adaptive loop, for the tests that run the real run script, runner and recorder.

It does what Palace 0.18.1 was recorded doing in the stop experiments of issue 248 (E1), for both problems, and numbers
a pass when Palace 0.20.0 does (``palace/drivers/basesolver.cpp``):

* each solve writes its tables at the top of ``results/palace`` as regular files and its counts into ``palace.json``,
  which has the ``Problem.Iteration`` of the pass before, and none in the first solve; an Eigenmode solve after the
  first starts ``eig.csv`` and ``port-EPR.csv`` with their header only;
* after solve k, when another pass follows, it prints ``Adaptive mesh refinement (AMR) iteration k:``,
  makes ``iteration<k>/``, moves the tables into it, leaves a link to each table at the top level and copies
  ``palace.json``.  Then it writes the number k, first there and then at the top level, whose ``palace.json`` it rewrites
  for the next mesh.  After the last solve it writes the number before it says that it has ended;
* with ``numbers_first`` in the schedule it writes the number k with the tables of solve k, as Palace 0.18.1 did;
* then it pauses for "refinement", prints the table of the next mesh, as it does before the first solve, and
  ``Proceeding with solve/estimate iteration k+1...``;
* as a solve starts it prints the pass's ``log`` text, if its schedule gives one: a Driven sweep's adaptive
  sampling, which Palace prints during the solve;
* with ``SaveAdaptIterations`` false in the run's ``config.json`` it makes no such folder, and each solve writes over
  the tables of the one before, after it has written the counts of its own mesh into ``palace.json``;
* the last solve stays at the top level, and it prints ``Completed N iterations of adaptive mesh refinement`` and, after
  ``last_writes_s``, the tables of time and memory with the empty line that ends them;
* with a ``MaxSize`` in ``config.json``, the first pass with more DOFs than that is the last solve, whatever the
  schedule still has;
* a pass whose tables folder has a ``paraview`` folder writes it with the tables, and it moves into
  ``iteration<k>/`` with them, as Palace's ``SaveAdaptIterations`` moves the saved fields.

Like a launcher (``prterun``) it starts one "rank" in a process group of the rank's own and answers SIGTERM
by ending the rank and exiting 1, after ``shutdown_s`` (a launcher takes a moment to bring its ranks down);
it then writes the time to ``launcher_ended`` beside ``pids``.  ``finish_s`` keeps it alive that long after
its last solve is complete; with ``ends_itself_on_decision`` it ignores SIGTERM and ends by itself, with exit
code 0, once its last solve is complete and the runner's decision record exists: a solver that ends on its own
in the moment the runner decides to stop it.  As ``prterun`` was seen to do, it closes
the descriptors it inherited beyond its output streams before its rank has ended, so nothing it inherited
tells when it ends.  Like an MPI rank, the rank ends by itself shortly after its launcher is gone.  ``behind_wrapper`` puts it behind a shell script that starts it as a child and passes
no signal on, as Palace's own ``palace`` wrapper does with ``prterun`` (issue 248, the stop check with real
Palace): a signal to the solver's first process then reaches the wrapper only.  A schedule (JSON beside the
script) sets the pass tables, the pauses, a failure after a pass, and whether it ignores SIGTERM.  A test can add
``version``, what it prints as its version, ``without_parmetis``, for the warning of Palace 0.20 built so in a dry
run of a config that asks for ParMETIS, ``finishes_anyway``, to go on after SIGTERM until its solves are done, ``cut_short``, the files of the results folder that SIGTERM leaves half written,
``next_tables``, the folder of the solve whose tables SIGTERM finds written at the top level without their
``palace.json``, ``last_words``, what it prints then, and ``told_to_end_exit``, what it exits with then, as a launcher
of the user's own may exit with 0.  A pass with ``archive_s`` stays at the top level that long after it was solved.
It writes
the ids of itself, the runner, its rank and its wrapper to ``pids`` in the schedule, so a test can check that
none of them is left.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

_SOURCE = r"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

SCHEDULE = json.loads(Path(__file__).with_suffix(".json").read_text())
RANK = "import os, signal, time\n" + (
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n" if SCHEDULE["ignore_sigterm"] else ""
) + "launcher = os.getppid()\nwhile os.getppid() == launcher:\n    time.sleep(0.05)\ntime.sleep(0.3)\n"


MESH = '''
Parallel Mesh Stats:

                minimum     average     maximum       total
 vertices  {0:>12}{0:>12}{0:>12}{0:>12}
 elements  {0:>12}{0:>12}{0:>12}{0:>12}
 neighbors {1:>12}{1:>12}{1:>12}
'''
LAST_LINES = ''' Indicator norm = 2.000e-02, global unknowns = 1000

Estimated peak per-rank memory usage is: Min. 1.0G, Max. 1.0G, Avg. 1.0G, Total 1.0G

Elapsed Time Report (s)           Min.        Max.        Avg.
==============================================================
Total                            1.000       1.000       1.000

Peak Memory                   Per-Node       Total   Total HWM
==============================================================
Total                             1.0G        1.0G        1.0G
'''


def pause(seconds):
    # Python notices a signal that comes just before a sleep starts only when the sleep is over, so no sleep is long.
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        time.sleep(min(left, 0.05))


def write_number(folder, number):
    # What Palace writes last of a pass; the first solve has no number before.
    record = json.loads((folder / "palace.json").read_text())
    record["Problem"].pop("Iteration", None)
    if number:
        record["Problem"]["Iteration"] = number
    (folder / "palace.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def main(arguments):
    arguments = [a for a in arguments if a != "-serial"]
    if arguments[:1] == ["--version"]:
        print("Palace version: " + SCHEDULE.get("version", "v0.20.0"))
        print("Schema version: 6-0-0")
        return 0
    if arguments[:1] == ["--dry-run"] and SCHEDULE.get("without_parmetis"):
        linear = json.loads(Path(arguments[1]).read_text())["Solver"]["Linear"]
        if linear.get("ColumnOrdering") == "ParMETIS":
            print("\n--> Warning!\nParMETIS column ordering requested but Palace was not built with "
                  "ParMETIS support, using METIS instead!\n")
    if arguments[:1] == ["--dry-run"]:
        return 0
    rank = subprocess.Popen([sys.executable, "-I", "-c", RANK], process_group=0)
    pids = {"solver": os.getpid(), "runner": os.getppid(), "rank": rank.pid}
    if SCHEDULE["behind_wrapper"]:
        wrapper = os.getppid()
        # /proc/<pid>/stat: "pid (name) state ppid ..."; the runner started the wrapper.
        runner = int(Path(f"/proc/{wrapper}/stat").read_text().rsplit(") ", 1)[1].split()[1])
        pids.update(wrapper=wrapper, runner=runner)
    Path(SCHEDULE["pids"]).write_text(json.dumps(pids))
    if SCHEDULE["ignore_sigterm"] or SCHEDULE["ends_itself_on_decision"] or SCHEDULE.get("finishes_anyway"):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    else:
        def stop(_signum, _frame):
            # Slurm sends a second SIGTERM at a job's time limit: it goes to the step, then to the job.
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            os.closerange(3, 64)
            time.sleep(SCHEDULE["shutdown_s"])
            rank.terminate()
            rank.wait()
            if SCHEDULE.get("next_tables"):
                # Every table of the next solve is written, and palace.json is still that of the pass before.
                for table in sorted(Path(SCHEDULE["next_tables"]).glob("*.csv")):
                    target = Path("results/palace", table.name)
                    target.unlink()
                    shutil.copyfile(table, target)
            for name in SCHEDULE.get("cut_short", []):
                record = Path("results/palace", name)
                record.write_bytes(record.read_bytes()[:40])
            os.write(1, SCHEDULE.get("last_words", "").encode())
            Path(SCHEDULE["pids"]).with_name("launcher_ended").write_text(repr(time.time()))
            os._exit(SCHEDULE.get("told_to_end_exit", 1))
        signal.signal(signal.SIGTERM, stop)
    results = Path("results/palace")
    passes = SCHEDULE["passes"]
    refinement = json.loads(Path("config.json").read_text())["Model"].get("Refinement", {})
    max_size = refinement.get("MaxSize", 0)
    keeps_passes = refinement.get("SaveAdaptIterations", True)
    for number, entry in enumerate(passes, start=1):
        mesh = json.loads(Path(entry["tables"], "palace.json").read_text())["Problem"]
        print(MESH.format(mesh.get("MeshElements", 0), 0), flush=True)
        if number > 1:
            # A test waits for this line and then ends the solver: that finds the counts of the new mesh written.
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
            print(f"Proceeding with solve/estimate iteration {number}...", flush=True)
            if SCHEDULE["problem"] == "Eigenmode":
                for name in ("eig.csv", "port-EPR.csv"):
                    header = (results / name).read_text().splitlines()[0]
                    (results / name).unlink()
                    (results / name).write_text(header + "\n")
            if not keeps_passes:
                record = json.loads((results / "palace.json").read_text())
                counts = ("MeshElements", "DegreesOfFreedom")
                record["Problem"].update({name: mesh[name] for name in counts})
                (results / "palace.json").write_text(json.dumps(record))
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
        # What Palace prints during the solve, a Driven sweep's adaptive sampling say, before the solve ends.
        print(entry.get("log", ""), end="", flush=True)
        pause(entry["solve_s"])
        source = Path(entry["tables"])
        for table in sorted(source.glob("*.csv")):
            target = results / table.name
            if target.is_symlink() or target.exists():
                target.unlink()
            shutil.copyfile(table, target)
        shutil.copyfile(source / "palace.json", results / "palace.json")
        if not SCHEDULE.get("numbers_first"):
            write_number(results, number - 1)
        if (source / "paraview").is_dir():
            shutil.rmtree(results / "paraview", ignore_errors=True)
            shutil.copytree(source / "paraview", results / "paraview")
        print(f" Indicator norm = {entry['norm']:.3e}", flush=True)
        fails = SCHEDULE["fail_after"] == number
        # Palace compares the DOFs of the pass it has just solved, before it refines again.
        last = number == len(passes) or 0 < max_size < mesh.get("DegreesOfFreedom", 0)
        if last and not fails:
            write_number(results, number)
            print(f"Completed {number - 1} iterations of adaptive mesh refinement (AMR):", flush=True)
            pause(entry.get("last_writes_s", 0))
            print(SCHEDULE.get("last_lines", LAST_LINES), flush=True)
            if SCHEDULE["ends_itself_on_decision"]:
                while not Path("metadata/palace_convergence_decision.json").exists():
                    time.sleep(0.01)
            pause(SCHEDULE["finish_s"])
            break
        pause(entry.get("archive_s", 0))
        print(f"Adaptive mesh refinement (AMR) iteration {number}:", flush=True)
        if fails and (not keeps_passes or number == len(passes)):
            break
        if not keeps_passes:
            write_number(results, number)
            pause(entry["refine_s"])
            continue
        # A test waits for iteration<k>/palace.json and then ends the solver: that finds the whole pass archived.
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        folder = results / f"iteration{number}"
        folder.mkdir()
        tables = sorted(results.glob("*.csv"))
        for table in tables:
            os.replace(table, folder / table.name)
        shutil.copyfile(results / "palace.json", folder / "palace.json")
        if (results / "paraview").is_dir():
            os.replace(results / "paraview", folder / "paraview")
        for table in tables:
            os.symlink(f"iteration{number}/{table.name}", table)
        write_number(folder, number)
        write_number(results, number)
        metadata = json.loads((results / "palace.json").read_text())
        metadata["Problem"]["DegreesOfFreedom"] *= 4
        (results / "palace.json").write_text(json.dumps(metadata))
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
        if fails:
            break
        pause(entry["refine_s"])
    if fails:
        print("Error: the stand-in solver failed", file=sys.stderr, flush=True)
    rank.terminate()
    rank.wait()
    return 2 if fails else 0


raise SystemExit(main(sys.argv[1:]))
"""


def write_stand_in(  # noqa: PLR0913 -- one schedule, each switch independent
    path: Path,
    *,
    problem: str,
    passes: list[dict[str, Any]],
    pids: Path,
    fail_after: int | None = None,
    ignore_sigterm: bool = False,
    behind_wrapper: bool = False,
    shutdown_s: float = 0.0,
    finish_s: float = 0.0,
    ends_itself_on_decision: bool = False,
) -> Path:
    """Write the stand-in solver at ``path`` (its schedule beside it) and return ``path``.

    Each pass is ``{"tables": folder, "norm": float, "solve_s": seconds, "refine_s": seconds}``: the folder
    holds the pass's tables and ``palace.json`` in Palace's formats.  An optional ``"log"`` is text the pass
    prints as its solve starts, as Palace prints a Driven sweep's adaptive sampling during the solve.  With ``behind_wrapper``, ``path`` is a
    shell script that runs the stand-in as its child.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    launcher = path.with_name(f"{path.name}-launcher") if behind_wrapper else path
    launcher.write_text(f"#!{sys.executable} -I\n{_SOURCE}", encoding="utf-8")
    launcher.chmod(0o755)
    launcher.with_suffix(".json").write_text(
        json.dumps(
            {
                "problem": problem,
                "passes": passes,
                "pids": str(pids),
                "fail_after": fail_after,
                "ignore_sigterm": ignore_sigterm,
                "behind_wrapper": behind_wrapper,
                "shutdown_s": shutdown_s,
                "finish_s": finish_s,
                "ends_itself_on_decision": ends_itself_on_decision,
            }
        ),
        encoding="utf-8",
    )
    if behind_wrapper:
        path.write_text(f'#!/bin/sh\n"{launcher}" "$@"\n', encoding="utf-8")
        path.chmod(0o755)
    return path


def read_pids(path: Path, timeout_s: float = 20.0) -> dict[str, int]:
    """The ids the stand-in wrote once it started, waiting for it up to ``timeout_s``."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.is_file() and path.read_text():
            return json.loads(path.read_text())
        time.sleep(0.05)
    raise AssertionError(f"the stand-in solver did not start within {timeout_s} s")


def alive(pid: int) -> bool:
    """Whether a process with id ``pid`` exists and is not a zombie."""
    try:
        os.kill(pid, 0)
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[-1][:1]
    except (ProcessLookupError, FileNotFoundError):
        return False  # it ended between the two looks
    return state != "Z"


def wait_until_gone(pids: dict[str, int], timeout_s: float = 10.0) -> list[str]:
    """The names of the processes in ``pids`` still alive after ``timeout_s``."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        left = [name for name, pid in pids.items() if alive(pid)]
        if not left:
            return []
        time.sleep(0.05)
    return [name for name, pid in pids.items() if alive(pid)]


def runner_processes(run_dir: Path) -> list[int]:
    """The ids of the processes started from the runner copy of ``run_dir``: the runner and its guard."""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if str(run_dir).encode() in command and any(
            part.endswith(b"run_palace_until_converged.py") for part in command
        ):
            found.append(int(entry.name))
    return [pid for pid in found if alive(pid)]


def end_left_over(pids: dict[str, int]) -> None:
    """End any process of a test's own run that is still there, so a failed test leaves nothing behind."""
    for pid in pids.values():
        if alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass  # it ended by itself meanwhile
