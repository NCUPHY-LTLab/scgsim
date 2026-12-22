"""Slurm's side of a run script, for tests without Slurm: how ``sbatch`` starts it, and a job it is started in.

``sbatch_copy`` is what ``sbatch`` runs: Slurm keeps the text of a script and runs it from a file of its own,
``slurm_script`` in a folder of its daemon (``src/slurmd/slurmstepd/mgr.c``; ``slurm.conf(5)``, ``SlurmdSpoolDir``).

``write_job`` puts an ``srun`` on ``PATH`` that belongs to a job with the CPUs it is given.  It reads the layout as
``srun(1)`` says: an option on the command line, else its environment variable.  It refuses more nodes or CPUs than
the job has, waits when another step holds them, and stops at two different numbers of CPUs per task.  Otherwise it
reads its input to the end, as ``srun`` does for its processes, records the launch and runs the command once; the node check's probe it answers for every rank, each on CPUs of its
own.  It says nothing of what a real Slurm does beyond that.

What it does was compared with Slurm 23.11.11 on one node: the refusals and their text; that a waiting ``srun`` is
silent, and what it says when it is ended; that ``SLURM_TRES_PER_TASK`` stops it only when no option gives the CPUs;
that ``SLURM_OVERCOMMIT`` lets processes share CPUs, and a left over ``SLURM_CPU_BIND`` puts them all on the same.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from scgsim.contracts.palace_run_folder import NODE_CHECK_SCRIPT

JOB_ID = "4242"


def sbatch_copy(script: Path, spool: Path) -> Path:
    """The copy of ``script`` that Slurm runs for ``sbatch``, below ``spool``."""
    copy = spool / f"job0{JOB_ID}" / "slurm_script"
    copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(script, copy)
    copy.chmod(0o700)
    return copy


def job_environment(
    directory: Path, cpus_per_node: str, **variables: str
) -> dict[str, str]:
    """The environment of a job's script: ``directory`` first on ``PATH``, and what Slurm sets for every job.

    The test's own ``SLURM_*`` variables are left out.  ``variables`` are what the job states besides.
    """
    inherited = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("SLURM", "SRUN", "SBATCH"))
    }
    return {
        **inherited,
        "PATH": f"{directory}{os.pathsep}{os.environ['PATH']}",
        "SLURM_JOB_ID": JOB_ID,
        "SLURM_JOB_NAME": "outer",
        "SLURM_JOB_CPUS_PER_NODE": cpus_per_node,
        **variables,
    }


_SRUN = """\
import json, os, re, signal, sys, time

SPEC = json.loads({spec!r})
NAMES = {{"nodes": "SLURM_JOB_NUM_NODES", "ntasks": "SLURM_NTASKS", "cpus-per-task": "SLURM_CPUS_PER_TASK"}}


def fail(message):
    print("srun: " + message, file=sys.stderr)
    raise SystemExit(1)


words = sys.argv[1:]
start = next(i for i, word in enumerate(words) if not word.startswith("-"))
given = dict(word[2:].split("=", 1) for word in words[:start] if "=" in word)
layout = {{key: int(given.get(key, os.environ.get(name, 1))) for key, name in NAMES.items()}}
stated = re.search(r"cpu[:=](\\d+)", os.environ.get("SLURM_TRES_PER_TASK", ""))
if stated and "cpus-per-task" not in given and int(stated[1]) != layout["cpus-per-task"]:
    fail("fatal: cpus_per_task set by two different environment variables")
nodes, tasks, cpus = layout.values()
if nodes > len(SPEC["cpus"]):
    fail(f"error: Only allocated {{len(SPEC['cpus'])}} nodes asked for {{nodes}}")
room = sum(sorted(SPEC["cpus"], reverse=True)[:nodes])
if tasks * cpus > room and os.environ.get("SLURM_OVERCOMMIT") != "1":
    fail("error: Unable to create step for job {job}: More processors requested than permitted")
if SPEC["busy"]:
    signal.signal(signal.SIGTERM, lambda *_: fail(
        "Cancelled pending job step with signal 15\\n"
        "srun: error: Unable to create step for job {job}: Job/step already completing or completed"
    ))
    time.sleep(600)
command = words[start:]
sys.stdin.read()
with open(SPEC["calls"], "a") as handle:
    handle.write(json.dumps({{
        "options": words[:start],
        "command": command,
        "layout": [nodes, tasks, cpus],
        "folder": os.getcwd(),
        "variables": {{name: value for name, value in os.environ.items() if name.startswith(("SLURM", "SRUN"))}},
    }}) + "\\n")
if command[:3] == ["python3", {probe!r}, "probe"]:
    for rank in range(tasks):
        node, place = divmod(rank, -(-tasks // nodes))
        entry = {{
            "rank": rank, "host": f"node{{node}}", "pid": 1000 + rank, "late_s": 0.0, "cpu_s": 1.0, "memory_s": 1.0,
            "cores": [0] if "mask_cpu" in os.environ.get("SLURM_CPU_BIND", "") else list(range(place * cpus, (place + 1) * cpus)),
        }}
        with open(f"{{command[3]}}/node{{node}}-{{rank}}.json", "w") as handle:
            json.dump(entry, handle)
    raise SystemExit(0)
os.execvp(command[0], command)
"""


def write_job(directory: Path, cpus: list[int], *, busy: bool = False) -> Path:
    """Write the ``srun`` of a job whose nodes have ``cpus``; return the file its launches are recorded in.

    ``busy`` is a job whose other step holds the CPUs.  ``timeout`` then gives up at once, not after the script's
    time.
    """
    directory.mkdir(parents=True, exist_ok=True)
    calls = directory / "srun-launches.jsonl"
    spec = json.dumps({"cpus": cpus, "busy": busy, "calls": str(calls)})
    programs = {
        "srun": f"#!{sys.executable}\n"
        + _SRUN.format(spec=spec, probe=NODE_CHECK_SCRIPT, job=JOB_ID)
    }
    if busy:
        programs["timeout"] = (
            f'#!/bin/sh\nshift\nexec {shutil.which("timeout")} 1 "$@"\n'
        )
    for name, text in programs.items():
        (directory / name).write_text(text)
        (directory / name).chmod(0o755)
    return calls


def launches(calls: Path) -> list[dict]:
    """The launches ``srun`` recorded, in order."""
    if not calls.is_file():
        return []
    return [json.loads(line) for line in calls.read_text().splitlines()]
