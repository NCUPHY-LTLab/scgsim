"""Whether a Slurm job that is already running can hold a handoff's Palace run, from what Slurm says of the job.

``sbatch run_palace.sbatch`` makes a job of the handoff's ``resources``.  A script started directly in a job
(``bash <run folder>/run_palace.sbatch``) gets that job instead, whoever submitted it, so the recorder's
``check-job`` step compares the two before the solve.

What counts is what the job has, not how it was submitted: a job of one process with 64 CPUs holds 16 processes
of one CPU.  Slurm says it in the environment of the job's script and of the shell ``salloc`` opens (``sbatch(1)``,
``salloc(1)``, output environment variables):

``SLURM_JOB_CPUS_PER_NODE``
    the CPUs the job has on each of its nodes, as in ``72(x2),36``.  Every job states it, except a heterogeneous
    one, which states each component apart.
``SLURM_MEM_PER_NODE``, ``SLURM_MEM_PER_CPU``
    its memory in MiB, one of the two, only when the job was submitted with a limit.

These rules say at once what a job lacks.  Whatever else keeps the run from starting shows when the step starts
the run's processes once.
"""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

_CPUS_OF_NODES = re.compile(r"(\d+)(?:\(x(\d+)\))?")
_MEMORY_SIZE = re.compile(r"(\d+)(?:([kmgt])b?)?", re.IGNORECASE)
_MIB_PER_UNIT = {"k": 1 / 1024, "m": 1, "g": 1024, "t": 1024 * 1024}


@dataclass(frozen=True)
class RunLayout:
    """The processes the handoff's ``resources`` ask for, and the memory each node must have, None when not given."""

    nodes: int
    tasks: int
    cpus_per_task: int
    memory_mib: int | None

    def __str__(self) -> str:
        return (
            f"{_counted(self.tasks, 'process', 'processes')} of {_counted(self.cpus_per_task, 'CPU', 'CPUs')} "
            f"on {_counted(self.nodes, 'node', 'nodes')}"
        )


def _counted(count: int, one: str, more: str) -> str:
    """``count`` with its noun: ``1 node``, ``2 nodes``."""
    return f"{count} {one if count == 1 else more}"


def run_layout(resources: Mapping[str, Any]) -> RunLayout:
    """The layout of a handoff's checked Slurm ``resources``.

    ``mem`` is a node's memory.  ``mem_per_cpu`` counts for the CPUs of the processes the fullest node has at the
    least.
    """
    nodes, tasks, cpus_per_task = (
        int(resources[key]) for key in ("nodes", "ntasks", "cpus_per_task")
    )
    memory_mib = _memory_mib(resources.get("mem", ""))
    per_cpu = _memory_mib(resources.get("mem_per_cpu", ""))
    if memory_mib is None and per_cpu is not None:
        memory_mib = per_cpu * cpus_per_task * math.ceil(tasks / nodes)
    return RunLayout(nodes, tasks, cpus_per_task, memory_mib)


def job_problems(
    job: Mapping[str, str], run: RunLayout, *, submitted_as: tuple[str, str] | None
) -> list[str]:
    """What the job with the environment ``job`` lacks for ``run``, one sentence each; empty when it can hold it.

    ``submitted_as`` are the job's own ``SLURM_NTASKS`` and ``SLURM_CPUS_PER_TASK``, empty when it had none, for a
    launcher that starts the processes the job was submitted for (``mpirun``), so that a larger job would start
    more of them.  It is None for ``srun``, which is told what to start.
    """
    cpus = _cpus_of_nodes(job.get("SLURM_JOB_CPUS_PER_NODE", ""))
    if cpus is None:
        return [
            "Slurm does not state the CPUs of its nodes (SLURM_JOB_CPUS_PER_NODE), as it does for every job "
            "but a heterogeneous one"
        ]
    problems: list[str] = []
    if len(cpus) < run.nodes:
        problems.append(f"it has {len(cpus)} of the {run.nodes} nodes")
    by_node = sorted((count // run.cpus_per_task for count in cpus), reverse=True)
    room = sum(by_node[: run.nodes])
    if room < run.tasks:
        problems.append(
            f"it has {_listed(cpus)} CPUs on a node, which is room for {room} of the {run.tasks} processes"
        )
    memory = _memory_of_nodes(job, cpus)
    if memory is not None and run.memory_mib is not None:
        enough = sum(size >= run.memory_mib for size in memory)
        if enough < min(run.nodes, len(cpus)):
            problems.append(
                f"it has {_listed(memory)} MiB of memory on a node, and the run needs {run.memory_mib} MiB"
            )
    if submitted_as is not None and (len(cpus), *submitted_as) != (
        run.nodes,
        str(run.tasks),
        str(run.cpus_per_task),
    ):
        problems.append(
            "a launcher other than srun starts the processes a job was submitted for, so the job must be "
            "submitted with exactly the run's --nodes, --ntasks and --cpus-per-task"
        )
    return problems


def _cpus_of_nodes(stated: str) -> tuple[int, ...] | None:
    """The CPUs of each node from ``72(x2),36``; None when ``stated`` is not of this form."""
    cpus: list[int] = []
    for part in stated.split(","):
        match = _CPUS_OF_NODES.fullmatch(part)
        if match is None:
            return None
        cpus.extend([int(match[1])] * int(match[2] or 1))
    return tuple(cpus)


def _memory_of_nodes(
    job: Mapping[str, str], cpus: tuple[int, ...]
) -> tuple[int, ...] | None:
    """The job's memory on each node, None when it states none.

    Slurm sets one of the two variables.  Both at once are left over from another job, and 0 is all the memory
    of a node, a size the job does not state.
    """
    per_node = _memory_mib(job.get("SLURM_MEM_PER_NODE", ""))
    per_cpu = _memory_mib(job.get("SLURM_MEM_PER_CPU", ""))
    if bool(per_node) == bool(per_cpu):
        return None
    return tuple(per_node or (per_cpu or 0) * count for count in cpus)


def _memory_mib(size: object) -> int | None:
    """A memory size as Slurm reads one, in MiB: ``8G``, ``512M``, ``8192``; None when it is not one."""
    match = _MEMORY_SIZE.fullmatch(str(size))
    if match is None:
        return None
    return math.ceil(int(match[1]) * _MIB_PER_UNIT[(match[2] or "m").lower()])


def _listed(values: tuple[int, ...]) -> str:
    """The value of each node: ``16`` when all have the same, else ``16, 8``."""
    return str(values[0]) if len(set(values)) == 1 else ", ".join(map(str, values))
