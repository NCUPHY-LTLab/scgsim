"""Whether a Slurm job that is already running can hold a handoff's Palace run, from what Slurm says of the job.

``sbatch run_palace.sbatch`` makes a job of the handoff's ``resources``.  A script started directly in a job
(``bash <run folder>/run_palace.sbatch``) gets the resources of that job instead, whoever submitted it, so the
script compares the two before the solve.  The recorder's ``check-job`` step does it in the run folder with the
functions here.

What Slurm says of a job is in the environment of its script and of the shell ``salloc`` opens (``sbatch(1)``,
``salloc(1)``, output environment variables):

``SLURM_JOB_CPUS_PER_NODE``
    the CPUs the job has on each of its nodes, as in ``72(x2),36``.  Every job states it, except a heterogeneous
    one, which states each component apart.
``SLURM_NTASKS``, ``SLURM_CPUS_PER_TASK``
    the ``--ntasks`` and ``--cpus-per-task`` the job was submitted with, only when it was.
``SLURM_MEM_PER_NODE``, ``SLURM_MEM_PER_CPU``
    its memory in MiB, one of the two, only when Slurm limits it.

A value the job does not state is not compared.  More than the run needs is no problem.
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_CPUS_OF_NODES = re.compile(r"(\d+)(?:\(x(\d+)\))?")
_MEMORY_SIZE = re.compile(r"(\d+)(?:([kmgt])b?)?", re.IGNORECASE)
_MIB_PER_UNIT = {"k": 1 / 1024, "m": 1, "g": 1024, "t": 1024 * 1024}


@dataclass(frozen=True)
class JobAllocation:
    """What Slurm states of the running job; None for what it does not state.

    ``cpus`` are the CPUs of each node, and ``memory_mib`` the memory of each, in the same order.
    """

    cpus: tuple[int, ...] | None
    tasks: int | None
    cpus_per_task: int | None
    memory_mib: tuple[int, ...] | None


@dataclass(frozen=True)
class RunLayout:
    """The processes the handoff's ``resources`` ask for, and the memory each node must have, None when not given."""

    nodes: int
    tasks: int
    cpus_per_task: int
    tasks_per_node: int | None
    memory_mib: int | None

    def __str__(self) -> str:
        return (
            f"{_counted(self.tasks, 'process', 'processes')} of {_counted(self.cpus_per_task, 'CPU', 'CPUs')} "
            f"on {_counted(self.nodes, 'node', 'nodes')}"
        )


def _counted(count: int, one: str, more: str) -> str:
    """``count`` with its noun: ``1 node``, ``2 nodes``."""
    return f"{count} {one if count == 1 else more}"


def job_allocation(
    environment: Mapping[str, str], *, tasks: str, cpus_per_task: str
) -> JobAllocation:
    """What ``environment`` states of the job.

    ``tasks`` and ``cpus_per_task`` are the job's ``SLURM_NTASKS`` and ``SLURM_CPUS_PER_TASK``, empty when it had
    none: the script replaces both by the run's own before the check.
    """
    cpus = _cpus_of_nodes(environment.get("SLURM_JOB_CPUS_PER_NODE", ""))
    return JobAllocation(
        cpus=cpus,
        tasks=int(tasks) if tasks.isdigit() else None,
        cpus_per_task=int(cpus_per_task) if cpus_per_task.isdigit() else None,
        memory_mib=_memory_of_nodes(environment, cpus),
    )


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
    environment: Mapping[str, str], cpus: tuple[int, ...] | None
) -> tuple[int, ...] | None:
    """The job's memory on each node, None when it states none.

    Slurm sets one of the two variables.  Both at once are left over from another job, and 0 is all the memory
    of a node, a size the job does not state.
    """
    per_node = _memory_mib(environment.get("SLURM_MEM_PER_NODE", ""))
    per_cpu = _memory_mib(environment.get("SLURM_MEM_PER_CPU", ""))
    if cpus is None or bool(per_node) == bool(per_cpu):
        return None
    return tuple(per_node or (per_cpu or 0) * count for count in cpus)


def _memory_mib(size: object) -> int | None:
    """A memory size as Slurm reads one, in MiB: ``8G``, ``512M``, ``8192``; None when it is not one."""
    match = _MEMORY_SIZE.fullmatch(str(size))
    if match is None:
        return None
    return math.ceil(int(match[1]) * _MIB_PER_UNIT[(match[2] or "m").lower()])


def run_layout(resources: Mapping[str, Any]) -> RunLayout:
    """The layout of a handoff's checked Slurm ``resources``.

    ``mem`` is a node's memory.  ``mem_per_cpu`` is multiplied by the CPUs of the processes the fullest node has
    at the least.
    """
    nodes, tasks = int(resources["nodes"]), int(resources["ntasks"])
    cpus_per_task = int(resources["cpus_per_task"])
    tasks_per_node = str(resources.get("ntasks_per_node", ""))
    per_cpu = _memory_mib(resources.get("mem_per_cpu", ""))
    memory_mib = (
        _memory_mib(resources["mem"])
        if "mem" in resources
        else None
        if per_cpu is None
        else per_cpu * cpus_per_task * math.ceil(tasks / nodes)
    )
    return RunLayout(
        nodes=nodes,
        tasks=tasks,
        cpus_per_task=cpus_per_task,
        tasks_per_node=int(tasks_per_node) if tasks_per_node.isdigit() else None,
        memory_mib=memory_mib,
    )


def job_problems(
    job: JobAllocation, run: RunLayout, launcher: Sequence[str]
) -> list[str]:
    """Why ``launcher`` cannot start ``run`` in ``job``, one sentence for each reason; empty when it can."""
    if job.cpus is None:
        return [
            "Slurm does not state the CPUs of its nodes (SLURM_JOB_CPUS_PER_NODE), as it does for every job "
            "but a heterogeneous one"
        ]
    problems: list[str] = []
    if len(job.cpus) < run.nodes:
        problems.append(f"it has {len(job.cpus)} of the {run.nodes} nodes")
    if job.tasks is not None and job.tasks < run.tasks:
        problems.append(
            f"it was submitted for {job.tasks} of the {run.tasks} processes (--ntasks)"
        )
    if job.cpus_per_task is not None and job.cpus_per_task < run.cpus_per_task:
        problems.append(
            f"it was submitted for {job.cpus_per_task} of the {run.cpus_per_task} CPUs of a process "
            "(--cpus-per-task)"
        )
    room = _room(job.cpus, run)
    if room < run.tasks:
        problems.append(
            f"its nodes have {_listed(job.cpus)} CPUs, which is room for {room} of the {run.tasks} processes"
        )
    if run.memory_mib and job.memory_mib is not None:
        enough = [memory for memory in job.memory_mib if memory >= run.memory_mib]
        if len(enough) < min(run.nodes, len(job.cpus)):
            problems.append(
                f"its nodes have {_listed(job.memory_mib)} MiB of memory, and the run needs "
                f"{run.memory_mib} MiB on each"
            )
    if not problems and not takes_layout_options(launcher):
        problems.extend(_other_launcher_problems(job.cpus, job, run, launcher[0]))
    return problems


def _room(cpus: Sequence[int], run: RunLayout) -> int:
    """How many of the run's processes the job's nodes hold, on as many nodes as the run takes."""
    by_node = [count // run.cpus_per_task for count in cpus]
    if run.tasks_per_node is not None:
        by_node = [min(count, run.tasks_per_node) for count in by_node]
    return sum(sorted(by_node, reverse=True)[: run.nodes])


def _listed(values: Sequence[int]) -> str:
    """The value of each node: ``16`` when all have the same, else ``16, 8``."""
    distinct = sorted(set(values), reverse=True)
    return str(distinct[0]) if len(distinct) == 1 else ", ".join(map(str, values))


def takes_layout_options(launcher: Sequence[str]) -> bool:
    """Whether ``launcher`` is ``srun``, which takes the number of nodes, processes and CPUs as its own options."""
    return Path(launcher[0]).name == "srun"


def _other_launcher_problems(
    cpus: Sequence[int], job: JobAllocation, run: RunLayout, name: str
) -> list[str]:
    """Why the launcher ``name``, which is not ``srun``, would not start ``run`` in a job that is large enough.

    A launcher such as ``mpirun`` starts what it reads of the job, so in a larger job it would start more
    processes than the handoff asks for, or put them on other nodes.
    """
    if (len(cpus), job.tasks, job.cpus_per_task or 1) == (
        run.nodes,
        run.tasks,
        run.cpus_per_task,
    ):
        return []
    return [
        f"the launcher {name} starts the processes a job was submitted for, so this job must be submitted for "
        "exactly the run's --nodes, --ntasks and --cpus-per-task"
    ]
