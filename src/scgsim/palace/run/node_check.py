"""The node check: before a Slurm job's solve, every rank measures its node, and a bad node stops the job.

A job whose nodes are not as allocated, or one of whose ranks is far slower than the others, stops before
Palace starts.  A long multi-node run is paid for by its time limit.  One bad node (seen: a node whose memory copies ran about
26 times slower than its neighbours', with its cores, its single-core speed and its network normal) can keep the
whole job running to its limit, so the check costs about half a minute to save that.

With the check on, the run script runs it after the setup commands, the check of the run folder and the cleanup,
and before Palace's dry run, through the copy of this module in the run folder (``NODE_CHECK_SCRIPT``)::

    timeout 120 srun python3 metadata/node_check.py probe metadata/node_check_probes/<job> <start>
    python3 metadata/node_check.py judge <run folder> --probes metadata/node_check_probes/<job> --ranks N \\
        --cores-per-rank C --slowdown-limit L --launch-exit-code <the launcher's exit code>

``probe`` runs once per rank, started by the launcher the solver is started by (``srun`` unless the handoff
names another), so each rank measures the node, the cores and the binding the solver's rank would get.  It
records the rank's host, its rank number and the logical CPUs it may run on, then waits for ``<start>``, a time the
script sets ``START_DELAY_S`` ahead so that every rank has started by then.  From that moment each rank times,
in the same slots as every other rank, a single-core pure-Python loop and then copies of a memory buffer; it
writes what it found into the job's folder in ``NODE_CHECK_PROBES``.

``judge`` reads every measurement in the job's folder and fails the check when

1. the ranks that reported are not the job's ``N`` ranks: one is missing (it hung past the timeout, or did not
   start) or a rank number is reported twice or not at all;
2. a rank may run on fewer than ``C`` logical CPUs, the job's ``cpus_per_task``.  More is no failure: a rank
   bound to whole cores of a node with two hardware threads per core may run on both threads of each;
3. two ranks on one host may run on one logical CPU;
4. a rank's loop or copy took more than ``L`` times its reference: the time that the fastest quarter of the ranks
   stay within.  Slow ranks do not move it while a quarter of the ranks are healthy, so with as many ranks on
   each node one slow node of two is found; the median would be slow itself.  Ranks on one node share its
   memory, so a copy on a node with fewer ranks counts as longer, by the ratio of the two numbers of ranks.
   So a slow node with fewer ranks is held against the times of a full one: where healthy copies take 4 s on a
   node with 48 ranks and 1 s on one with 16, the ranks of the latter fail above ``L`` times 4 s, not 1 s.

A measurement that cannot be read, or holds a time that no rank can take, fails the check too (``_is_probe``).

It writes ``NODE_CHECK_RECORD``, removes the measurements, prints one line per failing rank and a last line with
the verdict, and exits 0 when the check passed and ``FAILED_EXIT_CODE`` when it failed.  ``L`` is a limit on the
machine's health, not a scientific threshold: it tells a node an order of magnitude slow from the few per cent by
which healthy ranks differ.  The ranks are compared with one another only: when fewer than a quarter are healthy,
the reference can be a slow rank's and hide other slow ones, and when all are equally slow, as in a job on one slow
node, the check passes.  Its medians, held against those of an earlier job, show that.

Like the receipt recorder, the copy carries the contracts' text in place of their imports
(``standalone_copy``), so it runs with only a Python interpreter, 3.10 or later.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import socket
import statistics
import sys
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TypedDict, TypeGuard

from scgsim.contracts.palace_run_folder import (
    NODE_CHECK_PROBES,
    NODE_CHECK_RECORD,
    NODE_CHECK_SCHEMA,
    NodeCheckRank,
    NodeCheckRecord,
    utc_timestamp,
    write_json_atomic,
)

SLOWDOWN_LIMIT = 3.0
"""The default slowdown limit: a rank fails when its loop or its copy takes more than this many times the
reference (``_references``).  The node found slow took 26 times the median of its job; the healthy ranks of a
job on one node stayed within 1.02 times theirs."""
FAILED_EXIT_CODE = 3
"""The exit code of a failed node check, the judge's and the run script's."""
START_DELAY_S = 25
"""How far ahead of the launch the script sets the common start time: time for the launcher to start every rank.
A check of 70 ranks on 10 nodes took about 35 s in all."""
LAUNCH_TIMEOUT_S = 120
"""How long the script lets the launcher run the probes before ending it; a rank that hangs is then missing, and
no time that a rank reports is longer."""
SLOT_S = 10.0
"""The length of each timed slot: the loop's from the start time, the copy's from one slot later."""
CPU_ITERATIONS = 15_000_000
"""The iterations of the single-core loop: well under a second of one core."""
MEMORY_MIB = 512
"""The size of the buffer each rank copies.  A rank holds it and one copy at a time, about 1 GiB."""
MEMORY_COPIES = 4
"""How many copies of the buffer each rank times."""

_RANK_VARIABLES = ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK", "SLURM_PROCID")
"""Where a launcher puts the rank number, in the order read.  ``SLURM_PROCID`` is last: inside a batch job every
process inherits the job's own, 0, so only ``srun`` sets it to the rank."""
_PHASES = (("cpu_s", "single-core loop"), ("memory_s", "memory copy"))
"""The timed phases: the field of each rank's time and how a line names it."""


class RankProbe(TypedDict):
    """What one rank's probe found: written by ``probe`` into ``NODE_CHECK_PROBES``, read by ``judge``.

    ``rank`` is None when the launcher set none of the rank variables.  ``late_s`` is how long after the common
    start time the rank started; a rank started late still runs its two phases one slot apart.
    """

    rank: int | None
    host: str
    pid: int
    cores: list[int]
    late_s: float
    cpu_s: float
    memory_s: float


def _script_main() -> None:
    """Run the step the run script asks for: ``probe`` on each rank, then ``judge`` once."""
    step = sys.argv[1:2]
    if step == ["probe"]:
        raise SystemExit(_probe(sys.argv[2:]))
    if step == ["judge"]:
        raise SystemExit(_judge(sys.argv[2:]))
    print(
        f"usage: {sys.argv[0]} probe <folder> <start> | judge <run folder> ...",
        file=sys.stderr,
    )
    raise SystemExit(2)


# ---- probe: on each rank ------------------------------------------------------------------------------


def _probe(argv: list[str]) -> int:
    """Measure this rank in the common slots and write what it found; one file per process."""
    parser = argparse.ArgumentParser(description="Measure one rank's node.")
    parser.add_argument("folder", type=Path, help="Where the ranks write.")
    parser.add_argument("start", type=float, help="The common start, in Unix seconds.")
    args = parser.parse_args(argv)
    host = socket.gethostname().split(".")[0]
    cores = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    late_s = max(0.0, time.time() - args.start)
    _wait_until(args.start)
    cpu_s = _cpu_seconds()
    _wait_until(args.start + SLOT_S)
    memory_s = _memory_seconds()
    probe: RankProbe = {
        "rank": _rank(),
        "host": host,
        "pid": os.getpid(),
        "cores": cores,
        "late_s": late_s,
        "cpu_s": cpu_s,
        "memory_s": memory_s,
    }
    args.folder.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.folder / f"{host}-{os.getpid()}.json", probe)
    return 0


def _rank() -> int | None:
    """The rank number the launcher gave this process, None when it gave none."""
    for variable in _RANK_VARIABLES:
        value = os.environ.get(variable, "")
        if value.isdigit():
            return int(value)
    return None


def _wait_until(moment: float) -> None:
    """Sleep until Unix time ``moment``; return at once when it has passed."""
    delay = moment - time.time()
    if delay > 0:
        time.sleep(delay)


def _cpu_seconds() -> float:
    """The time of ``CPU_ITERATIONS`` turns of a pure-Python loop on one core."""
    started = time.perf_counter()
    total = 0
    for number in range(CPU_ITERATIONS):
        total += number * number
    return time.perf_counter() - started


def _memory_seconds() -> float:
    """The time of ``MEMORY_COPIES`` copies of a ``MEMORY_MIB`` buffer, each freed before the next."""
    # Filled, so the copies read memory the buffer holds rather than the kernel's shared page of zeros.
    buffer = bytearray(b"\x5a") * (MEMORY_MIB * 1024 * 1024)
    started = time.perf_counter()
    for _ in range(MEMORY_COPIES):
        copy = bytes(buffer)
        del copy
    return time.perf_counter() - started


# ---- judge: once, after every rank ---------------------------------------------------------------------


def _judge(argv: list[str]) -> int:
    """Judge the ranks' measurements, write the record, remove the measurements and say the verdict."""
    parser = argparse.ArgumentParser(description="Judge the node check of a run.")
    parser.add_argument("run_dir", type=Path, help="The run folder of the handoff.")
    parser.add_argument("--probes", required=True, help="Where this job's ranks wrote.")
    parser.add_argument("--ranks", type=int, required=True)
    parser.add_argument("--cores-per-rank", type=int, required=True)
    parser.add_argument("--slowdown-limit", type=float, required=True)
    parser.add_argument("--launch-exit-code", type=int, required=True)
    args = parser.parse_args(argv)
    if min(args.ranks, args.cores_per_rank) < 1:
        parser.error("--ranks and --cores-per-rank must be at least 1")
    if not is_slowdown_limit(args.slowdown_limit):
        parser.error("--slowdown-limit must be a finite number more than 1")
    root = args.run_dir.expanduser().resolve()
    probes, unreadable = _read_probes(root / args.probes)
    record = node_check_record(
        probes,
        expected_ranks=args.ranks,
        cores_per_rank=args.cores_per_rank,
        slowdown_limit=args.slowdown_limit,
        launch_exit_code=args.launch_exit_code,
        unreadable=unreadable,
    )
    write_json_atomic(root / NODE_CHECK_RECORD, record)
    shutil.rmtree(root / NODE_CHECK_PROBES, ignore_errors=True)
    for line in verdict_lines(record):
        print(line, file=sys.stderr if record["verdict"] == "failed" else sys.stdout)
    return 0 if record["verdict"] == "passed" else FAILED_EXIT_CODE


def is_slowdown_limit(value: object) -> bool:
    """Whether ``value`` can be the limit: a finite number more than 1, as healthy ranks differ a little."""
    return _is_finite(value) and value > 1


def _read_probes(folder: Path) -> tuple[list[RankProbe], list[str]]:
    """The measurements in ``folder``, and the names of the files that could not be read as one."""
    probes: list[RankProbe] = []
    unreadable: list[str] = []
    paths = sorted(folder.glob("*.json")) if folder.is_dir() else []
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = None
        if _is_probe(payload):
            probes.append(payload)
        else:
            unreadable.append(path.name)
    return probes, unreadable


def _is_probe(payload: object) -> TypeGuard[RankProbe]:
    """Whether ``payload`` has every field of a ``RankProbe``, each of its type and each time a possible one.

    A timed phase takes more than 0 s, and less than the launcher has for the whole check.
    """
    if not isinstance(payload, dict):
        return False
    rank, cores = payload.get("rank"), payload.get("cores")
    late = payload.get("late_s")
    return (
        (rank is None or _is_count(rank))
        and isinstance(payload.get("host"), str)
        and _is_count(payload.get("pid"))
        and isinstance(cores, list)
        and all(_is_count(core) for core in cores)
        and _is_finite(late)
        and all(
            _is_finite(payload.get(field)) and 0 < payload[field] <= LAUNCH_TIMEOUT_S
            for field, _ in _PHASES
        )
    )


def _is_finite(value: object) -> TypeGuard[float]:
    """Whether ``value`` is a number that is finite as a float, and not a boolean."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and abs(value) <= sys.float_info.max
    )


def _is_count(value: object) -> bool:
    """Whether ``value`` is a non-negative integer and not a boolean."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def node_check_record(  # noqa: PLR0913 -- the check's settings, each one independent
    probes: Sequence[RankProbe],
    *,
    expected_ranks: int,
    cores_per_rank: int,
    slowdown_limit: float,
    launch_exit_code: int,
    unreadable: Sequence[str] = (),
) -> NodeCheckRecord:
    """The node-check record of ``probes``: each rank's verdict, and the check's.

    A rank fails for its rank number, its cores or its times (conditions 1 to 4 of the module); the check fails
    when a rank does, or when a rank did not report (``problems``).
    """
    reasons: list[list[str]] = [[] for _ in probes]
    problems = _rank_number_problems(probes, expected_ranks, reasons)
    problems.extend(f"measurement {name} could not be read" for name in unreadable)
    _check_cores(probes, cores_per_rank, reasons)
    medians = {field: _median(probe[field] for probe in probes) for field, _ in _PHASES}
    references = _references(probes)
    _check_times(probes, references, slowdown_limit, reasons)
    ranks = sorted(map(_rank_entry, probes, references, reasons), key=_by_rank)
    failed = [entry for entry in ranks if entry["verdict"] == "failed"]
    return {
        "schema": NODE_CHECK_SCHEMA,
        "verdict": "failed" if problems or failed else "passed",
        "expected_ranks": expected_ranks,
        "cores_per_rank": cores_per_rank,
        "slowdown_limit": slowdown_limit,
        "launch_exit_code": launch_exit_code,
        "work": {
            "cpu_iterations": CPU_ITERATIONS,
            "memory_mib": MEMORY_MIB,
            "memory_copies": MEMORY_COPIES,
            "slot_s": SLOT_S,
        },
        "median_cpu_s": medians["cpu_s"],
        "median_memory_s": medians["memory_s"],
        "problems": problems,
        "failing_hosts": sorted({entry["host"] for entry in failed}),
        "ranks": ranks,
        "timestamp_utc": utc_timestamp(),
    }


def _rank_number_problems(
    probes: Sequence[RankProbe], expected_ranks: int, reasons: list[list[str]]
) -> list[str]:
    """Condition 1: each rank from 0 to ``expected_ranks - 1`` reported once, and nothing else did.

    A probe with no rank, one out of range or one reported twice fails itself; a rank that did not report is a
    problem of the check, since no host is known for it.
    """
    counts: dict[int, int] = {}
    for probe in probes:
        if probe["rank"] is not None:
            counts[probe["rank"]] = counts.get(probe["rank"], 0) + 1
    for probe, why in zip(probes, reasons, strict=True):
        rank = probe["rank"]
        if rank is None:
            why.append(
                "the launcher gave it no rank number ("
                + ", ".join(_RANK_VARIABLES)
                + ")"
            )
        elif not 0 <= rank < expected_ranks:
            why.append(
                f"rank {rank} is not one of the job's ranks 0 to {expected_ranks - 1}"
            )
        elif counts[rank] > 1:
            why.append(f"rank {rank} was reported by {counts[rank]} processes")
    missing = [rank for rank in range(expected_ranks) if rank not in counts]
    problems: list[str] = []
    if len(probes) != expected_ranks:
        problems.append(f"{len(probes)} of the job's {expected_ranks} ranks reported")
    if missing:
        problems.append("no measurement from rank " + _numbers(missing))
    return problems


def _check_cores(
    probes: Sequence[RankProbe], cores_per_rank: int, reasons: list[list[str]]
) -> None:
    """Conditions 2 and 3: each rank may run on at least ``cores_per_rank`` CPUs, none of them another rank's on its host.

    The CPUs are logical CPUs, as the operating system numbers them.  A rank may have more than it asked for:
    bound to whole cores, it may run on both hardware threads of each, which is not a rank short of CPUs.
    """
    for probe, why in zip(probes, reasons, strict=True):
        if len(probe["cores"]) < cores_per_rank:
            why.append(
                f"it may run on {_counted(len(probe['cores']), 'CPU')} ({_numbers(probe['cores'])}), "
                f"fewer than its {cores_per_rank}"
            )
    for first, second in _pairs_on_one_host(probes):
        shared = sorted(set(probes[first]["cores"]) & set(probes[second]["cores"]))
        if shared:
            reasons[first].append(
                f"it shares CPUs {_numbers(shared)} with rank {probes[second]['rank']}"
            )
            reasons[second].append(
                f"it shares CPUs {_numbers(shared)} with rank {probes[first]['rank']}"
            )


def _pairs_on_one_host(probes: Sequence[RankProbe]) -> Iterable[tuple[int, int]]:
    """Each pair of probes, by index, that ran on one host."""
    for first, probe in enumerate(probes):
        for second in range(first + 1, len(probes)):
            if probes[second]["host"] == probe["host"]:
                yield first, second


def _check_times(
    probes: Sequence[RankProbe],
    references: Sequence[dict[str, float]],
    slowdown_limit: float,
    reasons: list[list[str]],
) -> None:
    """Condition 4: no phase of a rank took more than ``slowdown_limit`` times the rank's reference for it."""
    for probe, expected, why in zip(probes, references, reasons, strict=True):
        for field, label in _PHASES:
            value, reference = probe[field], expected[field]
            if value > slowdown_limit * reference:
                why.append(
                    f"its {label} took {value:.3f} s, {value / reference:.1f} times the reference "
                    f"{reference:.3f} s (limit {slowdown_limit:g})"
                )


def _references(probes: Sequence[RankProbe]) -> list[dict[str, float]]:
    """For each probe, the time of each phase it is held against: what the fastest quarter of the ranks stay within.

    The copies of all ranks on a host share its memory, so each rank of a host with three times the ranks may
    take three times as long, and be healthy.  For a rank on such a host the copies of the ranks on emptier
    hosts count as that much longer.  The loop shares nothing.
    """
    ranks_on = Counter(probe["host"] for probe in probes)
    by_ranks = {
        ranks: {
            "cpu_s": _fastest_quarter(probe["cpu_s"] for probe in probes),
            "memory_s": _fastest_quarter(
                probe["memory_s"] * max(1.0, ranks / ranks_on[probe["host"]])
                for probe in probes
            ),
        }
        for ranks in set(ranks_on.values())
    }
    return [by_ranks[ranks_on[probe["host"]]] for probe in probes]


def _fastest_quarter(times: Iterable[float]) -> float:
    """The time that the fastest quarter of the ranks, rounded up, stay within."""
    ordered = sorted(times)
    return ordered[math.ceil(len(ordered) / 4) - 1]


def _median(values: Iterable[float]) -> float | None:
    """The median of ``values``, None when there are none."""
    present = list(values)
    return statistics.median(present) if present else None


def _rank_entry(
    probe: RankProbe, reference: dict[str, float], reasons: list[str]
) -> NodeCheckRank:
    """One rank as the record lists it, with what it was held against and its verdict."""
    return {
        "rank": probe["rank"],
        "host": probe["host"],
        "cores": probe["cores"],
        "cpu_s": probe["cpu_s"],
        "memory_s": probe["memory_s"],
        "reference_cpu_s": reference["cpu_s"],
        "reference_memory_s": reference["memory_s"],
        "late_s": probe["late_s"],
        "verdict": "failed" if reasons else "passed",
        "reasons": reasons,
    }


def _by_rank(entry: NodeCheckRank) -> tuple[bool, int]:
    """The order of the record's ranks: by rank number, a rank without one last."""
    return entry["rank"] is None, entry["rank"] or 0


def verdict_lines(record: NodeCheckRecord) -> list[str]:
    """What the judge prints: one line per problem and failing rank, then the verdict.

    A rank without the memory for its copy is ended by Slurm and only missing here, which reads like a bad node:
    a line of its own says what a rank needs.
    """
    lines = [f"node check: {problem}" for problem in record["problems"]]
    if len(record["ranks"]) < record["expected_ranks"]:
        lines.append(
            f"node check: each rank needs a little more than {2 * MEMORY_MIB / 1024:g} GiB of memory for the check; "
            "Slurm can end one whose job requested less, and it is then missing here"
        )
    lines.extend(
        f"node check: rank {entry['rank']} on {entry['host']}: {reason}"
        for entry in record["ranks"]
        for reason in entry["reasons"]
    )
    launcher = (
        f"; the launcher exited {record['launch_exit_code']}"
        if record["launch_exit_code"] != 0
        else ""
    )
    if record["verdict"] == "failed":
        hosts = ", ".join(record["failing_hosts"]) or "no host named"
        lines.append(
            f"node check failed ({hosts}){launcher}: Palace was not started; see {NODE_CHECK_RECORD}"
        )
        return lines
    hosts = {entry["host"] for entry in record["ranks"]}
    lines.append(
        f"node check passed: {_counted(len(record['ranks']), 'rank')} on {_counted(len(hosts), 'host')}, median single-core loop "
        f"{record['median_cpu_s']:.3f} s and memory copy {record['median_memory_s']:.3f} s, "
        f"limit {record['slowdown_limit']:g}{launcher}"
    )
    return lines


def _counted(count: int, noun: str) -> str:
    """``count`` and ``noun``, plural unless ``count`` is 1: ``1 core``, ``16 cores``."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _numbers(values: Sequence[int]) -> str:
    """Sorted numbers as ranges: ``0-15`` or ``48-55,104-111``."""
    ranges: list[str] = []
    ordered = sorted(values)
    start = 0
    for index in range(1, len(ordered) + 1):
        if index == len(ordered) or ordered[index] != ordered[index - 1] + 1:
            first, last = ordered[start], ordered[index - 1]
            ranges.append(str(first) if first == last else f"{first}-{last}")
            start = index
    return ",".join(ranges)


if __name__ == "__main__":
    _script_main()
