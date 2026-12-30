"""Where each AMR pass's time and memory went, by phase, from the timers Palace records in its ``palace.json``.

Palace times each phase of a run (its ``Timer`` phases: Initialization, Linear Solve, Estimation, ...).  At the end
of every pass it writes, for each phase, the seconds on MPI rank 0, how many times rank 0 ran it and how much the
peak memory of a node rose while it ran, all counted from the start of the run.  The phases do not overlap: time in
an inner phase, such as Preconditioner inside Linear Solve, is not counted in the outer one, so together they make
up the run's time.

This module reads those timers (``recorded_phase_timers``) and turns them into the cost of one pass, grouped
(``pass_phase_costs``).  The timing table in Palace's log adds only how each phase's time spread over the ranks,
so the log is not read.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from scgsim.palace.results.inspection_records import PhaseCost, PhaseTimers

PHASE_GROUPS: dict[str, tuple[str, ...]] = {
    "initialization": ("Initialization", "MPIStartup", "MeshPreprocessing"),
    "operator_construction": (
        "OperatorConstruction",
        "WavePorts",
        "Eigenproblem",
        "Fieldreconstruction",
        "Modepostprocessing",
    ),
    "linear_solve": (
        "LinearSolve",
        "InitialGuess",
        "Setup",
        "Preconditioner",
        "SubdomainSolve",
        "CoarseSolve",
    ),
    "eigenvalue_solve": ("EigenvalueSolve", "Div.-FreeProjection"),
    "error_estimation": ("Estimation", "Construction", "Solve"),
    "mesh_adaptation": ("Adaptation", "Rebalancing"),
    "postprocessing": ("Postprocessing", "FarFields", "DiskIO"),
    "field_output": ("Paraview", "Gridfunction"),
}
"""Each group and the Palace phases it adds up, by their ``palace.json`` names, in Palace's order.

A group is one of Palace's outer phases with the phases inside it (Palace's ``Setup`` is the linear solver's
setup, ``Construction`` and ``Solve`` are the error estimator's), except that the field files (``Paraview``,
``Gridfunction``) are their own group, ``DiskIO`` joins post-processing and the divergence-free projection,
which only Palace's eigenvalue solvers run, joins the eigenvalue solve.  ``MPIStartup`` and
``InitialGuess`` are there from Palace 0.20.0 on, and ``SubdomainSolve`` in a later one.  The wave-port phases under
``WavePorts`` are those of the Palace builds that time them apart.  Every other phase goes to ``OTHER``.
"""

OTHER = "other"
"""The group of every phase ``PHASE_GROUPS`` does not name: time stepping, the adaptive-sweep model and any
phase a later Palace adds, so no time or memory is left out."""

RUN_START = PhaseTimers(seconds={}, counts={}, peak_node_memory_growth_mb={})
"""The timers before a run's first pass: no phase has run."""

_TOTAL = "Total"


def recorded_phase_timers(
    palace_payload: Mapping[str, Any] | None,
) -> PhaseTimers | None:
    """The per-phase timers of one pass's ``palace.json``; None unless it records all three for every phase.

    Palace writes ``ElapsedTime.Durations``, ``ElapsedTime.Counts`` and ``PeakNodeMemoryGrowthMegabytes.Max``
    for the same phases.  A file without one of them, or with a phase one of them lacks or a value that is
    not a finite non-negative number, records no usable split, and the pass reports none rather than part.
    """
    if palace_payload is None:
        return None
    elapsed = palace_payload.get("ElapsedTime")
    memory = palace_payload.get("PeakNodeMemoryGrowthMegabytes")
    if not isinstance(elapsed, dict) or not isinstance(memory, dict):
        return None
    seconds = _phase_numbers(elapsed.get("Durations"))
    counts = _phase_numbers(elapsed.get("Counts"))
    growth = _phase_numbers(memory.get("Max"))
    if seconds is None or counts is None or growth is None:
        return None
    if not seconds or not seconds.keys() == counts.keys() == growth.keys():
        return None
    if not all(value.is_integer() for value in counts.values()):
        return None
    return PhaseTimers(
        seconds=seconds,
        counts={phase: int(count) for phase, count in counts.items()},
        peak_node_memory_growth_mb=growth,
    )


def pass_phase_costs(
    timers: PhaseTimers | None, start: PhaseTimers | None
) -> dict[str, PhaseCost] | None:
    """The cost of each group of phases in one pass, from the timers at its end (``timers``) and its start.

    ``start`` is ``RUN_START`` for the first pass and the timers of the pass before it otherwise; it is None
    when the timers at the start of the pass are not known, and then no group's seconds are.  The result is
    None when the pass records no per-phase timers.
    """
    if timers is None:
        return None
    return {
        group: PhaseCost(
            seconds=_pass_seconds(timers, start, phases),
            peak_node_memory_growth_mb=_peak_growth(timers, phases),
            palace_phases=phases,
        )
        for group, phases in _grouped(timers.counts).items()
    }


def _phase_numbers(payload: Any) -> dict[str, float] | None:
    """A ``palace.json`` mapping of phase to number, without ``Total``; None for anything else."""
    if not isinstance(payload, dict):
        return None
    numbers: dict[str, float] = {}
    for phase, value in payload.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return None
        if not math.isfinite(value) or value < 0:
            return None
        if phase != _TOTAL:
            numbers[str(phase)] = float(value)
    return numbers


def _grouped(phases: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Each group's phases among ``phases``, in group order; ``OTHER`` takes every phase no group names."""
    present = tuple(phases)
    named = {phase for members in PHASE_GROUPS.values() for phase in members}
    groups = {
        group: tuple(phase for phase in members if phase in present)
        for group, members in PHASE_GROUPS.items()
    }
    groups[OTHER] = tuple(phase for phase in present if phase not in named)
    return groups


def _pass_seconds(
    timers: PhaseTimers, start: PhaseTimers | None, phases: tuple[str, ...]
) -> float | None:
    """The seconds the pass spent in ``phases``: None when the start is not known or none of them ran in it."""
    if start is None:
        return None
    ran = any(timers.counts[phase] > start.counts.get(phase, 0) for phase in phases)
    if not ran:
        return None
    return sum(
        timers.seconds[phase] - start.seconds.get(phase, 0.0) for phase in phases
    )


def _peak_growth(timers: PhaseTimers, phases: tuple[str, ...]) -> float | None:
    """How much ``phases`` raised the peak memory of a node so far; None when none of them has run yet."""
    if not any(timers.counts[phase] > 0 for phase in phases):
        return None
    return sum(timers.peak_node_memory_growth_mb[phase] for phase in phases)
