"""Detached AMR, surface, selection and failure records used by Palace reports.

AMR means adaptive mesh refinement; surface EPR means energy participation ratio."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from scgsim.contracts.palace_convergence import SetAside
from scgsim.contracts.palace_run_folder import ExecutionStage


def pass_number(pass_index: int) -> int:
    """The pass a snapshot's ``pass_index`` is, as Palace counts its solves.

    Pass 1 is the solve on the input mesh, written to ``iteration1``; ``pass_index`` counts the refinements
    before the pass, so it is one less.
    """
    return pass_index + 1


@dataclass(frozen=True)
class SurfaceEprRecord:
    """One solver-native Surface-EPR row over a whole surface, bound to the sidecar rows it integrates.

    ``rows`` are the sidecar ``surface_epr_row`` ids; ``entities`` are the SGB Entities whose surfaces they
    are and ``nets`` their exact Nets.  ``sidewall_edge`` is ``gap`` or ``no_gap`` for a metal-air side-wall row
    of a conductor with a banded face, None for any other row.  ``lineage`` maps each face to the Entities that
    share it, as attribution only: it weights nothing.
    """

    index: int
    interface_type: str
    name: str
    rows: tuple[str, ...]
    face_kinds: tuple[str, ...]
    sidewall_edge: str | None
    entities: tuple[str, ...]
    nets: tuple[str, ...]
    attributes: tuple[int, ...]
    lineage: dict[str, dict[str, float]]
    participation: float
    quality_factor: float
    loss_tangent: float | None


@dataclass(frozen=True)
class SurfaceEprSeriesSnapshot:
    """Surface-EPR values for one mode or excitation at one solver snapshot."""

    pass_index: int
    source: str
    series_index: int
    series_kind: Literal["mode", "excitation"]
    records: tuple[SurfaceEprRecord, ...]
    quality_factor_total: float | None
    t1_seconds: float | None
    loss_status: Literal["available", "unavailable_missing", "unavailable_nonfinite"]


@dataclass(frozen=True)
class SurfaceMarginEprRecord:
    """One margin row: the union of the SGB bands from ``margin_um`` inwards, bound to its whole surface.

    The row is an ordinary Palace ``Dielectric`` row over the attributes of those bands, so it is one of
    the alternatives to its whole-surface row ``baseline_index`` and never adds to it.
    """

    index: int
    baseline_index: int
    margin_index: int
    margin_um: float
    bands: tuple[int, ...]
    interface_type: str
    name: str
    rows: tuple[str, ...]
    face_kinds: tuple[str, ...]
    entities: tuple[str, ...]
    nets: tuple[str, ...]
    attributes: tuple[int, ...]
    participation: float
    quality_factor: float
    loss_tangent: float | None


@dataclass(frozen=True)
class SurfaceMarginEprSeriesSnapshot:
    """Margin-row values for one mode or excitation at one source pass."""

    pass_index: int
    source: str
    series_index: int
    series_kind: Literal["mode", "excitation"]
    records: tuple[SurfaceMarginEprRecord, ...]


@dataclass(frozen=True)
class PhaseTimers:
    """Palace's timers of every phase at the end of one pass, as its ``palace.json`` records them.

    Each is keyed by Palace's phase name as ``palace.json`` writes it (``LinearSolve``, ``Preconditioner``,
    ...) and counts from the start of the run: ``seconds`` is ``ElapsedTime.Durations`` (the time on MPI rank
    0), ``counts`` is ``ElapsedTime.Counts`` (how many times rank 0 ran the phase) and
    ``peak_node_memory_growth_mb`` is ``PeakNodeMemoryGrowthMegabytes.Max`` (how much the peak memory of a
    node rose while the phase ran, on the node where it rose most).  ``Total`` is not a phase and is left out.
    """

    seconds: dict[str, float]
    counts: dict[str, int]
    peak_node_memory_growth_mb: dict[str, float]


@dataclass(frozen=True)
class AmrPassSnapshot:
    """One solver snapshot from an AMR pass or the final output folder ``results/palace``.

    ``pass_index`` counts the refinements before the pass (0 for the solve on the input mesh);
    ``pass_number`` is the pass as Palace counts its solves, from 1, as the folder records it.
    ``phase_timers`` are the per-phase timers of the pass's ``palace.json``, None when it records none.
    """

    pass_index: int
    source: str
    path: Path
    frequencies_ghz: tuple[float, ...] | None
    eig_columns: dict[str, tuple[float, ...]] | None
    port_epr: dict[str, tuple[float, ...]] | None
    capacitance_matrix_f: tuple[tuple[float, ...], ...] | None
    surface_epr: tuple[SurfaceEprSeriesSnapshot, ...] | None
    error_indicators: dict[str, float] | None
    error_norm: float | None
    degrees_of_freedom: int | None
    mesh_elements: int | None
    elapsed_total_s: float | None
    peak_node_memory_mb: float | None
    surface_margin_epr: tuple[SurfaceMarginEprSeriesSnapshot, ...] | None = None
    native_iteration: int | None = None
    phase_timers: PhaseTimers | None = None

    @property
    def pass_number(self) -> int:
        """The pass as Palace counts its solves (``pass_number``)."""
        return pass_number(self.pass_index)


@dataclass(frozen=True)
class PhaseCost:
    """One group of Palace phases in one AMR pass: the time the pass spent in them and the peak memory they raised.

    ``seconds`` is the time this pass spent in the group's phases, on MPI rank 0 as Palace records it.  It is
    None when no phase of the group ran in this pass, when the time of the pass cannot be told
    (``PassCostRecord.elapsed_pass_reason`` says why), and when the pass before it recorded no time by phase,
    since the seconds are the difference from that pass.

    ``peak_node_memory_growth_mb`` is how much the group's phases raised the peak memory of a node, from the
    start of the run to the end of this pass, on the node where it rose most.  A peak is the highest value so
    far, so like ``PassCostRecord.peak_node_memory_mb`` it is not split by pass.  It is None when no phase of
    the group has run yet.

    ``palace_phases`` are the Palace phases the group adds up, by their ``palace.json`` names.
    """

    seconds: float | None
    peak_node_memory_growth_mb: float | None
    palace_phases: tuple[str, ...]


@dataclass(frozen=True)
class PassCostRecord:
    """One AMR pass worth of solver cost, for this run and later accumulation.

    ``elapsed_cumulative_s`` is Palace's elapsed time from the start of the run to the end of this pass and
    ``elapsed_pass_s`` the time of this pass alone, the difference from the pass before; it is None when that
    difference cannot be told, and ``elapsed_pass_reason`` says why.  ``peak_node_memory_mb`` is the highest
    memory of a node so far.

    ``phases`` says where the time and memory of the pass went, one ``PhaseCost`` per group of Palace phases,
    in this order: ``initialization``, ``operator_construction``, ``linear_solve``, ``eigenvalue_solve``,
    ``error_estimation``, ``mesh_adaptation`` (the refinement that made this pass's mesh), ``postprocessing``,
    ``field_output`` (ParaView and grid-function files) and ``other`` (every phase no group names).  It is None
    when the pass's ``palace.json`` records no time and memory per phase.  Times are in seconds, memory in
    ``palace.json``'s megabytes (2**20 bytes).
    """

    pass_index: int
    source: str
    degrees_of_freedom: int | None
    mesh_elements: int | None
    elapsed_cumulative_s: float | None
    elapsed_pass_s: float | None
    seconds_per_million_dof: float | None
    peak_node_memory_mb: float | None
    phases: dict[str, PhaseCost] | None
    native_iteration: int | None = None
    elapsed_pass_reason: str | None = None


@dataclass(frozen=True)
class PalaceResultSelection:
    """The readable snapshot selected independently from the run outcome.

    ``selected_path`` is always relative to the run folder.  ``integrity`` is about the files of the snapshot only:

    * ``receipt_bound``: they are the ones the run returned, by the size and SHA-256 that its receipt records.
    * ``observed_unsealed``: they are what the folder holds now, which no receipt confirms.
    * ``unavailable``: no snapshot was selected.

    None of them says that the run solved the model that was prepared.  An input can have changed while the run ran; the
    receipt of a failed run names it, and one of a run prepared with SCGSim 4.5 or earlier does not say.
    """

    final_snapshot_status: Literal["readable", "missing", "unreadable"]
    selected_source: str | None
    selected_path: Path | None
    selected_pass_index: int | None
    reason: Literal[
        "final_snapshot",
        "last_pass_of_a_stopped_run",
        "latest_complete_iteration_after_failed_attempt",
        "no_complete_snapshot",
    ]
    integrity: Literal["receipt_bound", "observed_unsealed", "unavailable"]


FailureCategory = Literal[
    "node_check",
    "config_compatibility",
    "out_of_memory",
    "time_limit",
    "cancelled",
    "signal_killed",
    "convergence_stop",
    "solver_error",
    "output_capture_error",
    "unknown",
]
"""What a failed run's diagnosis attributes the failure to.

``time_limit``: Slurm ended the job at its time limit.  ``cancelled``: the run was told to end before that, for
example by ``scancel``.  A Slurm job that was told to end, and whose log does not say which of the two it was, is
``unknown``.
"""


@dataclass(frozen=True)
class PalaceFailureDiagnosis:
    """Evidence-based diagnosis that never changes the returned run status."""

    category: FailureCategory
    exit_code: int | None
    execution_stage: ExecutionStage | None
    solver_invoked: bool | None
    preflight_exit_code: int | None
    solver_exit_code: int | None
    tee_exit_code: int | None
    summary: str
    evidence: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class CollectedSnapshots:
    """Readable AMR snapshots plus the independently observed final-table status.

    ``final_reason`` says why the top level of ``results/palace`` is no pass of its own, when it is not;
    ``set_aside`` are the folders that are not read as passes, each with why.
    """

    passes: tuple[AmrPassSnapshot, ...]
    final_snapshot_status: Literal["readable", "missing", "unreadable"]
    final_reason: str | None = None
    set_aside: tuple[SetAside, ...] = ()
