"""The whole summary of one run: its source, its Palace, how it ended, its two larger parts and what it cost.

Every value is read from the checked run (``ResolvedRunData``, ``UnfinishedRunData``) or from the results detached
from it; nothing is calculated here but a change of unit.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from importlib.metadata import version
from typing import Any, assert_never, cast

from scgsim.contracts.palace_run_folder import TOLD_TO_END, SourceInput
from scgsim.palace.results.convergence import SolverEnd
from scgsim.palace.results.finished_passes import FinishedPass, last_finished_pass
from scgsim.palace.results.inspection_records import PalaceFailureDiagnosis
from scgsim.palace.results.recorded_passes import RecordedPasses, inputs_problem
from scgsim.palace.results.resolved_records import ResolvedRunData
from scgsim.palace.results.unfinished_run import UnfinishedRunData
from scgsim.refusal import internal

from .convergence import passes_of, summary_convergence
from .null_reasons import NullReasons
from .physics import pass_physics, run_physics
from .records import (
    PALACE_VERSION_PATTERN,
    RESULT_SUMMARY_SCHEMA,
    FinishedPassPhysics,
    Problem,
    ResultSummary,
    Route,
    RunFailure,
    SummaryBenchmark,
    SummaryPalace,
    SummaryRun,
    SummarySource,
)

MEGABYTE = 2**20
"""The bytes of one of Palace's megabytes; a power of two, so the product is exact."""

_NO_PACKAGE = "the run was prepared without an input package"
_NO_RECEIPT = (
    "the run folder has no record of an end: the run was not started, has not ended, or was ended before its "
    "script could record it"
)
_NOT_CHECKED = "the run ended before its script looked at Palace"
_NO_STEP_FAILED = (
    "no step ended with an error; the run failed because its files are not those of a complete run: an output is "
    "missing, or an input changed while it ran"
)
_RUNNER_LOST = (
    "the program that watches the convergence ended without recording how Palace ended, so Palace's exit code is "
    "not known"
)
_EXITED_WITH_0 = "Palace ended with exit code 0, which does not say what failed"


def result_summary(run: ResolvedRunData | UnfinishedRunData) -> ResultSummary:
    """The summary of ``run``; one that did not complete has the last pass it finished, no physics and no benchmark."""
    why = NullReasons()
    completed = isinstance(run, ResolvedRunData)
    no_result = _no_result(run)
    returned = passes_of(run)
    other_model = None if completed else _other_model(run)
    last = None if completed else _last_finished(run, returned, other_model)
    summary: ResultSummary = {
        "schema": RESULT_SUMMARY_SCHEMA,
        "scgsim_version": version("scgsim"),
        "source": _source(run),
        "palace": _palace(_receipt(run)),
        "run": _run(run),
        "convergence": summary_convergence(run, returned, other_model, last),
        "physics": run_physics(run, why)
        if completed
        else why.null("physics", no_result),
        "last_finished_pass": why.null(
            "last_finished_pass", "the run completed; its results are in physics"
        )
        if completed
        else _finished_pass(run, last, other_model, why),
        "benchmark": _benchmark(run) if completed else why.null("benchmark", no_result),
    }
    return why.attached(summary)


def _no_result(run: ResolvedRunData | UnfinishedRunData) -> str:
    """Why a run that did not complete has no result."""
    return _NO_RECEIPT if _receipt(run) is None else "the run failed"


def _other_model(run: UnfinishedRunData) -> str | None:
    """Why the passes of ``run`` may be of another model than the prepared one; None when no input changed."""
    problem = (
        None if run.returned_receipt is None else inputs_problem(run.returned_receipt)
    )
    return None if problem is None else f"the run's receipt {problem}"


def _last_finished(
    run: UnfinishedRunData, returned: RecordedPasses | None, other_model: str | None
) -> FinishedPass | None:
    """The last pass the run finished, of the ``returned`` ones, None without one or when they may be of another model."""
    receipt = run.returned_receipt
    if receipt is None or returned is None or other_model is not None:
        return None
    return last_finished_pass(run, receipt, returned)


def _finished_pass(
    run: UnfinishedRunData,
    last: FinishedPass | None,
    other_model: str | None,
    why: NullReasons,
) -> FinishedPassPhysics | None:
    """The numbers of the ``last`` pass the run finished."""
    if last is None:
        no_pass = "the files the run returned show no finished pass"
        return why.null(
            "last_finished_pass",
            _NO_RECEIPT if run.returned_receipt is None else other_model or no_pass,
        )
    of_pass = NullReasons()
    return of_pass.attached(
        {"number": last.number, "physics": pass_physics(last.read(), of_pass)}
    )


def _receipt(run: ResolvedRunData | UnfinishedRunData) -> Mapping[str, Any] | None:
    """The returned receipt as the recorder wrote it; None for a run that has none."""
    if isinstance(run, ResolvedRunData):
        return run.provenance.returned_receipt
    return run.returned_receipt


def _source(run: ResolvedRunData | UnfinishedRunData) -> SummarySource:
    """The ids of the run's inputs and the SCGSim versions that wrote them."""
    records = run.provenance if isinstance(run, ResolvedRunData) else run.prepared
    package: SourceInput | None = records.source_input
    handoff = records.handoff_metadata
    why = NullReasons()
    source: SummarySource = {
        "problem": cast(Problem, handoff["problem"]),
        "route": cast(Route, handoff["route"]),
        "handoff_id": handoff["handoff_id"],
        "handoff_scgsim_version": handoff["source_revisions"]["scgsim"],
        "input_id": why.null("input_id", _NO_PACKAGE)
        if package is None
        else package["input_id"],
        "input_scgsim_version": why.null("input_scgsim_version", _NO_PACKAGE)
        if package is None
        else package["scgsim_version"],
    }
    return why.attached(source)


def _palace(receipt: Mapping[str, Any] | None) -> SummaryPalace:
    """The Palace the script checked before the solve, by what it printed and by content, never by its path."""
    found = None if receipt is None else receipt.get("runtime_compatibility")
    observed = found.get("observed_identity") if isinstance(found, Mapping) else None
    why = NullReasons()
    if not isinstance(observed, Mapping):
        reason = _NO_RECEIPT if receipt is None else _NOT_CHECKED
        return why.attached(
            {
                "version": why.null("version", reason),
                "upstream_release": why.null("upstream_release", reason),
                "executable_sha256": why.null("executable_sha256", reason),
                "binary_sha256": why.null("binary_sha256", reason),
            }
        )
    # The executable is Palace's binary, or a wrapper that announced the binary it starts.
    binary = observed.get("runtime_binary_sha256") or observed.get(
        "announced_binary_sha256"
    )
    printed = observed.get("native_git_tag")
    palace: SummaryPalace = {
        "version": printed
        if printed is not None and re.search(PALACE_VERSION_PATTERN, printed)
        else why.null(
            "version", "Palace did not print one version that is a release or a commit"
        ),
        "upstream_release": observed.get("supported_upstream_release")
        or why.null(
            "upstream_release", "the version is not of a release SCGSim supports"
        ),
        "executable_sha256": observed.get("executable_sha256")
        or why.null("executable_sha256", "the executable could not be read"),
        "binary_sha256": binary
        or why.null(
            "binary_sha256",
            "the executable did not name the one Palace binary it starts, or it could not be read",
        ),
    }
    return why.attached(palace)


def _run(run: ResolvedRunData | UnfinishedRunData) -> SummaryRun:
    """How the run ended, as its receipt says."""
    receipt = _receipt(run)
    why = NullReasons()
    if receipt is None:
        return why.attached(
            {
                "status": "not_recorded",
                "stage": why.null("stage", _NO_RECEIPT),
                "solve_started": why.null("solve_started", _NO_RECEIPT),
                "failure": why.null("failure", _NO_RECEIPT),
            }
        )
    ended: SummaryRun = {
        "status": "completed" if isinstance(run, ResolvedRunData) else "failed",
        "stage": receipt["execution_stage"],
        "solve_started": receipt["solver_invoked"],
        "failure": why.null("failure", "the run completed")
        if isinstance(run, ResolvedRunData)
        else _failure(run),
    }
    return why.attached(ended)


def _failure(run: UnfinishedRunData) -> RunFailure:
    """Why the run failed, in the diagnosis's own fixed words; its evidence names computers and is left out."""
    if run.failure is None:
        raise ValueError(internal("a failed run has no diagnosis"))
    why = NullReasons()
    failure: RunFailure = {
        "cause": run.failure.category,
        "exit_code": _failed_step_exit_code(run.failure, run.solver_end, why),
        "explanation": run.failure.summary,
    }
    return why.attached(failure)


def _failed_step_exit_code(
    failure: PalaceFailureDiagnosis, end: SolverEnd, why: NullReasons
) -> int | None:
    """The code the receipt records for the step the cause names, null when that says nothing about the failure.

    The receipt's own ``exit_code`` is not it: for a run stopped at convergence that is the code of the stop, and
    for one whose files were not complete it is 0.
    """
    match failure.category:
        case "node_check" | "config_compatibility":
            return failure.preflight_exit_code
        case "output_capture_error":
            return failure.tee_exit_code
        case "unknown" if end.ending not in TOLD_TO_END:
            return why.null("exit_code", _NO_STEP_FAILED)
        case (
            "unknown"
            | "solver_error"
            | "signal_killed"
            | "out_of_memory"
            | "time_limit"
            | "cancelled"
            | "convergence_stop"
        ):
            if end.runner_lost:
                return why.null("exit_code", _RUNNER_LOST)
            return failure.solver_exit_code or why.null("exit_code", _EXITED_WITH_0)
        case _:
            assert_never(failure.category)


def _benchmark(run: ResolvedRunData) -> SummaryBenchmark:
    """The time, memory and processes of the run's solve, as Palace recorded them."""
    cost = run.cost
    return {
        "solve_time_second": run.performance.durations["Total"],
        "peak_node_memory_byte": _bytes(cost.peak_node_memory_megabytes["Max"]),
        "peak_process_memory_byte": _bytes(cost.peak_memory_megabytes["Max"]),
        "process_count": _known(cost.mpi_size),
        "threads_per_process": _known(cost.openmp_threads),
    }


def _bytes(megabytes: float | None) -> float:
    return _known(megabytes) * MEGABYTE


def _known[Number: (int, float)](value: Number | None) -> Number:
    """A cost figure of a completed run, each of which reading the run required."""
    if value is None:
        raise ValueError(internal("a completed run lacks a cost figure"))
    return value
