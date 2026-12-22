"""The convergence part of the summary: the verdict, why no further pass was solved, and every pass.

The verdict and what each criterion read are the run's ``ConvergenceCheck``; the size of each pass is the one the
trust report shows (``results.snapshots``).  A criterion's numbers are stored in the unit of Palace's tables; here
they are in SI units, by the same factor the results use, so the tracked frequency of a mode is the
``frequency_hertz`` of that mode.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
from typing import NamedTuple

from scgsim.contracts.palace_convergence import (
    ConvergenceCheck,
    ConvergencePlan,
    CriterionAtPass,
    PassFolder,
    PlannedCriterion,
    ValueAtPass,
    returned_passes,
)
from scgsim.contracts.palace_run_folder import (
    NATIVE_METADATA_NAME,
    OUTPUT_DIR,
    RETURNED_RECEIPT,
)
from scgsim.palace.results.convergence import SolverEnd, ended_at_pass_limit
from scgsim.palace.results.inspection_records import AmrPassSnapshot
from scgsim.palace.results.resolved_records import ResolvedRunData
from scgsim.palace.results.snapshots import collect_amr_passes
from scgsim.palace.results.tables import configured_mode_count
from scgsim.palace.results.unfinished_run import UnfinishedRunData
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared, internal

from .null_reasons import NullReasons
from .records import (
    SummaryConvergence,
    SummaryCriterion,
    SummaryPass,
    SummaryStopReason,
    ThresholdUnit,
    TrackedCriterion,
    TrackedValue,
    ValueUnit,
)

_NOT_DECLARED = "no convergence was declared for the run"
_NO_RECEIPT = "the run folder has no record of an end, so its passes are not read"
_FAILED = "the run failed, so no value it tracked is given"


class _Unit(NamedTuple):
    """The SI unit of a criterion's numbers, and what one of the plan's units is in it."""

    name: ValueUnit
    factor: float


_SI_UNITS = {
    "F": _Unit("farad", 1.0),
    "GHz": _Unit("hertz", 1e9),
    "1": _Unit("dimensionless", 1.0),
}
"""The SI unit of each unit a convergence plan stores numbers in (``PlannedCriterion.unit``)."""


def summary_convergence(
    run: ResolvedRunData | UnfinishedRunData,
) -> SummaryConvergence:
    """The declared convergence of ``run`` with its passes; a run that declared none has its passes' sizes only."""
    check, end = run.convergence, run.solver_end
    folders = _bound_passes(run)
    plan = _declared_plan(run)
    why = NullReasons()
    convergence: SummaryConvergence = {
        "verdict": why.null("verdict", _NO_RECEIPT)
        if check is None
        else check.verdict.state,
        "stop_reason": _stop_reason(run, folders, why),
        "converged_at_pass": _converged_at(check, why),
        "passes_allowed": why.null(
            "passes_allowed", "the configuration states no pass limit"
        )
        if end.passes_allowed is None
        else end.passes_allowed,
        "passes_in_a_row": why.null("passes_in_a_row", _NOT_DECLARED)
        if plan is None
        else plan.minimum_converged_passes,
        "criteria": []
        if plan is None
        else [_criterion(criterion) for criterion in plan.criteria],
        "passes": _passes(run, check, folders),
    }
    return why.attached(convergence)


def _declared_plan(run: ResolvedRunData | UnfinishedRunData) -> ConvergencePlan | None:
    """The convergence the run declared, which the handoff sealed; None when it declared none."""
    if isinstance(run, UnfinishedRunData):
        return run.convergence_plan
    return None if run.convergence is None else run.convergence.plan


def _converged_at(check: ConvergenceCheck | None, why: NullReasons) -> int | None:
    """The pass the run converged at."""
    if check is None:
        return why.null("converged_at_pass", _NO_RECEIPT)
    verdict = check.verdict
    if verdict.pass_number is not None:
        return verdict.pass_number
    return why.null(
        "converged_at_pass",
        _NOT_DECLARED
        if verdict.state == "not_declared"
        else "the run did not converge",
    )


def _stop_reason(
    run: ResolvedRunData | UnfinishedRunData,
    folders: tuple[PassFolder, ...],
    why: NullReasons,
) -> SummaryStopReason | None:
    """Why no further pass was solved: the receipt's ending, with a solver that ended by itself told apart."""
    end = run.solver_end
    if end.ending is None:
        return why.null("stop_reason", _NO_RECEIPT)
    if end.ending == "stopped_at_convergence":
        return "converged"
    if end.ending == "not_recorded":
        return "reason_not_recorded"
    if end.ending != "solver_ended":
        return end.ending
    if isinstance(run, UnfinishedRunData):
        return "run_failed"
    at_limit = ended_at_pass_limit(end, folders[-1].number if folders else None)
    if at_limit is None:
        return why.null("stop_reason", _unknown_limit(end))
    return "pass_limit_reached" if at_limit else "ended_before_pass_limit"


def _unknown_limit(end: SolverEnd) -> str:
    """Why it cannot be told whether a solver that ended by itself had reached its pass limit."""
    if end.passes_allowed is None:
        return "Palace ended by itself, and the configuration states no pass limit"
    return "Palace ended by itself, and no pass it returned records its number"


def _criterion(criterion: PlannedCriterion) -> SummaryCriterion:
    """One declared criterion, its threshold in percent or in the SI unit of what it tracks."""
    unit = _SI_UNITS[criterion.unit]
    in_percent = criterion.test == "percent_change"
    threshold_unit: ThresholdUnit = "percent" if in_percent else unit.name
    return {
        "name": criterion.name,
        "quantity": criterion.quantity,
        "value_unit": unit.name,
        "test": criterion.test,
        "threshold": criterion.threshold * _threshold_factor(criterion),
        "threshold_unit": threshold_unit,
    }


def _threshold_factor(criterion: PlannedCriterion) -> float:
    """What the threshold, and each number compared with it, is multiplied by: a percentage has no unit to change."""
    if criterion.test == "percent_change":
        return 1.0
    return _SI_UNITS[criterion.unit].factor


# ---- The passes -------------------------------------------------------------------------------------------


def _bound_passes(
    run: ResolvedRunData | UnfinishedRunData,
) -> tuple[PassFolder, ...]:
    """The passes the run returned, each recorded by the receipt; none for a run without one.

    Raises:
        ValueError: the results folder holds a pass the receipt does not record, so nothing says it is this run's.
    """
    recorded = _recorded_files(run)
    if recorded is None:
        return ()
    passes = returned_passes(run.run_dir / OUTPUT_DIR).passes
    for folder in passes:
        relative = _metadata_path(folder.path, run.run_dir)
        if relative not in recorded:
            raise ValueError(
                Declared(f"result file {relative}", RETURNED_RUN_FOLDER).refusal(
                    f"is not among the outputs {RETURNED_RECEIPT} records, so the pass is not known to be of this run"
                )
            )
    return passes


def _recorded_files(
    run: ResolvedRunData | UnfinishedRunData,
) -> Collection[str] | None:
    """The returned files the receipt records, whose hashes reading the run compared; None without a receipt."""
    if isinstance(run, ResolvedRunData):
        return {
            entry["path"]
            for entry in run.returned_receipt.output_files
            if entry.get("present") is True
        }
    return None if run.returned_receipt is None else run.receipt_paths


def _metadata_path(folder: Path, root: Path) -> str:
    return (folder / NATIVE_METADATA_NAME).relative_to(root).as_posix()


def _passes(
    run: ResolvedRunData | UnfinishedRunData,
    check: ConvergenceCheck | None,
    folders: tuple[PassFolder, ...],
) -> list[SummaryPass]:
    """Every returned pass with the size of its mesh and what the criteria read there."""
    if not folders:
        return []
    sizes = _pass_sizes(run)
    criteria = (
        {} if check is None else {item.number: item.criteria for item in check.passes}
    )
    return [
        _pass(
            folder,
            sizes.get(folder.number),
            None
            if isinstance(run, UnfinishedRunData)
            else criteria.get(folder.number, ()),
        )
        for folder in folders
    ]


def _pass_sizes(
    run: ResolvedRunData | UnfinishedRunData,
) -> dict[int, AmrPassSnapshot]:
    """The trust report's snapshot of each pass, by its number; only the sizes are read from it."""
    if isinstance(run, ResolvedRunData):
        problem, config = run.problem, run.provenance.config
    else:
        problem, config = run.prepared.problem, run.prepared.config
    collected = collect_amr_passes(
        run.run_dir, problem, None, None, mode_count=configured_mode_count(config)
    )
    return {item.pass_number: item for item in collected.passes}


def _pass(
    folder: PassFolder,
    size: AmrPassSnapshot | None,
    criteria: tuple[CriterionAtPass, ...] | None,
) -> SummaryPass:
    """One pass; ``criteria`` is None for a run that failed, whose tracked values are not given."""
    why = NullReasons()
    unread = folder.identity_problem or "Palace's record of the pass does not give it"
    elements = None if size is None else size.mesh_elements
    unknowns = None if size is None else size.degrees_of_freedom
    summary: SummaryPass = {
        "number": folder.number,
        "mesh_elements": why.null("mesh_elements", unread)
        if elements is None
        else elements,
        "degrees_of_freedom": why.null("degrees_of_freedom", unread)
        if unknowns is None
        else unknowns,
        "tracked": why.null("tracked", _FAILED)
        if criteria is None
        else [_tracked(item) for item in criteria],
    }
    return why.attached(summary)


def _tracked(item: CriterionAtPass) -> TrackedCriterion:
    """What one criterion read at one pass."""
    return {
        "criterion": item.criterion.name,
        "holds": item.holds,
        "values": [_tracked_value(item.criterion, value) for value in item.values],
    }


def _tracked_value(criterion: PlannedCriterion, value: ValueAtPass) -> TrackedValue:
    """One number in SI units, with what is compared with the threshold; pass 1 has no change to compare."""
    why = NullReasons()
    tracked: TrackedValue = {
        "name": value.label,
        "value": why.null("value", _reason(value))
        if value.value is None
        else value.value * _SI_UNITS[criterion.unit].factor,
        "measured": why.null("measured", _reason(value))
        if value.measured is None
        else value.measured * _threshold_factor(criterion),
        "holds": value.holds,
    }
    return why.attached(tracked)


def _reason(value: ValueAtPass) -> str:
    """Why the check has no such number."""
    if value.unavailable is None:
        raise ValueError(internal("a convergence value is missing without a reason"))
    return value.unavailable
