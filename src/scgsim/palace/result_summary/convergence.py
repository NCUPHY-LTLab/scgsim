"""The convergence part of the summary: the verdict, why no further pass was solved, and every pass.

The verdict and what each criterion read are the run's ``ConvergenceCheck``; the size of each pass is the one the
trust report shows (``results.snapshots``).  A criterion's numbers are stored in the unit of Palace's tables; here
they are in SI units, by the same factor the results use, so the tracked frequency of a mode is the
``frequency_hertz`` of that mode.
"""

from __future__ import annotations

from typing import NamedTuple

from scgsim.contracts.palace_convergence import (
    ConvergenceCheck,
    ConvergencePlan,
    CriterionAtPass,
    PassFolder,
    PlannedCriterion,
    ValueAtPass,
)
from scgsim.palace.results.convergence import SolverEnd, ended_at_pass_limit
from scgsim.palace.results.finished_passes import FinishedPass
from scgsim.palace.results.inspection import PalaceProgress
from scgsim.palace.results.inspection_records import AmrPassSnapshot
from scgsim.palace.results.recorded_passes import (
    RecordedPasses,
    read_recorded_passes,
)
from scgsim.palace.results.resolved_records import ResolvedRunData
from scgsim.palace.results.unfinished_run import (
    UnfinishedRunData,
    final_solve_is_whole,
)
from scgsim.refusal import internal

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
_NO_RECORD = "the run folder has no readable record of this pass; with save_adapt_iterations=False Palace keeps only the last"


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
    returned: RecordedPasses | None,
    other_model: str | None,
    last: FinishedPass | None,
) -> SummaryConvergence:
    """The declared convergence of ``run`` with its ``returned`` passes; without a declaration, their sizes only.

    The verdict on a run that did not complete is on the passes up to the ``last`` one it finished, and on none without
    one, as in the trust report; a pass that was cut off after it is only listed.
    ``other_model`` says why the passes may be of another model than the prepared one, None when they are not.  Such
    passes are counted, and nothing that was read in them is given.
    """
    end, plan = run.solver_end, _declared_plan(run)
    # Without a declared convergence there is nothing to check, whatever became of the run.
    check = ConvergenceCheck.not_declared() if plan is None else None
    if returned is not None and plan is not None and other_model is None:
        check = returned.check
        if isinstance(run, UnfinishedRunData):
            check = check.up_to(0) if last is None else last.convergence.check
    unchecked = other_model or _NO_RECEIPT
    why = NullReasons()
    convergence: SummaryConvergence = {
        "verdict": why.null("verdict", unchecked)
        if check is None
        else check.verdict.state,
        "stop_reason": _stop_reason(run, returned, why),
        "converged_at_pass": why.null("converged_at_pass", unchecked)
        if check is None
        else _converged_at(check, why),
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
        "passes": _passes(returned, other_model),
    }
    return why.attached(convergence)


def _declared_plan(run: ResolvedRunData | UnfinishedRunData) -> ConvergencePlan | None:
    """The convergence the run declared, which the handoff sealed; None when it declared none."""
    if isinstance(run, UnfinishedRunData):
        return run.convergence_plan
    return None if run.convergence is None else run.convergence.plan


def _converged_at(check: ConvergenceCheck, why: NullReasons) -> int | None:
    """The pass the run converged at."""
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
    returned: RecordedPasses | None,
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
    if end.ending in ("job_terminated", "runner_terminated"):
        return _told_to_end(run)
    if end.ending != "solver_ended":
        return end.ending
    if isinstance(run, UnfinishedRunData) and not _palace_finished(run, returned):
        return "run_failed"
    folders = () if returned is None else returned.folders
    at_limit = ended_at_pass_limit(end, folders[-1].number if folders else None)
    if at_limit is None:
        return why.null("stop_reason", _unknown_limit(end))
    return "pass_limit_reached" if at_limit else "ended_before_pass_limit"


def _told_to_end(run: ResolvedRunData | UnfinishedRunData) -> SummaryStopReason:
    """What told the run to end, as far as its log says; one out of memory can be told to end too, and had failed before that."""
    failure = run.failure if isinstance(run, UnfinishedRunData) else None
    if failure is None:
        return "run_failed"
    if failure.category in ("time_limit", "cancelled"):
        return failure.category
    return "reason_not_recorded" if failure.category == "unknown" else "run_failed"


def _palace_finished(run: UnfinishedRunData, returned: RecordedPasses | None) -> bool:
    """Whether Palace ended well by itself before the run failed, and its last solve is there to say which it was."""
    exited_with_0 = run.failure is not None and run.failure.solver_exit_code == 0
    if (
        not (exited_with_0 and run.progress.finished)
        or returned is None
        or not returned.ends_with_final_solve
    ):
        return False
    return final_solve_is_whole(run)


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


def passes_of(run: ResolvedRunData | UnfinishedRunData) -> RecordedPasses | None:
    """The passes the run returned, with the check of its declared convergence; None without a receipt to vouch for them."""
    if isinstance(run, ResolvedRunData):
        records, receipt = run.provenance, run.provenance.returned_receipt
    else:
        records, receipt = run.prepared, run.returned_receipt
    if receipt is None:
        return None
    return read_recorded_passes(
        run.run_dir,
        records.handoff_metadata["problem"],
        records.config,
        receipt,
        _declared_plan(run),
        progress=PalaceProgress(finished=True)
        if isinstance(run, ResolvedRunData)
        else run.progress,
    )


def _passes(
    returned: RecordedPasses | None, other_model: str | None
) -> list[SummaryPass]:
    """Every pass up to the last returned one: the size of its mesh and what the criteria read there."""
    if returned is None or not returned.folders:
        return []
    folders = {folder.number: folder for folder in returned.folders}
    criteria = {item.number: item.criteria for item in returned.check.passes}
    return [
        _pass(folders[number], returned.sizes.get(number), criteria.get(number, ()))
        if number in folders and other_model is None
        else _pass_without_numbers(number, other_model or _NO_RECORD)
        for number in range(1, max(folders) + 1)
    ]


def _pass_without_numbers(number: int, reason: str) -> SummaryPass:
    """A pass of which the run folder holds nothing that can be read, or that may be of another model."""
    why = NullReasons()
    summary: SummaryPass = {
        "number": number,
        "mesh_elements": why.null("mesh_elements", reason),
        "degrees_of_freedom": why.null("degrees_of_freedom", reason),
        "tracked": why.null("tracked", reason),
    }
    return why.attached(summary)


def _pass(
    folder: PassFolder,
    size: AmrPassSnapshot | None,
    criteria: tuple[CriterionAtPass, ...],
) -> SummaryPass:
    """One returned pass."""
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
        "tracked": [_tracked(item) for item in criteria],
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
