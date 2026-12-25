"""Read the passes a run finished before it ended, each as the result of a completed run is read.

A run that Slurm ended at its time limit, or that failed in its fifth pass, leaves the passes before in
``results/palace/iteration<k>/``: Palace moves the tables of a pass there once it has solved it and refines again.
``read_finished_passes`` reads those the receipt records and whose tables are complete.  The tables at the top level
are of the solve that was going on, or a mix of two solves, so they are a finished pass only when Palace itself ended
well and the run failed afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_convergence import PassFolder
from scgsim.contracts.palace_run_folder import OUTPUT_DIR, RETURNED_RECEIPT
from scgsim.palace.results.convergence import ReturnedConvergence
from scgsim.palace.results.recorded_passes import RecordedPasses, read_recorded_passes
from scgsim.palace.results.resolve import (
    check_index_and_config,
    read_result_folder,
    with_receipt,
)
from scgsim.palace.results.resolved_records import PalaceProvenance, ResolvedRunData
from scgsim.palace.results.unfinished_run import UnfinishedRunData
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared


@dataclass(frozen=True)
class FinishedPass:
    """One finished pass: its number, whether its tables are at the top level, and the run read at that pass."""

    number: int
    at_top_level: bool
    run: ResolvedRunData


def read_finished_passes(run: UnfinishedRunData) -> tuple[FinishedPass, ...]:
    """The finished passes of ``run``, in order; none for a run that ended before its first pass was solved.

    That the folder stays as it is meanwhile is the caller's to hold (``folder_at_rest``).

    Raises:
        FileNotFoundError: a table or a ``palace.json`` the receipt records is not there.
        ValueError: one of them changed since; the passes are not those the runner recorded; or the receipt does
            not say that every input stayed as it was prepared (``inputs_problem``).
    """
    receipt = run.returned_receipt
    if receipt is None:
        return ()
    problem = inputs_problem(receipt)
    if problem is not None:
        raise ValueError(
            Declared(f"{RETURNED_RECEIPT}", RETURNED_RUN_FOLDER).refusal(problem)
        )
    prepared = run.prepared
    returned = read_recorded_passes(
        run.run_dir, prepared.problem, prepared.config, receipt, run.convergence_plan
    )
    if not returned.folders:
        return ()
    records = with_receipt(prepared, receipt)
    check_index_and_config(records, route=prepared.route, problem=prepared.problem)
    finished = (
        _finished_pass(run, records, returned, folder) for folder in returned.folders
    )
    return tuple(item for item in finished if item is not None)


def inputs_problem(receipt: dict[str, Any]) -> str | None:
    """Why the passes may be of another model than the prepared one; None when no input changed during the run.

    A failed receipt does not show it otherwise, and the folder may have been brought back over the prepared one,
    whose inputs are as they were.
    """
    if "changed_inputs" not in receipt:
        return (
            "does not say whether an input changed while the run ran: the run folder was prepared with SCGSim 4.5 "
            "or earlier, so its passes are not given as results"
        )
    changed = receipt["changed_inputs"]
    if not isinstance(changed, list):
        return (
            f"has changed_inputs {changed!r}, which is not the list the recorder writes, so it does not say whether "
            "an input changed while the run ran"
        )
    if changed:
        return (
            f"says that these inputs changed while the run ran, so its passes may be of another model: "
            f"{', '.join(map(str, changed))}"
        )
    return None


def _finished_pass(
    run: UnfinishedRunData,
    records: PalaceProvenance,
    returned: RecordedPasses,
    folder: PassFolder,
) -> FinishedPass | None:
    """The pass in ``folder``, None when it was not finished: a table is missing, or not all of its rows are there."""
    relative = _relative(run.run_dir, folder.path)
    at_top_level = relative == OUTPUT_DIR
    if folder.identity_problem is not None or (
        at_top_level and not _palace_ended_well(run)
    ):
        return None
    convergence = ReturnedConvergence(
        check=returned.check,
        decision=None,
        end=run.solver_end,
        result_folder=relative,
    )
    try:
        read = read_result_folder(run.run_dir, records, convergence)
    except (FileNotFoundError, TypeError, ValueError):
        return None
    return FinishedPass(folder.number, at_top_level, read)


def _palace_ended_well(run: UnfinishedRunData) -> bool:
    return run.failure is not None and run.failure.solver_exit_code == 0


def _relative(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


__all__ = ["FinishedPass", "inputs_problem", "read_finished_passes"]
