"""Read the passes a run finished before it ended, each as the result of a completed run is read.

A run that Slurm ended at its time limit, or that failed in its fifth pass, leaves the passes before in
``results/palace/iteration<k>/``: Palace moves the tables of a pass there once it has solved it and refines again.
``read_finished_passes`` reads those the receipt records and whose tables are complete.  The top level holds the solve
that was going on, or a pass that was just written: Palace writes a pass's number into ``palace.json`` last, so the files
tell the two apart while the earlier passes have folders of their own (``files_tell_solves_apart``).  Where they have
none, the top level can be a mix of two solves, and is a finished pass only when Palace had solved every pass and the run
failed afterwards.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_convergence import ConvergenceCheck, PassFolder
from scgsim.contracts.palace_run_folder import OUTPUT_DIR, RETURNED_RECEIPT
from scgsim.palace.results.convergence import (
    ReturnedConvergence,
    files_tell_solves_apart,
)
from scgsim.palace.results.recorded_passes import (
    RecordedPasses,
    inputs_problem,
    read_recorded_passes,
)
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
    """One finished pass: its number, whether its tables are at the top level, and the run read at that pass.

    The ``convergence`` of ``run`` is checked on the passes up to the last one it finished.
    """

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
    return tuple(_finished_from_the_last(run, receipt, returned))[::-1]


def last_finished_pass(
    run: UnfinishedRunData, receipt: dict[str, Any], returned: RecordedPasses
) -> FinishedPass | None:
    """The last finished pass of ``run`` among its ``returned`` passes, None without one; no pass before it is read.

    That the ``receipt`` says that every input stayed as it was prepared is the caller's to check (``inputs_problem``).
    """
    return next(_finished_from_the_last(run, receipt, returned), None)


def _finished_from_the_last(
    run: UnfinishedRunData, receipt: dict[str, Any], returned: RecordedPasses
) -> Iterator[FinishedPass]:
    """The finished passes among the ``returned`` ones, the last one first, each read when it is asked for.

    The convergence of each is checked on the passes up to the last finished one: a pass that was cut off after it can
    have the table a criterion reads.
    """
    if not returned.folders:
        return
    prepared = run.prepared
    records = with_receipt(prepared, receipt)
    check_index_and_config(records, route=prepared.route, problem=prepared.problem)
    last: int | None = None
    for folder in reversed(returned.folders):
        check = returned.check.up_to(folder.number if last is None else last)
        finished = _finished_pass(run, records, check, folder)
        if finished is not None:
            last = finished.number if last is None else last
            yield finished


def _finished_pass(
    run: UnfinishedRunData,
    records: PalaceProvenance,
    check: ConvergenceCheck,
    folder: PassFolder,
) -> FinishedPass | None:
    """The pass in ``folder``, None when it was not finished: a table is missing, or not all of its rows are there."""
    relative = _relative(run.run_dir, folder.path)
    at_top_level = relative == OUTPUT_DIR
    if folder.identity_problem is not None:
        return None
    if at_top_level and not (
        run.palace_finished or files_tell_solves_apart(run.prepared.config)
    ):
        return None
    convergence = ReturnedConvergence(
        check=check,
        decision=None,
        end=run.solver_end,
        result_folder=relative,
    )
    try:
        read = read_result_folder(run.run_dir, records, convergence)
    except (FileNotFoundError, TypeError, ValueError):
        return None
    return FinishedPass(folder.number, at_top_level, read)


def _relative(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


__all__ = [
    "FinishedPass",
    "last_finished_pass",
    "read_finished_passes",
]
