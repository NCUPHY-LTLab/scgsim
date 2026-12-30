"""Read the passes a run finished before it ended, each as the result of a completed run is read.

A run that Slurm ended at its time limit, or that failed in its fifth pass, leaves the passes before in
``results/palace/iteration<k>/``: Palace moves the tables of a pass there once it has solved it and refines again.
``read_finished_passes`` reads those the receipt records and whose tables are complete.  The top level holds the solve
that was going on.  It is a finished pass only when Palace had written all of it (``recorded_passes``).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_convergence import ConvergenceCheck, PassFolder
from scgsim.contracts.palace_run_folder import (
    OUTPUT_DIR,
    RETURNED_RECEIPT,
)
from scgsim.palace.results.artifacts import FileHash, recorded_bytes
from scgsim.palace.results.convergence import ReturnedConvergence
from scgsim.palace.results.recorded_passes import (
    RecordedPasses,
    inputs_problem,
    is_read,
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
    """One finished pass: its number, whether its tables are at the top level, and what the run at that pass is read by.

    The passes of a run share the ``records``, and no table is kept.  ``convergence`` is checked on the passes up to the
    last one the run finished.
    """

    number: int
    at_top_level: bool
    run_dir: Path
    records: PalaceProvenance
    convergence: ReturnedConvergence

    def read(self) -> ResolvedRunData:
        """The run as it is read at this pass, from the files in its folder, each compared with the receipt.

        That the folder stays as it is meanwhile is the caller's to hold (``folder_at_rest``).

        Raises:
            FileNotFoundError: a table or ``palace.json`` is not there any more.
            TypeError: ``palace.json`` holds a value of another type than Palace writes.
            ValueError: one of the files is not the one the receipt records, or is cut short.
        """
        folder = self.convergence.result_folder
        for entry in self.records.returned_receipt["output_files"]:
            in_folder, _, name = entry["path"].rpartition("/")
            if in_folder == folder and is_read(name) and entry["present"] is True:
                recorded = FileHash(entry["bytes"], entry["sha256"])
                recorded_bytes(self.run_dir, entry["path"], recorded)
        run = read_result_folder(self.run_dir, self.records, self.convergence)
        # Of a pass that Palace had not moved, palace.json can still have the number of the one before.
        native = run.provenance.palace_json
        numbered = {
            **native,
            "Problem": {**(native.get("Problem") or {}), "Iteration": self.number},
        }
        return replace(run, provenance=replace(run.provenance, palace_json=numbered))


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
    returned = read_recorded_passes(
        run.run_dir,
        receipt,
        run.convergence_plan,
        progress=run.progress,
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
    """The finished passes among the ``returned`` ones, the last one first, each checked when it is asked for.

    The convergence of each is checked on the passes up to the last finished one: a pass that was cut off after it can
    have the table a criterion reads.
    """
    if not returned.folders:
        return
    prepared = run.prepared
    records = with_receipt(prepared, receipt)
    check_index_and_config(records, route=prepared.route, problem=prepared.problem)
    last: FinishedPass | None = None
    for folder in reversed(returned.folders):
        check = (
            returned.check.up_to(folder.number)
            if last is None
            else last.convergence.check
        )
        finished = _finished_pass(run, records, check, folder)
        if finished is not None:
            last = last or finished
            yield finished


def _finished_pass(
    run: UnfinishedRunData,
    records: PalaceProvenance,
    check: ConvergenceCheck,
    folder: PassFolder,
) -> FinishedPass | None:
    """The pass in ``folder``, None when it was not finished: a table is missing, or not all of its rows are there."""
    relative = _relative(run.run_dir, folder.path)
    if folder.identity_problem is not None:
        return None
    found = FinishedPass(
        number=folder.number,
        at_top_level=relative == OUTPUT_DIR,
        run_dir=run.run_dir,
        records=records,
        convergence=ReturnedConvergence(
            check=check, decision=None, end=run.solver_end, result_folder=relative
        ),
    )
    try:
        found.read()
    except (FileNotFoundError, TypeError, ValueError):
        return None
    return found


def _relative(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


__all__ = [
    "FinishedPass",
    "last_finished_pass",
    "read_finished_passes",
]
