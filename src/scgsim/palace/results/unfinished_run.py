"""Read a run folder whose run did not complete: a failed run, or one no receipt says the end of.

``read_returned_run`` is the reader for a caller that takes a run in either state: a completed run comes back as
the ``ResolvedRunData`` of ``results.resolve``, any other as an ``UnfinishedRunData``.  Both are held to the same
handoff: its identity, the bytes of every sealed input and of the archive, and every file the receipt records.
An ``UnfinishedRunData`` holds how the run ended and no result, because nothing in the folder is the run's result;
``results.finished_passes`` reads the passes it finished.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_convergence import ConvergencePlan
from scgsim.contracts.palace_run_folder import (
    RETURNED_RECEIPT,
    RUNTIME_COMPATIBILITY,
)
from scgsim.palace.results.artifacts import read_optional_json
from scgsim.palace.results.convergence import (
    SolverEnd,
    check_recorded_ending,
    files_tell_solves_apart,
    inspected_end,
    passes_allowed,
    read_plan,
)
from scgsim.palace.results.handoff_records import (
    HandoffRecords,
    check_handoff_files,
    check_handoff_identity,
    has_returned_record,
    read_handoff_records,
    require_handoff_id,
    require_returned_records,
)
from scgsim.palace.results.inspection import (
    failure_diagnosis,
    log_says_finished,
    validate_inspection_receipt,
    verify_receipt_file_record,
)
from scgsim.palace.results.inspection_records import PalaceFailureDiagnosis
from scgsim.palace.results.late_writes import receipt_of_what_stayed
from scgsim.palace.results.receipt_contract import (
    recorded_runtime_compatibility,
    validate_returned_state_agreement,
)
from scgsim.palace.results.resolve import read_resolved_run, read_result_tables
from scgsim.palace.results.resolved_records import ResolvedRunData
from scgsim.palace.results.runtime_contract import check_observed_digests
from scgsim.palace.results.tables import count_index_entries
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared, found_text


@dataclass(frozen=True)
class UnfinishedRunData:
    """The checked records of a run that did not complete.

    ``failure`` says why a failed run failed; it is None, as ``returned_receipt`` is, for a folder without a
    receipt: its run was not started, has not ended, or was ended before its script could record how.
    ``returned_receipt`` takes into account what Palace still wrote after it (``receipt_of_what_stayed``).
    ``palace_finished`` says that Palace had solved every pass it was going to solve: the run failed afterwards.
    ``convergence_plan`` is the convergence the run declared, None for one that declared none.
    """

    run_dir: Path
    prepared: HandoffRecords
    returned_receipt: dict[str, Any] | None
    failure: PalaceFailureDiagnosis | None
    palace_finished: bool
    convergence_plan: ConvergencePlan | None
    solver_end: SolverEnd


def read_returned_run(
    run_dir: str | Path, *, expected_handoff_id: str, where: str
) -> ResolvedRunData | UnfinishedRunData:
    """Read the run folder of the expected handoff, whatever became of its run; ``where`` names the call.

    That the folder stays as it is meanwhile is the caller's to hold (``folder_at_rest``).

    Raises:
        FileNotFoundError: a file the handoff, the receipt or a completed run needs is missing.
        TypeError: a record holds a value of another type than SCGSim writes.
        ValueError: the folder is of another handoff, a file changed since the run ended, or the receipt was
            written after the fact and verifies nothing.
    """
    require_handoff_id(expected_handoff_id, where)
    root = Path(run_dir).expanduser().resolve()
    receipt = read_optional_json(root / RETURNED_RECEIPT)
    if receipt is not None and receipt.get("status") == "completed":
        return read_resolved_run(root, expected_handoff_id=expected_handoff_id)
    return _read_unfinished_run(root, receipt, expected_handoff_id)


def final_solve_is_whole(run: UnfinishedRunData) -> bool:
    """Whether the tables at the top level are read as those of a completed run: each is there with all its rows.

    A run that failed after its solver had ended, for example on a full disk, may have lost some of them.
    """
    records = run.prepared
    try:
        read_result_tables(
            run.run_dir,
            records.problem,
            count_index_entries(records.index_map),
            records.config,
            receipt=run.returned_receipt or {},
        )
    except (FileNotFoundError, TypeError, ValueError):
        return False
    return True


def _read_unfinished_run(
    root: Path, receipt: dict[str, Any] | None, expected_handoff_id: str
) -> UnfinishedRunData:
    """The checked run; an error says besides which folder is read."""
    try:
        return _checked_unfinished_run(root, receipt, expected_handoff_id)
    except (FileNotFoundError, TypeError, ValueError) as error:
        # Each check names what disagrees; every one of them is acted on the same way.
        error.add_note(
            f"Run folder {root}, expected handoff {expected_handoff_id!r}: only the folder of that handoff, as its "
            "run left it, is read. Fetch the returned files again, or prepare and run a new handoff."
        )
        raise


def _checked_unfinished_run(
    root: Path, receipt: dict[str, Any] | None, expected_handoff_id: str
) -> UnfinishedRunData:
    """Check the folder against its handoff and its receipt, then read how the run ended."""
    prepared = read_handoff_records(root)
    check_handoff_identity(root, prepared, expected_handoff_id)
    receipt = receipt_of_what_stayed(root, receipt)
    _check_recorded_state(root, prepared, receipt)
    receipt_paths = validate_inspection_receipt(
        root, prepared.handoff_metadata, receipt
    )
    plan = read_plan(root, prepared.handoff_metadata, prepared.problem)
    if receipt is not None:
        _check_copied_records(root, receipt, receipt_paths)
        check_recorded_ending(root, receipt, declared=plan is not None)
    check_handoff_files(root, prepared)
    return UnfinishedRunData(
        run_dir=root,
        prepared=prepared,
        returned_receipt=receipt,
        failure=failure_diagnosis(root, receipt, receipt_paths),
        palace_finished=palace_had_finished(
            root, prepared.config, receipt, receipt_paths
        ),
        convergence_plan=plan,
        solver_end=inspected_end(root, receipt, passes_allowed(prepared.config)),
    )


def palace_had_finished(
    root: Path,
    config: dict[str, Any],
    receipt: dict[str, Any] | None,
    receipt_paths: frozenset[str],
) -> bool:
    """Whether Palace had solved every pass it was going to solve, as the log the ``receipt`` binds says."""
    return log_says_finished(
        root, receipt, receipt_paths
    ) is True or _finished_without_its_log(config, receipt)


def _finished_without_its_log(
    config: dict[str, Any], receipt: dict[str, Any] | None
) -> bool:
    """Whether Palace had solved every pass although its log, which could not be written whole, may not say so.

    Exit code 0 is taken for it.  A launcher that was told to end can exit with 0 too, so the files must show a solve
    that this cut off.
    """
    return (
        receipt is not None
        and receipt.get("ending") == "solver_ended"
        and receipt.get("solver_exit_code") == 0
        and receipt.get("tee_exit_code") != 0
        and files_tell_solves_apart(config)
    )


def _check_copied_records(
    root: Path, receipt: dict[str, Any], receipt_paths: frozenset[str]
) -> None:
    """What the receipt repeats of a record beside it is what that record says; each is there only when it was made.

    The solver's exit code is no such value: the receipt has the one the run script saw, which is the runner's when
    the runner failed after Palace had ended.  The recorder fails such a run, and its diagnosis tells the two apart.
    """
    if receipt.get("convergence_decision") is not None:
        verify_receipt_file_record(
            root, receipt["convergence_decision"], "convergence_decision"
        )
    if RUNTIME_COMPATIBILITY in receipt_paths or receipt.get("runtime_compatibility"):
        check_observed_digests(recorded_runtime_compatibility(receipt, root))


def _check_recorded_state(
    root: Path, prepared: HandoffRecords, receipt: dict[str, Any] | None
) -> None:
    """The receipt says the run failed, or is not there because nothing was recorded, as the run record agrees."""
    if receipt is None:
        # The recorder changes these two just before it writes the receipt, and a run started again leaves them as
        # they are.  Killed in between, or once started again, a run leaves the folder a lost receipt leaves.
        if has_returned_record(prepared):
            raise FileNotFoundError(
                Declared(
                    f"returned file {RETURNED_RECEIPT}", RETURNED_RUN_FOLDER
                ).refusal(
                    "is missing, and the records beside it say that a run in this folder has ended. Either the "
                    "file was left on the computer that ran Palace: bring it back too. Or the run was killed before "
                    "its script could write it, while its end was being recorded or after it was started again in "
                    "this folder: nothing is known of its end"
                )
            )
        return
    if receipt.get("status") != "failed":
        raise ValueError(
            Declared(
                f"status of {RETURNED_RECEIPT}, a receipt written after the fact, verifies nothing",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(receipt.get("status"), "completed or failed"))
        )
    require_returned_records(prepared)
    validate_returned_state_agreement(
        receipt_payload=receipt,
        run_metadata=prepared.run_metadata,
        resource_record=prepared.resource_record,
    )


__all__ = [
    "UnfinishedRunData",
    "final_solve_is_whole",
    "palace_had_finished",
    "read_returned_run",
]
