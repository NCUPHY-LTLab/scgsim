"""Verify report-readable receipts and classify attempted runs and selected snapshots."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, NamedTuple, get_args

from scgsim.contracts.palace_run_folder import (
    HANDOFF_METADATA,
    MESH_INPUTS,
    NATIVE_METADATA,
    NO_SLURM_JOB,
    NODE_CHECK_RECORD,
    RUNTIME_COMPATIBILITY,
    TOLD_TO_END,
    ExecutionStage,
    WrittenPass,
    confined_path,
    last_written_pass,
    log_of_the_run,
    palace_finished,
    palace_wrote_everything,
    why_slurm_ended_job,
)
from scgsim.palace.results.artifacts import (
    FileHash,
    compute_hash_entry,
    compute_log_hash_entry,
    extract_hash_map,
    read_run_record,
    recorded_bytes,
    require_receipt_file,
)
from scgsim.palace.results.convergence import recorded_decision
from scgsim.palace.results.inspection_records import (
    CollectedSnapshots,
    FailureCategory,
    PalaceFailureDiagnosis,
    PalaceResultSelection,
)
from scgsim.palace.results.receipt_contract import require_current_receipt
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.palace.run.returned_receipt import OTHER_PALACE_EXIT_CODE
from scgsim.refusal import Declared, found_text


def validate_inspection_receipt(
    root: Path,
    handoff: dict[str, Any],
    receipt: dict[str, Any] | None,
) -> frozenset[str]:
    """Verify the inputs that are there, and with a receipt its outputs and log, before snapshots are selected.

    Each input has to be the one the run was handed off with, by the SHA-256 in the ``handoff`` metadata: records of
    another run can agree with each other, and the outputs beside them are still of this one.  Without a ``receipt``
    an input may not be there yet, and the mesh is not compared: it can be gigabytes, and a report does not read it.
    With one, every input it records has to be there, the mesh too.
    """
    sealed = _sealed_inputs(handoff)
    if receipt is None:
        there = {
            path: recorded
            for path, recorded in sealed.items()
            if path not in MESH_INPUTS and confined_path(root, path).is_file()
        }
        _require_as_handed_off(root, there)
        return frozenset()
    require_current_receipt(receipt)
    _validate_inspection_identity(handoff, receipt)
    _require_receipt_of_handoff(receipt, sealed)
    for path in sealed:
        require_receipt_file(root, path)
    _require_as_handed_off(root, sealed)
    return _verified_receipt_files(root, receipt)


def _sealed_inputs(handoff: dict[str, Any]) -> dict[str, FileHash]:
    """The size and SHA-256 of each input the handoff metadata records."""
    entries = handoff.get("hashes")
    if not isinstance(entries, list):
        raise TypeError(
            Declared(f"{HANDOFF_METADATA} hashes", RETURNED_RUN_FOLDER).refusal(
                "must be a list, one entry per input: " + found_text(entries)
            )
        )
    return extract_hash_map(entries)


def _require_receipt_of_handoff(
    receipt: dict[str, Any], sealed: dict[str, FileHash]
) -> None:
    """The receipt records the inputs the handoff ``sealed``."""
    entries = receipt.get("input_hashes")
    if not isinstance(entries, list):
        raise TypeError(
            Declared(
                "returned receipt input_hashes must be a list", RETURNED_RUN_FOLDER
            ).refusal(found_text(entries))
        )
    recorded = extract_hash_map(entries)
    if recorded != sealed:
        raise ValueError(
            Declared(
                "returned receipt input hashes do not match handoff metadata",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(recorded, sealed))
        )


def _require_as_handed_off(root: Path, inputs: dict[str, FileHash]) -> None:
    """Each of ``inputs`` in the run folder has the size and the SHA-256 the handoff recorded."""
    for path, recorded in inputs.items():
        if compute_hash_entry(confined_path(root, path)) != recorded:
            raise ValueError(
                Declared(f"{path} in {root}", RETURNED_RUN_FOLDER).refusal(
                    f"is not the one this run was handed off with: its SHA-256 is not the one {HANDOFF_METADATA} "
                    "records"
                )
            )


def _verified_receipt_files(root: Path, receipt: dict[str, Any]) -> frozenset[str]:
    """The output files and the log the receipt records as present, each checked against the folder."""
    output_entries = receipt.get("output_files")
    if not isinstance(output_entries, list):
        raise TypeError(
            Declared(
                "returned receipt output_files must be a list", RETURNED_RUN_FOLDER
            ).refusal(found_text(output_entries))
        )
    log = receipt.get("log")
    if not isinstance(log, dict):
        raise TypeError(
            Declared(
                "returned receipt log must be a mapping", RETURNED_RUN_FOLDER
            ).refusal(found_text(log))
        )
    verified: set[str] = set()
    seen: set[str] = set()
    for index, entry in enumerate(output_entries):
        relative = verify_receipt_file_record(
            root, entry, f"output_files[{index}]", log=log.get("path")
        )
        if relative in seen:
            raise ValueError(
                Declared("returned receipt", RETURNED_RUN_FOLDER).refusal(
                    f"contains duplicate path {relative!r}"
                )
            )
        seen.add(relative)
        if entry["present"] is True:
            verified.add(relative)

    log_relative = verify_receipt_file_record(root, log, "log", log=log.get("path"))
    if log["present"] is True:
        verified.add(log_relative)
    return frozenset(verified)


def verify_receipt_file_record(
    root: Path, entry: Any, label: str, *, log: str | None = None
) -> str:
    """Check one recorded artifact, keeping absent and present files distinct; the ``log`` may have grown since."""
    if not isinstance(entry, dict):
        raise TypeError(
            Declared(f"returned receipt {label}", RETURNED_RUN_FOLDER).refusal(
                "must be a mapping"
            )
        )
    relative = entry.get("path")
    present = entry.get("present")
    if not isinstance(relative, str) or not relative:
        raise ValueError(
            Declared(f"returned receipt {label} path", RETURNED_RUN_FOLDER).refusal(
                "must be non-empty"
            )
        )
    if not isinstance(present, bool):
        raise TypeError(
            Declared(f"returned receipt {label} present", RETURNED_RUN_FOLDER).refusal(
                "must be bool"
            )
        )
    path = confined_path(root, relative)
    if present:
        size = entry.get("bytes")
        sha256 = entry.get("sha256")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(
                Declared(
                    f"returned receipt {label} bytes", RETURNED_RUN_FOLDER
                ).refusal("must be non-negative")
            )
        if not isinstance(sha256, str) or len(sha256) != 64:
            raise ValueError(
                Declared(
                    f"returned receipt {label} sha256", RETURNED_RUN_FOLDER
                ).refusal("must have 64 digits")
            )
        require_receipt_file(root, relative)
        recorded = FileHash(size, sha256)
        observed = (
            compute_log_hash_entry(path, recorded)
            if relative == log
            else compute_hash_entry(path)
        )
        if observed != recorded:
            raise ValueError(
                Declared("returned receipt output hash", RETURNED_RUN_FOLDER).refusal(
                    f"mismatch for {relative}"
                )
            )
    elif entry.get("bytes") is not None or entry.get("sha256") is not None:
        raise ValueError(
            Declared("returned receipt", RETURNED_RUN_FOLDER).refusal(
                f"missing {label} must not carry a hash"
            )
        )
    elif compute_hash_entry(path) != FileHash(None, None):
        raise ValueError(
            Declared("returned receipt", RETURNED_RUN_FOLDER).refusal(
                f"missing output now exists: {relative}"
            )
        )
    return relative


def _receipt_exit_code(receipt: dict[str, Any], field: str) -> int:
    """Read an integer exit code while rejecting boolean receipt values."""
    value = receipt.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            Declared(f"returned receipt {field}", RETURNED_RUN_FOLDER).refusal(
                "must be an integer"
            )
        )
    return value


@dataclass(frozen=True)
class _ExecutionState:
    """Which stage a returned run reached and the exit codes the receipt records for it."""

    stage: ExecutionStage | None
    solver_invoked: bool | None
    preflight_exit_code: int | None
    solver_exit_code: int | None
    exit_code: int
    tee_exit_code: int


def _receipt_execution_state(receipt: dict[str, Any]) -> _ExecutionState:
    """Interpret receipt execution stages without conflating failed preflight and solver invocation."""
    exit_code = _receipt_exit_code(receipt, "exit_code")
    tee_exit_code = _receipt_exit_code(receipt, "tee_exit_code")
    stage = receipt.get("execution_stage")
    if stage is None:
        return _ExecutionState(
            None,
            None,
            None,
            _receipt_exit_code(receipt, "solver_exit_code"),
            exit_code,
            tee_exit_code,
        )
    if stage not in get_args(ExecutionStage):
        raise ValueError(
            Declared("returned receipt execution_stage", RETURNED_RUN_FOLDER).refusal(
                f"is invalid: {stage!r}; the recorder writes one of {list(get_args(ExecutionStage))}"
            )
        )
    solver_invoked = receipt.get("solver_invoked")
    if not isinstance(solver_invoked, bool):
        raise TypeError(
            Declared("returned receipt solver_invoked", RETURNED_RUN_FOLDER).refusal(
                f"must be boolean; got {solver_invoked!r}"
            )
        )
    preflight_exit_code = _receipt_exit_code(receipt, "preflight_exit_code")
    solver_exit_code = receipt.get("solver_exit_code")
    if stage != "solver":
        if solver_invoked or solver_exit_code is not None:
            raise ValueError(
                Declared(
                    f"{stage.replace('_', ' ')} failure", RETURNED_RUN_FOLDER
                ).refusal(
                    f"must record solver not invoked: the receipt records solver_invoked={solver_invoked!r}, solver_exit_code={solver_exit_code!r}"
                )
            )
    else:
        if not solver_invoked or preflight_exit_code != 0:
            raise ValueError(
                Declared("solver execution", RETURNED_RUN_FOLDER).refusal(
                    f"requires a successful config compatibility preflight: the receipt records solver_invoked={solver_invoked!r}, preflight_exit_code={preflight_exit_code!r}"
                )
            )
        solver_exit_code = _receipt_exit_code(receipt, "solver_exit_code")
    return _ExecutionState(
        stage,
        solver_invoked,
        preflight_exit_code,
        solver_exit_code,
        exit_code,
        tee_exit_code,
    )


def result_selection(
    *,
    root: Path,
    collected: CollectedSnapshots,
    receipt_bound: bool,
    stopped_at_convergence: bool,
) -> PalaceResultSelection:
    """Choose final or iteration data from completion state and receipt-bound readable snapshots.

    The last readable pass is selected.  It is the final snapshot when it is the top level, the result of
    the run when the convergence runner stopped the solver after it, and otherwise the evidence a failed
    attempt left.  ``receipt_bound`` says that the passes were read from the files the receipt records alone.
    """
    if not collected.passes:
        return PalaceResultSelection(
            final_snapshot_status=collected.final_snapshot_status,
            selected_source=None,
            selected_path=None,
            selected_pass_index=None,
            reason="no_complete_snapshot",
            integrity="unavailable",
        )
    selected = collected.passes[-1]
    reason: Literal[
        "final_snapshot",
        "last_pass_of_a_stopped_run",
        "latest_complete_iteration_after_failed_attempt",
    ] = (
        "final_snapshot"
        if selected.source == "final"
        else "last_pass_of_a_stopped_run"
        if stopped_at_convergence
        else "latest_complete_iteration_after_failed_attempt"
    )
    return PalaceResultSelection(
        final_snapshot_status=collected.final_snapshot_status,
        selected_source=selected.source,
        selected_path=selected.path.relative_to(root),
        selected_pass_index=selected.pass_index,
        reason=reason,
        integrity="receipt_bound" if receipt_bound else "observed_unsealed",
    )


def failure_diagnosis(
    root: Path,
    receipt: dict[str, Any] | None,
    receipt_paths: frozenset[str],
) -> PalaceFailureDiagnosis | None:
    """Describe the failed attempt from receipt status and verified log evidence."""
    if receipt is None or receipt.get("status") != "failed":
        return None
    state = _receipt_execution_state(receipt)
    evidence: list[dict[str, Any]] = [
        {
            "source": "returned_receipt",
            "exit_code": state.exit_code,
            "execution_stage": state.stage,
            "solver_invoked": state.solver_invoked,
            "preflight_exit_code": state.preflight_exit_code,
            "solver_exit_code": state.solver_exit_code,
            "tee_exit_code": state.tee_exit_code,
        }
    ]
    oom_evidence = (
        _slurm_oom_evidence(root, receipt, receipt_paths)
        if state.stage in ("solver", None)
        else None
    )
    # With a declared convergence the script sees the runner's exit code; the runner recorded Palace's own.
    script_saw = state.solver_exit_code
    decision = recorded_decision(root, receipt)
    if decision is not None and decision.solver is not None:
        state = replace(state, solver_exit_code=decision.solver.exit_code)
    cause = _failure_cause(
        state, oom_evidence is not None, receipt.get("ending"), script_saw
    )
    if cause.category == "out_of_memory" and oom_evidence is not None:
        evidence.append(oom_evidence)
    if cause == _TOLD_TO_END:
        cause = _told_to_end_by(root, receipt, receipt_paths)
    if cause == _TIME_LIMIT:
        evidence.append(_log_evidence(receipt, "slurm_time_limit"))
    if cause.category == "node_check":
        evidence.extend(_node_check_evidence(root, receipt, receipt_paths))
    if (
        cause.category == "unknown"
        and cause != _TOLD_TO_END
        and state.solver_exit_code == 0
        and log_says_finished(root, receipt, receipt_paths) is False
    ):
        cause = _ENDED_EARLY_WITH_0
        evidence.append(_log_evidence(receipt, "no_palace_closing_line"))
    changed = receipt.get("changed_inputs")
    return PalaceFailureDiagnosis(
        category=cause.category,
        exit_code=state.exit_code,
        execution_stage=state.stage,
        solver_invoked=state.solver_invoked,
        preflight_exit_code=state.preflight_exit_code,
        solver_exit_code=state.solver_exit_code,
        tee_exit_code=state.tee_exit_code,
        summary=cause.summary + _of_changed_inputs(changed),
        evidence=tuple(evidence),
    )


def _of_changed_inputs(changed: object) -> str:
    """What to know of the passes of a run whose receipt says that inputs changed; empty when it names none."""
    if not isinstance(changed, list) or not changed:
        return ""
    return (
        " These inputs changed while the run ran, so its passes may be of another model: "
        f"{', '.join(map(str, changed))}."
    )


@dataclass(frozen=True)
class PalaceProgress:
    """How far Palace had come, as the log that the receipt binds says.

    ``finished`` says that it had solved every pass and written its last file.  ``written_pass`` is the last pass it had
    written whole before it refined the mesh again.  In a run that keeps no earlier pass the next solve writes over that
    one, so it is None there once that solve has written anything.
    """

    finished: bool = False
    written_pass: int | None = None


def palace_progress(
    root: Path,
    receipt: dict[str, Any] | None,
    receipt_paths: frozenset[str],
    config: Mapping[str, Any] | None,
) -> PalaceProgress:
    """How far the Palace of the run in ``root`` had come; without a log in the ``receipt`` nothing says it.

    Palace's closing line is enough for ``finished`` when Palace ended by itself with exit code 0.  Whether the run keeps
    its earlier passes, the ``config`` says.
    """
    log = None if receipt is None else _receipt_bound_log(root, receipt, receipt_paths)
    if receipt is None or log is None:
        return PalaceProgress()
    ended_well = (
        receipt.get("ending") == "solver_ended" and receipt.get("solver_exit_code") == 0
    )
    keeps_passes = config is not None and config.get("Model", {}).get(
        "Refinement", {}
    ).get("SaveAdaptIterations", True)
    written = last_written_pass(log)
    if written and not keeps_passes and not _has_the_mesh_of(root, receipt, written):
        written = None
    return PalaceProgress(
        finished=palace_wrote_everything(log) or (ended_well and palace_finished(log)),
        written_pass=written.number if written else None,
    )


def _has_the_mesh_of(root: Path, receipt: dict[str, Any], written: WrittenPass) -> bool:
    """Whether the ``palace.json`` that the ``receipt`` records at the top level is still that of the pass ``written``.

    A solve of Palace 0.18.1 writes how many elements its mesh has into that file before it writes a table, and refining
    a mesh always adds elements.  The recorder reads the files after the log, all as they were at one moment.  So with
    the elements that the log gives the pass there, no table is of the next solve.
    """
    try:
        recorded = extract_hash_map(
            receipt["output_files"], require_optional_values=True
        )
        content = recorded_bytes(root, NATIVE_METADATA, recorded[NATIVE_METADATA])
        metadata = json.loads(content)
        return metadata["Problem"]["MeshElements"] == written.mesh_elements
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return False


def log_says_finished(
    root: Path, receipt: dict[str, Any] | None, receipt_paths: frozenset[str]
) -> bool | None:
    """Whether the log says that Palace solved every pass it was going to solve; None when the receipt binds no log."""
    if receipt is None:
        return None
    log = _receipt_bound_log(root, receipt, receipt_paths)
    return None if log is None else palace_finished(log)


class _FailureCause(NamedTuple):
    """The category a failed run falls in and the sentence that tells a person why."""

    category: FailureCategory
    summary: str


_TOLD_TO_END = _FailureCause(
    "unknown",
    "The Slurm job was told to end while Palace was solving. Its log does not say whether it had reached its time "
    "limit or was cancelled.",
)
_TIME_LIMIT = _FailureCause("time_limit", "The Slurm job reached its time limit.")
_CANCELLED = _FailureCause(
    "cancelled",
    "The run was told to end while Palace was solving, as scancel tells a Slurm job.",
)
_ENDED_EARLY_WITH_0 = _FailureCause(
    "solver_error",
    "The Palace solver exited with status 0 before it had solved its last pass: the log does not hold the line "
    "that Palace writes then. A launcher can exit so when it is told to end.",
)
_STOP_FAILURES = {
    "stop_escalated": "The convergence runner stopped Palace at convergence, but Palace did not end on "
    "SIGTERM within the runner's wait and was killed with SIGKILL; such a stop is not a completed run.",
    "not_recorded": "The convergence runner left no complete decision record, so how Palace ended is not "
    "known.",
}
"""The failures of a run with a convergence plan that its receipt's ending names."""


def _failure_cause(
    state: _ExecutionState,
    scheduler_oom: bool,
    ending: Any,
    script_saw: int | None,
) -> _FailureCause:
    """Classify a failure: the checks before the solve, memory, a run told to end, a stop, a kill, the solver, the runner, the capture.

    Memory comes first of the endings Slurm causes: ranks left by one that was killed for memory can wait for it
    until the time limit.

    ``script_saw`` is the exit code of the solver step in the run script, which is Palace's own unless the
    convergence runner failed after it had recorded how Palace ended.
    """
    if state.stage == "node_check":
        return _FailureCause(
            "node_check",
            "The node check before the solve failed: a rank was missing, had fewer CPUs than allocated, shared "
            f"one with another rank or was far slower than the others ({NODE_CHECK_RECORD} names it); the solver "
            "was not invoked.",
        )
    if (
        state.stage == "config_compatibility"
        and state.preflight_exit_code == OTHER_PALACE_EXIT_CODE
    ):
        return _FailureCause(
            "config_compatibility",
            "The Palace found is not the one the handoff pins with expected_palace "
            f"({RUNTIME_COMPATIBILITY} holds both SHA-256 values); the solver was not invoked.",
        )
    if state.stage == "config_compatibility" and state.preflight_exit_code != 0:
        return _FailureCause(
            "config_compatibility",
            "Palace config compatibility preflight exited with status "
            f"{state.preflight_exit_code}; the solver was not invoked.",
        )
    if state.stage == "config_compatibility" and state.tee_exit_code != 0:
        return _FailureCause(
            "output_capture_error",
            "Config compatibility output capture exited with status "
            f"{state.tee_exit_code}; the solver was not invoked.",
        )
    if state.stage == "config_compatibility":
        return _FailureCause(
            "unknown",
            "The run failed during config compatibility preflight; the solver "
            "was not invoked.",
        )
    if scheduler_oom:
        return _FailureCause("out_of_memory", "Slurm reported an out-of-memory event.")
    if ending in TOLD_TO_END:
        return _TOLD_TO_END
    if ending in _STOP_FAILURES:
        return _FailureCause("convergence_stop", _STOP_FAILURES[ending])
    # The code of a Palace stopped at convergence is the stop's, not an error of Palace.
    solver_exit_code = (
        0 if ending == "stopped_at_convergence" else state.solver_exit_code
    )
    if solver_exit_code == 137:
        return _FailureCause(
            "signal_killed",
            "The solver was killed with exit 137; out of memory is possible but "
            "not confirmed by scheduler evidence.",
        )
    if solver_exit_code != 0:
        return _FailureCause(
            "solver_error",
            f"The Palace solver exited with status {solver_exit_code}.",
        )
    if script_saw != state.solver_exit_code:
        return _FailureCause(
            "convergence_stop",
            "The convergence runner recorded that Palace ended with status "
            f"{state.solver_exit_code}, and then failed itself with status {script_saw}.",
        )
    if state.tee_exit_code != 0:
        return _FailureCause(
            "output_capture_error",
            f"Solver output capture exited with status {state.tee_exit_code}.",
        )
    return _FailureCause(
        "unknown", "The returned receipt reports failure without a classified cause."
    )


def _node_check_evidence(
    root: Path, receipt: dict[str, Any], receipt_paths: frozenset[str]
) -> list[dict[str, Any]]:
    """What the node check found, read from its record only when the receipt binds it and the folder matches.

    ``receipt_paths`` are the outputs checked against the folder; a record the receipt does not bind gives no
    evidence, and the receipt's own summary of the check is never taken in its place.
    """
    if NODE_CHECK_RECORD not in receipt_paths:
        return []
    record = read_run_record(confined_path(root, NODE_CHECK_RECORD))
    bound = next(
        entry
        for entry in receipt["output_files"]
        if isinstance(entry, dict) and entry.get("path") == NODE_CHECK_RECORD
    )
    return [
        {
            "source": "hash_verified_node_check",
            "path": NODE_CHECK_RECORD,
            "sha256": bound.get("sha256"),
            "verdict": record.get("verdict"),
            "failing_hosts": record.get("failing_hosts"),
            "problems": record.get("problems"),
        }
    ]


_OUT_OF_MEMORY = re.compile(
    r"slurmstepd[^\s:]*: error: Detected \d+ oom[-_]kill event(?:s|\(s\))? in (?:StepId=|step )(?P<job>\d+)[.+]"
)
"""What slurmstepd writes when a rank is out of memory, in Slurm 18.08 to 25.05, with the job of the step."""


def _slurm_oom_evidence(
    root: Path,
    receipt: dict[str, Any],
    receipt_paths: frozenset[str],
) -> dict[str, Any] | None:
    """Slurm's out-of-memory message in the log that the receipt binds, if it names the job that the receipt names."""
    job = receipt.get("job_identity")
    job_id = job.get("job_id") if isinstance(job, dict) else None
    log = _receipt_bound_log(root, receipt, receipt_paths)
    if log is None:
        return None
    for event in _OUT_OF_MEMORY.finditer(log_of_the_run(log)):
        if event["job"] == job_id:
            return _log_evidence(receipt, "slurm_out_of_memory")
    return None


def _told_to_end_by(
    root: Path, receipt: dict[str, Any], receipt_paths: frozenset[str]
) -> _FailureCause:
    """What told the run to end: for a Slurm job its time limit or a cancellation, as Slurm's line in its log says.

    Without that line it is not known which.  A run outside a Slurm job has no time limit, so it was cancelled.
    """
    job = receipt.get("job_identity")
    job_id = job.get("job_id") if isinstance(job, dict) else None
    if job_id == NO_SLURM_JOB:
        return _CANCELLED
    log = _receipt_bound_log(root, receipt, receipt_paths)
    match None if log is None else why_slurm_ended_job(log, job_id):
        case "time_limit":
            return _TIME_LIMIT
        case "cancelled":
            return _CANCELLED
        case None:
            return _TOLD_TO_END


def _receipt_bound_log(
    root: Path, receipt: dict[str, Any], receipt_paths: frozenset[str]
) -> bytes | None:
    """The solver log as the receipt records it, None when it records none."""
    log = receipt.get("log")
    if not isinstance(log, dict) or log.get("path") not in receipt_paths:
        return None
    recorded = FileHash(log.get("bytes"), log.get("sha256"))
    return recorded_bytes(root, log["path"], recorded, may_have_grown=True)


def _log_evidence(receipt: dict[str, Any], marker: str) -> dict[str, Any]:
    """What was found in the solver log, with the log's identity in the receipt."""
    return {
        "source": "hash_verified_log",
        "path": receipt["log"]["path"],
        "marker": marker,
        "sha256": receipt["log"].get("sha256"),
    }


def selection_payload(selection: PalaceResultSelection) -> dict[str, Any]:
    """Serialize snapshot choice and integrity fields for the report metadata."""
    return {
        "final_snapshot_status": selection.final_snapshot_status,
        "selected_source": selection.selected_source,
        "selected_path": (
            None if selection.selected_path is None else str(selection.selected_path)
        ),
        "selected_pass_index": selection.selected_pass_index,
        "reason": selection.reason,
        "integrity": selection.integrity,
    }


def failure_payload(
    failure: PalaceFailureDiagnosis | None,
) -> dict[str, Any] | None:
    """Serialize an available failure diagnosis without manufacturing absent evidence."""
    if failure is None:
        return None
    return {
        "category": failure.category,
        "exit_code": failure.exit_code,
        "execution_stage": failure.execution_stage,
        "solver_invoked": failure.solver_invoked,
        "preflight_exit_code": failure.preflight_exit_code,
        "solver_exit_code": failure.solver_exit_code,
        "tee_exit_code": failure.tee_exit_code,
        "summary": failure.summary,
        "evidence": failure.evidence,
    }


def _validate_inspection_identity(handoff: Any, receipt: Any) -> None:
    """Match receipt route, problem, handoff and thin-film identity before inspecting files."""
    for field in ("handoff_id", "route", "problem"):
        value = receipt.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(
                Declared(f"returned receipt {field}", RETURNED_RUN_FOLDER).refusal(
                    "must be a non-empty string"
                )
            )
        if field in handoff and handoff.get(field) != value:
            raise ValueError(
                Declared(
                    f"returned receipt {field} does not match handoff metadata",
                    RETURNED_RUN_FOLDER,
                ).refusal(found_text(value, handoff.get(field)))
            )
    if receipt.get("route_a_thin_film") != handoff.get("route_a_thin_film"):
        raise ValueError(
            Declared(
                "returned receipt Route-A thin-film identity mismatch",
                RETURNED_RUN_FOLDER,
            ).refusal(
                found_text(
                    receipt.get("route_a_thin_film"), handoff.get("route_a_thin_film")
                )
            )
        )
    if not isinstance(receipt.get("status"), str) or not receipt["status"]:
        raise ValueError(
            Declared(
                "returned receipt status must be a non-empty string",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(receipt.get("status")))
        )
    _receipt_execution_state(receipt)
