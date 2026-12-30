# long-file: the check of the run folder, the receipt, the ending it states and the dry run travel to the solver host as one standalone script.

"""The receipt recorder of a manual Palace run: it runs in the run folder with only a Python interpreter.

The run script calls it three times: ``check-record-and-inputs`` first, which stops the script before Palace
starts when another run of the folder is going on, or unless the folder holds its handoff's resource record and the
inputs the handoff sealed;
``verify-config`` before the solve, which records Palace's dry run of ``config.json``; and then with the solver's
exit codes, which writes the returned-run receipt and the run's status into that resource record and the run
metadata.  For a handoff that pins its Palace,
``find-executable`` gives the script the one file that ``verify-config`` compares with the pin and the solve
starts.  When a check before the solve fails (the
node check or the dry run), the receipt is written after it instead, and the solver is not started.  The receipt
summarizes the node check from the handoff's setting and the check's record.  For a run with
a convergence plan the receipt states how the solver ended from the runner's decision record, which it binds by
hash.  When the config saves fields, it first writes the field manifest of the ParaView files Palace saved and
records that manifest, not the field files, among the outputs.  For a run that was told to end during the solve
it leaves the fields out: Slurm gives a job half a minute then, and hashing them can take longer.  The paths,
problems and helpers it imports are the run-folder, field-manifest and convergence contracts; the copy
``prepare_handoff`` puts in the run folder carries their text in place of the imports, so the copy imports only
the standard library.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypedDict, get_args

from scgsim.contracts.palace_convergence import (
    ConvergenceDecision,
    completed_stop_problem,
)
from scgsim.contracts.palace_field_manifest import (
    field_manifest,
    writes_paraview_fields,
)
from scgsim.contracts.palace_run_folder import (
    ADAPTED_MESH_SUFFIXES,
    CONFIG,
    CONVERGENCE_DECISION,
    CONVERGENCE_PLAN,
    EXPECTED_PALACE,
    FIELD_MANIFEST,
    HANDOFF_METADATA,
    NATIVE_METADATA,
    NATIVE_METADATA_NAME,
    NODE_CHECK_RECORD,
    OUTPUT_DIR,
    RESOURCE_RECORD,
    RETURNED_RECEIPT,
    RETURNED_RECEIPT_SCHEMA,
    RETURNED_RECEIPT_SCHEMA_VERSION,
    RUN_LOCK,
    RUN_METADATA,
    RUNTIME_COMPATIBILITY,
    RUNTIME_COMPATIBILITY_SCHEMA,
    TOLD_TO_END,
    WHERE_RUN_FOLDER,
    ExecutionStage,
    FileRecord,
    JobIdentity,
    NodeCheckDecider,
    NodeCheckSetting,
    NodeCheckSummary,
    ObservedIdentity,
    PalacePin,
    PalacePinCheck,
    ReceiptStatus,
    ReturnedReceipt,
    RunEnding,
    canonical_sha256,
    collects_adapted_meshes,
    confined_path,
    iteration_number,
    last_written_pass,
    log_of_the_run,
    node_check_outputs,
    output_table,
    palace_finished,
    palace_output,
    palace_problem,
    read_json,
    record_for_path,
    refused,
    sha256,
    slurm_ended_job,
    slurm_ended_solve,
    table_name,
    utc_timestamp,
    write_json_atomic,
)

_WHERE_RUN_SCRIPT = "the run script that calls the recorder: prepare the handoff again"
"""Where a refused recorder call is set right: ``prepare_handoff`` writes the script and its arguments."""


def _script_main() -> None:
    """Run the step the run script asks for: the check of the run folder first, the dry run, then the receipt."""
    step = sys.argv[1:2]
    if step == ["check-record-and-inputs"]:
        raise SystemExit(_check_record_and_inputs(sys.argv[2:]))
    if step == ["find-executable"]:
        raise SystemExit(_print_executable(sys.argv[2:]))
    if step == ["verify-config"]:
        raise SystemExit(_verify_config(sys.argv[2:]))
    raise SystemExit(_record_return(_return_request(sys.argv[1:])))


# ---- The run folder, before Palace starts ---------------------------------------------------------------


def _check_record_and_inputs(argv: list[str]) -> int:
    """Require the run folder to be free and to hold its handoff's resource record and inputs; exit 2 otherwise.

    The run script calls this after its setup commands, and before it removes an earlier run's outputs and starts
    Palace.  The receipt step writes the run's status into the record: without it, a run would end with no status
    recorded.  The archive cannot carry the record, which holds the archive's SHA-256, so the record is copied
    beside it.  Another input would be solved, and only the receipt would say that the result is not of this
    handoff.
    """
    parser = argparse.ArgumentParser(
        description="Check that the run folder holds its handoff's record and inputs before Palace starts.",
    )
    parser.add_argument("run_dir", type=Path, help="The run folder of the handoff.")
    root = parser.parse_args(argv).run_dir.expanduser().resolve()
    refusal = _run_lock_refusal(root)
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return 2
    problem = _resource_record_problem(root)
    if problem is not None:
        print(
            f"{problem}, so Palace was not started. The archive does not hold this record: copy this run's "
            f"record from the computer that prepared the run, where it is {root.name}/{RESOURCE_RECORD} in the "
            f"run folder beside the archive, to {root / RESOURCE_RECORD}, and run the script again.",
            file=sys.stderr,
        )
        return 2
    changed = _changed_inputs(root, read_json(root / HANDOFF_METADATA).get("hashes"))
    if changed:
        print(
            f"{', '.join(changed)} in this run folder: not the input this run was prepared with, so Palace was not "
            "started. Take the run folder from its archive again, or prepare another run with the input you want.",
            file=sys.stderr,
        )
        return 2
    return 0


_STANDARD_INPUT = 0
_NO_LOCKS = {errno.ENOLCK, errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOTSUP}
"""How a file system says that it has no locks.  NFS says ``ENOLCK`` when its lock service cannot be reached or has
none to give, and says it to every run."""


def _run_lock_refusal(root: Path) -> str | None:
    """Take the lock of the run folder, or say why this run must not go on: two runs would write the same files.

    The lock is on ``RUN_LOCK`` as the script opened it.  So it outlasts this process, through the solve and the
    receipt, and ends with the last process that has the file open: a job that Slurm killed leaves none behind.
    Where no lock can be had the run says so and goes on, because it would otherwise run nowhere there.
    """
    import fcntl  # noqa: PLC0415 -- Windows has none, where this module is imported but no run script runs.

    try:
        handed_over = _run_lock_is_the_input(root)
    except OSError as error:
        return _lock_failure(root, error)
    if not handed_over:
        _say_unlocked(root, "this Bash or python3 cannot hold a lock")
        return None
    try:
        fcntl.flock(_STANDARD_INPUT, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return (
            f"another run, or a Palace that a stopped run left behind, is using {root}, so Palace was not started "
            "and no file was changed. Wait until it ends, or prepare another run folder."
        )
    except OSError as error:
        if error.errno not in _NO_LOCKS:
            return _lock_failure(root, error)
        _say_unlocked(root, f"the file system has no locks ({error})")
    return None


def _run_lock_is_the_input(root: Path) -> bool:
    """Whether the script's open ``RUN_LOCK`` arrived as the standard input; no input at all is a no.

    A ``python3`` that starts another one passes the standard input on, and closes any other file it was given.
    The script has made the file, so any error in looking at it is raised, and does not say that no lock can be held.
    """
    try:
        given = os.fstat(_STANDARD_INPUT)
    except OSError as error:
        if error.errno == errno.EBADF:
            return False
        raise
    return os.path.samestat(given, os.stat(root / RUN_LOCK))


def _lock_failure(root: Path, error: OSError) -> str:
    """The refusal of a run whose lock failed: another run may be going on."""
    return f"{RUN_LOCK} in {root} could not be locked ({error}), so Palace was not started."


def _say_unlocked(root: Path, reason: str) -> None:
    """Say in the run's log that nothing keeps a second run out of the folder."""
    print(
        f"{reason}, so another run of {root} would not be noticed",
        file=sys.stderr,
    )


def _resource_record_problem(root: Path) -> str | None:
    """Why the run folder's resource record cannot take this run's status; None when it can."""
    path = root / RESOURCE_RECORD
    if not path.is_file():
        return f"{RESOURCE_RECORD} is missing from this run folder"
    try:
        recorded = read_json(path).get("handoff_id")
    except (OSError, ValueError, TypeError) as error:
        return f"{RESOURCE_RECORD} cannot be read ({error})"
    expected = read_json(root / HANDOFF_METADATA).get("handoff_id")
    if recorded != expected:
        return (
            f"{RESOURCE_RECORD} is the record of handoff {recorded!r}, and this run folder is handoff "
            f"{expected!r} ({HANDOFF_METADATA})"
        )
    return None


# ---- The ParMETIS column ordering ---------------------------------------------------------------------

_PARMETIS_REPLACED = "ParMETIS column ordering requested but Palace was not built with"
"""What a Palace built without ParMETIS (possible from 0.20) prints as it reads the config, and goes on with METIS."""


class ColumnOrdering(TypedDict):
    """The receipt's ``column_ordering``: what the config asks for and what the log of the solve says was used."""

    requested: Literal["ParMETIS"]
    used: Literal["ParMETIS", "METIS", "unknown"]


class _Receipt(ReturnedReceipt, total=False):
    """The receipt with the field that only a run whose config asks for ParMETIS has."""

    column_ordering: ColumnOrdering


def asks_for_parmetis(config: dict[str, Any]) -> bool:
    """Whether ``config`` names the ParMETIS column ordering, which not every Palace is built with."""
    linear = config.get("Solver", {}).get("Linear", {})
    return linear.get("ColumnOrdering") == "ParMETIS"


def _column_ordering(request: _ReturnRequest) -> ColumnOrdering:
    """Which ordering the solve used, from Palace's own output in the log of this run.

    Palace prints the warning before its first pass.  So a log without it says ParMETIS only when it has a line that
    Palace prints after a pass: the closing line, or, of a solve that was stopped, that of a pass it had written.
    """
    log = request.log if request.solver_invoked else None
    used: Literal["ParMETIS", "METIS", "unknown"] = "unknown"
    if log is not None:
        if _PARMETIS_REPLACED in palace_output(log_of_the_run(log)):
            used = "METIS"
        elif request.palace_finished or last_written_pass(log) is not None:
            used = "ParMETIS"
    return {"requested": "ParMETIS", "used": used}


# ---- The returned-run receipt -------------------------------------------------------------------------


@dataclass(frozen=True)
class _ReturnRequest:
    """What the run script tells the recorder about one execution stage, from its arguments.

    ``exit_code`` is the stage's pipeline exit code; ``solver_exit_code`` is given only when the solver ran.
    ``script_told_to_end`` is whether the script got a SIGTERM during the solve, which Slurm sends to a whole job.
    """

    root: Path
    exit_code: int
    log_path: str
    job: JobIdentity
    execution_stage: ExecutionStage
    preflight_exit_code: int
    solver_exit_code: int | None
    tee_exit_code: int | None
    script_told_to_end: bool
    diagnostic_after_the_fact: bool
    receipt_path: str

    @property
    def solver_invoked(self) -> bool:
        """Whether the solver ran: the preflight passed and the script reached the solve."""
        return self.execution_stage == "solver"

    @cached_property
    def log(self) -> bytes | None:
        """The solver log, None when there is none.

        It is read once, and before the outputs are.  Slurm, or a Palace whose launcher has ended, can still write into
        it, so what the receipt says of the log is of the same bytes everywhere, and no output is older than them.
        """
        log = confined_path(self.root, self.log_path)
        return log.read_bytes() if log.is_file() else None

    @property
    def job_told_to_end(self) -> bool:
        """Whether the job was told to end during the solve.

        The solver can get its SIGTERM, and end, before the script has got the one that tells it so.  Slurm wrote its
        line to the job's log before that.  When Palace had ended well by itself before that line, the job was told to
        end after the solve.
        """
        log, job_id = self.log or b"", self.job["job_id"]
        ended_during_solve = (
            slurm_ended_solve(log, job_id)
            if self.solver_exit_code == 0
            else slurm_ended_job(log, job_id)
        )
        return self.script_told_to_end or ended_during_solve

    @property
    def palace_finished(self) -> bool:
        """Whether the log says that Palace solved every pass it was going to solve."""
        return palace_finished(self.log or b"")

    def log_record(self) -> FileRecord:
        """The receipt's record of the log, as it was read."""
        found = self.log
        return {
            "path": self.log_path,
            "bytes": None if found is None else len(found),
            "sha256": None if found is None else hashlib.sha256(found).hexdigest(),
            "present": found is not None,
        }


@dataclass(frozen=True)
class _Handoff:
    """The handoff metadata the receipt is written against, with the fields the receipt reads checked."""

    metadata: dict[str, Any]
    route: str
    problem: str
    input_hashes: list[dict[str, Any]]
    handoff_id: str


def _record_return(request: _ReturnRequest) -> int:
    """Write the returned-run receipt of one execution stage, and the status into the two run records.

    The exit code is 0 for a completed or diagnostic receipt, else the stage's exit code (3 when the stage
    exited 0 but the receipt failed).
    """
    handoff = _read_handoff(request)
    receipt = _receipt(request, handoff)
    for path in (RESOURCE_RECORD, RUN_METADATA):
        _record_status(request, handoff, receipt, path)
    write_json_atomic(confined_path(request.root, request.receipt_path), receipt)
    if receipt.get("column_ordering", {}).get("used") == "METIS":
        print(
            "Palace solved with the METIS column ordering, not with ParMETIS as the config asks, because it was built "
            f"without ParMETIS: {request.receipt_path} records it. The ordering does not change the result."
        )
    if receipt["status"] == "completed" or request.diagnostic_after_the_fact:
        return 0
    return request.exit_code if request.exit_code != 0 else 3


def _return_request(argv: list[str]) -> _ReturnRequest:
    """The recorder call of one execution stage; exit codes that contradict the stage are refused."""
    parser = argparse.ArgumentParser(
        description="Write a returned Palace run receipt for manual handoff.",
    )
    parser.add_argument("run_dir", type=Path, help="The run folder of the handoff.")
    parser.add_argument("exit_code", type=int, help="Palace process exit code.")
    parser.add_argument("--log-path", dest="log_path", required=True)
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--job-name", default=None)
    parser.add_argument(
        "--execution-stage",
        choices=get_args(ExecutionStage),
        required=True,
    )
    parser.add_argument("--preflight-exit-code", type=int, required=True)
    parser.add_argument("--solver-exit-code", type=int, default=None)
    parser.add_argument("--tee-exit-code", type=int, default=None)
    parser.add_argument("--job-told-to-end", choices=("yes", "no"), default="no")
    parser.add_argument("--diagnostic-after-the-fact", action="store_true")
    parser.add_argument("--receipt-path", default=RETURNED_RECEIPT)
    args = parser.parse_args(argv)
    _check_stage_exit_codes(args)
    return _ReturnRequest(
        root=args.run_dir.expanduser().resolve(),
        exit_code=args.exit_code,
        log_path=args.log_path,
        job={"job_id": args.job_id, "job_name": args.job_name},
        execution_stage=args.execution_stage,
        preflight_exit_code=args.preflight_exit_code,
        solver_exit_code=args.solver_exit_code,
        tee_exit_code=args.tee_exit_code,
        script_told_to_end=args.job_told_to_end == "yes",
        diagnostic_after_the_fact=args.diagnostic_after_the_fact,
        receipt_path=args.receipt_path,
    )


def _check_stage_exit_codes(args: argparse.Namespace) -> None:
    """Refuse a solver stage without a passed preflight and its exit code, or a preflight stage with one."""
    stage = f"recorder call --execution-stage {args.execution_stage}"
    if args.execution_stage == "solver":
        if args.preflight_exit_code != 0:
            raise ValueError(
                refused(
                    stage,
                    f"needs a passed preflight, got --preflight-exit-code {args.preflight_exit_code}",
                    _WHERE_RUN_SCRIPT,
                )
            )
        if args.solver_exit_code is None:
            raise ValueError(
                refused(
                    stage, "needs the solver's --solver-exit-code", _WHERE_RUN_SCRIPT
                )
            )
    elif args.solver_exit_code is not None:
        raise ValueError(
            refused(
                stage,
                "must not pass --solver-exit-code: the solver did not run",
                _WHERE_RUN_SCRIPT,
            )
        )


def _read_handoff(request: _ReturnRequest) -> _Handoff:
    """The handoff metadata of the run folder; a diagnostic receipt may stand in for a missing handoff id."""
    metadata = read_json(request.root / HANDOFF_METADATA)
    route = metadata.get("route")
    problem = metadata.get("problem")
    if not isinstance(route, str) or route not in {"A", "B"}:
        raise ValueError(
            refused(
                f"{HANDOFF_METADATA} route",
                f"must be 'A' or 'B', found {route!r}",
                WHERE_RUN_FOLDER,
            )
        )
    if not isinstance(problem, str) or not problem:
        raise ValueError(
            refused(
                f"{HANDOFF_METADATA} problem",
                f"must be a non-empty name, found {problem!r}",
                WHERE_RUN_FOLDER,
            )
        )
    input_hashes = metadata.get("hashes")
    if not isinstance(input_hashes, list):
        raise TypeError(
            refused(f"{HANDOFF_METADATA} hashes", "must be a list", WHERE_RUN_FOLDER)
        )
    handoff_id = metadata.get("handoff_id")
    if not isinstance(handoff_id, str) or not handoff_id:
        if not request.diagnostic_after_the_fact:
            raise ValueError(
                refused(
                    f"{HANDOFF_METADATA} handoff_id",
                    "is missing; only a --diagnostic-after-the-fact receipt is written without it",
                    WHERE_RUN_FOLDER,
                )
            )
        handoff_id = _diagnostic_handoff_id(
            route=route, problem=problem, input_hashes=input_hashes
        )
    return _Handoff(
        metadata=metadata,
        route=route,
        problem=problem,
        input_hashes=input_hashes,
        handoff_id=handoff_id,
    )


def _diagnostic_handoff_id(
    *, route: str, problem: str, input_hashes: list[dict[str, Any]]
) -> str:
    """The id of a handoff that recorded none, for a receipt written after the fact.

    Its ``diagnostic-`` start is a label for a person reading the receipt; no reader tests it, the
    receipt's ``diagnostic_unverified`` status is what keeps ``resolve`` from accepting it.
    """
    return "diagnostic-" + canonical_sha256(
        {"route": route, "problem": problem, "input_hashes": input_hashes}
    )


def _receipt(request: _ReturnRequest, handoff: _Handoff) -> _Receipt:
    """Observe the run's outputs and inputs, judge its status, and assemble its receipt."""
    root = request.root
    compatibility_schema = _compatibility_schema(handoff.metadata)
    runtime_compatibility = _runtime_compatibility(root, compatibility_schema)
    config = read_json(root / CONFIG)
    ended = _how_it_ended(request, handoff)
    if _records_fields(request, config, ended):
        _write_field_manifest(request, handoff)
    changed_inputs = _changed_inputs(root, handoff.input_hashes)
    log = request.log_record()
    output_files = _output_records(
        root,
        lambda: _output_paths(request, handoff, config, compatibility_schema, ended),
        log,
    )
    solver_identity = _solver_identity(root, output_files)
    status = _status(
        request,
        ended,
        outputs_present=solver_identity is not None
        and all(record["present"] is True for record in output_files),
        inputs_match=not changed_inputs,
        runtime_compatible=_runtime_compatibility_verified(
            root, compatibility_schema, runtime_compatibility
        ),
    )
    receipt: _Receipt = {
        "schema": RETURNED_RECEIPT_SCHEMA,
        "schema_version": RETURNED_RECEIPT_SCHEMA_VERSION,
        "handoff_id": handoff.handoff_id,
        "route": handoff.route,
        "problem": handoff.problem,
        "status": status,
        "exit_code": request.exit_code,
        "execution_stage": request.execution_stage,
        "solver_invoked": request.solver_invoked,
        "preflight_exit_code": request.preflight_exit_code,
        "solver_exit_code": request.solver_exit_code,
        "tee_exit_code": request.tee_exit_code,
        "ending": ended.ending,
        "identity_verified": status == "completed",
        "timestamp_utc": utc_timestamp(),
        "job_identity": request.job,
        "input_hashes": handoff.input_hashes,
        "changed_inputs": changed_inputs,
        "output_files": output_files,
        "log": log,
        "convergence_decision": record_for_path(root, CONVERGENCE_DECISION)
        if ended.declared
        else None,
        "solver_identity": solver_identity or {},
    }
    if compatibility_schema is not None:
        receipt["runtime_compatibility"] = runtime_compatibility
    if handoff.metadata.get("route_a_thin_film") is not None:
        receipt["route_a_thin_film"] = handoff.metadata["route_a_thin_film"]
    if "node_check" in handoff.metadata:
        receipt["node_check"] = _node_check_summary(root, handoff.metadata)
    if asks_for_parmetis(config):
        receipt["column_ordering"] = _column_ordering(request)
    return receipt


_READINGS = 20
"""How often the recorder reads a file that changes: Palace writes one once in a solve, so this many are of many solves."""


def _output_records(
    root: Path, listed: Callable[[], list[str]], log: FileRecord
) -> list[FileRecord]:
    """The records of the ``listed`` outputs, all as they were at one moment; that of the ``log`` is there already.

    A Palace whose launcher has ended may still write while the files are read, and records of two moments do not say
    which solve a file is of.  So the recorder looks at the files again when it has read them, and reads those that
    changed or came once more, until a look finds what the one before it found.

    A file that never rests is left as it was read last, after ``_READINGS`` readings, so that there always is a
    receipt.  Only a file at the top level can be one, when solves follow each other faster than they are recorded.  A
    reader leaves the top level out then, and the folders ``iteration<k>/`` have the passes: Palace writes each once.
    """
    records: dict[str, FileRecord] = {log["path"]: log}
    readings: Counter[str] = Counter()
    seen: dict[str, _FileState | None] = {}
    while True:
        found = {path: _file_state(root, path) for path in listed()}
        came = [path for path in found if path not in seen and path != log["path"]]
        changed = [
            path
            for path, state in seen.items()
            if _palace_writes(path)
            and (
                found.get(path) != state or records[path]["present"] is (state is None)
            )
        ]
        to_read = [path for path in [*came, *changed] if readings[path] < _READINGS]
        if not to_read:
            return [records[path] for path in found]
        records.update((path, record_for_path(root, path)) for path in to_read)
        readings.update(to_read)
        seen = found


class _FileState(NamedTuple):
    """What differs when a file was written or replaced, without reading it."""

    inode: int
    size: int
    modified_ns: int


def _file_state(root: Path, path: str) -> _FileState | None:
    """The state of a file, None when it is not there.

    One that Palace moved and left a link to keeps its state, also when it was read in between and was not there.
    """
    try:
        found = confined_path(root, path).stat()
    except FileNotFoundError:
        return None
    return _FileState(found.st_ino, found.st_size, found.st_mtime_ns)


def _palace_writes(path: str) -> bool:
    """Whether Palace writes the file, other than its log, which only becomes longer."""
    return path.startswith(f"{OUTPUT_DIR}/")


def _node_check_summary(root: Path, metadata: dict[str, Any]) -> NodeCheckSummary:
    """The handoff's node-check setting and, when the check is on, the verdict and failing hosts of its record.

    A check that is on but left no readable record has not passed.
    """
    setting = _node_check_setting(metadata)
    if not setting["enabled"]:
        return {**setting, "passed": None, "failing_hosts": [], "record": None}
    path = confined_path(root, NODE_CHECK_RECORD)
    try:
        found = read_json(path) if path.is_file() else {}
    except (OSError, ValueError, TypeError):
        found = {}
    hosts = found.get("failing_hosts")
    return {
        **setting,
        "passed": found.get("verdict") == "passed",
        "failing_hosts": [str(host) for host in hosts]
        if isinstance(hosts, list)
        else [],
        "record": NODE_CHECK_RECORD,
    }


def _node_check_setting(metadata: dict[str, Any]) -> NodeCheckSetting:
    """The handoff metadata's ``node_check``, each field checked."""
    setting = metadata["node_check"]
    fields: dict[str, Any] = setting if isinstance(setting, dict) else {}
    enabled = fields.get("enabled")
    # The decider as its literal: the one value of ``NodeCheckDecider`` equal to the recorded one, if any.
    decided_by = next(
        (
            name
            for name in get_args(NodeCheckDecider)
            if name == fields.get("decided_by")
        ),
        None,
    )
    limit = fields.get("slowdown_limit")
    if (
        not isinstance(enabled, bool)
        or decided_by is None
        or not (limit is None or isinstance(limit, float))
    ):
        raise TypeError(
            refused(
                f"{HANDOFF_METADATA} node_check",
                "must be a JSON object of enabled (true or false), decided_by ('profile' or 'caller') and "
                f"slowdown_limit (a number, or null), found {setting!r}",
                WHERE_RUN_FOLDER,
            )
        )
    return {"enabled": enabled, "decided_by": decided_by, "slowdown_limit": limit}


def _records_fields(
    request: _ReturnRequest, config: dict[str, Any], ended: _Ended
) -> bool:
    """Whether the receipt records the saved fields: hashing many takes longer than Slurm waits for a job it told to
    end, so then only a run that can be complete has them recorded.
    """
    cut_short = ended.told_to_end or (
        request.job_told_to_end and ended.ending == "stop_escalated"
    )
    return writes_paraview_fields(config) and not cut_short


def _write_field_manifest(request: _ReturnRequest, handoff: _Handoff) -> None:
    """Write the manifest of the ParaView files in the output folder and in each ``iteration<N>`` folder."""
    root = request.root
    folders = [
        OUTPUT_DIR,
        *(path.relative_to(root).as_posix() for path in _iteration_directories(root)),
    ]
    write_json_atomic(
        confined_path(root, FIELD_MANIFEST),
        field_manifest(
            root, folders, handoff_id=handoff.handoff_id, problem=handoff.problem
        ),
    )


@dataclass(frozen=True)
class _Ended:
    """How the solver ended, as the recorder reads it, and why that cannot complete the run when it cannot.

    ``declared`` runs have a sealed convergence plan: their solver ran through the convergence runner, and the
    runner's ``decision`` says how it ended.  ``problem`` is set when the decision is missing, unreadable, for
    another plan, contradicts the exit code the script passed, or does not record a completed stop.
    """

    ending: RunEnding
    declared: bool
    decision: ConvergenceDecision | None = None
    problem: str | None = None

    @property
    def told_to_end(self) -> bool:
        """Whether the job or the runner was told to end while the solver ran."""
        return self.ending in TOLD_TO_END

    @property
    def stopped(self) -> bool:
        """Whether the solver was ended during its adaptive loop, so the top level is no solve of its own."""
        return self.told_to_end or self.ending in (
            "stopped_at_convergence",
            "stop_escalated",
        )

    def required_result_folder(self) -> str | None:
        """The pass folder whose tables are the result of a run stopped at convergence, None otherwise."""
        if self.ending != "stopped_at_convergence" or self.decision is None:
            return None
        return self.decision.result_folder


def _how_it_ended(request: _ReturnRequest, handoff: _Handoff) -> _Ended:
    """The solver's ending: the runner's decision for a declared run, and whether the whole job was told to end.

    Slurm tells the solver to end as it tells the script and the runner, so the solver may have ended before the
    runner could end it.  Slurm can end the runner before it has completed its decision too: the job was told to end all the same.
    """
    sealed = next(
        (
            entry
            for entry in handoff.input_hashes
            if isinstance(entry, dict) and entry.get("path") == CONVERGENCE_PLAN
        ),
        None,
    )
    if not request.solver_invoked:
        return _Ended("not_started", declared=sealed is not None)
    ended_by_itself = not request.job_told_to_end
    without_a_stop: RunEnding = "solver_ended" if ended_by_itself else "job_terminated"
    without_a_record: RunEnding = "not_recorded" if ended_by_itself else without_a_stop
    if sealed is None:
        return _Ended(without_a_stop, declared=False)
    try:
        decision = ConvergenceDecision.from_payload(
            read_json(request.root / CONVERGENCE_DECISION)
        )
    except (OSError, ValueError, TypeError) as error:
        return _Ended(
            without_a_record, declared=True, problem=f"{CONVERGENCE_DECISION}: {error}"
        )
    ending = decision.ending
    if ending is None or decision.solver is None:
        return _Ended(
            without_a_record,
            declared=True,
            decision=decision,
            problem=f"{CONVERGENCE_DECISION} was written before the stop and never completed",
        )
    return _Ended(
        without_a_stop if ending == "solver_ended" else ending,
        declared=True,
        decision=decision,
        problem=_decision_problem(request, decision, sealed),
    )


def _decision_problem(
    request: _ReturnRequest, decision: ConvergenceDecision, sealed: dict[str, Any]
) -> str | None:
    """Why the runner's decision cannot complete the run, None when it can."""
    if decision.plan_sha256 != sealed.get("sha256"):
        return f"{CONVERGENCE_DECISION} is for another plan than the one the handoff sealed"
    if (
        decision.solver is not None
        and decision.solver.exit_code != request.solver_exit_code
    ):
        return (
            f"{CONVERGENCE_DECISION} records solver exit code {decision.solver.exit_code}, and the run "
            f"script passed {request.solver_exit_code}"
        )
    if decision.ending == "stopped_at_convergence":
        return completed_stop_problem(decision)
    return None


def _solver_identity(
    root: Path, output_files: list[FileRecord]
) -> dict[str, Any] | None:
    """The release and peak memory in the ``palace.json`` that ``output_files`` records; empty when Palace wrote none.

    None when that file is not whole, or is another one by now: such a run is not complete.
    """
    recorded = next(item for item in output_files if item["path"] == NATIVE_METADATA)
    if not recorded["present"]:
        return {}
    path = root / NATIVE_METADATA
    content = path.read_bytes() if path.is_file() else b""
    if hashlib.sha256(content).hexdigest() != recorded["sha256"]:
        return None
    try:
        payload = json.loads(content)
    except ValueError:
        return None
    return {
        k: payload[k]
        for k in ("GitTag", "PeakMemoryMegabytes", "PeakNodeMemoryMegabytes")
        if k in payload
    }


def _read_native_metadata(path: Path) -> dict[str, Any] | None:
    """A ``palace.json``; None for one that is no whole JSON, which a Palace ended while it wrote the file leaves,
    and for one that a Palace whose launcher has ended moves away at this moment.

    The receipt still records the file as it is, and the passes before it.
    """
    try:
        return read_json(path)
    except (FileNotFoundError, ValueError):
        return None


def _compatibility_schema(handoff_metadata: dict[str, Any]) -> str | None:
    """The config schema the run had to be dry-run against before the solve; None when no probe was asked."""
    subject = f"{HANDOFF_METADATA} palace_identity"
    palace_identity = handoff_metadata.get("palace_identity")
    if not isinstance(palace_identity, dict):
        raise TypeError(refused(subject, "must be a JSON object", WHERE_RUN_FOLDER))
    probe = palace_identity.get("config_compatibility_probe")
    if probe is None:
        return None
    expected = {
        "config_compatibility_probe": "native_dry_run",
        "config_compatibility_semantics": "required_before_solve",
        "runtime_identity_semantics": "observed_provenance_only",
    }
    for field, value in expected.items():
        if palace_identity.get(field) != value:
            raise ValueError(
                refused(
                    f"{subject} {field}",
                    f"must be {value!r}, found {palace_identity.get(field)!r}",
                    WHERE_RUN_FOLDER,
                )
            )
    config_schema = palace_identity.get("config_schema")
    if not isinstance(config_schema, str) or not config_schema:
        raise ValueError(
            refused(
                f"{subject} config_schema", "must be a non-empty name", WHERE_RUN_FOLDER
            )
        )
    return config_schema


def _runtime_compatibility(
    root: Path, compatibility_schema: str | None
) -> dict[str, Any]:
    """The dry-run record ``verify-config`` wrote, as it is; empty when none was asked or none was written."""
    if compatibility_schema is None:
        return {}
    path = confined_path(root, RUNTIME_COMPATIBILITY)
    if not path.is_file():
        return {}
    return read_json(path)


def _output_paths(
    request: _ReturnRequest,
    handoff: _Handoff,
    config: dict[str, Any],
    compatibility_schema: str | None,
    ended: _Ended,
) -> list[str]:
    """Every output the receipt records: tables, ``palace.json``, the log, the dry run, the node check, meshes, fields.

    The node check's record is among them when the handoff's check is on: every stage the script writes a
    receipt after comes after the check.  A run's result is its top-level tables, each required.  A solver the runner ended during its adaptive loop
    left no solve of its own at the top level (links into its last pass, or a solve under way): those tables
    are recorded when present, and for a stop at convergence the tables of the last pass recorded are
    required instead.  The problem's optional tables, which only some Palace builds write, are recorded where
    they are present and never required.  So are the adapted meshes when Palace was told to end: it can still move
    one into the folder of its pass, where a record that it is missing would then be wrong.  A config that saves fields requires the field manifest, which stands
    for the field files: they are recorded there, not here, and not at all for a run cut short (``_records_fields``).
    """
    families = _written_families(handoff.problem, config)
    result_folder = ended.required_result_folder()
    paths = [
        *(
            output_table(family)
            for family in families
            if not ended.stopped
            or confined_path(request.root, output_table(family)).is_file()
        ),
        *(
            output_table(family)
            for family in palace_problem(handoff.problem).optional_families
            if confined_path(request.root, output_table(family)).is_file()
        ),
        NATIVE_METADATA,
        *([request.log_path] if request.log_path else []),
        *iteration_output_paths(request.root, handoff.problem, config=config),
        *(
            [
                *(output_table(family, result_folder) for family in families),
                f"{result_folder}/{NATIVE_METADATA_NAME}",
            ]
            if result_folder is not None
            else []
        ),
        *([RUNTIME_COMPATIBILITY] if compatibility_schema is not None else []),
        *([FIELD_MANIFEST] if _records_fields(request, config, ended) else []),
        *node_check_outputs(handoff.metadata),
    ]
    if collects_adapted_meshes(handoff.metadata.get("palace_identity")):
        paths.extend(
            path
            for path in adapted_mesh_output_paths(request.root, config)
            if not ended.told_to_end or confined_path(request.root, path).is_file()
        )
    return list(dict.fromkeys(paths))


def _written_families(problem: str, config: dict[str, Any]) -> tuple[str, ...]:
    """The output families Palace writes for ``problem`` from this ``config``: its ports' circuits and Surface-EPR rows."""
    record = palace_problem(problem)
    boundaries = config.get("Boundaries")
    if not isinstance(boundaries, dict):
        raise TypeError(
            refused(f"{CONFIG} Boundaries", "must be a JSON object", WHERE_RUN_FOLDER)
        )
    ports = boundaries.get(record.excitation, []) if record.port_tables else []
    postprocessing = boundaries.get("Postprocessing", {})
    if (
        not isinstance(ports, list)
        or not all(isinstance(port, dict) for port in ports)
        or not isinstance(postprocessing, dict)
    ):
        raise TypeError(
            refused(
                f"{CONFIG} Boundaries",
                f"must hold {record.excitation} as a list of JSON objects and Postprocessing as a JSON object",
                WHERE_RUN_FOLDER,
            )
        )
    surfaces = postprocessing.get("Dielectric", [])
    if not isinstance(surfaces, list):
        raise TypeError(
            refused(
                f"{CONFIG} Boundaries.Postprocessing.Dielectric",
                "must be a list",
                WHERE_RUN_FOLDER,
            )
        )
    return record.written_families(lumped_ports=ports, surfaces=bool(surfaces))


def iteration_output_paths(
    root: Path, problem: str, *, config: dict[str, Any]
) -> list[str]:
    """The output tables, optional ones included, and ``palace.json`` present in the ``iteration<N>`` folders."""
    names = [
        *(table_name(family) for family in _written_families(problem, config)),
        *(table_name(family) for family in palace_problem(problem).optional_families),
        NATIVE_METADATA_NAME,
    ]
    return [
        (directory / name).relative_to(root).as_posix()
        for directory in _iteration_directories(root)
        for name in names
        if (directory / name).is_file()
    ]


def _iteration_directories(root: Path) -> list[Path]:
    """The ``iteration<N>`` folders of the output folder, by pass number."""
    results = root / OUTPUT_DIR
    if not confined_path(root, OUTPUT_DIR).is_dir():
        return []
    numbered: list[tuple[int, Path]] = []
    for path in results.iterdir():
        number = iteration_number(path.name)
        if (
            number is not None
            and confined_path(root, path.relative_to(root).as_posix()).is_dir()
        ):
            numbered.append((number, path))
    return [path for _, path in sorted(numbered, key=lambda item: item[0])]


def adapted_mesh_output_paths(root: Path, config: dict[str, Any]) -> list[str]:
    """The adapted meshes Palace declares it saved, each after the ``palace.json`` that declares it.

    Palace 0.18.1 writes the ``Model.Mesh`` stem plus ``.meshgz`` (zlib) or ``.mesh`` next to
    ``palace.json``, in the output folder and in each ``iteration<N>`` folder (``SaveAdaptIterations`` can
    leave confined links there).  Without a ``SaveAdaptMesh`` request no adapted mesh is expected, and the
    sealed input mesh is never among the paths.  A ``palace.json`` that is no whole JSON declares none.
    """
    if config.get("Model", {}).get("Refinement", {}).get("SaveAdaptMesh") is not True:
        return []
    mesh_name = Path(config["Model"]["Mesh"]).stem
    if not confined_path(root, OUTPUT_DIR).is_dir():
        return []
    outputs: list[str] = []
    for directory in [root / OUTPUT_DIR, *_iteration_directories(root)]:
        metadata = _declared_adapted_mesh(root, directory)
        if metadata is not None:
            outputs.extend(_adapted_mesh_paths_in(root, directory, mesh_name, metadata))
    return outputs


def _declared_adapted_mesh(root: Path, directory: Path) -> str | None:
    """The path of one output folder's ``palace.json`` when it declares an adapted mesh, None otherwise."""
    metadata_relative = (directory / NATIVE_METADATA_NAME).relative_to(root).as_posix()
    metadata_path = confined_path(root, metadata_relative)
    if not metadata_path.is_file():
        return None  # The receipt records the missing palace.json among the required outputs.
    metadata = _read_native_metadata(metadata_path)
    if metadata is None or "SavedAdaptedMesh" not in metadata:
        return None
    if not isinstance(metadata["SavedAdaptedMesh"], dict):
        raise TypeError(
            refused(
                f"{metadata_relative} SavedAdaptedMesh",
                "must be a JSON object",
                WHERE_RUN_FOLDER,
            )
        )
    return metadata_relative


def _adapted_mesh_paths_in(
    root: Path, directory: Path, mesh_name: str, metadata_relative: str
) -> list[str]:
    """The ``palace.json`` of one output folder (``metadata_relative``) and the adapted mesh it declares."""
    alternatives = [
        (directory / f"{mesh_name}{suffix}").relative_to(root).as_posix()
        for suffix in ADAPTED_MESH_SUFFIXES
    ]
    present = [
        relative for relative in alternatives if confined_path(root, relative).is_file()
    ]
    if len(present) > 1:
        raise ValueError(
            refused(
                f"adapted mesh {mesh_name} declared in {metadata_relative}",
                f"has ambiguous compression variants: both {present[0]} and {present[1]} are present; remove the stale one",
                WHERE_RUN_FOLDER,
            )
        )
    # A missing mesh is recorded under both names as not present, rather than guessing which compression
    # the Palace build was configured with.
    return [metadata_relative, *(present if present else alternatives)]


def _status(
    request: _ReturnRequest,
    ended: _Ended,
    *,
    outputs_present: bool,
    inputs_match: bool,
    runtime_compatible: bool,
) -> ReceiptStatus:
    """Completed when the inputs match, the outputs are present, the dry run passed and the solver ended well.

    The solver ended well in one of two ways.  ``solver_ended``: every exit code is 0, as for every run, and the
    log says that Palace solved every pass it was going to solve.
    ``stopped_at_convergence``: the runner's decision records a completed stop and the script's exit code is
    the solver's own, whatever the stop gave.  The output capture must have exited 0 in both.  Everything else
    is ``failed``.
    """
    if request.diagnostic_after_the_fact:
        return "diagnostic_unverified"
    if not (
        request.solver_invoked
        and request.preflight_exit_code == 0
        and request.tee_exit_code == 0
        and inputs_match
        and outputs_present
        and runtime_compatible
        and ended.problem is None
    ):
        return "failed"
    if ended.ending == "solver_ended":
        ended_well = (
            request.exit_code == 0
            and request.solver_exit_code == 0
            and request.palace_finished
        )
    else:
        ended_well = (
            ended.ending == "stopped_at_convergence"
            and request.exit_code == request.solver_exit_code
        )
    return "completed" if ended_well else "failed"


def _changed_inputs(root: Path, input_hashes: object) -> list[str]:
    """The sealed inputs that are gone or have another size or SHA-256 than the handoff hashed.

    Handoff metadata that seals none, or seals one in another form, is named itself.
    """
    if not isinstance(input_hashes, list) or not input_hashes:
        return [HANDOFF_METADATA]
    changed = []
    for entry in input_hashes:
        name, size, digest = (entry.get(key) for key in ("path", "bytes", "sha256"))
        if (
            not isinstance(name, str)
            or not isinstance(size, int)
            or not isinstance(digest, str)
            or len(digest) != 64
        ):
            return [HANDOFF_METADATA]
        path = confined_path(root, name)
        if not path.is_file() or path.stat().st_size != size or sha256(path) != digest:
            changed.append(name)
    return changed


def _runtime_compatibility_verified(
    root: Path, compatibility_schema: str | None, runtime_compatibility: dict[str, Any]
) -> bool:
    """Whether the dry run passed on the ``config.json`` the run folder holds now, for the declared schema."""
    if compatibility_schema is None:
        return True
    if runtime_compatibility.get("schema") != RUNTIME_COMPATIBILITY_SCHEMA:
        return False
    config = runtime_compatibility.get("config")
    compatibility = runtime_compatibility.get("compatibility")
    if not isinstance(config, dict) or not isinstance(compatibility, dict):
        return False
    if (
        config.get("path") != CONFIG
        or config.get("declared_schema") != compatibility_schema
    ):
        return False
    current = record_for_path(root, CONFIG)
    if (
        current["present"] is not True
        or config.get("bytes") != current["bytes"]
        or config.get("sha256") != current["sha256"]
    ):
        return False
    return (
        compatibility.get("method") == "native_dry_run"
        and compatibility.get("probe_exit_code") == 0
        and compatibility.get("verified") is True
    )


def _record_status(
    request: _ReturnRequest,
    handoff: _Handoff,
    receipt: ReturnedReceipt,
    relative: str,
) -> None:
    """Write the receipt's status, exit code and job into run record ``relative`` of the same handoff."""
    path = request.root / relative
    record = read_json(path)
    if record.get("handoff_id") != handoff.metadata.get("handoff_id"):
        raise ValueError(
            refused(
                f"{relative} handoff_id",
                f"{record.get('handoff_id')!r} does not match {HANDOFF_METADATA} ({handoff.metadata.get('handoff_id')!r})",
                WHERE_RUN_FOLDER,
            )
        )
    record.update(
        {
            "status": receipt["status"],
            "exit_code": request.exit_code,
            "job_identity": receipt["job_identity"],
            "returned_receipt_path": RETURNED_RECEIPT,
        }
    )
    write_json_atomic(path, record)


# ---- The dry run before the solve ---------------------------------------------------------------------

_SUPPORTED_PALACE_RELEASE = "0.18.1"
_SUPPORTED_PALACE_COMMIT = "0dc74cdf8c36c58b69b21c4a06e816048ec0b83f"
_SUPPORTED_PALACE_TAGS = frozenset(
    {
        _SUPPORTED_PALACE_RELEASE,
        "v" + _SUPPORTED_PALACE_RELEASE,
        # A build from a git checkout prints its commit, abbreviated to at least git's 7 hex digits.
        *(_SUPPORTED_PALACE_COMMIT[:length] for length in range(7, 41)),
    }
)
"""The ``Palace version`` lines of the supported upstream release; recognising one attests no build."""
CONFIG_REFUSED_EXIT_CODE = 78
"""The exit code of ``verify-config``, and of the run script, when Palace does not accept the config as it is."""
_CONFIG_ACCEPTED = "Dry-run: No errors detected in configuration file"
"""What Palace prints at the end of a dry run that found no error, after any warning about the config."""
OTHER_PALACE_EXIT_CODE = 4
"""The exit code of ``verify-config``, and of the run script, when the Palace found is not the one the handoff pins."""


@dataclass(frozen=True)
class _ProbeRequest:
    """The ``verify-config`` call: the Palace command, the config to dry-run and where to record it.

    ``executable_name`` is the name the handoff gave the executable, and ``pin`` the Palace the handoff expects,
    None when it expects none.  ``launcher`` is the command that starts the dry run, as the solver's
    launcher starts the solve; without words Palace is started directly.
    """

    executable: str
    executable_name: str
    command_style: Literal["binary", "wrapper"]
    output_path: str
    config_path: str
    config_schema: str
    pin: PalacePin | None
    launcher: tuple[str, ...]

    def command(self, *arguments: str) -> list[str]:
        """The Palace command with ``arguments``; the wrapper runs one process with ``-serial``."""
        serial = ["-serial"] if self.command_style == "wrapper" else []
        return [self.executable, *serial, *arguments]

    def dry_run_command(self) -> list[str]:
        """The command of the dry run: behind the launcher it is the solve's, with ``--dry-run``."""
        if not self.launcher:
            return self.command("--dry-run", self.config_path)
        return [*self.launcher, self.executable, "--dry-run", self.config_path]


@dataclass(frozen=True)
class _ProbeOutput:
    """What one probe of Palace returned: its exit code (None when it could not start) and its output."""

    exit_code: int | None
    text: str


@dataclass(frozen=True)
class _DryRun:
    """Palace's dry run of the config: its exit code, the config's record, and whether it passed unchanged.

    ``problem`` is what to tell the user when Palace's own output does not reach the log or says too little.
    """

    exit_code: int | None
    config: FileRecord
    verified: bool
    problem: str | None = None


@dataclass(frozen=True)
class _PalaceFile:
    """A file of the Palace found, the executable or its binary: its name and SHA-256, or why there are none."""

    name: str | None = None
    sha256: str | None = None
    problem: str | None = None


def _print_executable(argv: list[str]) -> int:
    """Print the absolute path of the file the executable's name starts here, or the name when there is none.

    A pinned handoff's script asks for it once, after its setup commands, and gives that path to
    ``verify-config`` and to the solve: a launcher with another ``PATH`` then starts the file that was compared.
    """
    parser = argparse.ArgumentParser(
        description="Print the absolute path of the Palace executable."
    )
    parser.add_argument("executable")
    executable = parser.parse_args(argv).executable
    print(_resolved_executable(executable) or executable)
    return 0


def _verify_config(argv: list[str]) -> int:
    """Dry-run Palace on the sealed config and record what it met.

    The exit code is 0 for an accepted config and ``CONFIG_REFUSED_EXIT_CODE`` for one Palace does not accept
    or would solve with another column ordering.
    When the handoff pins its Palace, the files are compared with the pin before Palace is given the config: an
    executable that differs is not run at all, a wrapper only for its version, and the exit code is
    ``OTHER_PALACE_EXIT_CODE``.
    """
    probe = _probe_request(argv)
    root = Path.cwd().resolve()
    path = _resolved_executable(probe.executable)
    executable = _palace_file(path, "the executable")
    # A pinned executable is compared before it is run for anything, its version included.
    starts = probe.pin is None or executable.sha256 == probe.pin["executable_sha256"]
    version = (
        _run_probe(probe.command("--version")) if starts else _ProbeOutput(None, "")
    )
    binary = (
        executable
        if probe.command_style == "binary"
        else _announced_binary(
            version.text, None if probe.pin is None or path is None else path.parent
        )
    )
    observed = _observed_identity(probe.command_style, version, executable, binary)
    pin_check = None if probe.pin is None else _pin_check(probe.pin, executable, binary)
    allowed = pin_check is None or pin_check["matched"]
    dry_run = _dry_run(probe, root) if allowed else _no_dry_run(probe, root)
    write_json_atomic(
        confined_path(root, probe.output_path),
        _compatibility_record(probe, observed, dry_run, pin_check),
    )
    if pin_check is not None and not pin_check["matched"]:
        print(
            "This is not the Palace the handoff expects, so nothing was solved: "
            f"{pin_check['problem']}."
        )
        return OTHER_PALACE_EXIT_CODE
    tag = observed["native_git_tag"]
    observed_label = tag if tag is not None else "unavailable"
    print(
        "SCGSim Palace config compatibility: "
        f"schema={probe.config_schema} dry_run_exit={dry_run.exit_code} "
        f"compatible={str(dry_run.verified).lower()} native_git_tag={observed_label} "
        f"binary_sha_recorded={str(binary.sha256 is not None).lower()}"
    )
    if dry_run.problem is not None:
        print(dry_run.problem)
    return 0 if dry_run.verified else CONFIG_REFUSED_EXIT_CODE


def _probe_request(argv: list[str]) -> _ProbeRequest:
    """The ``verify-config`` call the run script makes."""
    parser = argparse.ArgumentParser(
        description="Verify that Palace accepts the sealed config before solving."
    )
    parser.add_argument("executable")
    parser.add_argument("command_style", choices=("binary", "wrapper"))
    parser.add_argument("output_path")
    parser.add_argument("config_path")
    parser.add_argument("--config-schema", required=True)
    parser.add_argument("--executable-name", default=None)
    parser.add_argument("--dry-run-launcher", action="append", default=[])
    parser.add_argument("--expected-executable-sha256", default=None)
    parser.add_argument("--expected-binary-sha256", default=None)
    args = parser.parse_args(argv)
    given = (args.expected_executable_sha256, args.expected_binary_sha256)
    if (given[0] is None) != (given[1] is None):
        raise ValueError(
            refused(
                "recorder call verify-config",
                "must give both expected SHA-256 values or neither",
                _WHERE_RUN_SCRIPT,
            )
        )
    return _ProbeRequest(
        executable=args.executable,
        executable_name=args.executable_name or Path(args.executable).name,
        command_style=args.command_style,
        output_path=args.output_path,
        config_path=args.config_path,
        config_schema=args.config_schema,
        launcher=tuple(args.dry_run_launcher),
        pin=None
        if given[0] is None
        else {"executable_sha256": given[0], "binary_sha256": given[1]},
    )


def _palace_file(path: Path | None, what: str) -> _PalaceFile:
    """The name and SHA-256 of the file at ``path``, which messages call ``what``.

    A file that may be run and not read, as some installations set theirs, has a problem and no SHA-256.
    """
    if path is None:
        return _PalaceFile(problem=f"{what} was not found")
    try:
        return _PalaceFile(path.name, sha256(path))
    except OSError as error:
        return _PalaceFile(problem=f"{what} could not be read ({error.strerror})")


def _observed_identity(
    command_style: str,
    version: _ProbeOutput,
    executable: _PalaceFile,
    binary: _PalaceFile,
) -> ObservedIdentity:
    """The release and schema Palace printed for ``--version``, the executable's content, and the binary's."""
    native_git_tag = _single_line_value("Palace version", version.text)
    supported = version.exit_code == 0 and native_git_tag in _SUPPORTED_PALACE_TAGS
    nothing = _PalaceFile()
    configured, announced = (
        (binary, nothing) if command_style == "binary" else (nothing, binary)
    )
    return {
        "native_git_tag": native_git_tag,
        "supported_upstream_release": _SUPPORTED_PALACE_RELEASE if supported else None,
        "native_schema_version": _single_line_value("Schema version", version.text),
        "version_probe_exit_code": version.exit_code,
        "runtime_binary_identity": configured.name,
        "runtime_binary_sha256": configured.sha256,
        "executable_sha256": executable.sha256,
        "announced_binary_identity": announced.name,
        "announced_binary_sha256": announced.sha256,
    }


def _pin_check(
    pin: PalacePin, executable: _PalaceFile, binary: _PalaceFile
) -> PalacePinCheck:
    """Compare the Palace found with the pinned one: the executable first, then the binary it starts."""
    if executable.problem is not None:
        problem = executable.problem
    elif executable.sha256 != pin["executable_sha256"]:
        problem = (
            f"the executable has SHA-256 {executable.sha256}, and the handoff expects "
            f"{pin['executable_sha256']}"
        )
    elif binary.problem is not None:
        problem = binary.problem
    elif binary.sha256 != pin["binary_sha256"]:
        problem = (
            f"the Palace binary has SHA-256 {binary.sha256}, and the handoff expects "
            f"{pin['binary_sha256']}"
        )
    else:
        problem = None
    return {
        "expected": pin,
        "observed": {
            "executable_sha256": executable.sha256,
            "binary_sha256": binary.sha256,
        },
        "matched": problem is None,
        "problem": problem,
    }


# Palace's wrapper prints the command it is about to run: ``>> <binary> --version`` for the serial version
# probe, after ``cd <dir> &&`` when it runs in a set work folder.  The binary path holds no space: the wrapper
# runs it unquoted.
_ANNOUNCED_COMMAND = re.compile(r"(?m)^>> (?:cd \S+ && )?(/\S+) --version\s*$")


def _announced_binary(text: str, folder: Path | None) -> _PalaceFile:
    """The binary a wrapper announced it ran for ``--version``, which with ``folder`` must be in or below it.

    The announcement is the wrapper's own statement of the command it runs next, as Palace's wrapper prints it;
    SCGSim does not watch the process.  ``folder`` is the wrapper's own, given for a pinned handoff: Palace's
    wrapper (0.16 to 0.18.1) starts the one ``palace-*.bin`` there, stops when there are several, and looks for
    it before it looks at how many processes to start, so the binary of this one-process call is the binary of
    the solve.  A wrapper that runs a binary from elsewhere chose it by another rule, which may give another one
    for the solve.

    A pinned wrapper is trusted to solve with the binary it names here: its content decides that, and is pinned
    too.  So only Palace's own wrapper may be pinned; another Palace is pinned with ``command_style="binary"``.
    """
    announced = _ANNOUNCED_COMMAND.findall(text)
    unknown = _PalaceFile(
        problem="the wrapper did not name the one Palace binary it runs, so it cannot be compared"
    )
    if len(announced) != 1:
        return unknown
    named = Path(os.path.normpath(announced[0]))
    if folder is not None and not named.is_relative_to(folder):
        return _PalaceFile(
            problem=f"the wrapper runs {named}, which is not in its own folder as with Palace's wrapper, so "
            "nothing says it runs the same binary for the solve"
        )
    try:
        path = named.resolve(strict=True)
    except (OSError, RuntimeError):
        return unknown
    return _palace_file(path, "the Palace binary") if path.is_file() else unknown


def _single_line_value(label: str, text: str) -> str | None:
    """The value of the one ``<label>: <value>`` line of ``text``; None when there is none or more than one."""
    matches = re.findall(rf"(?m)^{re.escape(label)}: ([^\s]+)\s*$", text)
    return matches[0] if len(matches) == 1 else None


def _dry_run(probe: _ProbeRequest, root: Path) -> _DryRun:
    """Palace's ``--dry-run`` of the config; it passes only when Palace accepts it as it is and leaves it unchanged."""
    before = record_for_path(root, probe.config_path)
    output = _run_probe(probe.dry_run_command())
    after = record_for_path(root, probe.config_path)
    accepted = output.exit_code == 0 and after["present"] is True and after == before
    problem = None
    if probe.launcher and output.exit_code != 0:
        problem = _launch_problem(probe, output)
    elif accepted and asks_for_parmetis(read_json(root / probe.config_path)):
        problem = _parmetis_problem(output.text)
    return _DryRun(output.exit_code, after, accepted and problem is None, problem)


def _parmetis_problem(output: str) -> str | None:
    """Why the ``output`` of a dry run that exited 0 does not show that Palace has ParMETIS, None when it does.

    Palace says only that it lacks ParMETIS.  Its silence counts when its last line shows that the output arrived.
    """
    if _PARMETIS_REPLACED in output:
        return (
            "This Palace was built without ParMETIS and would use METIS instead, so nothing was solved: "
            "leave column_ordering out or give another one, or use a Palace built with ParMETIS."
        )
    if _CONFIG_ACCEPTED not in output:
        return (
            "The output of Palace's dry run did not reach the run script, which cannot tell whether this Palace has "
            f"ParMETIS, so nothing was solved: the line {_CONFIG_ACCEPTED!r} is missing. Let the launcher leave the "
            "output of Palace where it is, or leave column_ordering out or give another one."
        )
    return None


def _launch_problem(probe: _ProbeRequest, output: _ProbeOutput) -> str:
    """Why a dry run behind the launcher failed: only its output tells a broken launcher from a refused config."""
    if output.exit_code is None:
        ended = "could not be started"
    elif output.exit_code < 0:
        # ``timeout`` ends itself too when it has to kill the launcher.
        ended = f"was ended by signal {-output.exit_code}"
    else:
        ended = f"ended with exit code {output.exit_code}"
    return (
        f"Palace's dry run {ended}, so nothing was solved. It was started with the launcher, as the solve would be: "
        f"{shlex.join(probe.dry_run_command())}\nIt printed:\n{output.text.strip() or '(nothing)'}"
    )


def _no_dry_run(probe: _ProbeRequest, root: Path) -> _DryRun:
    """The dry run of a Palace that was not started: no exit code, and a config that is not verified."""
    return _DryRun(
        exit_code=None, config=record_for_path(root, probe.config_path), verified=False
    )


def _compatibility_record(
    probe: _ProbeRequest,
    observed: ObservedIdentity,
    dry_run: _DryRun,
    pin_check: PalacePinCheck | None,
) -> dict[str, Any]:
    """The runtime-compatibility record, in the order it is written; the pin's check only when there is a pin."""
    return {
        "schema": RUNTIME_COMPATIBILITY_SCHEMA,
        "config": {
            "path": dry_run.config["path"],
            "bytes": dry_run.config["bytes"],
            "sha256": dry_run.config["sha256"],
            "declared_schema": probe.config_schema,
        },
        "compatibility": {
            "method": "native_dry_run",
            "probe_exit_code": dry_run.exit_code,
            "verified": dry_run.verified,
        },
        "observed_identity": observed,
        "command": {
            "command_style": probe.command_style,
            "executable_identity": probe.executable_name,
        },
        **({} if pin_check is None else {EXPECTED_PALACE: pin_check}),
    }


def _run_probe(command: list[str]) -> _ProbeOutput:
    """Run one Palace probe and keep its exit code and combined output; a command that cannot start gives None."""
    try:
        completed = subprocess.run(
            command,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
    except OSError:
        return _ProbeOutput(exit_code=None, text="")
    return _ProbeOutput(exit_code=completed.returncode, text=completed.stdout)


def _resolved_executable(executable: str) -> Path | None:
    """The file ``executable`` runs from, found on PATH when it names no folder; None when there is none.

    Like the shell, any ``/`` makes it a path: ``./palace`` is the file in this folder, never one on PATH.
    """
    candidate = Path(
        executable if "/" in executable else (shutil.which(executable) or "")
    )
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    return resolved if resolved.is_file() else None


if __name__ == "__main__":
    _script_main()
