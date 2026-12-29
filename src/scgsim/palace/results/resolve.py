"""Read a sealed manual Palace run folder into the checked run record ``ResolvedRunData``.

Validation keeps the recorded artifact order; this module never runs a solver."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

from scgsim.contracts.palace_run_folder import (
    NATIVE_METADATA,
    NATIVE_METADATA_NAME,
    OUTPUT_DIR,
    RETURNED_RECEIPT,
    mesh_input,
    output_table,
    palace_problem,
)
from scgsim.palace.results.artifacts import (
    as_float_map,
    expect_int,
    expect_scalar,
    read_optional_json,
    read_run_record,
    to_float,
)
from scgsim.palace.results.convergence import (
    ReturnedConvergence,
    passes_allowed,
    returned_convergence,
)
from scgsim.palace.results.handoff_records import (
    HandoffRecords,
    check_handoff_files,
    check_handoff_identity,
    read_handoff_records,
    require_file,
    require_handoff_id,
    require_returned_records,
)
from scgsim.palace.results.index_contract import (
    RouteConsistency,
    validate_config_index_correspondence,
    validate_config_problem,
)
from scgsim.palace.results.provenance_contract import require_completed
from scgsim.palace.results.receipt_contract import (
    ReceiptValidation,
    build_returned_receipt,
    validate_returned_state_agreement,
)
from scgsim.palace.results.resolved_records import (
    PalaceCost,
    PalacePerformance,
    PalaceProvenance,
    ParsedTable,
    ResolvedRunData,
)
from scgsim.palace.results.tables import (
    count_index_entries,
    output_families,
    read_result_table,
)
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared

_WHERE_RESOLVE_CALL = "the call to resolve_palace_result"


def read_resolved_run(
    run_dir: str | Path, *, expected_handoff_id: str
) -> ResolvedRunData:
    """Read a completed Palace run folder and check every record in it against the handoff it must match.

    That the folder stays as it is meanwhile is the caller's to hold (``folder_at_rest``).
    """
    require_handoff_id(expected_handoff_id, _WHERE_RESOLVE_CALL)
    root = Path(run_dir).expanduser().resolve()
    try:
        return _checked_run(root, expected_handoff_id)
    except (FileNotFoundError, TypeError, ValueError) as error:
        # Each check names what disagrees; every one of them is acted on the same way.
        error.add_note(
            f"Run folder {root}, expected handoff {expected_handoff_id!r}: resolve_palace_result reads only "
            "the folder Palace returned for that handoff, complete and unchanged. Fetch the returned folder "
            "again, or prepare and run a new handoff."
        )
        raise


def _checked_run(root: Path, expected_handoff_id: str) -> ResolvedRunData:
    """Read the run folder's records, check them in the recorded order and read the result tables."""
    prepared = read_handoff_records(root)
    problem, route = prepared.problem, prepared.route
    require_file(root / RETURNED_RECEIPT)
    records = with_receipt(prepared, read_run_record(root / RETURNED_RECEIPT))
    _check_identity(root, prepared, records, expected_handoff_id)
    check_index_and_config(records, route=route, problem=problem)
    # The passes are read only for a declared run, so one without a plan costs what it did before.
    convergence = returned_convergence(
        root,
        records.handoff_metadata,
        problem,
        records.returned_receipt,
        passes_allowed(records.config),
    )
    return read_result_folder(root, records, convergence)


def require_same_run(result: ResolvedRunData, where: str) -> None:
    """Refuse a folder that holds another run than the one ``result`` was read from.

    A handoff that was run once more in the same folder has another receipt.  ``where`` is the call that reads the
    folder again, and that the folder stays as it is meanwhile is the caller's to hold (``folder_at_rest``).

    Raises:
        FileNotFoundError: there is no receipt any more.
        ValueError: the receipt is that of another run.
    """
    recorded = read_optional_json(result.run_dir / RETURNED_RECEIPT)
    if recorded is None:
        raise FileNotFoundError(
            Declared(f"run folder {result.run_dir}", where).refusal(
                f"has no {RETURNED_RECEIPT}: the run this result was read from is no longer there, or the handoff is "
                "being run once more"
            )
        )
    if recorded != result.provenance.returned_receipt:
        raise ValueError(
            Declared(f"run folder {result.run_dir}", where).refusal(
                "holds another run than the one this result was read from: read it with resolve_palace_result again"
            )
        )


def read_result_folder(
    root: Path, records: PalaceProvenance, convergence: ReturnedConvergence
) -> ResolvedRunData:
    """The run record of the result in ``convergence.result_folder``: its tables, its cost and its timing.

    The folder is the one of a completed run's result, or of a pass that a run finished before it ended
    (``results.unfinished_run``).  Every check of the run's identity comes before.
    """
    problem = records.handoff_metadata["problem"]
    solve = read_whole_solve(
        root,
        problem,
        count_index_entries(records.index_map),
        records.config,
        receipt=records.returned_receipt,
        result_folder=convergence.result_folder,
    )
    return ResolvedRunData(
        run_dir=root,
        problem=problem,
        route=records.handoff_metadata["route"],
        has_returned_outputs=True,
        status=expect_scalar(records.run_metadata, "status", str),
        performance=solve.performance,
        cost=solve.cost,
        tables=solve.tables,
        returned_receipt=build_returned_receipt(records.returned_receipt),
        provenance=replace(records, palace_json=solve.palace_json),
        convergence=convergence.check,
        solver_end=convergence.end,
    )


class WholeSolve(NamedTuple):
    """One solve of which every file is there and could be read: its tables, and its cost and timing."""

    palace_json: dict[str, Any]
    tables: dict[str, ParsedTable]
    cost: PalaceCost
    performance: PalacePerformance


def read_whole_solve(  # noqa: PLR0913 -- the solve, where it is, and what binds it
    root: Path,
    problem: str,
    index_counts: dict[str, int],
    config: dict[str, Any],
    *,
    receipt: dict[str, Any],
    result_folder: str,
) -> WholeSolve:
    """Read the solve in ``result_folder``; whatever reads it without an error is a whole one, for every reader.

    The top-level ``palace.json`` of a stopped run may already describe the mesh of the solve that was cut
    short, so the cost of a solve is read beside its own tables.

    Raises:
        FileNotFoundError: a table or ``palace.json`` is not there.
        TypeError: ``palace.json`` holds a value of another type than Palace writes.
        ValueError: the receipt does not list a file, or a table or ``palace.json`` is cut short.
    """
    metadata = f"{result_folder}/{NATIVE_METADATA_NAME}"
    _require_receipt_bound(receipt, metadata)
    palace_json = read_run_record(root / metadata)
    return WholeSolve(
        palace_json,
        read_result_tables(
            root,
            problem,
            index_counts,
            config,
            result_folder=result_folder,
            receipt=receipt,
        ),
        _build_cost(palace_json),
        _build_performance(palace_json),
    )


def with_receipt(prepared: HandoffRecords, receipt: dict[str, Any]) -> PalaceProvenance:
    """The handoff's records with the receipt; Palace's ``palace.json`` comes with the result that is read."""
    return PalaceProvenance(
        handoff_metadata=prepared.handoff_metadata,
        run_metadata=prepared.run_metadata,
        resource_record=prepared.resource_record,
        handoff_archive_manifest=prepared.archive_manifest,
        index_map=prepared.index_map,
        mesh_manifest=prepared.mesh_manifest,
        config=prepared.config,
        palace_json={},
        returned_receipt=receipt,
        reused_mesh=prepared.reused_mesh,
        source_input=prepared.source_input,
    )


def _check_identity(
    root: Path,
    prepared: HandoffRecords,
    records: PalaceProvenance,
    expected_handoff_id: str,
) -> None:
    """Check that the metadata, the receipt, the hashes and the archive all name the expected handoff."""
    check_handoff_identity(root, prepared, expected_handoff_id)
    require_returned_records(prepared)
    require_completed(records.resource_record)
    require_file(root / NATIVE_METADATA)
    ReceiptValidation(
        receipt_payload=records.returned_receipt,
        expected_handoff_id=expected_handoff_id,
        handoff_metadata=records.handoff_metadata,
        run_metadata=records.run_metadata,
        problem=prepared.problem,
        route=prepared.route,
        root=root,
    ).validate()
    validate_returned_state_agreement(
        receipt_payload=records.returned_receipt,
        run_metadata=records.run_metadata,
        resource_record=records.resource_record,
    )
    check_handoff_files(root, prepared)


def check_index_and_config(
    records: PalaceProvenance, *, route: str, problem: str
) -> None:
    """Check that the route, the mesh manifest, the index map and the config describe one model."""
    index_counts = count_index_entries(records.index_map)
    RouteConsistency(
        route,
        records.run_metadata,
        records.handoff_metadata,
        records.mesh_manifest,
        records.index_map,
        index_counts,
        problem,
        records.config,
    ).validate()
    validate_config_problem(
        records.config, problem, mesh=mesh_input(records.reused_mesh)
    )
    validate_config_index_correspondence(
        records.config, records.index_map, index_counts, problem
    )


def read_result_tables(  # noqa: PLR0913 -- the tables, where they are, and what binds them
    root: Path,
    problem: str,
    index_counts: dict[str, int],
    config: dict[str, Any],
    *,
    receipt: dict[str, Any],
    result_folder: str = OUTPUT_DIR,
) -> dict[str, ParsedTable]:
    """Read every native table of the run's result and validate its sealed config/index correspondence.

    The result is the top level of ``results/palace`` or ``result_folder``.  Wherever it is, a table is read
    only when ``receipt`` lists it: the receipt check compared a listed file's hash, so its bytes are the
    ones returned.  Each required table must be there; an optional one is read when the receipt lists it,
    and otherwise left out, as a Palace that does not write it leaves it out.
    """
    discovered: dict[str, ParsedTable] = {}
    for family in output_families(problem, config, index_counts):
        relative = output_table(family, result_folder)
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(
                Declared("required result family", RETURNED_RUN_FOLDER).refusal(
                    f"is missing: {path}"
                )
            )
        _require_receipt_bound(receipt, relative)
        discovered[family] = read_result_table(path, problem, index_counts, config)
    for family in palace_problem(problem).optional_families:
        relative = output_table(family, result_folder)
        if relative in _receipt_listed(receipt):
            discovered[family] = read_result_table(
                root / relative, problem, index_counts, config
            )
    return discovered


def _receipt_listed(receipt: dict[str, Any]) -> set[str]:
    """The paths of the returned files the receipt lists as present, each with the hash the receipt check compared."""
    return {
        entry["path"]
        for entry in receipt.get("output_files", [])
        if isinstance(entry, dict)
        and entry.get("present") is True
        and isinstance(entry.get("path"), str)
    }


def _require_receipt_bound(receipt: dict[str, Any], relative: str) -> None:
    """A result file is read only when the receipt lists it (its hash was checked)."""
    if relative not in _receipt_listed(receipt):
        raise ValueError(
            Declared(f"result file {relative}", RETURNED_RUN_FOLDER).refusal(
                f"is not among the outputs {RETURNED_RECEIPT} records, so its bytes are not the ones returned"
            )
        )


def _numeric_timings(elapsed: dict[str, Any], block: str) -> dict[str, float]:
    """The numeric entries of one ``ElapsedTime`` block, as floats; other entries are left out."""
    raw = elapsed.get(block)
    if not isinstance(raw, dict):
        raise TypeError(
            Declared(
                f"{NATIVE_METADATA_NAME} ElapsedTime.{block}", RETURNED_RUN_FOLDER
            ).refusal("must be a mapping")
        )
    return {
        str(key): float(value)
        for key, value in raw.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def _build_performance(palace_payload: dict[str, Any]) -> PalacePerformance:
    """Detach native elapsed counts and durations without filling absent measurements."""
    elapsed = palace_payload.get("ElapsedTime")
    if not isinstance(elapsed, dict):
        raise TypeError(
            Declared(f"{NATIVE_METADATA_NAME}", RETURNED_RUN_FOLDER).refusal(
                "missing ElapsedTime block"
            )
        )

    counts: dict[str, int | float] = dict(_numeric_timings(elapsed, "Counts"))
    durations = _numeric_timings(elapsed, "Durations")
    if not counts or not durations:
        raise ValueError(
            Declared(
                f"{NATIVE_METADATA_NAME} performance payload", RETURNED_RUN_FOLDER
            ).refusal("is missing numeric timing data")
        )
    if any(not math.isfinite(value) or value < 0 for value in counts.values()) or any(
        not math.isfinite(value) or value < 0 for value in durations.values()
    ):
        raise ValueError(
            Declared(
                f"{NATIVE_METADATA_NAME} timing payload", RETURNED_RUN_FOLDER
            ).refusal("contains invalid numeric data")
        )
    if (
        "Total" not in counts
        or "Total" not in durations
        or counts["Total"] < 1
        or durations["Total"] < 0
    ):
        raise ValueError(
            Declared(
                f"{NATIVE_METADATA_NAME} timing payload", RETURNED_RUN_FOLDER
            ).refusal("must include non-negative Total")
        )
    return PalacePerformance(counts=counts, durations=durations)


def _build_cost(palace_payload: dict[str, Any]) -> PalaceCost:
    """Detach solver, mesh, memory and parallel-resource observations from Palace JSON."""
    problem_block = palace_payload.get("Problem")
    if not isinstance(problem_block, dict):
        raise TypeError(
            Declared(f"{NATIVE_METADATA_NAME}", RETURNED_RUN_FOLDER).refusal(
                "missing Problem block"
            )
        )

    linear_solver = palace_payload.get("LinearSolver")
    if not isinstance(linear_solver, dict):
        linear_solver = {}

    cost = PalaceCost(
        problem_degrees_of_freedom=expect_int(
            problem_block.get("DegreesOfFreedom"),
            f"{NATIVE_METADATA_NAME} Problem.DegreesOfFreedom",
        ),
        mesh_elements=expect_int(
            problem_block.get("MeshElements"),
            f"{NATIVE_METADATA_NAME} Problem.MeshElements",
        ),
        mpi_size=expect_int(
            problem_block.get("MPISize"), f"{NATIVE_METADATA_NAME} Problem.MPISize"
        ),
        openmp_threads=expect_int(
            problem_block.get("OpenMPThreads"),
            f"{NATIVE_METADATA_NAME} Problem.OpenMPThreads",
        ),
        peak_memory_megabytes=as_float_map(
            palace_payload.get("PeakMemoryMegabytes"),
            ("Average", "Max", "Min", "Total"),
        ),
        peak_node_memory_megabytes=as_float_map(
            palace_payload.get("PeakNodeMemoryMegabytes"),
            ("Average", "Max", "Min", "Total"),
        ),
        linear_solver={
            key: to_float(value, f"{NATIVE_METADATA_NAME} LinearSolver.{key}")
            for key, value in linear_solver.items()
            if isinstance(linear_solver, dict)
            and isinstance(key, str)
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
        },
        git_tag=(
            palace_payload["GitTag"]
            if isinstance(palace_payload.get("GitTag"), str)
            else None
        ),
    )
    _check_cost(cost)
    return cost


def _check_cost(cost: PalaceCost) -> None:
    """Refuse a cost record that lacks a size, a positive size, the tag, or readable memory and solver figures."""
    sizes = {
        "Problem.DegreesOfFreedom": cost.problem_degrees_of_freedom,
        "Problem.MeshElements": cost.mesh_elements,
        "Problem.MPISize": cost.mpi_size,
        "Problem.OpenMPThreads": cost.openmp_threads,
    }
    missing = [
        name
        for name, value in {**sizes, "GitTag": cost.git_tag}.items()
        if value is None
    ]
    if missing:
        raise ValueError(
            Declared(f"{NATIVE_METADATA_NAME}", RETURNED_RUN_FOLDER).refusal(
                f"is missing required solver cost metadata: {missing}; the run Palace returned is incomplete"
            )
        )
    not_positive = {
        name: value for name, value in sizes.items() if value is None or value <= 0
    }
    if not_positive:
        raise ValueError(
            Declared(f"{NATIVE_METADATA_NAME}", RETURNED_RUN_FOLDER).refusal(
                f"has invalid solver cost metadata: {not_positive} must be positive"
            )
        )
    unreadable = [
        *([] if cost.linear_solver else ["LinearSolver"]),
        *(
            f"PeakMemoryMegabytes.{key}"
            for key, value in cost.peak_memory_megabytes.items()
            if value is None or not math.isfinite(value) or value < 0
        ),
        *(
            f"PeakNodeMemoryMegabytes.{key}"
            for key, value in cost.peak_node_memory_megabytes.items()
            if value is None or not math.isfinite(value) or value < 0
        ),
        *(
            f"LinearSolver.{key}"
            for key, value in cost.linear_solver.items()
            if not math.isfinite(value) or value < 0
        ),
    ]
    if unreadable:
        raise ValueError(
            Declared(f"{NATIVE_METADATA_NAME}", RETURNED_RUN_FOLDER).refusal(
                f"is missing required resource cost metadata: {unreadable} are absent, negative or not finite"
            )
        )


__all__ = [
    "WholeSolve",
    "check_index_and_config",
    "read_resolved_run",
    "read_result_folder",
    "read_result_tables",
    "read_whole_solve",
    "require_same_run",
    "with_receipt",
]
