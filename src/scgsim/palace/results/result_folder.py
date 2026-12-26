"""The folder a detached result is read from: the run's result, or one sealed AMR iteration, and its provenance.

A resolved run's tables come from its result folder: the top level of ``results/palace``, or, for a run the
convergence runner stopped, the folder of its last pass.  A detached result may instead be read from the sealed
folder of one adaptive pass, ``palace_iteration=N`` (``iteration_run``).  Either way a table is read only when the
returned receipt records it with the size and SHA-256 its file still has.  ``result_provenance`` records the run,
the folder and the receipt's record of each file a detached result was read from.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

from scgsim.contracts.palace_run_folder import (
    NATIVE_METADATA_NAME,
    OUTPUT_DIR,
    confined_path,
    iteration_number,
    palace_problem,
    sha256,
    table_name,
)
from scgsim.palace.results.resolved_records import ResolvedRunData
from scgsim.palace.results.tables import (
    count_index_entries,
    output_families,
    read_result_table,
)
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared, found_text


class IterationRun(NamedTuple):
    """A resolved run read at one sealed AMR iteration, and the folder of that iteration's outputs."""

    run: ResolvedRunData
    output_prefix: str


def iteration_run(result: ResolvedRunData, iteration: int, where: str) -> IterationRun:
    """Read one sealed native iteration with the table validators of ``results.tables``.

    Its optional tables are read when the receipt records them in that iteration's folder.  ``where`` is the
    call that asked for the iteration, named in the refusal of an iteration that is not a positive integer.

    A caller asks for an iteration at any time after the run was read, when the folder may be run again or copied over.
    So each file is read once, and what is parsed is what was compared with the receipt.
    """
    if type(iteration) is not int or iteration <= 0:
        raise ValueError(
            Declared("palace_iteration must be a positive integer", where).refusal(
                found_text(iteration)
            )
        )
    records = {item["path"]: item for item in result.returned_receipt.output_files}
    prefix = _iteration_prefix(records, iteration)
    native = json.loads(receipt_bound_bytes(result, f"{prefix}/{NATIVE_METADATA_NAME}"))
    if (
        not isinstance(native, dict)
        or not isinstance(native.get("Problem"), dict)
        or native["Problem"].get("Iteration") != iteration
    ):
        raise ValueError(
            Declared(
                f"native iteration metadata in {prefix}/{NATIVE_METADATA_NAME} disagrees with selected directory",
                RETURNED_RUN_FOLDER,
            ).refusal(
                found_text(
                    native.get("Problem", {}).get("Iteration")
                    if isinstance(native, dict)
                    and isinstance(native.get("Problem"), dict)
                    else None,
                    iteration,
                )
            )
        )
    counts = count_index_entries(result.provenance.index_map)
    tables = {}
    # The required tables of the pass, then the optional ones the receipt records there.
    families = [
        *output_families(result.problem, result.provenance.config, counts),
        *(
            family
            for family in palace_problem(result.problem).optional_families
            if records.get(f"{prefix}/{table_name(family)}", {}).get("present") is True
        ),
    ]
    for family in families:
        relative = f"{prefix}/{table_name(family)}"
        tables[family] = read_result_table(
            # The path in the receipt, not where a link leads by now: the result's provenance is told by it.
            result.run_dir / relative,
            result.problem,
            counts,
            result.provenance.config,
            receipt_bound_bytes(result, relative),
        )
    return IterationRun(
        replace(
            result,
            tables=tables,
            provenance=replace(result.provenance, palace_json=native),
        ),
        prefix,
    )


def _iteration_prefix(records: dict[str, Any], iteration: int) -> str:
    """The one receipt-bound output folder of ``iteration``."""
    prefixes = set()
    for path in records:
        parts = Path(path).parts
        if (
            len(parts) != 4
            or parts[:2] != Path(OUTPUT_DIR).parts
            or parts[3] != NATIVE_METADATA_NAME
        ):
            continue
        if iteration_number(parts[2]) == iteration:
            prefixes.add("/".join(parts[:3]))
    if len(prefixes) != 1:
        raise ValueError(
            Declared(
                f"requested native iteration {iteration} lacks one receipt-bound directory",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(sorted(prefixes)))
        )
    return prefixes.pop()


def receipt_bound_file(
    result: ResolvedRunData, relative: str
) -> tuple[Path, dict[str, Any]]:
    """The returned file ``relative`` and the receipt's record of it, only when it still has that size and SHA-256.

    It can be another file by the time it is opened, so whoever copies it compares the copy with the record.
    """
    record = output_record(result, relative)
    path = confined_path(result.run_dir, relative)
    if (
        record is None
        or record.get("present") is not True
        or not path.is_file()
        or path.stat().st_size != record.get("bytes")
        or sha256(path) != record.get("sha256")
    ):
        raise _not_as_recorded(relative, record)
    return path, record


def receipt_bound_bytes(result: ResolvedRunData, relative: str) -> bytes:
    """What the returned file ``relative`` holds, read once, only when it is what the receipt records."""
    record = output_record(result, relative)
    path = confined_path(result.run_dir, relative)
    if record is None or record.get("present") is not True or not path.is_file():
        raise _not_as_recorded(relative, record)
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != record.get("sha256"):
        raise _not_as_recorded(relative, record)
    return content


def _not_as_recorded(relative: str, record: Mapping[str, Any] | None) -> ValueError:
    return ValueError(
        Declared(
            f"returned file {relative} is missing or changed since the receipt recorded it",
            RETURNED_RUN_FOLDER,
        ).refusal(found_text(record))
    )


def table_folder(run: ResolvedRunData, family: str) -> str:
    """The folder, relative to the run folder, that the resolved table ``family`` was read from."""
    return run.tables[family].path.parent.relative_to(run.run_dir).as_posix()


def native_iteration(run: ResolvedRunData) -> int | None:
    """The adaptive pass Palace's ``palace.json`` of the result says it is; None when it says none."""
    problem = run.provenance.palace_json.get("Problem")
    return problem.get("Iteration") if isinstance(problem, dict) else None


def output_record(run: ResolvedRunData, relative: str) -> dict[str, Any] | None:
    """The receipt's record of returned file ``relative``: its path, size and SHA-256; None when it has none."""
    return next(
        (
            item
            for item in run.returned_receipt.output_files
            if item.get("path") == relative
        ),
        None,
    )


def result_provenance(
    run: ResolvedRunData, source: str, families: tuple[str, ...]
) -> dict[str, Any]:
    """The run, the folder ``families`` were read from, the Palace that wrote them and the receipt's record of each file."""
    folder = table_folder(run, families[0])
    read = [f"{folder}/{table_name(family)}" for family in families]
    metadata = f"{folder}/{NATIVE_METADATA_NAME}"
    palace_json = output_record(run, metadata)
    compatibility = run.provenance.returned_receipt.get("runtime_compatibility")
    observed = (
        compatibility.get("observed_identity")
        if isinstance(compatibility, Mapping)
        else None
    )
    palace_identity = run.provenance.handoff_metadata.get("palace_identity")
    return {
        "solver": "Palace",
        "problem": run.problem,
        "handoff_id": run.returned_receipt.handoff_id,
        "route": run.route,
        "run_status": run.status,
        "source": source,
        "result_folder": folder,
        "palace_native_iteration": native_iteration(run),
        "palace_json_sha256": None if palace_json is None else palace_json["sha256"],
        "solver_git_tag": run.provenance.palace_json.get("GitTag"),
        "runtime_identity": observed,
        "runtime_identity_semantics": palace_identity.get("runtime_identity_semantics")
        if isinstance(palace_identity, Mapping)
        else None,
        "receipt_timestamp_utc": run.returned_receipt.timestamp_utc,
        "input_files": list(run.returned_receipt.input_hashes),
        "output_files": [
            record
            for record in run.returned_receipt.output_files
            if record.get("path") in {*read, metadata}
        ],
    }
