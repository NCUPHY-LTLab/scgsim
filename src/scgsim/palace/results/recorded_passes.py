"""The passes a run returned, once the files they are read from are shown to be the ones its receipt records.

A caller that reads the pass files again after the run was read, as the result summary does, asks here first: a
file changed, removed or added since the receipt was written is refused by name instead of being read.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from scgsim.contracts.palace_convergence import PassFolder, returned_passes
from scgsim.contracts.palace_run_folder import (
    NATIVE_METADATA_NAME,
    OUTPUT_DIR,
    RETURNED_RECEIPT,
    confined_path,
    palace_problem,
    table_name,
)
from scgsim.palace.results.artifacts import (
    FileHash,
    compute_hash_entry,
    extract_hash_map,
    require_receipt_file,
)
from scgsim.palace.results.tables import count_index_entries, output_families
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared


def recorded_passes(
    root: Path,
    problem: str,
    config: Mapping[str, Any],
    index_map: dict[str, Any],
    output_files: Sequence[Mapping[str, Any]],
) -> tuple[PassFolder, ...]:
    """The passes in the results of the run folder ``root``, in order; ``output_files`` are the receipt's entries.

    Raises:
        FileNotFoundError: a table or a ``palace.json`` the receipt records is not there.
        ValueError: one of them changed since, or a pass holds one the receipt does not record, so nothing says it
            is this run's.
    """
    families = (
        *output_families(problem, config, count_index_entries(index_map)),
        *palace_problem(problem).optional_families,
    )
    names = (NATIVE_METADATA_NAME, *(table_name(family) for family in families))
    recorded = {
        path: entry
        for path, entry in extract_hash_map(
            [dict(entry) for entry in output_files if entry.get("present") is True]
        ).items()
        if path.startswith(f"{OUTPUT_DIR}/") and PurePosixPath(path).name in names
    }
    for relative, entry in recorded.items():
        require_unchanged(root, relative, entry)
    passes = returned_passes(root / OUTPUT_DIR).passes
    for folder in passes:
        for name in names:
            relative = (folder.path / name).relative_to(root).as_posix()
            if (folder.path / name).is_file() and relative not in recorded:
                raise ValueError(
                    Declared(f"result file {relative}", RETURNED_RUN_FOLDER).refusal(
                        f"is not among the outputs {RETURNED_RECEIPT} records, so the pass is not known to be of "
                        "this run"
                    )
                )
    return passes


def require_unchanged(root: Path, relative: str, recorded: FileHash) -> None:
    """Refuse a returned file that is gone or is not, byte for byte, the one the receipt records."""
    require_receipt_file(root, relative)
    if compute_hash_entry(confined_path(root, relative)) != recorded:
        raise ValueError(
            Declared(f"returned file {relative}", RETURNED_RUN_FOLDER).refusal(
                f"changed after {RETURNED_RECEIPT} was written: its size or SHA-256 is not the one recorded there"
            )
        )
