"""The passes a run returned, read from the files its receipt records and from no other.

The result summary reads the pass tables again after the run was read.  By then the folder may have been copied over
once more, or hold tables of the user's own.  So each recorded table and ``palace.json`` is compared with the receipt
and put into a temporary folder of the same shape; the passes are then found and read there, by the code that reads a
run folder.  That nothing changes meanwhile is the caller's to hold (``folder_at_rest``).
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from scgsim.contracts.palace_convergence import (
    ConvergenceCheck,
    ConvergencePlan,
    PassFolder,
    returned_passes,
)
from scgsim.contracts.palace_run_folder import (
    NATIVE_METADATA_NAME,
    OUTPUT_DIR,
    confined_path,
)
from scgsim.palace.results.artifacts import extract_hash_map, recorded_bytes
from scgsim.palace.results.convergence import check_passes
from scgsim.palace.results.inspection_records import AmrPassSnapshot
from scgsim.palace.results.snapshots import collect_amr_passes
from scgsim.palace.results.tables import configured_mode_count


@dataclass(frozen=True)
class RecordedPasses:
    """The returned passes in order, what each cost by its number, and the check of the declared convergence.

    The paths in ``folders`` are of the temporary folder, which is gone: their numbers and problems are to be used.
    """

    folders: tuple[PassFolder, ...]
    sizes: Mapping[int, AmrPassSnapshot]
    check: ConvergenceCheck


def read_recorded_passes(
    root: Path,
    problem: str,
    config: dict[str, Any],
    receipt: Mapping[str, Any],
    plan: ConvergencePlan | None,
) -> RecordedPasses:
    """Read the passes of the run folder ``root`` that its ``receipt`` records.

    Raises:
        FileNotFoundError: a table or a ``palace.json`` the receipt records is not there.
        ValueError: one of them is not, byte for byte, the one recorded.
    """
    # Reading a completed run whose solver ended by itself refused a top level of links.
    final_solve = (
        receipt["status"] == "completed" and receipt["ending"] == "solver_ended"
    )
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        copy = Path(temporary)
        _copy_recorded_tables(
            root, copy, receipt["output_files"], final_solve=final_solve
        )
        collected = collect_amr_passes(
            copy, problem, None, None, mode_count=configured_mode_count(config)
        )
        return RecordedPasses(
            folders=returned_passes(copy / OUTPUT_DIR).passes,
            sizes={item.pass_number: item for item in collected.passes},
            check=check_passes(plan, copy),
        )


def _copy_recorded_tables(
    root: Path,
    copy: Path,
    output_files: Sequence[Mapping[str, Any]],
    *,
    final_solve: bool,
) -> None:
    """Put the recorded tables and ``palace.json`` files of ``root`` into ``copy``, Palace's links as links.

    Palace links the tables at the top level to those of the last pass while it refines, which tells them from the
    tables of a solve of its own; with ``final_solve`` they are of one.  Every other link is not Palace's: some tool
    put it in the place of the file, whose content it has.
    """
    recorded = extract_hash_map(
        [dict(entry) for entry in output_files if entry.get("present") is True]
    )
    for relative, entry in recorded.items():
        name = PurePosixPath(relative).name
        if not relative.startswith(f"{OUTPUT_DIR}/") or not (
            name == NATIVE_METADATA_NAME or name.endswith(".csv")
        ):
            continue
        content = recorded_bytes(root, relative, entry)
        source, target = root / relative, copy / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        linked = confined_path(root, relative)
        if (
            not final_solve
            and source.is_symlink()
            and PurePosixPath(relative).parent == PurePosixPath(OUTPUT_DIR)
            and name != NATIVE_METADATA_NAME
            and linked.relative_to(root.resolve()).as_posix() in recorded
        ):
            target.symlink_to(os.path.relpath(linked, source.parent.resolve()))
        else:
            target.write_bytes(content)


__all__ = ["RecordedPasses", "read_recorded_passes"]
