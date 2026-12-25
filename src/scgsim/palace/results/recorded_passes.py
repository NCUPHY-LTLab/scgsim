"""The passes a run returned, read from the files its receipt records and from no other.

The folder may hold tables of the user's own, or of another run it was copied over.  So each recorded table and
``palace.json`` is compared with the receipt and put into a temporary folder of the same shape; the passes are then
found and read there, by the code that reads a run folder.  That nothing changes meanwhile is the caller's to hold
(``folder_at_rest``).
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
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
    TOLD_TO_END,
    confined_path,
)
from scgsim.palace.results.artifacts import extract_hash_map, recorded_bytes
from scgsim.palace.results.convergence import check_passes, check_recorded_passes
from scgsim.palace.results.inspection_records import AmrPassSnapshot
from scgsim.palace.results.snapshots import collect_amr_passes
from scgsim.palace.results.tables import configured_mode_count


@dataclass(frozen=True)
class RecordedPasses:
    """The returned passes in order, what each cost by its number, and the check of the declared convergence.

    ``folders`` are the run folder's own, and ``check`` is made on them.  ``ends_with_final_solve`` says that the last
    one is the solve at the top level, which Palace did not refine after; whether its tables are complete is not looked
    at (``unfinished_run.final_solve_is_whole``).
    """

    folders: tuple[PassFolder, ...]
    ends_with_final_solve: bool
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
        ValueError: one of them is not, byte for byte, the one recorded, or the passes are not those the runner
            recorded.
    """
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        copy = Path(temporary)
        _copy_recorded_tables(root, copy, receipt["output_files"])
        # The runner's record holds what it found, so it is compared before anything is set aside.
        check = check_passes(plan, copy)
        check_recorded_passes(root, receipt, check, copy)
        returned = returned_passes(copy / OUTPUT_DIR)
        if receipt.get("status") == "failed" and _leave_out_the_next_solve(copy):
            returned = returned_passes(copy / OUTPUT_DIR)
            check = check_passes(plan, copy)
        collected = collect_amr_passes(
            copy, problem, None, None, mode_count=configured_mode_count(config)
        )
        return RecordedPasses(
            folders=tuple(
                replace(folder, path=root / folder.path.relative_to(copy))
                for folder in returned.passes
            ),
            ends_with_final_solve=returned.final == "pass",
            sizes={item.pass_number: item for item in collected.passes},
            check=check_in(root, check, copy),
        )


@contextmanager
def folder_of_the_passes(
    root: Path, receipt: Mapping[str, Any] | None
) -> Iterator[Path]:
    """The folder a report of the run folder ``root`` finds the passes in: ``root``, as the run left it.

    For a run that was told to end it is a temporary copy of what the ``receipt`` records, because Palace can have
    written after it, and without the solve that was going on.
    """
    if receipt is None or receipt.get("ending") not in TOLD_TO_END:
        yield root
        return
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        copy = Path(temporary)
        _copy_recorded_tables(root, copy, receipt["output_files"])
        _leave_out_the_next_solve(copy)
        yield copy


def check_in(root: Path, check: ConvergenceCheck, copy: Path) -> ConvergenceCheck:
    """The ``check`` made in ``copy`` with the folders of the run folder ``root``, which are there later too."""
    return replace(
        check,
        passes=tuple(
            replace(item, folder=root / item.folder.relative_to(copy))
            for item in check.passes
        ),
        set_aside=tuple(
            replace(item, folder=root / item.folder.relative_to(copy))
            for item in check.set_aside
        ),
    )


def _leave_out_the_next_solve(copy: Path) -> bool:
    """Take the tables of the next solve from the top level of ``copy`` when they seem to be those of the pass before.

    That is so when the run ended after Palace had written them and before it wrote their ``palace.json``.  The pass
    before is in a folder of its own.
    """
    results = copy / OUTPUT_DIR
    if all(
        folder.identity_problem is None for folder in returned_passes(results).passes
    ):
        return False
    for table in results.glob("*.csv"):
        table.unlink()
    return True


def _copy_recorded_tables(
    root: Path, copy: Path, output_files: Sequence[Mapping[str, Any]]
) -> None:
    """Put the recorded tables and ``palace.json`` files of ``root`` into ``copy``, Palace's links as links.

    Palace links the tables at the top level to those of the last pass while it refines, which tells them from the
    tables of a solve of its own.  Every other link is not Palace's: some tool put it in the place of the file,
    whose content it has.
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
            source.is_symlink()
            and PurePosixPath(relative).parent == PurePosixPath(OUTPUT_DIR)
            and name != NATIVE_METADATA_NAME
            and linked.relative_to(root.resolve()).as_posix() in recorded
        ):
            target.symlink_to(os.path.relpath(linked, source.parent.resolve()))
        else:
            target.write_bytes(content)


__all__ = [
    "RecordedPasses",
    "check_in",
    "folder_of_the_passes",
    "read_recorded_passes",
]
