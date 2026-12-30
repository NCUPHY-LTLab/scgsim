"""The passes a run returned, read from the files its receipt records and from no other.

The folder may hold tables of the user's own, or of another run it was copied over.  So each recorded table and
``palace.json`` is compared with the receipt and put into a temporary folder of the same shape; the passes are then
found and read there, by the code that reads a run folder.  That nothing changes meanwhile is the caller's to hold
(``folder_at_rest``).
"""

from __future__ import annotations

import json
import os
import shutil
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
    ITERATION_PREFIX,
    NATIVE_METADATA,
    NATIVE_METADATA_NAME,
    OUTPUT_DIR,
    confined_path,
    iteration_number,
    read_json,
)
from scgsim.palace.results.artifacts import (
    as_int,
    extract_hash_map,
    read_optional_json,
    recorded_bytes,
)
from scgsim.palace.results.convergence import check_passes, check_recorded_passes
from scgsim.palace.results.inspection import PalaceProgress
from scgsim.refusal import found_text


@dataclass(frozen=True)
class MeshSize:
    """The mesh of a pass, as its ``palace.json`` records it; None for a number that is not there."""

    elements: int | None
    degrees_of_freedom: int | None


@dataclass(frozen=True)
class RecordedPasses:
    """The returned passes in order, the mesh of each by its number, and the check of the declared convergence.

    ``folders`` are the run folder's own, and ``check`` is made on them.  ``ends_with_final_solve`` says that the last
    one is the solve at the top level, which Palace did not refine after; whether its tables are complete is not looked
    at (``unfinished_run.final_solve_is_whole``).
    """

    folders: tuple[PassFolder, ...]
    ends_with_final_solve: bool
    sizes: Mapping[int, MeshSize]
    check: ConvergenceCheck


def read_recorded_passes(
    root: Path,
    receipt: Mapping[str, Any],
    plan: ConvergencePlan | None,
    *,
    progress: PalaceProgress,
) -> RecordedPasses:
    """Find the passes of the run folder ``root`` that its ``receipt`` records, and hold none of their tables.

    ``progress`` tells whether the solve at the top level of a failed run was finished.

    Raises:
        FileNotFoundError: a table or a ``palace.json`` the receipt records is not there.
        ValueError: one of them is not, byte for byte, the one recorded, or the passes are not those the runner
            recorded.
    """
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        copy = Path(temporary)
        _copy_recorded_tables(root, copy, receipt["output_files"])
        # The runner's record holds what it found, so it is compared before anything is set aside.  A plan that changed
        # while a failed run ran gave it other criteria than the prepared ones.
        check = check_passes(plan, copy)
        failed = receipt.get("status") == "failed"
        if not failed or inputs_problem(receipt) is None:
            check_recorded_passes(root, receipt, check, copy)
        if failed:
            _leave_out_a_cut_off_solve(copy, progress, _names(receipt))
            check = check_passes(plan, copy)
        returned = returned_passes(copy / OUTPUT_DIR)
        return RecordedPasses(
            folders=tuple(
                replace(found, path=root / found.path.relative_to(copy))
                for found in returned.passes
            ),
            ends_with_final_solve=returned.final == "pass",
            sizes={
                found.number: _mesh_size(found.path)
                for found in returned.passes
                if found.identity_problem is None
            },
            check=check_in(root, check, copy),
        )


def _mesh_size(folder: Path) -> MeshSize:
    record = read_optional_json(folder / NATIVE_METADATA_NAME) or {}
    problem = record.get("Problem")
    counts = problem if isinstance(problem, dict) else {}
    return MeshSize(
        elements=as_int(counts.get("MeshElements")),
        degrees_of_freedom=as_int(counts.get("DegreesOfFreedom")),
    )


def inputs_problem(receipt: Mapping[str, Any]) -> str | None:
    """Why the passes may be of another model than the prepared one; None when no input changed during the run.

    A failed receipt does not show it otherwise, and the folder may have been brought back over the prepared one,
    whose inputs are as they were.
    """
    if "changed_inputs" not in receipt:
        return (
            "does not say whether an input changed while the run ran: the run folder was prepared with SCGSim 4.5 "
            "or earlier, so its passes are not given as results"
        )
    changed = receipt["changed_inputs"]
    if not isinstance(changed, list):
        return (
            f"has changed_inputs {changed!r}, which is not the list the recorder writes, so it does not say whether "
            "an input changed while the run ran"
        )
    if changed:
        return (
            f"says that these inputs changed while the run ran, so its passes may be of another model: "
            f"{', '.join(map(str, changed))}"
        )
    return None


@contextmanager
def folder_of_the_passes(
    root: Path, receipt: Mapping[str, Any] | None, progress: PalaceProgress
) -> Iterator[Path]:
    """The folder a report of the run folder ``root`` finds the passes in: ``root`` itself, while nothing says how the
    run ended, and otherwise a copy of what the ``receipt`` records.

    So a pass of an earlier run that is still there, or one that Palace wrote after the receipt, is not among them.  Nor
    is a solve that the end of a failed run cut off; ``progress`` is as for ``read_recorded_passes``.
    """
    if receipt is None or receipt.get("status") not in ("completed", "failed"):
        yield root
        return
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        copy = Path(temporary)
        _copy_recorded_tables(root, copy, receipt["output_files"])
        if receipt["status"] == "failed":
            _leave_out_a_cut_off_solve(copy, progress, _names(receipt))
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


def _names(receipt: Mapping[str, Any]) -> frozenset[str]:
    """The names of the files a pass is read from that the ``receipt`` lists in any result folder, also as not there."""
    return frozenset(
        name
        for entry in receipt["output_files"]
        if entry["path"].startswith(f"{OUTPUT_DIR}/")
        and is_read(name := PurePosixPath(entry["path"]).name)
    )


def _leave_out_a_cut_off_solve(
    copy: Path, progress: PalaceProgress, names: frozenset[str]
) -> None:
    """Remove the top level of the temporary ``copy`` of a failed run, unless it is a finished pass.

    Palace writes the tables of a pass there, and then what it took into ``palace.json``.  Only after that does it say so
    in the log and move the pass into a folder of its own, or end.  So the solve at the top level is a finished pass
    when Palace had finished, was moving it, or had said so and not begun to move it.  Then it gets its number here:
    ``palace.json`` can still have the one of the pass before, since Palace writes it last from 0.20.0 on.  ``names`` are
    those of the files a pass has.
    """
    if progress.finished:
        return
    if _put_back_a_pass_being_moved(copy):
        return
    _number_a_moved_pass(copy / OUTPUT_DIR, names)
    written = progress.written_pass
    if written is not None and _is_written_and_not_moved(copy, written):
        _make_a_pass_of_its_own(copy / OUTPUT_DIR, written)
        return
    for path in [*(copy / OUTPUT_DIR).glob("*")]:
        if not path.is_dir():
            path.unlink()


def _number_a_moved_pass(results: Path, names: frozenset[str]) -> None:
    """Give the last ``iteration<k>/`` of the temporary copy its number k, when it has every file of the pass, ``names``.

    From 0.20.0 on it still has the number of the pass before until Palace has left the last link.  Palace makes that
    folder only for a pass that it has written.  While a file is not there, the folder is not that pass.
    """
    folders = {
        number: folder
        for folder in results.glob(f"{ITERATION_PREFIX}*")
        if (number := iteration_number(folder.name)) is not None
    }
    if not folders:
        return
    last = max(folders)
    if not names <= _contents(folders[last]).keys():
        return
    try:
        if _recorded_number(folders[last] / NATIVE_METADATA_NAME) != last - 1:
            return
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return
    _write_number(folders[last], last)


def _make_a_pass_of_its_own(results: Path, number: int) -> None:
    """Let the top level ``results`` of the temporary copy be pass ``number``: its files, no links, and its number."""
    for name, content in _contents(results).items():
        (results / name).unlink()
        (results / name).write_bytes(content)
    _write_number(results, number)


def _write_number(folder: Path, number: int) -> None:
    metadata = folder / NATIVE_METADATA_NAME
    record = read_json(metadata)
    record["Problem"]["Iteration"] = number
    metadata.write_text(json.dumps(record), encoding="utf-8")


def _is_written_and_not_moved(copy: Path, written_pass: int) -> bool:
    """Whether the top level of ``copy`` has a pass that Palace had written whole and had not begun to move.

    Only the recorded log says so (``written_pass``).  An ``iteration<k>/`` that the receipt does not record can be of an
    earlier run of the same handoff, whatever is in it.  When the receipt has files in that folder, the next solve is at
    the top level.
    """
    try:
        number = _recorded_number(copy / NATIVE_METADATA)
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return False
    folders = (copy / OUTPUT_DIR).glob(f"{ITERATION_PREFIX}*")
    return number in (written_pass, written_pass - 1) and all(
        iteration_number(folder.name) != written_pass for folder in folders
    )


def _recorded_number(metadata: Path) -> Any:
    """The pass a ``palace.json`` records, 0 when it records none, as in the first solve.

    Raises:
        FileNotFoundError, KeyError, TypeError, ValueError: there is none, or it is no whole one.
    """
    problem = read_json(metadata)["Problem"]
    if not isinstance(problem, dict):
        raise TypeError(found_text(problem, "a JSON object"))
    return problem.get("Iteration", 0)


def _put_back_a_pass_being_moved(copy: Path) -> bool:
    """Leave a pass that Palace was moving into its ``iteration<k>/`` at the top level of the temporary ``copy`` alone.

    Palace moves its files one by one, leaves a link to each, and writes to the top level again only after the last.  So
    while the folder has a part of what is at the top level, and nothing else, the top level still has the whole pass.
    A run that ended after a table was moved and before its link was there has the pass in no folder whole: it is left
    out, for a pass is read from one folder, unless that table was the last one.
    Returns whether there was such a folder.
    """
    results = copy / OUTPUT_DIR
    whole = _contents(results)
    for folder in results.glob(f"{ITERATION_PREFIX}*"):
        number = iteration_number(folder.name)
        if number is None or not folder.is_dir():
            continue
        moved = _contents(folder)
        if _is_being_moved(folder, number, moved, whole):
            _make_a_pass_of_its_own(results, number)
            shutil.rmtree(folder)
            return True
    return False


def _contents(folder: Path) -> dict[str, bytes]:
    """What ``palace.json`` and each table in ``folder`` hold, by their names, also through a link."""
    return {
        path.name: path.read_bytes()
        for path in folder.glob("*")
        if is_read(path.name) and path.is_file()
    }


def _is_being_moved(
    folder: Path, number: int, moved: dict[str, bytes], whole: dict[str, bytes]
) -> bool:
    """Whether the files ``moved`` into the ``folder`` of pass ``number`` are of the pass at the top level, ``whole``.

    Of ``palace.json``, which is copied, the folder can have a half.  With every file moved the pass still lacks its
    number from 0.20.0 on, and once it has that, it is read from the folder.
    """
    if NATIVE_METADATA_NAME not in whole:
        return False
    if moved.keys() == whole.keys():
        try:
            if _recorded_number(folder / NATIVE_METADATA_NAME) == number:
                return False
        except (KeyError, TypeError, ValueError):
            pass  # A half of it, or none of Palace's.
    return all(
        whole.get(name, b"").startswith(content)
        if name == NATIVE_METADATA_NAME
        else whole.get(name) == content
        for name, content in moved.items()
    )


def is_read(name: str) -> bool:
    """Whether a pass is read from its file ``name``: ``palace.json`` or a table."""
    return name == NATIVE_METADATA_NAME or name.endswith(".csv")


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
        if not relative.startswith(f"{OUTPUT_DIR}/") or not is_read(name):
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
    "MeshSize",
    "RecordedPasses",
    "check_in",
    "folder_of_the_passes",
    "inputs_problem",
    "is_read",
    "read_recorded_passes",
]
