"""Hold that a run folder stays as it is while it is read.

A reader opens the files of a run folder more than once: to compare them with the receipt, and to read each table,
log and record.  A folder that is still being copied back, or copied over once more, could give one state to the
comparison and another to the reading.  ``folder_at_rest`` looks at the whole folder before and after, so one rule
holds for every file and no reader needs its own.
"""

from __future__ import annotations

import os
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path

from scgsim.contracts.palace_run_folder import LOGS_DIR, OUTPUT_DIR, RETURNED_RECEIPT
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared


@contextmanager
def folder_at_rest(root: Path) -> Generator[None]:
    """Refuse what was read inside the ``with`` when anything in the run folder ``root`` changed meanwhile.

    The results and logs of a folder without a receipt are left out: its solver may be writing them, and nothing is
    read from them.

    Raises:
        ValueError: a file or a folder was added, changed, replaced or removed, also when the old one is back.
            It takes the place of an error of the reading, which the change may have caused.
    """
    ended = os.path.lexists(root / RETURNED_RECEIPT)
    before = _state(root, with_output=ended)
    if (RETURNED_RECEIPT in before) is not ended:
        # It came or went in between, so the look covers other files than those of the run that is read.
        raise _changed(root, RETURNED_RECEIPT)
    try:
        yield
    except Exception as error:
        _refuse_a_change(root, before, _state(root, with_output=ended), error)
        raise
    _refuse_a_change(root, before, _state(root, with_output=ended), None)


def _refuse_a_change(
    root: Path,
    before: Mapping[str, tuple[int, ...]],
    after: Mapping[str, tuple[int, ...]],
    cause: Exception | None,
) -> None:
    changed = [
        path
        for path in sorted({*before, *after})
        if before.get(path) != after.get(path)
    ]
    if changed:
        # A folder changes with what is in it, so the last one is the file, when a file changed.
        raise _changed(root, changed[-1]) from cause


def _changed(root: Path, path: str) -> ValueError:
    return ValueError(
        Declared(f"run folder {root}", RETURNED_RUN_FOLDER).refusal(
            f"changed while it was read ({path}): wait until nothing writes to it, then call again"
        )
    )


def _state(root: Path, *, with_output: bool) -> dict[str, tuple[int, ...]]:
    """What tells each file, link and folder from ``root`` down from one put in its place, by its path.

    The change time does, also when the size and the modification time are the old ones: writing, renaming and
    replacing all set it, and no program can set it back.
    """
    output = {Path(OUTPUT_DIR).parts[0], LOGS_DIR}
    paths = [root]
    for folder, folders, files in os.walk(root):
        if folder == str(root) and not with_output:
            folders[:] = [name for name in folders if name not in output]
        paths.extend(Path(folder, name) for name in (*folders, *files))
    found: dict[str, tuple[int, ...]] = {}
    for path in paths:
        try:
            status = path.lstat()
        except FileNotFoundError:
            continue
        found[path.relative_to(root).as_posix()] = (
            status.st_mode,
            status.st_ino,
            status.st_size,
            status.st_mtime_ns,
            status.st_ctime_ns,
        )
    return found


__all__ = ["folder_at_rest"]
