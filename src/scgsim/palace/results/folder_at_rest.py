"""Hold that a run folder stays as it is while it is read.

A reader opens the files of a run folder more than once: to compare them with the receipt, and to read each table,
log and record.  A folder that is still being copied back, or copied over once more, could give one state to the
comparison and another to the reading.  ``folder_at_rest`` looks at every file before and after, so one rule holds
for all of them and no reader needs its own.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from scgsim.contracts.palace_run_folder import LOGS_DIR, OUTPUT_DIR, RETURNED_RECEIPT
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared

type _Identity = tuple[int, ...]


@contextmanager
def folder_at_rest(root: Path) -> Generator[None]:
    """Refuse what was read inside the ``with`` when a file of the run folder ``root`` changed meanwhile.

    A file that is added counts only when it is the receipt.  The results and logs of a folder without a receipt
    are left out: its solver may be writing them, and nothing is read from them.

    Raises:
        ValueError: a file was changed, replaced or removed, or the receipt arrived.
    """
    ended = (root / RETURNED_RECEIPT).exists()
    before = _files(root, with_output=ended)
    yield
    after = _files(root, with_output=ended)
    changed = [
        path
        for path in sorted({*before, RETURNED_RECEIPT})
        if before.get(path) != after.get(path)
    ]
    if changed:
        raise ValueError(
            Declared(f"run folder {root}", RETURNED_RUN_FOLDER).refusal(
                f"changed while it was read ({changed[0]}): wait until nothing writes to it, then call again"
            )
        )


def _files(root: Path, *, with_output: bool) -> dict[str, _Identity]:
    """What tells each file, link and folder under ``root`` from one put in its place; hidden ones are left out."""
    output = {Path(OUTPUT_DIR).parts[0], LOGS_DIR}
    found: dict[str, _Identity] = {}
    for folder, folders, files in os.walk(root):
        here = Path(folder)
        folders[:] = [
            name
            for name in folders
            if not name.startswith(".")
            and (with_output or here != root or name not in output)
        ]
        for name in [*folders, *files]:
            try:
                status = (here / name).lstat()
            except FileNotFoundError:
                continue
            if not name.startswith("."):
                found[(here / name).relative_to(root).as_posix()] = _identity(status)
    return found


def _identity(status: os.stat_result) -> _Identity:
    """A changed or replaced file has another change time, also when its size and modification time are the old ones."""
    if stat.S_ISDIR(status.st_mode):
        return (status.st_mode, status.st_ino)
    return (
        status.st_mode,
        status.st_ino,
        status.st_size,
        status.st_mtime_ns,
        status.st_ctime_ns,
    )


__all__ = ["folder_at_rest"]
