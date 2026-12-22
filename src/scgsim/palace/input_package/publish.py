"""Give a finished file its final name without ever replacing a file that is there."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def publish(staged: Path, target: Path) -> None:
    """Move the finished file ``staged`` to the new name ``target`` in the same file system.

    A hard link is one step that fails when anything has the name, however late it came.  Where the file system
    has no hard links (exFAT, some network folders), the content is copied into a file that is created only when
    nothing has the name; until the copy ends, others see an unfinished file there.

    Raises:
        FileExistsError: something has the name ``target``; it is left as it is.
        OSError: the file cannot be written; nothing of it is left.
    """
    try:
        os.link(staged, target)
    except FileExistsError:
        raise
    except OSError:
        _copy_to_new_file(staged, target)
    staged.unlink()


def _copy_to_new_file(source: Path, target: Path) -> None:
    created = None
    try:
        with target.open("xb") as copy, source.open("rb") as content:
            created = os.fstat(copy.fileno())
            shutil.copyfileobj(content, copy)
    except BaseException:
        # Only the file this call created is removed: another may have taken its name since.
        if created is not None and os.path.samestat(created, target.lstat()):
            target.unlink()
        raise


__all__ = ["publish"]
