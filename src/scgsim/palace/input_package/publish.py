"""Give a finished file its final name without ever replacing a file that is there."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def publish(staged: Path, target: Path) -> os.stat_result:
    """Give the finished file ``staged`` the new name ``target`` in the same file system.

    What it returns tells the file at ``target`` from any other (``remove_published``).

    ``staged`` lies in a temporary folder of the caller and is removed with it.  A hard link is one step that fails
    when anything has the name, however late it came.  Where the file system has no hard links (exFAT, some network
    folders), the content is copied into a file that is created only when nothing has the name; until the copy
    ends, others see an unfinished file there.

    Raises:
        FileExistsError: something has the name ``target``; it is left as it is.
        OSError: the file cannot be read or written; nothing of it is left at ``target``.
    """
    try:
        os.link(staged, target)
    except FileExistsError:
        raise
    except OSError:
        return _copy_to_new_file(staged, target)
    return staged.stat()


def _copy_to_new_file(source: Path, target: Path) -> os.stat_result:
    # The source first: when it cannot be opened, nothing was created.
    with source.open("rb") as content:
        copy = target.open("xb")
        created = os.fstat(copy.fileno())
        try:
            with copy:
                shutil.copyfileobj(content, copy)
        except BaseException:
            remove_published(target, created)
            raise
    return created


def remove_published(target: Path, published: os.stat_result) -> None:
    """Remove the file ``published`` at ``target``, unless it is gone or another file has its name by now."""
    try:
        if os.path.samestat(published, target.lstat()):
            target.unlink()
    except FileNotFoundError:
        pass


__all__ = ["publish", "remove_published"]
