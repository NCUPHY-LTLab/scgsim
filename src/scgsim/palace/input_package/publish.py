"""Give a finished file or folder its final name without ever replacing what is there."""

from __future__ import annotations

import os
import shutil
from contextlib import suppress
from pathlib import Path


def is_taken(path: Path) -> bool:
    """Whether something is at ``path``, a link that leads nowhere included."""
    return os.path.lexists(path) or path.resolve().exists()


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
    # Asked before the link, which makes the same file: nothing may fail once ``target`` is there.
    linked = staged.stat()
    try:
        os.link(staged, target)
    except FileExistsError:
        raise
    except OSError:
        return _copy_to_new_file(staged, target)
    return linked


def _copy_to_new_file(source: Path, target: Path) -> os.stat_result:
    copy = target.open("xb")
    created = None
    try:
        with copy, source.open("rb") as content:
            created = os.fstat(copy.fileno())
            shutil.copyfileobj(content, copy)
    except BaseException:
        if created is None:
            target.unlink(missing_ok=True)
        else:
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


def publish_folder(staged: Path, target: Path) -> None:
    """Give the finished folder ``staged`` the new name ``target`` in the same file system.

    A rename would take the place of an empty folder without a word.  So a new folder takes the name first, which
    fails when anything has it, and the rename replaces that one.

    Raises:
        FileExistsError: something has the name ``target``; it is left as it is.
        OSError: the folder cannot be moved; what someone else wrote to ``target`` by then stays.
    """
    target.mkdir()
    try:
        staged.replace(target)
    except BaseException:
        with suppress(OSError):  # It holds something, which is not ours.
            target.rmdir()
        raise


__all__ = ["is_taken", "publish", "publish_folder", "remove_published"]
