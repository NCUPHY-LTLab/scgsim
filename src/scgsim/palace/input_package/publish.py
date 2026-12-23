"""Give a finished file or folder its final name without ever replacing what is there."""

from __future__ import annotations

import os
import shutil
from contextlib import suppress
from pathlib import Path


def final_path(given: str | Path) -> Path:
    """The full path of ``given``.  Links are followed in its folders only: a link at the name itself has the name."""
    path = Path(given).expanduser()
    return path.parent.resolve() / path.name


def is_taken(path: Path) -> bool:
    """Whether anything has the name ``path``, a link that leads nowhere included."""
    return os.path.lexists(path)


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
    """Copy ``source`` into a file that is created here, only when nothing has the name ``target``.

    A copy that fails is removed: by its identity (``remove_published``), or by its name when the file system did not
    even tell the identity of the file just created.  Both assume that nobody removes the unfinished file and puts
    another of the same name in its place before the removal; that file would be lost.
    """
    copy = created = None
    try:
        with source.open("rb") as content:
            copy = target.open("xb")
            with copy:
                created = os.fstat(copy.fileno())
                shutil.copyfileobj(content, copy)
    except BaseException:
        if created is not None:
            remove_published(target, created)
        elif copy is not None:
            # Made this moment, and the file system cannot tell which file it is.
            target.unlink(missing_ok=True)
        raise
    return created


def remove_published(target: Path, published: os.stat_result) -> None:
    """Remove the file ``published`` at ``target``, unless it is gone or another file has its name by now.

    A process that put its own file there between the comparison and the removal, two calls in a row, would lose it.
    It would first have to remove a file it did not make; the system has no removal by identity.
    """
    try:
        if os.path.samestat(published, target.lstat()):
            target.unlink()
    except FileNotFoundError:
        pass


def publish_folder(staged: Path, target: Path) -> None:
    """Give the finished folder ``staged`` the new name ``target`` in the same file system.

    A rename would take the place of an empty folder without a word.  So a new folder takes the name first, which
    fails when anything has it, and the rename replaces that one.  Between the two calls another process could only
    lose an empty folder, and only one it put there after removing this one.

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


__all__ = [
    "final_path",
    "is_taken",
    "publish",
    "publish_folder",
    "remove_published",
]
