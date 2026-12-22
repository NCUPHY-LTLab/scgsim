"""Give a finished file its final name without ever replacing a file that is there."""

from __future__ import annotations

import os
import shutil
import stat
from functools import partial
from pathlib import Path


def publish(staged: Path, target: Path) -> os.stat_result:
    """Give the finished file ``staged`` the new name ``target`` in the same file system, with its permissions.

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
    # The source first: when it cannot be opened, nothing was created.
    with source.open("rb") as content:
        mode = stat.S_IMODE(os.fstat(content.fileno()).st_mode)
        # Created with the mode, so nobody the source is closed to can open the copy before it is finished.
        copy = open(target, "xb", opener=partial(os.open, mode=mode))
        created = None
        try:
            with copy:
                created = os.fstat(copy.fileno())
                if stat.S_IMODE(created.st_mode) != mode:  # The umask took some of it.
                    os.chmod(copy.fileno(), mode)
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


__all__ = ["publish", "remove_published"]
