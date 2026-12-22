"""Write the run folder a checked input package is solved in, or leave nothing behind.

The folder is built beside its final place under a temporary name: the package's files, read again and compared
with the id the check read, the record of the package, and then the handoff itself, written by the code every
handoff is written by (``run.handoff``).  Only a finished folder is moved into place, after its archive, and that is
the last step that can fail.
"""

from __future__ import annotations

import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from scgsim.contracts.palace_run_folder import (
    HANDOFF_METADATA,
    MESH_MANIFEST,
    SOURCE_INPUT_RECORD,
    SourceInput,
    write_json,
)
from scgsim.palace.run.archive import sibling_run_archive_path
from scgsim.palace.run.handoff import HandoffPlan, handoff_plan, write_handoff
from scgsim.palace.run.settings import WHERE_HANDOFF_CALL, ExecutionSettings
from scgsim.refusal import Declared

from .archive import listed_files, open_archive, read_record
from .contents import package_id
from .problems import Problems
from .publish import publish, remove_published


def write_run_folder(
    archive: Path,
    source: SourceInput,
    output_dir: str | Path,
    *,
    problem: str,
    execution: ExecutionSettings,
) -> HandoffPlan:
    """Write the run folder ``output_dir`` with the files of the package ``archive`` and a handoff of its own.

    Raises:
        InputPackageError: the package is not the one ``source`` names any more.
        ValueError: ``output_dir`` is not empty, lies inside another run folder or has an archive beside it
            already.
        FileExistsError: the archive appeared while the handoff was prepared.
    """
    target = _new_folder(output_dir)
    with _staging(target) as staged:
        _extract(archive, source["input_id"], staged)
        write_json(staged / SOURCE_INPUT_RECORD, source)
        written = write_handoff(staged, problem=problem, execution=execution)
        plan = handoff_plan(target, execution.profile, written.handoff_id)
        _move_into_place(staged, target)
    return plan


def _new_folder(output_dir: str | Path) -> Path:
    """The resolved ``output_dir``, refused before anything is created when a file is or would be in the way."""
    target = Path(output_dir).expanduser().resolve()
    declared = _output_dir(target)
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ValueError(declared.refusal("must be a new or an empty folder"))
    for parent in target.parents:
        if any((parent / record).is_file() for record in _RUN_FOLDER_RECORDS):
            raise ValueError(
                declared.refusal(
                    f"lies inside the run folder {parent}; choose a folder outside it"
                )
            )
    archive = sibling_run_archive_path(target)
    if archive.exists() or archive.is_symlink():
        raise ValueError(_archive_in_the_way(target, archive))
    return target


def _archive_in_the_way(target: Path, archive: Path) -> str:
    return _output_dir(target).refusal(
        f"would write its archive over {archive}; choose a folder with another name"
    )


def _output_dir(target: Path) -> Declared:
    return Declared(f"output_dir {target}", WHERE_HANDOFF_CALL)


_RUN_FOLDER_RECORDS = (HANDOFF_METADATA, MESH_MANIFEST)
"""A folder with one of these is a run folder."""


@contextmanager
def _staging(target: Path) -> Iterator[Path]:
    """A folder named like ``target`` in a temporary folder beside it, on the same file system.

    The name matters: a run folder's archive holds it.  The temporary folder is removed, and when the work fails
    so are the parent folders of ``target`` that were created for it.  A temporary folder the file system does not
    let go of hides neither the error of the work nor its success.
    """
    created = [parent for parent in target.parents if not parent.exists()]
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f".{target.name}.", dir=target.parent, ignore_cleanup_errors=True
        ) as temporary:
            staged = Path(temporary) / target.name
            staged.mkdir()
            yield staged
    except BaseException:
        for parent in created:
            if parent.is_dir() and not any(parent.iterdir()):
                parent.rmdir()
        raise


def _extract(archive: Path, input_id: str, folder: Path) -> None:
    """Write the package's files into ``folder``; its record stays out, since the run folder names the package.

    The record must have the id the check found, so it lists the files the check read, and each file must be the
    one it lists: nothing else can reach the folder.
    """
    problems = Problems()
    with open_archive(archive, problems) as entries:
        record = read_record(entries, problems)
        if package_id(record) != input_id:
            problems.stop(
                "",
                "input_id_mismatch",
                f"changed since it was checked: its input id is not {input_id} any more",
            )
        for entry in listed_files(entries, record, problems):
            path = folder / entry.name
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as handle:
                handle.writelines(entry.blocks)
    problems.refuse_any()


def _move_into_place(staged: Path, target: Path) -> None:
    """Give the archive its name, then the finished folder; neither replaces a file someone else made meanwhile.

    A name that is taken by then is found before the folder of the caller is touched.  The folder can be moved only
    while ``target`` is empty; when it cannot, the archive is removed, so the call leaves nothing behind.  An empty
    ``target`` that was there keeps its mode, which says who may read the run: the archive holds the same files, so
    it has that mode too before it gets its name, without the bits that let a folder be entered.
    """
    archive, staged_archive = map(sibling_run_archive_path, (target, staged))
    if target.exists():
        mode = stat.S_IMODE(target.stat().st_mode)
        staged_archive.chmod(mode & 0o666)
        staged.chmod(mode)
    try:
        published = publish(staged_archive, archive)
    except FileExistsError as error:
        raise FileExistsError(_archive_in_the_way(target, archive)) from error
    try:
        staged.replace(target)
    except BaseException:
        remove_published(archive, published)
        raise


__all__ = ["write_run_folder"]
