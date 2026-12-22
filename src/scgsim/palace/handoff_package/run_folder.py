"""Write the run folder a checked handoff package is solved in, or leave nothing behind.

The folder is built beside its final place under a temporary name: the package's inputs, extracted again and
compared with what the check read, the record of the package, and then the handoff itself, written by the code
every handoff is written by (``run.handoff``).  Only a finished folder is moved into place, with its archive.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from scgsim.contracts.palace_run_folder import (
    HANDOFF_METADATA,
    MESH_MANIFEST,
    SOURCE_HANDOFF_RECORD,
    SourceHandoff,
    write_json,
)
from scgsim.palace.run.archive import (
    ArchivedFile,
    extract_files,
    sibling_run_archive_path,
)
from scgsim.palace.run.handoff import HandoffPlan, handoff_plan, write_handoff
from scgsim.palace.run.settings import WHERE_HANDOFF_CALL, ExecutionSettings
from scgsim.refusal import Declared, found_text


@dataclass(frozen=True)
class PackageFiles:
    """A checked package's archive and the files of it a new run folder gets.

    ``folder`` is the archive's top-level folder; ``carried`` maps each run-folder path to the size and SHA-256
    the check read it with.
    """

    archive: Path
    archive_sha256: str
    folder: str
    carried: Mapping[str, ArchivedFile]


def write_run_folder(
    files: PackageFiles,
    source: SourceHandoff,
    output_dir: str | Path,
    *,
    problem: str,
    execution: ExecutionSettings,
) -> HandoffPlan:
    """Write the run folder ``output_dir`` with the package's inputs and a handoff of its own.

    Raises:
        ValueError: ``output_dir`` is not empty, lies inside another run folder or has an archive beside it
            already, or the package's archive changed since it was checked.
    """
    target = _new_folder(output_dir)
    with _staging(target) as staged:
        _extract(files, staged)
        write_json(staged / SOURCE_HANDOFF_RECORD, source)
        plan = write_handoff(staged, problem=problem, execution=execution)
        _move_into_place(staged, target)
    return handoff_plan(target, execution.profile, plan.handoff_id)


def _new_folder(output_dir: str | Path) -> Path:
    """The resolved ``output_dir``, refused before anything is created when a file is or would be in the way."""
    target = Path(output_dir).expanduser().resolve()
    declared = Declared(f"output_dir {target}", WHERE_HANDOFF_CALL)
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
        raise ValueError(
            declared.refusal(
                f"would write its archive over {archive}; choose a folder with another name"
            )
        )
    return target


_RUN_FOLDER_RECORDS = (HANDOFF_METADATA, MESH_MANIFEST)
"""A folder with one of these is a run folder."""


@contextmanager
def _staging(target: Path) -> Iterator[Path]:
    """A folder named like ``target`` in a temporary folder beside it, on the same file system.

    The name matters: a run folder's archive holds it.  The temporary folder is always removed, and when the
    work fails so are the parent folders of ``target`` that were created for it.
    """
    created = [parent for parent in target.parents if not parent.exists()]
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f".{target.name}.", dir=target.parent
        ) as temporary:
            staged = Path(temporary) / target.name
            staged.mkdir()
            yield staged
    except BaseException:
        for parent in created:
            if parent.is_dir() and not any(parent.iterdir()):
                parent.rmdir()
        raise


def _extract(files: PackageFiles, folder: Path) -> None:
    """Extract the carried files; an archive that is not the one the check read is refused."""
    with files.archive.open("rb") as handle:
        found = hashlib.file_digest(handle, "sha256").hexdigest()
        if found != files.archive_sha256:
            raise ValueError(
                Declared(
                    f"handoff package {files.archive}",
                    "the package: check it again with check_handoff_package",
                ).refusal(
                    f"changed since it was checked: {found_text(found, files.archive_sha256)}"
                )
            )
        extract_files(handle, files.folder, files.carried, folder)


def _move_into_place(staged: Path, target: Path) -> None:
    """Move the finished folder, then its archive.

    Moving the folder fails when ``target`` got a file meanwhile, so two calls with one ``output_dir`` never
    mix; its archive is moved only after that, and a folder whose archive cannot be moved is taken back.
    """
    was_there = target.exists()
    staged.replace(target)
    archive = sibling_run_archive_path(target)
    try:
        if archive.exists():
            raise FileExistsError(f"{archive} appeared while the handoff was prepared")
        sibling_run_archive_path(staged).replace(archive)
    except BaseException:
        shutil.rmtree(target)
        if was_there:
            target.mkdir()
        raise


__all__ = ["PackageFiles", "write_run_folder"]
