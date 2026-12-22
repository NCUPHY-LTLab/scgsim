"""Sibling `.tar.gz` layout for a prepared Palace run folder."""

from __future__ import annotations

import hashlib
import tarfile
from collections.abc import Mapping
from pathlib import Path
from typing import IO

from scgsim.refusal import Declared, found_text, internal

RETURNED_RUN_FOLDER = (
    "the run folder Palace returned: fetch it again, or run the handoff again"
)
"""Where a refused record of a returned run folder is set right: the files are Palace's and the recorder's."""


def sibling_run_archive_path(run_dir: Path) -> Path:
    """Return `{run_dir.name}.tar.gz` beside the run folder."""
    run_dir = Path(run_dir)
    return run_dir.parent / f"{run_dir.name}.tar.gz"


def sibling_run_archive_relative(run_dir: Path) -> str:
    """Return the run-folder-relative path of the sibling archive."""
    return f"../{Path(run_dir).name}.tar.gz"


def run_archive_arcname(run_dir: Path, path: Path) -> str:
    """Name a tar member so extracting the sibling archive recreates the folder."""
    return f"{Path(run_dir).name}/{path.relative_to(run_dir).as_posix()}"


def logical_tar_member_name(member_name: str, folder: str) -> str | None:
    """Map a tar member name onto a path inside the run folder.

    Every member is prefixed with the run folder name; the top-level folder member has no logical path,
    and a member outside the folder is refused.
    """
    name = member_name.replace("\\", "/").rstrip("/")
    prefix = f"{folder}/"
    if name == folder:
        return None
    if not name.startswith(prefix):
        raise ValueError(
            Declared(f"archive member {member_name!r}", RETURNED_RUN_FOLDER).refusal(
                "is outside the run folder"
            )
        )
    return name[len(prefix) :]


def resolve_run_archive_path(root: Path, relative: str) -> Path:
    """Resolve a resource-record archive path, which names the archive beside the run folder.

    The archive is not inside the run folder, so the run-folder confinement (``confined_path``) does not
    apply: the one path accepted is the sibling named after the folder.
    """
    root = Path(root).resolve()
    expected = sibling_run_archive_relative(root)
    if relative != expected:
        raise ValueError(
            Declared("handoff archive", RETURNED_RUN_FOLDER).refusal(
                f"must be named like the run folder and sit beside it (expected {expected!r}, the resource record names {relative!r})"
            )
        )
    candidate = sibling_run_archive_path(root).resolve()
    if candidate.parent != root.parent:
        raise ValueError(
            Declared(f"handoff archive {candidate}", RETURNED_RUN_FOLDER).refusal(
                f"resolves outside the folder {root.parent} that holds the run folder; replace the link with the archive itself"
            )
        )
    return candidate


def read_back_archive(archive: Path, folder: str, recorded: Mapping[str, str]) -> int:
    """Read ``archive`` back and require each recorded file to be in it with its recorded SHA-256.

    ``recorded`` maps a run-folder path to the SHA-256 recorded for it; ``folder`` is the run folder's name,
    the prefix of every member.  Returns how many files were checked.

    Raises:
        ValueError: a recorded file is missing from the archive or has other bytes in it.
    """
    in_archive: dict[str, str] = {}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            logical = logical_tar_member_name(member.name, folder)
            handle = tar.extractfile(member) if member.isfile() else None
            if logical is not None and handle is not None:
                in_archive[logical] = _sha256_of(handle)
    for path, sha256 in recorded.items():
        if path not in in_archive:
            raise ValueError(
                internal(
                    f"handoff archive {archive.name} does not hold {path}, which the handoff records"
                )
            )
        if in_archive[path] != sha256:
            raise ValueError(
                internal(
                    f"handoff archive {archive.name} holds {path} with other bytes than the handoff recorded: "
                    + found_text(in_archive[path], sha256)
                )
            )
    return len(recorded)


def _sha256_of(handle: IO[bytes]) -> str:
    """The SHA-256 of the bytes ``handle`` yields, read in blocks."""
    digest = hashlib.sha256()
    for chunk in iter(lambda: handle.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()
