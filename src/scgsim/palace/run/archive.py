"""The `.tar.gz` archive beside a prepared Palace run folder: its layout, and the one reader of its members.

``read_archive`` reads an archive nobody has checked yet: it takes only plain files and folders inside one
top-level folder and hashes each file.  ``extract_files`` then writes chosen files of it, comparing each with
the size and SHA-256 that reading found.
"""

from __future__ import annotations

import gzip
import hashlib
import tarfile
import zlib
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO, NamedTuple

from scgsim.refusal import Declared, found_text, internal

RETURNED_RUN_FOLDER = "the run folder or handoff package it was read from: fetch it again, or prepare and run the handoff again"
"""Where a refused record of a returned run folder, or of a handoff package, is set right: nobody edits one, the
files are SCGSim's, Palace's and the recorder's."""
_BLOCK_BYTES = 1 << 20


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
    the archive's one top-level folder.  Returns how many files were checked.

    Raises:
        ValueError: a recorded file is missing from the archive or has other bytes in it, or the archive holds
            something else than plain files and folders inside ``folder``.
    """
    with archive.open("rb") as handle:
        content = read_archive(handle)
    if content.folder != folder:
        raise ValueError(
            internal(
                f"handoff archive {archive.name} holds the folder {content.folder!r}, not {folder!r}"
            )
        )
    for path, sha256 in recorded.items():
        found = content.files.get(path)
        if found is None:
            raise ValueError(
                internal(
                    f"handoff archive {archive.name} does not hold {path}, which the handoff records"
                )
            )
        if found.sha256 != sha256:
            raise ValueError(
                internal(
                    f"handoff archive {archive.name} holds {path} with other bytes than the handoff recorded: "
                    + found_text(found.sha256, sha256)
                )
            )
    return len(recorded)


class ArchivedFile(NamedTuple):
    """The size and SHA-256 of one file of an archive, as it was read."""

    bytes: int
    sha256: str


@dataclass(frozen=True)
class ArchiveContent:
    """What an archive holds, by path inside its run folder: every file, every folder, and the texts asked for.

    ``folder`` is the one top-level folder, the name of the run folder it was made from.  ``texts`` are the
    bytes of the files ``read_archive`` was asked to keep.
    """

    folder: str
    files: Mapping[str, ArchivedFile]
    folders: frozenset[str]
    texts: Mapping[str, bytes]


def read_archive(handle: IO[bytes], keep: Collection[str] = ()) -> ArchiveContent:
    """Read every member of the ``.tar.gz`` in ``handle`` and hash each file; write nothing.

    ``keep`` names the files whose bytes are returned as well.

    Raises:
        ValueError: it is not a readable ``.tar.gz``, or a member is not a plain file or folder, is named
            outside the one top-level folder, or is there twice.
    """
    folder = ""
    files: dict[str, ArchivedFile] = {}
    folders: set[str] = set()
    texts: dict[str, bytes] = {}
    with _opened(handle) as archive:
        for member in archive:
            top, path = _member_path(member)
            folder = folder or top
            if top != folder:
                raise _member_refusal(
                    member, f"is outside the archive's one top-level folder {folder!r}"
                )
            if path is None:
                continue
            if path in files or path in folders:
                raise _member_refusal(member, "is in the archive twice")
            if member.isdir():
                folders.add(path)
                continue
            content = _content(archive, member)
            if path in keep:
                texts[path] = content.read()
                files[path] = ArchivedFile(
                    len(texts[path]), hashlib.sha256(texts[path]).hexdigest()
                )
            else:
                files[path] = ArchivedFile(member.size, _sha256_of(content))
    if not files:
        raise ValueError(
            Declared("handoff archive", RETURNED_RUN_FOLDER).refusal("holds no file")
        )
    for path in (*files, *folders):
        if parents := set(map(str, PurePosixPath(path).parents)) & files.keys():
            raise ValueError(
                Declared(f"archive member {path!r}", RETURNED_RUN_FOLDER).refusal(
                    f"lies inside {min(parents)!r}, which the archive holds as a file"
                )
            )
    return ArchiveContent(folder, files, frozenset(folders), texts)


def extract_files(
    handle: IO[bytes], folder: str, files: Mapping[str, ArchivedFile], target: Path
) -> None:
    """Write ``files`` of the archive in ``handle`` below ``target``, each only with the bytes it was read with.

    ``files`` are paths of ``read_archive``'s content and what it found for each.  The files are written new,
    as plain files without the archive's owner, mode or time.

    Raises:
        ValueError: a file is missing from the archive or has other bytes than when it was read.
    """
    left = dict(files)
    with _opened(handle) as archive:
        for member in archive:
            top, path = _member_path(member)
            if top != folder or path is None or member.isdir():
                continue
            expected = left.pop(path, None)
            if expected is None:
                continue
            if member.size != expected.bytes:
                raise _changed(path)
            destination = target / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with destination.open("xb") as written:
                for chunk in _blocks(_content(archive, member)):
                    digest.update(chunk)
                    written.write(chunk)
            if digest.hexdigest() != expected.sha256:
                raise _changed(path)
    if left:
        raise _changed(min(left))


@contextmanager
def _opened(handle: IO[bytes]) -> Iterator[tarfile.TarFile]:
    """The ``.tar.gz`` in ``handle``, read from its start; bytes that are no such archive are refused."""
    handle.seek(0)
    try:
        with tarfile.open(fileobj=handle, mode="r:gz") as archive:
            yield archive
    except (tarfile.TarError, gzip.BadGzipFile, EOFError, zlib.error) as error:
        raise ValueError(
            Declared("handoff archive", RETURNED_RUN_FOLDER).refusal(
                f"cannot be read as a .tar.gz ({error})"
            )
        ) from error


class _MemberPath(NamedTuple):
    """The top-level folder of an archive member and its path inside it, None for the folder itself."""

    top: str
    path: str | None


def _member_path(member: tarfile.TarInfo) -> _MemberPath:
    """Where ``member`` lies; a link, a device, or a name that is not a plain path below one folder is refused.

    A name is compared as text, not resolved: only a name written as its own plain path is taken, so nothing
    can point outside the folder or name one file in two ways.
    """
    if not member.isdir() and (not member.isreg() or member.issparse()):
        raise _member_refusal(member, "is not a plain file or folder")
    name = member.name
    parts = PurePosixPath(name).parts
    if (
        not parts
        or name.startswith("/")
        or "\\" in name
        or "\0" in name
        or ".." in parts
        or "/".join(parts) != name.rstrip("/")
    ):
        raise _member_refusal(member, "is not a plain path inside the run folder")
    if len(parts) == 1:
        if not member.isdir():
            raise _member_refusal(member, "is outside the run folder")
        return _MemberPath(parts[0], None)
    return _MemberPath(parts[0], "/".join(parts[1:]))


def _member_refusal(member: tarfile.TarInfo, problem: str) -> ValueError:
    """The refusal of ``problem`` on ``member``."""
    return ValueError(
        Declared(f"archive member {member.name!r}", RETURNED_RUN_FOLDER).refusal(
            problem
        )
    )


def _content(archive: tarfile.TarFile, member: tarfile.TarInfo) -> IO[bytes]:
    """The bytes of plain file ``member``."""
    content = archive.extractfile(member)
    if content is None:
        raise _member_refusal(member, "cannot be read")
    return content


def _changed(path: str) -> ValueError:
    """The refusal of an archive that no longer holds ``path`` as it was read."""
    return ValueError(
        Declared(f"archive member {path!r}", RETURNED_RUN_FOLDER).refusal(
            "is not the file the archive held when it was checked"
        )
    )


def _blocks(handle: IO[bytes]) -> Iterator[bytes]:
    """The bytes ``handle`` yields, in blocks."""
    return iter(lambda: handle.read(_BLOCK_BYTES), b"")


def _sha256_of(handle: IO[bytes]) -> str:
    """The SHA-256 of the bytes ``handle`` yields, read in blocks."""
    digest = hashlib.sha256()
    for chunk in _blocks(handle):
        digest.update(chunk)
    return digest.hexdigest()
