"""The ``.tar.gz`` of an input package: written the same way every time, and read back only in that form.

The archive holds ``input_package.json`` first, then each file it lists, in its order, each named by its path in
the run folder.  An entry's header is a function of its name and size alone (``_header``): a plain file with fixed
permissions and no owner, group or time.  The reader compares each header with that one, so a link, a device, a
folder or an extended header is refused without being interpreted.

``tarfile`` is not used to read: it loads an extended header whole into memory, however long the header says it is.
Only its codec of one 512-byte header is.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import tarfile
import zlib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, Any

from scgsim.contracts.palace_run_folder import canonical_json

from .contents import PACKAGE_RECORD, PackageRecord, package_record
from .problems import Problems

RECORDS_LIMIT = 64 << 20
"""The most bytes the JSON records of one package may have together, 64 MiB.  They are read into memory, so the
check's memory has a bound too: 1.7 GB was the most for records made to take much of it.  The largest set
SCGSim wrote for a design so far has 7 MB."""

_BLOCK = tarfile.BLOCKSIZE
_CHUNK = 1 << 20


@dataclass(frozen=True)
class ArchiveEntry:
    """One entry of the archive; ``blocks`` yields its bytes once, before the next entry is taken.

    ``is_plain`` is whether its header is the one SCGSim writes for a file of this name and size.
    """

    name: str
    size: int
    is_plain: bool
    blocks: Iterator[bytes]


def write_archive(archive: Path, record: bytes, files: Mapping[str, Path]) -> None:
    """Write the package ``archive`` with the bytes of its record, then each of ``files`` in their order.

    The same files give the same bytes: no entry has an owner, a group or a time, and neither has the gzip header.
    """
    with (
        archive.open("wb") as raw,
        # Level 9, the default, takes several times as long on a mesh for one percent of its size.
        gzip.GzipFile(
            filename="", mode="wb", compresslevel=6, fileobj=raw, mtime=0
        ) as stream,
    ):
        _write_entry(stream, PACKAGE_RECORD, len(record), iter((record,)))
        for name, path in files.items():
            with path.open("rb") as handle:
                _write_entry(stream, name, path.stat().st_size, _chunks(handle))
        stream.write(bytes(2 * _BLOCK))


def _write_entry(
    stream: gzip.GzipFile, name: str, size: int, blocks: Iterator[bytes]
) -> None:
    stream.write(_header(name, size))
    for block in blocks:
        stream.write(block)
    stream.write(bytes(-size % _BLOCK))


def _chunks(handle: IO[bytes]) -> Iterator[bytes]:
    while chunk := handle.read(_CHUNK):
        yield chunk


def _header(name: str, size: int) -> bytes:
    """The one header an entry of this name and size can have."""
    entry = tarfile.TarInfo(name)
    entry.size = size
    entry.mode = 0o644
    return entry.tobuf(tarfile.GNU_FORMAT, "utf-8", "surrogateescape")


@contextmanager
def open_archive(archive: Path, problems: Problems) -> Iterator[Iterator[ArchiveEntry]]:
    """The entries of ``archive`` in order; one that is not a complete ``.tar.gz`` stops the check."""
    with archive.open("rb") as raw, gzip.GzipFile(fileobj=raw, mode="rb") as stream:
        try:
            yield _entries(stream)
        except _UnreadableArchiveError as error:
            problems.stop(
                "",
                "unreadable_archive",
                f"is not a complete .tar.gz as SCGSim writes one: {error}",
            )


class _UnreadableArchiveError(Exception):
    """The archive's bytes are not those of a ``.tar.gz`` with nothing but its entries; the message says why."""


def _entries(stream: gzip.GzipFile) -> Iterator[ArchiveEntry]:
    while any(header := _exactly(stream, _BLOCK)):
        try:
            info = tarfile.TarInfo.frombuf(header, "utf-8", "surrogateescape")
        except tarfile.TarError as error:
            raise _UnreadableArchiveError(str(error)) from error
        if info.size < 0:
            raise _UnreadableArchiveError("an entry has a negative size")
        blocks = _content(stream, info.size)
        is_plain = header == _header(info.name, info.size)
        yield ArchiveEntry(info.name, info.size, is_plain, blocks)
        for _ in blocks:
            pass  # What the reader of this entry left.
    while block := _read(stream, _CHUNK):
        if any(block):
            raise _UnreadableArchiveError("it holds bytes after its last entry")


def _content(stream: gzip.GzipFile, size: int) -> Iterator[bytes]:
    """The ``size`` bytes of one entry, then its padding, which must be empty."""
    left = size
    while left:
        block = _exactly(stream, min(left, _CHUNK))
        left -= len(block)
        yield block
    if any(_exactly(stream, -size % _BLOCK)):
        raise _UnreadableArchiveError("it holds bytes between its entries")


def _exactly(stream: gzip.GzipFile, size: int) -> bytes:
    data = _read(stream, size)
    if len(data) != size:
        raise _UnreadableArchiveError("it ends too early")
    return data


def _read(stream: gzip.GzipFile, size: int) -> bytes:
    try:
        return stream.read(size)
    except (OSError, EOFError, zlib.error) as error:
        raise _UnreadableArchiveError(str(error)) from error


def read_record(entries: Iterator[ArchiveEntry], problems: Problems) -> PackageRecord:
    """The package's record, its first entry; without one there is no package to check."""
    first = next(entries, None)
    if first is None or first.name != PACKAGE_RECORD or not first.is_plain:
        problems.stop(
            "",
            "not_an_input_package",
            f"does not start with the plain file {PACKAGE_RECORD}; if it is the archive prepare_handoff() "
            "writes, that one holds scripts and is not taken: write an input package with "
            "sim.write_input_package()",
        )
    if first.size > RECORDS_LIMIT:
        problems.stop(PACKAGE_RECORD, "too_large", too_large(first.size))
    data = b"".join(first.blocks)
    try:
        payload = json_object(data)
    except ValueError as error:
        problems.stop(PACKAGE_RECORD, "invalid_json", str(error))
    if canonical_json(payload) != data:
        problems.stop(
            PACKAGE_RECORD,
            "invalid_record",
            "is not in the one form SCGSim writes it in: compact JSON with sorted keys, in ASCII, without a "
            "line end",
        )
    return package_record(payload, problems)


def too_large(size: int) -> str:
    """The sentence that refuses JSON records of ``size`` bytes."""
    return f"the JSON records would have {size:,} bytes or more, and at most {RECORDS_LIMIT:,} are read"


def json_object(data: bytes) -> dict[str, Any]:
    """The JSON object in ``data``.

    Raises:
        ValueError: ``data`` is not a JSON object, holds a number JSON does not have (NaN), or gives a key twice,
            of which readers of JSON differ on which one counts.
    """

    def refused(name: str) -> None:
        raise ValueError(f"{name} is not a JSON number")

    def once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        found = dict(pairs)
        if len(found) != len(pairs):
            raise ValueError("a key is given twice")
        return found

    try:
        record = json.loads(
            data.decode("utf-8"), object_pairs_hook=once, parse_constant=refused
        )
    except (ValueError, RecursionError) as error:
        raise ValueError(f"is not readable JSON: {error}") from error
    if not isinstance(record, dict):
        raise ValueError("does not hold a JSON object")
    return record


def listed_files(
    entries: Iterator[ArchiveEntry], record: PackageRecord, problems: Problems
) -> Iterator[ArchiveEntry]:
    """The entries after ``record`` that it lists, each compared with its line there once it is read.

    An entry that is not listed, is there twice or is not a plain file is a problem and is skipped; so is a listed
    file that is missing or whose bytes are others.
    """
    listed = {file["path"]: file for file in record["files"]}
    left = dict(listed)
    for entry in entries:
        file = left.pop(entry.name, None)
        if not entry.is_plain:
            problems.add(
                entry.name,
                "not_a_plain_file",
                "is a link, a folder or an entry with an owner or a time, not a file as "
                "sim.write_input_package() writes it",
            )
        elif file is None:
            twice = entry.name in listed or entry.name == PACKAGE_RECORD
            problems.add(
                entry.name,
                "duplicate_file" if twice else "unexpected_file",
                "is in the archive twice"
                if twice
                else f"is not a file {PACKAGE_RECORD} lists",
            )
        else:
            digest = hashlib.sha256()
            yield replace(entry, blocks=_hashed(entry.blocks, digest))
            for block in entry.blocks:
                digest.update(block)  # What the reader of this entry left.
            if (entry.size, digest.hexdigest()) != (file["bytes"], file["sha256"]):
                problems.add(
                    entry.name,
                    "changed_file",
                    f"has {entry.size} bytes with SHA-256 {digest.hexdigest()}, and {PACKAGE_RECORD} lists "
                    f"{file['bytes']} bytes with {file['sha256']}",
                )
    for path in left:
        problems.add(
            path,
            "missing_file",
            f"is listed in {PACKAGE_RECORD} and is not in the archive",
        )


def _hashed(blocks: Iterator[bytes], digest: hashlib._Hash) -> Iterator[bytes]:
    for block in blocks:
        digest.update(block)
        yield block


__all__ = [
    "RECORDS_LIMIT",
    "ArchiveEntry",
    "json_object",
    "listed_files",
    "open_archive",
    "read_record",
    "too_large",
    "write_archive",
]
