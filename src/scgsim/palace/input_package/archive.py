"""The ``.tar.gz`` of an input package: written the same way every time, and read back only in that form.

The archive holds ``input_package.json`` first, then each file it lists, in its order, each named by its path in
the run folder.  An entry's header is a function of its name and size alone (``_header``): a plain file with fixed
permissions and no owner, group or time.  The reader compares each header with that one, so a link, a device, a
folder or an extended header is refused without being interpreted.  The gzip file around it is one member, whose
header has no name and no time either, and nothing follows it: whatever the archive holds, the input id covers.

``tarfile`` is not used to read: it loads an extended header whole into memory, however long the header says it is.
Only its codec of one 512-byte header is.  ``gzip`` is not either: it takes any header, and any member after the first.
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
from .problems import ProblemCode, Problems

RECORDS_LIMIT = 64 << 20
"""The most bytes the JSON records of one package may have together, 64 MiB.  They are read into memory, so the
check's memory has a bound too: 1.7 GB was the most for records made to take much of it.  The largest set
SCGSim wrote for a design so far has 7 MB."""

GZIP_HEADER = b"\x1f\x8b\x08\0\0\0\0\0\0\xff"
"""The start of the gzip file ``write_archive`` writes: no file name, no comment, no time and no operating system."""

_BLOCK = tarfile.BLOCKSIZE
_CHUNK = 1 << 20
_PACKED_CHUNK = 1 << 16
"""Small, because each read of a header copies what is left of it."""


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
    with archive.open("rb") as raw:
        try:
            yield _entries(_GzipContent(raw))
        except _UnreadableArchiveError as error:
            problems.stop(
                "",
                "unreadable_archive",
                f"is not a complete .tar.gz as SCGSim writes one: {error}",
            )


class _UnreadableArchiveError(Exception):
    """The archive's bytes are not those of a ``.tar.gz`` with nothing but its entries; the message says why."""


class _GzipContent:
    """What the gzip file ``raw`` holds, read in order and compared with its checksum at its end.

    ``is_plain`` is whether it has the header SCGSim writes.
    """

    def __init__(self, raw: IO[bytes]) -> None:
        self._raw = raw
        self._packed = raw.read(len(GZIP_HEADER))
        self._member = zlib.decompressobj(zlib.MAX_WBITS | 16)
        self.is_plain = self._packed == GZIP_HEADER

    def read(self, size: int) -> bytes:
        """The next ``size`` bytes, fewer only at the end.

        Raises:
            _UnreadableArchiveError: it is no whole gzip file, or something follows its first member.
        """
        parts = []
        while size and not self._member.eof:
            packed = self._packed or self._raw.read(_PACKED_CHUNK)
            if not packed:
                raise _UnreadableArchiveError("it ends too early")
            try:
                parts.append(self._member.decompress(packed, size))
            except zlib.error as error:
                raise _UnreadableArchiveError(str(error)) from error
            size -= len(parts[-1])
            self._packed = self._member.unconsumed_tail
        if self._member.eof and (self._member.unused_data or self._raw.read(1)):
            raise _UnreadableArchiveError("it holds bytes after its end")
        return b"".join(parts)


def _entries(stream: _GzipContent) -> Iterator[ArchiveEntry]:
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
    # The empty block just read is the first of the two that end the archive.
    if any(_exactly(stream, _BLOCK)) or stream.read(1):
        raise _UnreadableArchiveError(
            "it does not end with two empty blocks after its last entry"
        )
    if not stream.is_plain:
        raise _UnreadableArchiveError(
            "its gzip header has a name, a time or another field SCGSim does not write"
        )


def _content(stream: _GzipContent, size: int) -> Iterator[bytes]:
    """The ``size`` bytes of one entry, then its padding, which must be empty."""
    left = size
    while left:
        block = _exactly(stream, min(left, _CHUNK))
        left -= len(block)
        yield block
    if any(_exactly(stream, -size % _BLOCK)):
        raise _UnreadableArchiveError("it holds bytes between its entries")


def _exactly(stream: _GzipContent, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise _UnreadableArchiveError("it ends too early")
    return data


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

    An entry that is not listed, is there twice, is not a plain file or has another size is a problem and is skipped,
    so whoever writes the files to a disk writes no more than the record lists.  A listed file that is missing or
    whose bytes are others is a problem too.

    Raises:
        _UnreadableArchiveError: the files are not in the order of the record, as SCGSim writes them, or what is
            refused is larger than the records can be, which is not read through.
    """
    listed = {file["path"]: file for file in record["files"]}
    left, last, refused = dict(listed), "", 0
    for entry in entries:
        file = left.pop(entry.name, None)
        again = entry.name in listed or entry.name == PACKAGE_RECORD
        if (refusal := _refusal(entry, file, again=again)) is not None:
            problems.add(entry.name, *refusal)
            refused += entry.size
            _require_little_refused(refused)
            continue
        if entry.name < last:
            raise _UnreadableArchiveError(
                f"{entry.name} comes after {last}, and the files are in the order of their names"
            )
        last = entry.name
        digest = hashlib.sha256()
        yield replace(entry, blocks=_hashed(entry.blocks, digest))
        for (
            block
        ) in entry.blocks:  # What the reader of this entry left, so it is refused.
            digest.update(block)
            refused += len(block)
            _require_little_refused(refused)
        found, stated = digest.hexdigest(), listed[entry.name]["sha256"]
        if found != stated:
            problems.add(
                entry.name,
                "changed_file",
                f"has the SHA-256 {found}, and {PACKAGE_RECORD} lists {stated}",
            )
    for path in left:
        problems.add(
            path,
            "missing_file",
            f"is listed in {PACKAGE_RECORD} and is not in the archive",
        )


def _require_little_refused(refused: int) -> None:
    if refused > RECORDS_LIMIT:
        raise _UnreadableArchiveError(
            f"what is refused in it has {refused:,} bytes or more, and nothing after that is read"
        )


def _refusal(
    entry: ArchiveEntry, file: Mapping[str, Any] | None, *, again: bool
) -> tuple[ProblemCode, str] | None:
    """The problem that the header of ``entry`` shows; ``file`` is its line in the record, if it is still open."""
    if not entry.is_plain:
        return (
            "not_a_plain_file",
            "is a link, a folder or an entry with an owner or a time, not a file as "
            "sim.write_input_package() writes it",
        )
    if file is None:
        return (
            ("duplicate_file", "is in the archive twice")
            if again
            else ("unexpected_file", f"is not a file {PACKAGE_RECORD} lists")
        )
    if entry.size != file["bytes"]:
        return (
            "changed_file",
            f"has {entry.size} bytes, and {PACKAGE_RECORD} lists {file['bytes']}",
        )
    return None


def _hashed(blocks: Iterator[bytes], digest: hashlib._Hash) -> Iterator[bytes]:
    for block in blocks:
        digest.update(block)
        yield block


__all__ = [
    "GZIP_HEADER",
    "RECORDS_LIMIT",
    "ArchiveEntry",
    "json_object",
    "listed_files",
    "open_archive",
    "read_record",
    "too_large",
    "write_archive",
]
