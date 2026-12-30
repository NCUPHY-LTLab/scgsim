"""What Palace still did after the receipt of a run that was told to end.

The run script writes the receipt as soon as its launcher has ended, because Slurm waits only for a moment.  Palace can
need a moment more, on this node or another.  It then writes the solve at the top level of ``results/palace``, and moves
a pass that it has finished from there into a folder of its own, where from 0.20.0 on it writes the number of the pass
last.  Everything else has to be as the receipt records it; the log can go on after any run
(``artifacts.compute_log_hash_entry``).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from scgsim.contracts.palace_run_folder import (
    ADAPTED_MESH_SUFFIXES,
    NATIVE_METADATA,
    NATIVE_METADATA_NAME,
    OUTPUT_DIR,
    TOLD_TO_END,
    confined_path,
    iteration_number,
)
from scgsim.palace.results.artifacts import FileHash, compute_hash_entry
from scgsim.palace.results.inspection import palace_progress


def receipt_of_what_stayed(
    root: Path, receipt: dict[str, Any] | None, config: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """The receipt of the files that are still what it records, also where Palace has moved them since.

    * The top level is left out when one of its files is another one now: Palace writes there what a pass took and its
      number, and then the next solve.  The adapted mesh that Palace saves there is left out alone: Palace writes the
      next one before that solve.
    * A file that Palace had moved from there, and not yet left a link to, is recorded there when the link has come.
    * The pass that was there is recorded in its ``iteration<k>/`` too, when every file of it is there now, byte for
      byte but for the number k in its ``palace.json``, and the receipt shows that Palace had written all of it: it has
      a file of that folder, or its log says so.  The files alone can be of an earlier run of the same handoff.  The
      run's ``config`` says whether Palace moves its passes at all.
    * The ``palace.json`` of an ``iteration<k>/`` can have become longer when the receipt has the first part of it only:
      Palace copies it there.  While the file at the top level begins with all that it has now, it is recorded as it is
      now, since it shows that Palace was moving the pass; otherwise it is left out.  Once it has the number k it is
      whole, and is recorded as it is now whatever the top level has.  The tables of a pass are moved whole, and nothing
      else is written to these folders, so any other file there that changed is refused where the receipt is checked.
    """
    outputs = None if receipt is None else receipt.get("output_files")
    if (
        receipt is None
        or receipt.get("ending") not in TOLD_TO_END
        or not isinstance(outputs, list)
        or not all(_names_a_file(entry) for entry in outputs)
    ):
        return receipt
    linked = _linked_since(root, outputs)
    replaced = {entry["path"] for entry in linked}
    outputs = [*(entry for entry in outputs if entry["path"] not in replaced), *linked]
    top_level = [entry for entry in outputs if _folder(entry) == OUTPUT_DIR]
    half_copied = [entry for entry in outputs if _was_half_copied(root, entry)]
    left_out = list(half_copied)
    changed = [entry for entry in top_level if not _is_as_recorded(root, entry)]
    left_out.extend(
        changed if all(_is_adapted_mesh(entry) for entry in changed) else top_level
    )
    kept = [entry for entry in outputs if entry not in left_out]
    if any(entry["path"] == NATIVE_METADATA for entry in kept):
        whole = confined_path(root, NATIVE_METADATA).read_bytes()
        kept.extend(
            _as_it_is_now(root, entry)
            for entry in half_copied
            if not _was_numbered(root, entry)
            and whole.startswith(_before_its_number(root, entry["path"]))
        )
    kept.extend(_as_it_is_now(root, e) for e in half_copied if _was_numbered(root, e))
    there = _moved_since(root, top_level, {entry["path"] for entry in kept})
    numbers = {_pass_of(entry["path"]) for entry in there}
    written = {k for k in numbers if _was_written(root, receipt, config, k)}
    moved = [entry for entry in there if _pass_of(entry["path"]) in written]
    if not linked and not left_out and not moved:
        return receipt
    return {**receipt, "output_files": [*kept, *moved]}


def _linked_since(root: Path, outputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The records of the files of the last ``iteration<k>/`` only, as those of the links to them that are there now.

    Palace moves a table or a mesh and leaves a link in its place, and the receipt can be of the moment between the two.
    The last folder is the one that Palace moves a pass into.  A table of the next solve can be the same as that of an
    earlier pass, and is no such link.
    """
    present = {entry["path"] for entry in outputs if entry.get("present") is True}
    passes = [number for path in present if (number := _pass_of(path)) is not None]
    linked: list[dict[str, Any]] = []
    for entry in outputs:
        there = {**entry, "path": f"{OUTPUT_DIR}/{PurePosixPath(entry['path']).name}"}
        if (
            entry["path"] in present
            and _pass_of(entry["path"]) == max(passes, default=0)
            and there["path"] not in present
            and _is_as_recorded(root, there)
        ):
            linked.append(there)
    return linked


def _is_adapted_mesh(entry: dict[str, Any]) -> bool:
    return PurePosixPath(entry["path"]).suffix in ADAPTED_MESH_SUFFIXES


def _pass_of(path: str) -> int | None:
    """The number of the pass in whose ``iteration<k>/`` the output file ``path`` is, None for any other file."""
    folder = PurePosixPath(path).parent
    return (
        iteration_number(folder.name)
        if folder.parent == PurePosixPath(OUTPUT_DIR)
        else None
    )


def _moved_since(
    root: Path, top_level: list[dict[str, Any]], recorded: set[str]
) -> list[dict[str, Any]]:
    """The records of the ``top_level`` files as those of the ``iteration<k>/`` that Palace has moved the pass into.

    That folder has every one of them, its ``palace.json`` too, byte for byte but for the number that Palace writes there
    last (``_as_before_its_number``): one table alone can be of another solve, and until the last has moved the top level
    still has them all, through links.  The adapted mesh can come later.
    """
    present = [entry for entry in top_level if entry.get("present") is True]
    if f"{OUTPUT_DIR}/{NATIVE_METADATA_NAME}" not in {
        entry["path"] for entry in present
    }:
        return []
    moved: list[dict[str, Any]] = []
    for folder in (root / OUTPUT_DIR).glob("*"):
        if iteration_number(folder.name) is None:
            continue
        there = [
            in_folder
            for entry in present
            if not _is_adapted_mesh(in_folder := _in_folder(entry, folder.name))
            or confined_path(root, in_folder["path"]).exists()
        ]
        numbered = {e["path"] for e in there if _was_numbered(root, e)}
        if all(e["path"] in numbered or _is_as_recorded(root, e) for e in there):
            moved.extend(
                _as_it_is_now(root, entry) if entry["path"] in numbered else entry
                for entry in there
                if entry["path"] not in recorded
            )
    return moved


def _was_written(
    root: Path,
    receipt: dict[str, Any],
    config: Mapping[str, Any] | None,
    number: int | None,
) -> bool:
    """Whether the ``receipt`` shows that Palace had written all of pass ``number``: it was moving it, or had said so."""
    recorded = frozenset(
        entry["path"]
        for entry in receipt["output_files"]
        if entry.get("present") is True
    )
    return (
        any(_pass_of(path) == number for path in recorded)
        or palace_progress(root, receipt, recorded, config).written_pass == number
    )


def _in_folder(entry: dict[str, Any], name: str) -> dict[str, Any]:
    """The record of a top-level file as that of the file of the same name in the pass's folder ``name``."""
    return {**entry, "path": f"{OUTPUT_DIR}/{name}/{PurePosixPath(entry['path']).name}"}


def _was_half_copied(root: Path, entry: dict[str, Any]) -> bool:
    """Whether a record is of a pass's ``palace.json`` before Palace had written all of it: the file has more by now, or
    has got its number (``_was_numbered``).

    A part of a JSON object is no JSON, unless only the line break at its end is missing.  So a file that was whole when
    it was recorded, and has more in it now, is never taken for one.
    """
    if _was_numbered(root, entry):
        return True
    path, size = confined_path(root, entry["path"]), entry.get("bytes")
    if (
        path.name != NATIVE_METADATA_NAME
        or _folder(entry) == OUTPUT_DIR
        or not isinstance(size, int)
        or not path.is_file()
    ):
        return False
    content = _before_its_number(root, entry["path"])
    first, rest = content[:size], content[size:]
    recorded = FileHash(size, entry.get("sha256"))
    return (
        bool(rest)
        and FileHash(len(first), hashlib.sha256(first).hexdigest()) == recorded
        and (rest == b"\n" or not _is_json(first))
    )


def _was_numbered(root: Path, entry: dict[str, Any]) -> bool:
    """Whether a record is of the ``palace.json`` in an ``iteration<k>/`` as it was before it got its number k."""
    path = confined_path(root, entry["path"])
    if path.name != NATIVE_METADATA_NAME or not path.is_file():
        return False
    before = _before_its_number(root, entry["path"])
    recorded = FileHash(entry.get("bytes"), entry.get("sha256"))
    return (
        before != path.read_bytes()
        and FileHash(len(before), hashlib.sha256(before).hexdigest()) == recorded
    )


def _before_its_number(root: Path, relative: str) -> bytes:
    """What the ``palace.json`` of an ``iteration<k>/`` held before Palace wrote the number k into it; as it is without.

    Palace had the number of the pass before there, and in the first solve none.  It writes one key to a line.
    """
    content = confined_path(root, relative).read_bytes()
    number = _pass_of(relative)
    if number is None:
        return content
    line = rb'(?m)^( *"Iteration": )%d(,?\n)' % number
    earlier = rb"\g<1>%d\g<2>" % (number - 1) if number > 1 else b""
    return re.sub(line, earlier, content, count=1)


def _as_it_is_now(root: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """The record ``entry`` with the size and the SHA-256 that the file has now."""
    now = compute_hash_entry(confined_path(root, entry["path"]))
    return {**entry, "bytes": now.bytes, "sha256": now.sha256}


def _is_json(content: bytes) -> bool:
    try:
        json.loads(content)
    except ValueError:
        return False
    return True


def _names_a_file(entry: Any) -> bool:
    return isinstance(entry, dict) and isinstance(entry.get("path"), str)


def _folder(entry: dict[str, Any]) -> str:
    return entry["path"].rpartition("/")[0]


def _is_as_recorded(root: Path, entry: dict[str, Any]) -> bool:
    """Whether a file still is what its record says, or still is not there."""
    observed = compute_hash_entry(confined_path(root, entry["path"]))
    return observed == FileHash(entry.get("bytes"), entry.get("sha256"))


__all__ = ["receipt_of_what_stayed"]
