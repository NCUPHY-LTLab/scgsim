"""What Palace still did after the receipt of a run that was told to end.

The run script writes the receipt as soon as its launcher has ended, because Slurm waits only for a moment.  Palace can
need a moment more, on this node or another.  It then writes the solve at the top level of ``results/palace``, and moves
a pass that it has finished from there into a folder of its own.  Everything else has to be as the receipt records it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any

from scgsim.contracts.palace_run_folder import (
    ITERATION_PREFIX,
    NATIVE_METADATA_NAME,
    OUTPUT_DIR,
    TOLD_TO_END,
    confined_path,
)
from scgsim.palace.results.artifacts import FileHash, compute_hash_entry


def receipt_of_what_stayed(
    root: Path, receipt: dict[str, Any] | None
) -> dict[str, Any] | None:
    """The receipt of the files that are still what it records, also where Palace has moved them since.

    * The top level is left out when one of its files is another one now: the next solve writes there.
    * The pass that was there is recorded in its ``iteration<k>/``, when that has the recorded ``palace.json`` now, with
      each file that is there byte for byte.
    * The ``palace.json`` of an ``iteration<k>/`` is left out when the receipt has the first part of it only: Palace
      copies it there.  The tables of a pass are moved whole, and nothing else is written to these folders, so any
      other file there that changed is refused where the receipt is checked.
    """
    outputs = None if receipt is None else receipt.get("output_files")
    if (
        receipt is None
        or receipt.get("ending") not in TOLD_TO_END
        or not isinstance(outputs, list)
        or not all(_names_a_file(entry) for entry in outputs)
    ):
        return receipt
    top_level = [entry for entry in outputs if _folder(entry) == OUTPUT_DIR]
    left_out = [entry for entry in outputs if _was_half_copied(root, entry)]
    if not all(_is_as_recorded(root, entry) for entry in top_level):
        left_out.extend(top_level)
    kept = [entry for entry in outputs if entry not in left_out]
    moved = _moved_since(root, top_level, {entry["path"] for entry in kept})
    if not left_out and not moved:
        return receipt
    return {**receipt, "output_files": [*kept, *moved]}


def _moved_since(
    root: Path, top_level: list[dict[str, Any]], recorded: set[str]
) -> list[dict[str, Any]]:
    """The records of the ``top_level`` files that Palace has moved into a pass's folder, with the path they have there.

    The folder is that of the pass at the top level only when it has the ``palace.json`` recorded there: a table alone
    can be one of another solve.  Palace copies that file, so with nothing else in the folder the pass has not moved.
    """
    present = [entry for entry in top_level if entry.get("present") is True]
    for folder in (root / OUTPUT_DIR).glob(f"{ITERATION_PREFIX}*"):
        there = [
            entry
            for entry in (_in_folder(entry, folder.name) for entry in present)
            if _is_as_recorded(root, entry)
        ]
        metadata = f"{OUTPUT_DIR}/{folder.name}/{NATIVE_METADATA_NAME}"
        if len(there) > 1 and any(entry["path"] == metadata for entry in there):
            return [entry for entry in there if entry["path"] not in recorded]
    return []


def _in_folder(entry: dict[str, Any], name: str) -> dict[str, Any]:
    """The record of a top-level file as that of the file of the same name in the pass's folder ``name``."""
    return {**entry, "path": f"{OUTPUT_DIR}/{name}/{PurePosixPath(entry['path']).name}"}


def _was_half_copied(root: Path, entry: dict[str, Any]) -> bool:
    """Whether a record is of the first part of a pass's ``palace.json``, which has the rest of it by now.

    A part of a JSON object is no JSON, so a file that was whole when it was recorded is never taken for one.
    """
    path, size = confined_path(root, entry["path"]), entry.get("bytes")
    if (
        path.name != NATIVE_METADATA_NAME
        or _folder(entry) == OUTPUT_DIR
        or not isinstance(size, int)
        or not path.is_file()
    ):
        return False
    with path.open("rb") as handle:
        first, more = handle.read(size), handle.read(1)
    recorded = FileHash(size, entry.get("sha256"))
    return (
        bool(more)
        and FileHash(len(first), hashlib.sha256(first).hexdigest()) == recorded
        and not _is_json(first)
    )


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
