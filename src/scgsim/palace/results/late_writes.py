"""What Palace still did after the receipt of a run that was told to end.

The run script writes the receipt as soon as its launcher has ended, because Slurm waits only for a moment.  Palace can
need a moment more, on this node or another.  It then writes the solve at the top level of ``results/palace``, and moves
a pass that it has finished from there into a folder of its own.  Everything else has to be as the receipt records it.
"""

from __future__ import annotations

import hashlib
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

    * A file of the top level that is now in ``iteration<k>/``, byte for byte, is recorded there too.
    * The top level is left out when one of its files is another one now: the next solve writes there.
    * The ``palace.json`` of the last ``iteration<k>/`` is left out when it grew: Palace copies it there, and the
      receipt has the part that was written.  The tables of a pass are moved whole, and no other folder is written to,
      so any other file there that changed is refused where the receipt is checked.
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
    left_out = _metadata_in_the_making(root, outputs)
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

    The folder is that of the solve at the top level only when its ``palace.json`` is the one recorded, there or here.
    Palace copies that file, so with nothing else in the folder the pass is still at the top level.
    """
    moved: list[dict[str, Any]] = []
    for folder in sorted((root / OUTPUT_DIR).glob(f"{ITERATION_PREFIX}*")):
        new = [
            there
            for entry in top_level
            if entry.get("present") is True
            and (there := _in_folder(entry, folder.name))["path"] not in recorded
            and _is_as_recorded(root, there)
        ]
        inside = f"{OUTPUT_DIR}/{folder.name}/"
        known = {path for path in recorded if path.startswith(inside)}
        known.update(entry["path"] for entry in new)
        if inside + NATIVE_METADATA_NAME in known and len(known) > 1:
            moved.extend(new)
    return moved


def _in_folder(entry: dict[str, Any], name: str) -> dict[str, Any]:
    """The record of a top-level file as that of the file of the same name in the pass's folder ``name``."""
    return {**entry, "path": f"{OUTPUT_DIR}/{name}/{PurePosixPath(entry['path']).name}"}


def _metadata_in_the_making(
    root: Path, outputs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The record of the ``palace.json`` of the last pass that has a folder, when it grew since."""
    of_passes = {
        int(number): entry
        for entry in outputs
        if (number := _pass_of_metadata(entry["path"])).isdigit()
    }
    last = [of_passes[max(of_passes)]] if of_passes else []
    return [entry for entry in last if _grew(root, entry)]


def _pass_of_metadata(path: str) -> str:
    """The ``<k>`` of ``results/palace/iteration<k>/palace.json``; empty for another path."""
    start, end = f"{OUTPUT_DIR}/{ITERATION_PREFIX}", f"/{NATIVE_METADATA_NAME}"
    inside = path.startswith(start) and path.endswith(end)
    return path.removeprefix(start).removesuffix(end) if inside else ""


def _names_a_file(entry: Any) -> bool:
    return isinstance(entry, dict) and isinstance(entry.get("path"), str)


def _folder(entry: dict[str, Any]) -> str:
    return entry["path"].rpartition("/")[0]


def _is_as_recorded(root: Path, entry: dict[str, Any]) -> bool:
    """Whether a file still is what its record says, or still is not there."""
    observed = compute_hash_entry(confined_path(root, entry["path"]))
    return observed == FileHash(entry.get("bytes"), entry.get("sha256"))


def _grew(root: Path, entry: dict[str, Any]) -> bool:
    """Whether a file has more in it now, after exactly what its record says."""
    path, size = confined_path(root, entry["path"]), entry.get("bytes")
    if not isinstance(size, int) or not path.is_file():
        return False
    with path.open("rb") as handle:
        recorded, more = handle.read(size), handle.read(1)
    observed = FileHash(len(recorded), hashlib.sha256(recorded).hexdigest())
    return bool(more) and observed == FileHash(size, entry.get("sha256"))


__all__ = ["receipt_of_what_stayed"]
