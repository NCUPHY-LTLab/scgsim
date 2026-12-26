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
    ADAPTED_MESH_SUFFIXES,
    NATIVE_METADATA_NAME,
    OUTPUT_DIR,
    TOLD_TO_END,
    confined_path,
    iteration_number,
)
from scgsim.palace.results.artifacts import FileHash, compute_hash_entry


def receipt_of_what_stayed(
    root: Path, receipt: dict[str, Any] | None
) -> dict[str, Any] | None:
    """The receipt of the files that are still what it records, also where Palace has moved them since.

    * The top level is left out when one of its files is another one now: the next solve writes there.  The adapted mesh
      that Palace saves there is left out alone: Palace writes the next one before that solve.
    * A file that Palace had moved from there, and not yet left a link to, is recorded there when the link has come.
    * An adapted mesh that was still there, and not yet in the ``iteration<k>/`` of its pass, is recorded in that folder
      when it has come.
    * The pass that was there is recorded in its ``iteration<k>/`` too, when every file of it is there now, byte for
      byte.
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
    came = [*_linked_since(root, outputs), *_mesh_moved_since(root, outputs)]
    replaced = {entry["path"] for entry in came}
    outputs = [*(entry for entry in outputs if entry["path"] not in replaced), *came]
    top_level = [entry for entry in outputs if _folder(entry) == OUTPUT_DIR]
    left_out = [entry for entry in outputs if _was_half_copied(root, entry)]
    changed = [entry for entry in top_level if not _is_as_recorded(root, entry)]
    left_out.extend(
        changed if all(_is_adapted_mesh(entry) for entry in changed) else top_level
    )
    kept = [entry for entry in outputs if entry not in left_out]
    moved = _moved_since(root, top_level, {entry["path"] for entry in kept})
    if not came and not left_out and not moved:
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


def _mesh_moved_since(
    root: Path, outputs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The record of the adapted mesh at the top level as that of the ``iteration<k>/`` that Palace has moved it into.

    The ``palace.json`` of a pass says that Palace saved its mesh.  So the receipt that found it in that folder before
    the mesh was there says that the mesh is missing.
    """
    meshes = [entry for entry in outputs if _is_adapted_mesh(entry)]
    moved: list[dict[str, Any]] = []
    for mesh in meshes:
        if _folder(mesh) != OUTPUT_DIR or mesh.get("present") is not True:
            continue
        for missing in meshes:
            there = {**mesh, "path": missing["path"]}
            if (
                missing.get("present") is False
                and _pass_of(missing["path"]) is not None
                and PurePosixPath(missing["path"]).name
                == PurePosixPath(mesh["path"]).name
                and _is_as_recorded(root, there)
            ):
                moved.append(there)
    return moved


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

    That folder has every one of them, its ``palace.json`` too, byte for byte: one table alone can be of another solve,
    and until the last has moved the top level still has them all, through links.  The adapted mesh can come later.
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
        if all(_is_as_recorded(root, entry) for entry in there):
            moved.extend(entry for entry in there if entry["path"] not in recorded)
    return moved


def _in_folder(entry: dict[str, Any], name: str) -> dict[str, Any]:
    """The record of a top-level file as that of the file of the same name in the pass's folder ``name``."""
    return {**entry, "path": f"{OUTPUT_DIR}/{name}/{PurePosixPath(entry['path']).name}"}


def _was_half_copied(root: Path, entry: dict[str, Any]) -> bool:
    """Whether a record is of the first part of a pass's ``palace.json``, which has the rest of it by now.

    A part of a JSON object is no JSON, unless only the line break at its end is missing.  So a file that was whole when
    it was recorded, and has more in it now, is never taken for one.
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
        first, rest = handle.read(size), handle.read()
    recorded = FileHash(size, entry.get("sha256"))
    return (
        bool(rest)
        and FileHash(len(first), hashlib.sha256(first).hexdigest()) == recorded
        and (rest == b"\n" or not _is_json(first))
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
