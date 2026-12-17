"""The saved fields of a resolved run: its receipt-bound field manifest and the field files that manifest records.

Both field readers, an Electrostatic run's field basis and an Eigenmode run's mode fields, read their fields the
same way.  The manifest is read only when the receipt records it, and hashed again against that record
(``sealed_manifest``); a cycle is found in the manifest by its collection, kind and series index
(``domain_collection``, ``saved_cycle``); each field file is hashed again against the manifest as it is opened
(``read_cycle``), so its bytes are the ones the run returned.  A field reader's ``field_status`` is
``"available"`` or ``"absent: <reason>"`` (``check_field_status``), and only an available reader holds
``SavedFields``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from scgsim.contracts.palace_field_manifest import FIELD_MANIFEST_SCHEMA, CycleKind
from scgsim.contracts.palace_run_folder import FIELD_MANIFEST, confined_path
from scgsim.palace.results.field_map import FieldGrid
from scgsim.palace.results.paraview_pieces import (
    FieldPiece,
    joined_pieces,
    read_piece,
)
from scgsim.palace.results.resolved_records import ResolvedRunData
from scgsim.palace.results.result_folder import output_record
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared, found_text

FIELD_AVAILABLE = "available"
"""``field_status`` of a reader holding every field it reads."""

FIELD_ABSENT = "absent: "
"""How ``field_status`` of a reader without fields begins; the reason follows."""


@dataclass(frozen=True, eq=False)
class SavedFields:
    """Where a reader's fields are: the run folder, the manifest's record of each cycle's pieces, the units.

    ``pieces[key]`` are the run-folder records (path, size, SHA-256) of the pieces of one cycle, in the order its
    ``.pvtu`` names them, keyed by what the cycle holds (a terminal's name, a mode's number);
    ``permittivity_f_per_m`` is each mesh attribute's permittivity and ``length_unit_m`` the model's length
    unit, both from the run's config.
    """

    run_dir: Path
    pieces: Mapping[Any, tuple[Mapping[str, Any], ...]]
    permittivity_f_per_m: Mapping[int, float]
    length_unit_m: float


def check_field_status(status: object, saved: SavedFields | None) -> None:
    """Refuse a status that is not ``"available"`` with saved fields, or ``"absent: <reason>"`` without."""
    available = status == FIELD_AVAILABLE
    absent = (
        isinstance(status, str)
        and status.startswith(FIELD_ABSENT)
        and bool(status.removeprefix(FIELD_ABSENT).strip())
    )
    if not (available or absent) or available != (saved is not None):
        raise ValueError(
            Declared("field status", RETURNED_RUN_FOLDER).refusal(
                f"must be {FIELD_AVAILABLE!r} with saved fields, or {FIELD_ABSENT!r} and a reason "
                f"without; {found_text(status)}"
            )
        )


@dataclass(frozen=True)
class SealedManifest:
    """The field manifest, as the receipt records it, and its SHA-256."""

    payload: Mapping[str, Any]
    sha256: str


def sealed_manifest(run: ResolvedRunData) -> SealedManifest | None:
    """The run's field manifest, hashed again against the receipt; None when the receipt records none.

    Raises:
        ValueError: the manifest's bytes are not the ones the receipt records, or it is not a manifest of this
            run and problem of the schema this SCGSim writes.
    """
    record = output_record(run, FIELD_MANIFEST)
    if record is None or record.get("present") is not True:
        return None
    data = verified_bytes(run.run_dir, record)
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(
            Declared(FIELD_MANIFEST, RETURNED_RUN_FOLDER).refusal(
                f"is not JSON: {error}"
            )
        ) from error
    expected = (FIELD_MANIFEST_SCHEMA, run.returned_receipt.handoff_id, run.problem)
    found = tuple(
        payload.get(key) if isinstance(payload, dict) else None
        for key in ("schema", "handoff_id", "problem")
    )
    if found != expected or not isinstance(payload.get("folders"), list):
        raise ValueError(
            Declared(FIELD_MANIFEST, RETURNED_RUN_FOLDER).refusal(
                f"must be this run's {FIELD_MANIFEST_SCHEMA} manifest with its folders: schema, handoff and "
                f"problem {found_text(found, expected)}"
            )
        )
    return SealedManifest(payload, record["sha256"])


def no_manifest_reason() -> str:
    """Why a run whose config saves fields has none to read: its receipt records no manifest."""
    return (
        f"the run's receipt records no field manifest ({FIELD_MANIFEST}): a handoff prepared before SCGSim "
        "recorded saved fields has none, so no field file is read"
    )


def domain_collection(
    manifest: Mapping[str, Any], folder: str, name: str
) -> Mapping[str, Any] | str:
    """The manifest's collection ``name`` in output folder ``folder``, or why there is none."""
    entry = next(
        (
            item
            for item in manifest["folders"]
            if isinstance(item, dict) and item.get("folder") == folder
        ),
        None,
    )
    if entry is None:
        return f"the field manifest records no output folder {folder}"
    if entry.get("error"):
        return f"the recorder could not list the ParaView files of {folder}: {entry['error']}"
    collection = next(
        (
            item
            for item in entry.get("collections", [])
            if isinstance(item, dict) and item.get("name") == name
        ),
        None,
    )
    if collection is None:
        return f"Palace wrote no ParaView collection {name!r} in {folder}"
    if collection.get("error"):
        return f"the recorder could not read the {name!r} collection of {folder}: {collection['error']}"
    return collection


def saved_cycle(
    collection: Mapping[str, Any],
    kind: CycleKind,
    series_index: int,
    *,
    label: str,
    arrays: Sequence[str],
) -> tuple[Mapping[str, Any], ...] | str:
    """The records of the pieces of the one complete ``kind`` cycle numbered ``series_index``, or why there is none.

    ``label`` names the cycle in the reason, such as ``"terminal 'pad' (Index 1)"``; the cycle must hold the
    point fields ``arrays``.
    """
    cycles = [
        item
        for item in collection.get("cycles", [])
        if isinstance(item, dict)
        and item.get("kind") == kind
        and item.get("series_index") == series_index
    ]
    where = f"the {collection.get('name')!r} collection of {collection.get('pvd', {}).get('path')}"
    if len(cycles) != 1:
        return f"the field manifest records {len(cycles)} {kind} cycles of {label} in {where}, not one"
    cycle = cycles[0]
    pieces = tuple(cycle.get("pieces", []))
    missing = [
        record.get("path")
        for record in (cycle.get("pvtu", {}), *pieces)
        if not isinstance(record, dict) or record.get("present") is not True
    ]
    if not pieces or missing:
        return f"the cycle of {label} in {where} was incomplete when the run returned: missing {missing or 'its pieces'}"
    lacking = [array for array in arrays if array not in cycle.get("point_arrays", [])]
    if lacking:
        return f"the cycle of {label} in {where} holds no point field {lacking}"
    return pieces


def read_cycle(
    run_dir: Path, pieces: Sequence[Mapping[str, Any]], components: Mapping[str, int]
) -> FieldPiece:
    """A cycle read from its pieces, each hashed again against the manifest as it is opened.

    ``components`` names each point field the reader needs and its number of components.

    Raises:
        ValueError: a piece is not the one the manifest records, or the cycle lacks a needed field or holds
            it with another number of components.
    """
    cycle = joined_pieces(
        [
            read_piece(verified_bytes(run_dir, record), record["path"])
            for record in pieces
        ]
    )
    shapes = {
        name: cycle.point_fields[name].shape[1:]
        for name in components
        if name in cycle.point_fields
    }
    expected = {name: (count,) for name, count in components.items()}
    if shapes != expected:
        raise ValueError(
            Declared(
                f"the field files {pieces[0]['path']}, ...", RETURNED_RUN_FOLDER
            ).refusal(
                f"must hold the point fields {dict(components)} (name: components); "
                f"{found_text(shapes, expected)}"
            )
        )
    return cycle


def verified_bytes(run_dir: Path, record: Mapping[str, Any]) -> bytes:
    """The bytes of run-folder file ``record['path']``, when its size and SHA-256 are still the recorded ones."""
    path = confined_path(run_dir, record["path"])
    data = path.read_bytes() if path.is_file() else None
    if (
        data is None
        or len(data) != record.get("bytes")
        or hashlib.sha256(data).hexdigest() != record.get("sha256")
    ):
        raise ValueError(
            Declared(str(record["path"]), RETURNED_RUN_FOLDER).refusal(
                "is missing or changed since the run returned: its size and SHA-256 are not the recorded "
                f"{record.get('bytes')} bytes and {record.get('sha256')}"
            )
        )
    return data


def field_grid(cycle: FieldPiece, length_unit_m: float) -> FieldGrid:
    """The grid of a cycle, its arrays read-only, in a model unit of ``length_unit_m`` metres."""
    return FieldGrid(
        points=read_only(cycle.points),
        connectivity=read_only(cycle.connectivity),
        offsets=read_only(cycle.offsets),
        cell_types=read_only(cycle.cell_types),
        attributes=read_only(cycle.attributes),
        length_unit_m=length_unit_m,
    )


def on_grid(grid: FieldGrid, cycle: FieldPiece) -> bool:
    """Whether ``cycle`` holds ``grid``, node for node and cell for cell, as one solve writes every cycle."""
    return all(
        np.array_equal(getattr(grid, part), getattr(cycle, part))
        for part in ("points", "connectivity", "offsets", "cell_types", "attributes")
    )


def read_only(values: np.ndarray) -> np.ndarray:
    """``values`` as a float64, complex or integer array no caller can change in place, so kept fields stay as read."""
    array = (
        np.array(values, dtype=float) if values.dtype.kind == "f" else np.array(values)
    )
    array.flags.writeable = False
    return array
