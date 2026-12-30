"""Read sealed JSON, hashes and confined paths without interpreting solver physics.

The file helpers (``read_json``, ``sha256``, ``confined_path``) are the run-folder contract's, which the
receipt recorder uses too; this module adds the typed field readers ``results`` checks records with, and
``read_run_record``, which names a record that is no longer JSON.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, NamedTuple, overload

from scgsim.contracts.palace_run_folder import (
    HANDOFF_METADATA,
    MESH,
    MESH_INPUTS,
    RETURNED_RECEIPT,
    RUN_RECORD_SCHEMA_VERSION,
    SEALED_WHEN_PRESENT,
    confined_path,
    read_json,
    sealed_inputs,
    sha256,
)
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared


class FileHash(NamedTuple):
    """The size and SHA-256 of one run-folder file; both None for a file that is absent."""

    bytes: int | None
    sha256: str | None


def expect_mapping(value: Any, name: str) -> dict[str, Any]:
    """Require a JSON object before reading its named artifact fields."""
    if not isinstance(value, dict):
        raise TypeError(
            Declared(f"{name}", RETURNED_RUN_FOLDER).refusal("must be a JSON object")
        )
    return value


def extract_hash_map(
    entries: list[dict[str, Any]],
    label: str = "hash entries",
    *,
    require_optional_values: bool = False,
) -> dict[str, FileHash]:
    """Index recorded file sizes and SHA-256 values, rejecting duplicate paths."""
    result: dict[str, FileHash] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise TypeError(
                Declared(f"{label}", RETURNED_RUN_FOLDER).refusal("must be mappings")
            )
        path = expect_scalar(entry, "path", str)
        if path in result:
            raise ValueError(
                Declared(f"{label}", RETURNED_RUN_FOLDER).refusal(
                    f"contains duplicate path {path!r}"
                )
            )
        if require_optional_values:
            bytes_value = expect_int(
                entry.get("bytes"), f"{label} {path!r} bytes", optional=True
            )
            sha_value = expect_scalar(entry, "sha256", str, fallback=None)
        else:
            bytes_value = expect_int(entry.get("bytes"), f"{label} {path!r} bytes")
            sha_value = expect_scalar(entry, "sha256", str)
        result[path] = FileHash(bytes_value, sha_value)
    return result


def handed_off_inputs(root: Path, handoff: Mapping[str, Any]) -> dict[str, FileHash]:
    """The size and SHA-256 of each input in the ``handoff`` metadata of the run folder ``root``.

    It is what a run folder is compared with, and without a receipt nothing vouches for it in turn: it is trusted.  So
    it has to record every input the handoff always seals, and each that it seals when there is one and that is there.
    """
    entries = handoff.get("hashes")
    subject = Declared(f"{HANDOFF_METADATA} hashes in {root}", RETURNED_RUN_FOLDER)
    if not isinstance(entries, list):
        raise TypeError(subject.expected("hashes", "a list", entries))
    recorded = extract_hash_map(entries)
    mesh = next((path for path in MESH_INPUTS if path in recorded), MESH)
    there = (path for path in SEALED_WHEN_PRESENT if (root / path).is_file())
    without = [path for path in (*sealed_inputs(mesh), *there) if path not in recorded]
    if without:
        raise ValueError(
            subject.refusal(
                f"do not record {without}, so nothing says that these are the files this run was handed off with"
            )
        )
    return recorded


def read_handed_off_record(
    root: Path, relative: str, inputs: Mapping[str, FileHash]
) -> dict[str, Any] | None:
    """The JSON record at ``relative``, None when it is not there: what is compared with ``inputs`` is what is read.

    ``inputs`` are those of :func:`handed_off_inputs`.
    """
    try:
        content = (root / relative).read_bytes()
    except FileNotFoundError:
        return None
    observed = FileHash(len(content), hashlib.sha256(content).hexdigest())
    require_as_handed_off(root, relative, observed, inputs)
    return json.loads(content)


def require_as_handed_off(
    root: Path, relative: str, observed: FileHash, inputs: Mapping[str, FileHash]
) -> None:
    """Refuse the file at ``relative`` when what was ``observed`` of it is not what the handoff recorded."""
    if observed != inputs.get(relative):
        raise ValueError(
            Declared(f"{relative} in {root}", RETURNED_RUN_FOLDER).refusal(
                f"is not the one this run was handed off with: its SHA-256 is not the one {HANDOFF_METADATA} records"
            )
        )


def require_receipt_file(root: Path, relative: str) -> None:
    """Refuse a file the returned receipt records that the run folder does not hold, naming the file.

    Raises:
        FileNotFoundError: nothing is at ``relative``; a file that is there and differs is the caller's to refuse.
    """
    if not confined_path(root, relative).is_file():
        raise FileNotFoundError(
            Declared(f"returned file {relative}", RETURNED_RUN_FOLDER).refusal(
                f"is missing, and {RETURNED_RECEIPT} records it: bring it back from the computer that ran Palace"
            )
        )


def recorded_bytes(
    root: Path, relative: str, recorded: FileHash, *, may_have_grown: bool = False
) -> bytes:
    """The bytes of a returned file, read once and shown to be the ones the receipt records.

    With ``may_have_grown``, what the file held then: a program of the job, or Slurm, can still write into the log after
    the receipt.

    Raises:
        FileNotFoundError: the file is not there.
        ValueError: its size or SHA-256 is another one.
    """
    require_receipt_file(root, relative)
    with confined_path(root, relative).open("rb") as handle:
        content = handle.read(recorded.bytes) if may_have_grown else handle.read()
    if FileHash(len(content), hashlib.sha256(content).hexdigest()) != recorded:
        raise ValueError(
            Declared(f"returned file {relative}", RETURNED_RUN_FOLDER).refusal(
                f"changed after {RETURNED_RECEIPT} was written: its size or SHA-256 is not the one recorded there"
            )
        )
    return content


def compute_hash_entry(path: Path) -> FileHash:
    """Return the current file size and SHA-256, or the absent-file hash."""
    if not path.is_file():
        return FileHash(None, None)
    return FileHash(path.stat().st_size, sha256(path))


def compute_log_hash_entry(path: Path, recorded: FileHash) -> FileHash:
    """The size and SHA-256 of the part of the log at ``path`` that the receipt records: it may have grown since."""
    with path.open("rb") as handle:
        content = handle.read(recorded.bytes)
    return FileHash(len(content), hashlib.sha256(content).hexdigest())


def compute_input_hash_entry(root: Path, rel: str) -> FileHash:
    """Resolve one confined input path before measuring its recorded identity."""
    path = confined_path(root, rel)
    return compute_hash_entry(path)


def validate_timestamp(value: str, label: str) -> None:
    """Require a timestamp accepted by the recorded ISO-8601 contract."""
    try:
        parsed = value
        if value.endswith("Z"):
            parsed = value.replace("Z", "+00:00")
        __import__("datetime").datetime.fromisoformat(parsed)
    except Exception as exc:
        raise ValueError(
            Declared(f"{label}", RETURNED_RUN_FOLDER).refusal(
                "must be an ISO-8601 UTC timestamp"
            )
        ) from exc


def validate_contract_schema(payload: dict[str, Any], label: str) -> None:
    """Require the schema version of the handoff's run records (``RUN_RECORD_SCHEMA_VERSION``)."""
    if (
        expect_scalar(payload, "schema_version", int, fallback=0)
        != RUN_RECORD_SCHEMA_VERSION
    ):
        raise ValueError(
            Declared(f"{label} schema_version", RETURNED_RUN_FOLDER).refusal(
                f"must be integer {RUN_RECORD_SCHEMA_VERSION}"
            )
        )


def expect_scalar(
    payload: Mapping[str, Any],
    field: str,
    _type: type,
    *,
    fallback: Any = None,
) -> Any:
    """Read a typed field with ``fallback`` when the field is absent."""
    value = payload.get(field) if isinstance(payload, dict) else fallback
    if value is None:
        return fallback
    if (_type is int and isinstance(value, bool)) or not isinstance(value, _type):
        raise TypeError(
            Declared(f"field {field!r}", RETURNED_RUN_FOLDER).refusal(
                f"must be {_type.__name__}"
            )
        )
    return value


def expect_list(payload: Any, label: str, *, allow_empty: bool = False) -> list[Any]:
    """Require an artifact array and enforce its caller-selected empty-list rule."""
    if not isinstance(payload, list):
        raise TypeError(
            Declared(f"{label}", RETURNED_RUN_FOLDER).refusal("must be a list")
        )
    if not allow_empty and not payload:
        raise ValueError(
            Declared(f"{label}", RETURNED_RUN_FOLDER).refusal("must not be empty")
        )
    return payload


@overload
def expect_int(value: Any, name: str, *, optional: Literal[False] = False) -> int: ...


@overload
def expect_int(value: Any, name: str, *, optional: Literal[True]) -> int | None: ...


def expect_int(value: Any, name: str, *, optional: bool = False) -> int | None:
    """Read the integer-compatible JSON value ``name`` while keeping booleans distinct."""
    if value is None and optional:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise TypeError(
        Declared(f"{name}", RETURNED_RUN_FOLDER).refusal(
            f"must be integer-compatible; got {value!r}"
        )
    )


def checked_number(value: Any, name: str, *, positive: bool = False) -> float:
    """Require a finite non-negative recorded number (not a boolean), and above zero when ``positive``."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        raise ValueError(
            Declared(f"{name}", RETURNED_RUN_FOLDER).refusal(
                f"must be finite and {('positive' if positive else 'non-negative')}"
            )
        )
    return float(value)


def to_float(value: Any, name: str) -> float:
    """Convert the recorded real number ``name`` without accepting booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            Declared(f"{name}", RETURNED_RUN_FOLDER).refusal(
                f"must be float-compatible; got {value!r}"
            )
        )
    return float(value)


def as_float_map(payload: Any, keys: tuple[str, ...]) -> dict[str, float | None]:
    """Project selected numeric observations, retaining missing values as None."""
    if not isinstance(payload, dict):
        return {key: None for key in keys}
    return {
        key: to_float(payload.get(key), key)
        if isinstance(payload.get(key), (int, float))
        else None
        for key in keys
    }


def optional_dict(value: Any) -> dict[str, Any] | None:
    """Return a JSON object unchanged; represent other shapes as unavailable."""
    return value if isinstance(value, dict) else None


def read_run_record(path: Path) -> dict[str, Any]:
    """The JSON object in a file of a run folder; a file that was cut short or damaged is refused by its name."""
    try:
        return read_json(path)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(
            Declared(f"file {path}", RETURNED_RUN_FOLDER).refusal(
                f"is not the JSON record SCGSim or Palace wrote, but cut short or changed ({error})"
            )
        ) from error


def read_optional_json(path: Path) -> dict[str, Any] | None:
    """Read a run-folder file that an incomplete run may lack as JSON; None only when it is absent.

    A folder without a receipt is read while its Palace runs, so a file can go after it was seen.
    """
    try:
        return read_run_record(path) if path.is_file() else None
    except FileNotFoundError:
        return None


def mapping_max(payload: Any) -> float | None:
    """Read a recorded Max observation or scalar without inferring missing measurements."""
    if isinstance(payload, dict):
        value = payload.get("Max")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return None
    if isinstance(payload, (int, float)) and not isinstance(payload, bool):
        return float(payload)
    return None


def as_int(value: Any) -> int | None:
    """Project a finite recorded numerical observation to an integer, None for anything else."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)):
        return None
    return int(value)


__all__ = [
    "RETURNED_RUN_FOLDER",
    "FileHash",
    "as_float_map",
    "as_int",
    "checked_number",
    "compute_hash_entry",
    "compute_input_hash_entry",
    "expect_int",
    "expect_list",
    "expect_mapping",
    "expect_scalar",
    "extract_hash_map",
    "mapping_max",
    "optional_dict",
    "read_optional_json",
    "to_float",
    "validate_contract_schema",
    "validate_timestamp",
]
