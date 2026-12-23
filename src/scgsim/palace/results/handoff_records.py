"""The records a prepared run folder holds from its handoff on, read and checked whatever became of the run.

``read_handoff_records`` reads the handoff, the run and resource records, the archive manifest, the index map,
the mesh manifest, the config and the sealed records that say where the run's inputs come from.
``check_handoff_identity`` and ``check_handoff_files`` then hold them to the handoff the caller expects: one
identity in every record, and the bytes of every sealed input and of the archive.  A completed run
(``results.resolve``) and one that did not complete (``results.unfinished_run``) are both read through them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_run_folder import (
    ARCHIVE_MANIFEST,
    CONFIG,
    HANDOFF_METADATA,
    INDEX_MAP,
    MESH_MANIFEST,
    RESOURCE_RECORD,
    RETURNED_RECEIPT,
    REUSED_MESH_RECORD,
    RUN_METADATA,
    SOURCE_INPUT_RECORD,
    SOURCE_INPUT_SCHEMA,
    SourceInput,
    mesh_input,
    sha256,
)
from scgsim.palace.results.artifacts import (
    expect_scalar,
    read_run_record,
    validate_contract_schema,
)
from scgsim.palace.results.index_contract import (
    require_index_map_schema,
    require_manifest_schema,
)
from scgsim.palace.results.provenance_contract import (
    validate_archive_manifest,
    validate_archive_record,
    validate_execution_identity,
    validate_handoff_id,
    validate_hashes,
    validate_resource_identity,
    validate_scalar_identity,
)
from scgsim.palace.results.tables import read_problem
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared, found_text

_HANDOFF_FILES = (
    HANDOFF_METADATA,
    RUN_METADATA,
    RESOURCE_RECORD,
    ARCHIVE_MANIFEST,
    INDEX_MAP,
    MESH_MANIFEST,
    CONFIG,
)
"""The records every run folder holds from its handoff on; its mesh input is named by ``mesh_input``."""


_SCHEMA_FILES = (INDEX_MAP, MESH_MANIFEST)

_PREPARED_RUN_STATUS = "not_run"
_PREPARED_RESOURCE_STATUS = "not_submitted"
"""The status of the run and the resource record from the handoff until the recorder writes the receipt's."""


@dataclass(frozen=True)
class HandoffRecords:
    """The records of a run folder that its handoff wrote, and which problem and route they name.

    ``reused_mesh`` and ``source_input`` are the sealed records of a run that reuses a returned mesh and of one
    prepared from an input package, None for any other run.  The run and resource records hold the run's status
    too, once the recorder has written it.
    """

    problem: str
    route: str
    handoff_metadata: dict[str, Any]
    run_metadata: dict[str, Any]
    resource_record: dict[str, Any]
    archive_manifest: dict[str, Any]
    index_map: dict[str, Any]
    mesh_manifest: dict[str, Any]
    config: dict[str, Any]
    reused_mesh: dict[str, Any] | None
    source_input: SourceInput | None

    @property
    def mesh(self) -> str:
        """The run-folder path of the mesh Palace solves on."""
        return mesh_input(self.reused_mesh)


def require_handoff_id(expected_handoff_id: object, where: str) -> None:
    """Refuse a call, named by ``where``, that does not say which handoff the run folder must be of."""
    if not isinstance(expected_handoff_id, str) or not expected_handoff_id:
        raise ValueError(
            Declared("expected_handoff_id", where).refusal(
                f"must be a non-empty string; got {expected_handoff_id!r}. Pass the handoff_id that prepare_handoff() returned"
            )
        )


def require_file(path: Path) -> None:
    """Raise when a required artifact of the run folder is missing."""
    if not path.exists():
        raise FileNotFoundError(
            Declared("required artifact", RETURNED_RUN_FOLDER).refusal(
                f"missing: {path}"
            )
        )


def read_handoff_records(root: Path) -> HandoffRecords:
    """Read every handoff record of the run folder, the two schema records first.

    A run folder of another schema is refused with its recorded version, whatever else it lacks.
    """
    for relative in _SCHEMA_FILES:
        require_file(root / relative)
    index_map = read_run_record(root / INDEX_MAP)
    mesh_manifest = read_run_record(root / MESH_MANIFEST)
    require_manifest_schema(mesh_manifest)
    require_index_map_schema(index_map)
    for relative in _HANDOFF_FILES:
        require_file(root / relative)
    handoff = read_run_record(root / HANDOFF_METADATA)
    reused_mesh = _sealed_reused_mesh(root, handoff)
    require_file(root / mesh_input(reused_mesh))
    source_input = _sealed_source_input(root, handoff)
    route = expect_scalar(handoff, "route", str)
    problem = expect_scalar(handoff, "problem", str)
    if route not in {"A", "B"}:
        raise ValueError(
            Declared(
                f"route {route!r} of {HANDOFF_METADATA}", RETURNED_RUN_FOLDER
            ).refusal("must be 'A' or 'B'")
        )
    # Refuses a problem SCGSim does not write, naming those it does.
    read_problem(problem, str(root))
    return HandoffRecords(
        problem=problem,
        route=route,
        handoff_metadata=handoff,
        run_metadata=read_run_record(root / RUN_METADATA),
        resource_record=read_run_record(root / RESOURCE_RECORD),
        archive_manifest=read_run_record(root / ARCHIVE_MANIFEST),
        index_map=index_map,
        mesh_manifest=mesh_manifest,
        config=read_run_record(root / CONFIG),
        reused_mesh=reused_mesh,
        source_input=source_input,
    )


def check_handoff_identity(
    root: Path, records: HandoffRecords, expected_handoff_id: str
) -> None:
    """Check that the handoff is the expected one and that the run and resource records name the same handoff."""
    handoff, run, resource = (
        records.handoff_metadata,
        records.run_metadata,
        records.resource_record,
    )
    _validate_metadata_headers(handoff, resource, run)
    validate_scalar_identity(handoff, run)
    validate_execution_identity(root, handoff)
    validate_handoff_id(handoff, expected_handoff_id)
    validate_resource_identity(resource, handoff)


def has_returned_record(records: HandoffRecords) -> bool:
    """Whether the run record or the resource record is one the recorder changed, so that the run has ended."""
    return (
        records.run_metadata.get("status") != _PREPARED_RUN_STATUS
        or records.resource_record.get("status") != _PREPARED_RESOURCE_STATUS
    )


def require_returned_records(records: HandoffRecords) -> None:
    """Refuse a record that is still the prepared one in a folder whose receipt says the run has ended.

    The recorder changes both beside the receipt, so one that did not change was left on the computer that ran
    Palace when the rest was brought back.  The returned file is what is missing, so it is a ``FileNotFoundError``
    as for any other file left behind.
    """
    for relative, record, prepared in (
        (RUN_METADATA, records.run_metadata, _PREPARED_RUN_STATUS),
        (RESOURCE_RECORD, records.resource_record, _PREPARED_RESOURCE_STATUS),
    ):
        if record.get("status") == prepared:
            raise FileNotFoundError(
                Declared(f"returned file {relative}", RETURNED_RUN_FOLDER).refusal(
                    f"is still the one written when the run was prepared (status {prepared!r}), and "
                    f"{RETURNED_RECEIPT} says the run has ended: bring the file back from the computer that ran "
                    "Palace too"
                )
            )


def check_handoff_files(root: Path, records: HandoffRecords) -> None:
    """Check the bytes of every sealed input in the run folder, and of the archive beside it and its members."""
    handoff, resource, mesh = (
        records.handoff_metadata,
        records.resource_record,
        records.mesh,
    )
    validate_hashes(root, handoff, "handoff", mesh=mesh)
    validate_hashes(root, records.run_metadata, "run", mesh=mesh)
    validate_archive_record(root, resource)
    validate_archive_manifest(
        root, records.archive_manifest, resource, handoff, mesh=mesh
    )


def _sealed_reused_mesh(root: Path, handoff: dict[str, Any]) -> dict[str, Any] | None:
    """The reused-mesh record of the run folder, None for a run that meshed its own.

    The record names the run's mesh input, so its mesh must be the mesh input the handoff sealed.
    """
    record = _sealed_record(root, handoff, REUSED_MESH_RECORD)
    if record is None:
        return None
    mesh = mesh_input(record)
    if record["mesh"].get("sha256") != _sealed_hashes(handoff).get(mesh):
        raise ValueError(
            Declared(f"{REUSED_MESH_RECORD} in {root}", RETURNED_RUN_FOLDER).refusal(
                f"names a mesh {mesh} whose SHA-256 is not the mesh input {HANDOFF_METADATA} sealed"
            )
        )
    return record


def _sealed_source_input(root: Path, handoff: dict[str, Any]) -> SourceInput | None:
    """The input package the run folder was prepared from, None for a run prepared where it was meshed."""
    record = _sealed_record(root, handoff, SOURCE_INPUT_RECORD)
    if record is None:
        return None
    if record.get("schema") != SOURCE_INPUT_SCHEMA:
        raise ValueError(
            Declared(f"{SOURCE_INPUT_RECORD} in {root}", RETURNED_RUN_FOLDER).expected(
                "schema", repr(SOURCE_INPUT_SCHEMA), record.get("schema")
            )
        )
    return SourceInput(
        schema=SOURCE_INPUT_SCHEMA,
        input_id=expect_scalar(record, "input_id", str),
        scgsim_version=expect_scalar(record, "scgsim_version", str),
    )


def _sealed_record(
    root: Path, handoff: dict[str, Any], relative: str
) -> dict[str, Any] | None:
    """The record at ``relative``, which only some run folders have, as the handoff sealed it; None without one.

    It says where the run's inputs come from, so it is read only with the hash the handoff sealed.
    """
    path = root / relative
    sealed = _sealed_hashes(handoff).get(relative)
    if sealed is None and not path.is_file():
        return None
    if sealed is not None:
        require_file(path)
    if sealed is None or sha256(path) != sealed:
        raise ValueError(
            Declared(f"{relative} in {root}", RETURNED_RUN_FOLDER).refusal(
                f"is not the record {HANDOFF_METADATA} sealed (sealed: {sealed is not None})"
            )
        )
    return read_run_record(path)


def _sealed_hashes(handoff: dict[str, Any]) -> dict[Any, Any]:
    """The SHA-256 of each input the handoff sealed, by path."""
    return {
        entry.get("path"): entry.get("sha256")
        for entry in handoff.get("hashes", ())
        if isinstance(entry, dict)
    }


def _validate_metadata_headers(
    handoff_metadata: Any, resource_record: Any, run_metadata: Any
) -> None:
    """Validate manual-handoff kind, schema and nonempty state before identity checks."""
    if run_metadata.get("kind") != "manual_handoff":
        raise ValueError(
            Declared(
                "run metadata does not identify manual_handoff kind",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(run_metadata.get("kind"), "manual_handoff"))
        )
    if handoff_metadata.get("kind") != "manual_handoff":
        raise ValueError(
            Declared(
                "handoff metadata does not identify manual_handoff kind",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(handoff_metadata.get("kind"), "manual_handoff"))
        )
    validate_contract_schema(handoff_metadata, "handoff metadata")
    validate_contract_schema(run_metadata, "run metadata")
    validate_contract_schema(resource_record, "resource record")

    if expect_scalar(run_metadata, "status", str, fallback="") == "":
        raise ValueError(
            Declared(
                "run metadata status must be a non-empty string", RETURNED_RUN_FOLDER
            ).refusal(found_text(run_metadata.get("status")))
        )
    if expect_scalar(resource_record, "status", str, fallback="") == "":
        raise ValueError(
            Declared(
                "resource record status must be a non-empty string", RETURNED_RUN_FOLDER
            ).refusal(found_text(resource_record.get("status")))
        )


__all__ = [
    "HandoffRecords",
    "check_handoff_files",
    "check_handoff_identity",
    "read_handoff_records",
    "require_file",
    "require_handoff_id",
]
