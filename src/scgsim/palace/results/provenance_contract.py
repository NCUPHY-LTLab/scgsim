"""Validate handoff identity, recorded hashes and exact archived input members.

The checks take the records and a ``FileLookup``, so they serve a returned run folder on disk and a handoff
package whose run folder is still in its archive alike.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

from scgsim.contracts.palace_run_folder import (
    ARCHIVE_MANIFEST,
    EXPECTED_PALACE,
    HANDOFF_METADATA,
    RESOURCE_RECORD,
    RUN_METADATA,
    RUN_RECORD_SCHEMA_VERSION,
    HandoffIdentity,
    sealed_inputs,
    sha256,
)
from scgsim.palace.results.artifacts import (
    FileHash,
    FileLookup,
    expect_int,
    expect_list,
    expect_mapping,
    expect_scalar,
    extract_hash_map,
    optional_dict,
    validate_contract_schema,
)
from scgsim.palace.results.runtime_contract import validate_palace_identity
from scgsim.palace.run.archive import (
    RETURNED_RUN_FOLDER,
    ArchiveContent,
    read_archive,
    resolve_run_archive_path,
)
from scgsim.refusal import Declared, found_text


def validate_metadata_headers(
    handoff_metadata: dict[str, Any],
    resource_record: dict[str, Any],
    run_metadata: dict[str, Any],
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


def validate_scalar_identity(
    handoff_metadata: dict[str, Any], run_metadata: dict[str, Any]
) -> None:
    """Match shared handoff and run fields before checking artifact identities."""
    _validate_source_identity(handoff_metadata, run_metadata)
    _validate_shared_handoff(handoff_metadata, run_metadata)


def _validate_source_identity(
    handoff_metadata: dict[str, Any], run_metadata: dict[str, Any]
) -> None:
    """Both records name the same source revisions, and each declares a valid Palace identity."""
    handoff_identity = handoff_metadata.get("source_revisions")
    run_identity = run_metadata.get("source_revisions")
    if not isinstance(handoff_identity, dict) or not handoff_identity:
        raise ValueError(
            Declared(
                "handoff source_revisions must be a non-empty mapping",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(handoff_identity))
        )
    if not isinstance(run_identity, dict) or not run_identity:
        raise ValueError(
            Declared(
                "run source_revisions must be a non-empty mapping", RETURNED_RUN_FOLDER
            ).refusal(found_text(run_identity))
        )

    validate_palace_identity(
        expect_mapping(
            handoff_metadata.get("palace_identity"), "handoff_metadata.palace_identity"
        )
    )
    validate_palace_identity(
        expect_mapping(
            run_metadata.get("palace_identity"), "run_metadata.palace_identity"
        )
    )

    if handoff_identity != run_identity:
        raise ValueError(
            Declared(
                "manual handoff identity mismatch between handoff and run metadata",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(run_identity, handoff_identity))
        )


def _validate_shared_handoff(
    handoff_metadata: dict[str, Any], run_metadata: dict[str, Any]
) -> None:
    """Both records name the same Palace identity, handoff id and Route-A film."""
    handoff_palace_identity = handoff_metadata.get("palace_identity")
    run_palace_identity = run_metadata.get("palace_identity")
    if handoff_palace_identity != run_palace_identity:
        raise ValueError(
            Declared(
                "palace identity mismatch between handoff and run metadata",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(run_palace_identity, handoff_palace_identity))
        )

    handoff_id = handoff_metadata.get("handoff_id")
    run_id = run_metadata.get("handoff_id")
    if not isinstance(handoff_id, str) or not handoff_id:
        raise ValueError(
            Declared(
                "handoff metadata must include handoff_id", RETURNED_RUN_FOLDER
            ).refusal(found_text(handoff_id))
        )
    if not isinstance(run_id, str) or not run_id:
        raise ValueError(
            Declared(
                "run metadata must include handoff_id", RETURNED_RUN_FOLDER
            ).refusal(found_text(run_id))
        )
    if handoff_id != run_id:
        raise ValueError(
            Declared(
                "handoff id mismatch between handoff and run metadata",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(run_id, handoff_id))
        )
    if handoff_metadata.get("route_a_thin_film") != run_metadata.get(
        "route_a_thin_film"
    ):
        raise ValueError(
            Declared(
                "Route-A thin-film identity mismatch between handoff and run metadata",
                RETURNED_RUN_FOLDER,
            ).refusal(
                found_text(
                    run_metadata.get("route_a_thin_film"),
                    handoff_metadata.get("route_a_thin_film"),
                )
            )
        )


def validate_handoff_id(
    handoff_metadata: dict[str, Any], expected_handoff_id: str
) -> None:
    """Recompute the identity; colocated copied IDs are not evidence."""

    computed = HandoffIdentity(
        profile=expect_scalar(handoff_metadata, "profile", str),
        route=expect_scalar(handoff_metadata, "route", str),
        problem=expect_scalar(handoff_metadata, "problem", str),
        source_revisions=expect_mapping(
            handoff_metadata.get("source_revisions"), "handoff source_revisions"
        ),
        palace_identity=expect_mapping(
            handoff_metadata.get("palace_identity"), "handoff palace_identity"
        ),
        hashes=expect_list(handoff_metadata.get("hashes"), "handoff metadata hashes"),
        execution_identity=expect_mapping(
            handoff_metadata.get("execution_identity"), "handoff execution_identity"
        ),
        route_a_thin_film=expect_mapping(
            handoff_metadata.get("route_a_thin_film"),
            "handoff route_a_thin_film",
        )
        if handoff_metadata.get("route_a_thin_film") is not None
        else None,
    ).digest()
    recorded = expect_scalar(handoff_metadata, "handoff_id", str)
    if computed != recorded or computed != expected_handoff_id:
        raise ValueError(
            Declared(
                "recomputed handoff identity does not match expected handoff_id; the sealed "
                "inputs or the recorded handoff_id changed",
                RETURNED_RUN_FOLDER,
            ).refusal(
                found_text(
                    {"recomputed": computed, "recorded": recorded}, expected_handoff_id
                )
            )
        )


def validate_execution_identity(
    files: FileLookup, handoff_metadata: dict[str, Any]
) -> None:
    """Validate the command identity and its sealed execution-side metadata."""
    execution = expect_mapping(
        handoff_metadata.get("execution_identity"), "handoff execution_identity"
    )
    recorded = {
        "profile": expect_scalar(handoff_metadata, "profile", str),
        "resources": expect_mapping(
            handoff_metadata.get("requested_resources"), "handoff requested_resources"
        ),
        "setup_commands": expect_list(
            handoff_metadata.get("setup_commands"),
            "handoff setup_commands",
            allow_empty=True,
        ),
        "petsc_options": expect_list(
            handoff_metadata.get("petsc_options"),
            "handoff petsc_options",
            allow_empty=True,
        ),
        "command": expect_mapping(handoff_metadata.get("command"), "handoff command"),
        "script": execution.get("script"),
        "recorder": execution.get("recorder"),
        # The convergence runner is part of the execution only when the handoff declared convergence.
        **(
            {"runner": execution.get("runner")}
            if "convergence_runner" in handoff_metadata
            else {}
        ),
        # A handoff from before the node check records no setting; the check's script only when it is on.
        **(
            {"node_check": handoff_metadata["node_check"]}
            if "node_check" in handoff_metadata
            else {}
        ),
        **(
            {"node_check_script": execution.get("node_check_script")}
            if "node_check_script" in handoff_metadata
            else {}
        ),
        # The Palace the handoff pins, only when it pins one.
        **(
            {EXPECTED_PALACE: handoff_metadata[EXPECTED_PALACE]}
            if EXPECTED_PALACE in handoff_metadata
            else {}
        ),
    }
    if execution != recorded:
        raise ValueError(
            Declared(
                "handoff execution identity does not match handoff metadata",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(execution, recorded))
        )
    parts = [
        ("script", expect_scalar(handoff_metadata, "script", str)),
        ("recorder", expect_scalar(handoff_metadata, "returned_receipt_recorder", str)),
    ]
    if "convergence_runner" in handoff_metadata:
        parts.append(
            ("runner", expect_scalar(handoff_metadata, "convergence_runner", str))
        )
    if "node_check_script" in handoff_metadata:
        parts.append(
            (
                "node_check_script",
                expect_scalar(handoff_metadata, "node_check_script", str),
            )
        )
    for field, relative in parts:
        _validate_execution_file(files, execution, field, relative)


def _validate_execution_file(
    files: FileLookup, execution: dict[str, Any], field: str, relative: str
) -> None:
    """One file of the execution identity sits at its recorded path with its recorded hash."""
    item = expect_mapping(execution.get(field), f"execution identity {field}")
    recorded_path = expect_scalar(item, "path", str)
    if recorded_path != relative:
        raise ValueError(
            Declared(
                f"handoff execution identity {field} path is inconsistent",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(recorded_path, relative))
        )
    observed = files(relative).sha256
    if observed is None or expect_scalar(item, "sha256", str) != observed:
        raise ValueError(
            Declared(
                f"handoff execution identity {field} hash is inconsistent for {relative}",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(observed or "no file", item.get("sha256")))
        )


def validate_resource_identity(
    resource_record: dict[str, Any], handoff_metadata: dict[str, Any]
) -> None:
    """Require the resource record to describe the same handoff and route as the handoff metadata."""
    for field in (
        "profile",
        "route",
        "problem",
        "handoff_id",
        "source_revisions",
        "palace_identity",
        "execution_identity",
        "requested_resources",
        "resolved_resources",
        "route_a_thin_film",
    ):
        if resource_record.get(field) != handoff_metadata.get(field):
            raise ValueError(
                Declared(
                    f"resource record {field} does not match handoff metadata",
                    RETURNED_RUN_FOLDER,
                ).refusal(
                    found_text(resource_record.get(field), handoff_metadata.get(field))
                )
            )


def validate_completed_resource(resource_record: dict[str, Any]) -> None:
    """Require the resource record of a returned run to say that the run completed."""
    status = expect_scalar(resource_record, "status", str)
    if status != "completed":
        raise ValueError(
            Declared(
                "resource record status must be completed for a returned run",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(status, "completed"))
        )
    # Which exit code a completed run has depends on how its solver ended: the receipt's check decides it,
    # and the resource record must agree with the receipt (``validate_returned_state_agreement``).
    expect_int(resource_record.get("exit_code"), "resource record exit_code")


def validate_hashes(
    files: FileLookup, metadata: dict[str, Any], label: str, *, mesh: str
) -> None:
    """Verify required input identities against the exact bytes of ``files``; ``mesh`` is the run's mesh input."""
    hashes = expect_list(metadata.get("hashes"), f"{label} metadata hashes")
    if not hashes:
        raise ValueError(
            Declared(f"{label} metadata", RETURNED_RUN_FOLDER).refusal(
                "has no hash entries"
            )
        )

    observed: dict[str, FileHash] = {}
    for entry in hashes:
        if not isinstance(entry, dict):
            raise TypeError(
                Declared(
                    f"{label} metadata hashes must be mapping entries",
                    RETURNED_RUN_FOLDER,
                ).refusal(found_text(entry))
            )
        path_name = expect_scalar(entry, "path", str)
        bytes_value = expect_int(
            entry.get("bytes"), f"{label} metadata hash entry {path_name!r} bytes"
        )
        sha_value = expect_scalar(entry, "sha256", str)
        found = files(path_name)
        if found.sha256 is None:
            raise FileNotFoundError(
                Declared(f"{label} metadata", RETURNED_RUN_FOLDER).refusal(
                    f"references missing artifact {path_name}"
                )
            )

        observed[path_name] = found
        if bytes_value != observed[path_name].bytes:
            raise ValueError(
                Declared(f"{label} hash byte size", RETURNED_RUN_FOLDER).refusal(
                    f"mismatch for {path_name}: declared {bytes_value}, observed {observed[path_name].bytes}"
                )
            )
        if sha_value != observed[path_name].sha256:
            raise ValueError(
                Declared(
                    f"{label} hash mismatch for {path_name}", RETURNED_RUN_FOLDER
                ).refusal(found_text(observed[path_name].sha256, sha_value))
            )

    missing = [name for name in sealed_inputs(mesh) if name not in observed]
    if missing:
        raise ValueError(
            Declared(f"{label} metadata", RETURNED_RUN_FOLDER).refusal(
                f"missing hash entries for: {', '.join(missing)}"
            )
        )


def validate_archive_record(root: Path, resource_record: dict[str, Any]) -> None:
    """Verify the retained compressed handoff archive against its resource record."""
    archive = recorded_archive(resource_record)
    path_name = expect_scalar(archive, "path", str)
    archive_path = resolve_run_archive_path(root, path_name)
    if not archive_path.is_file():
        raise FileNotFoundError(
            Declared("resource record", RETURNED_RUN_FOLDER).refusal(
                f"references missing archive payload {archive_path}"
            )
        )
    validate_archive_hash(resource_record, sha256(archive_path), str(archive_path))


def validate_archive_hash(
    resource_record: dict[str, Any], archive_sha: str, archive: str
) -> None:
    """Require the SHA-256 of ``archive`` to be the one its resource record holds."""
    expected_sha = expect_scalar(recorded_archive(resource_record), "sha256", str)
    if archive_sha != expected_sha:
        raise ValueError(
            Declared(
                f"resource record archive hash mismatch for {archive}",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(archive_sha, expected_sha))
        )


def recorded_archive(resource_record: dict[str, Any]) -> dict[str, Any]:
    """The ``archive`` field of a resource record that has every field a handoff writes."""
    if resource_record.get("kind") != "manual_handoff":
        raise ValueError(
            Declared(
                "resource record kind must be manual_handoff", RETURNED_RUN_FOLDER
            ).refusal(found_text(resource_record.get("kind"), "manual_handoff"))
        )

    if expect_scalar(resource_record, "status", str, fallback="") == "":
        raise ValueError(
            Declared(
                "resource record status must be a non-empty string", RETURNED_RUN_FOLDER
            ).refusal(found_text(resource_record.get("status")))
        )
    requested_resources = optional_dict(resource_record.get("requested_resources"))
    resolved_resources = optional_dict(resource_record.get("resolved_resources"))
    if not requested_resources:
        raise ValueError(
            Declared(
                "resource record requested_resources must be a non-empty mapping",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(resource_record.get("requested_resources")))
        )
    if not resolved_resources:
        raise ValueError(
            Declared(
                "resource record resolved_resources must be a non-empty mapping",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(resource_record.get("resolved_resources")))
        )

    archive = optional_dict(resource_record.get("archive"))
    if not archive:
        raise ValueError(
            Declared(
                "resource record archive must be a non-empty mapping",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(resource_record.get("archive")))
        )
    return archive


def validate_archive_manifest(
    root: Path,
    manifest: dict[str, Any],
    resource_record: dict[str, Any],
    handoff_metadata: dict[str, Any],
    *,
    mesh: str,
) -> None:
    """Read the archive beside the run folder and check it as ``validate_archive_content`` does."""
    archive = recorded_archive(resource_record)
    archive_path = resolve_run_archive_path(root, expect_scalar(archive, "path", str))
    with archive_path.open("rb") as handle:
        content = read_archive(handle)
    validate_archive_content(
        content,
        manifest,
        resource_record,
        handoff_metadata,
        folder=root.name,
        mesh=mesh,
    )


def validate_archive_content(  # noqa: PLR0913 -- the archive is checked against each record that describes it
    content: ArchiveContent,
    manifest: dict[str, Any],
    resource_record: dict[str, Any],
    handoff_metadata: dict[str, Any],
    *,
    folder: str,
    mesh: str,
) -> None:
    """Require the archive to hold exactly the members its manifest lists, each with its size and SHA-256.

    ``folder`` is the run folder's name, the archive's one top-level folder, and ``mesh`` the mesh input.
    """
    if content.folder != folder:
        raise ValueError(
            Declared("handoff archive's top-level folder", RETURNED_RUN_FOLDER).refusal(
                found_text(content.folder, folder)
            )
        )
    _validate_manifest_header(manifest, resource_record, handoff_metadata)
    members = _manifest_members(manifest)
    required = {*sealed_inputs(mesh), HANDOFF_METADATA, RUN_METADATA}
    if missing := required - members.files.keys():
        raise ValueError(
            Declared("handoff archive manifest", RETURNED_RUN_FOLDER).refusal(
                "lacks required files: " + ", ".join(sorted(missing))
            )
        )
    _validate_manifest_inputs(members.files, handoff_metadata, manifest)
    _validate_unlisted(manifest)
    # The manifest cannot list itself; every other member must be in it.
    listed = {*members.files, *members.folders, ARCHIVE_MANIFEST}
    held = {*content.files, *content.folders}
    if held != listed:
        raise ValueError(
            Declared(
                "archive members do not match the archive manifest",
                RETURNED_RUN_FOLDER,
            ).refusal(
                f"not listed: {sorted(held - listed)}; missing: {sorted(listed - held)}"
            )
        )
    if folders := members.folders ^ content.folders:
        raise ValueError(
            Declared(f"archive member {min(folders)!r}", RETURNED_RUN_FOLDER).refusal(
                "is a file in one of the archive and its manifest and a folder in the other"
            )
        )
    for path, expected in members.files.items():
        found = FileHash(*content.files[path])
        if found != expected:
            raise ValueError(
                Declared(
                    f"archive member size or hash mismatch for {path}",
                    RETURNED_RUN_FOLDER,
                ).refusal(found_text(tuple(found), tuple(expected)))
            )


def _validate_unlisted(manifest: dict[str, Any]) -> None:
    """The manifest names what it cannot list: itself, and the resource record that travels beside the archive."""
    for field, expected in (
        ("archive_members_excluded_from_self_listing", [ARCHIVE_MANIFEST]),
        ("archive_members_excluded", [RESOURCE_RECORD]),
    ):
        if manifest.get(field) != expected:
            raise ValueError(
                Declared(
                    f"handoff archive manifest {field}", RETURNED_RUN_FOLDER
                ).refusal(found_text(manifest.get(field), expected))
            )


def _validate_manifest_header(
    manifest: dict[str, Any],
    resource_record: dict[str, Any],
    handoff_metadata: dict[str, Any],
) -> None:
    """Check the manifest's schema, input hashes and archive path."""
    schema_version = expect_scalar(manifest, "schema_version", int, fallback=0)
    if schema_version != RUN_RECORD_SCHEMA_VERSION:
        raise ValueError(
            Declared(
                "handoff archive manifest schema_version must be integer "
                f"{RUN_RECORD_SCHEMA_VERSION}",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(schema_version))
        )
    archive = expect_mapping(resource_record.get("archive"), "resource_record.archive")
    manifest_hashes = extract_hash_map(
        expect_list(manifest.get("input_hashes"), "archive manifest input_hashes")
    )
    handoff_hashes = extract_hash_map(
        expect_list(handoff_metadata.get("hashes"), "handoff metadata hashes")
    )
    if manifest_hashes != handoff_hashes:
        raise ValueError(
            Declared(
                "archive manifest input hashes do not match handoff metadata",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(manifest_hashes, handoff_hashes))
        )
    manifest_archive = expect_scalar(manifest, "archive", str)
    record_archive = expect_scalar(archive, "path", str)
    if manifest_archive != record_archive:
        raise ValueError(
            Declared(
                "handoff archive manifest archive path does not match the resource record",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(manifest_archive, record_archive))
        )


class _ManifestMembers(NamedTuple):
    """The archive manifest's members: each regular file's size and SHA-256, and every folder."""

    files: dict[str, FileHash]
    folders: set[str]


def _manifest_members(manifest: dict[str, Any]) -> _ManifestMembers:
    """Read unique archive-member paths, declared types and regular-file identities."""
    files: dict[str, FileHash] = {}
    folders: set[str] = set()
    for entry in expect_list(
        manifest.get("members"), "handoff archive manifest members"
    ):
        data = expect_mapping(entry, "handoff archive manifest member")
        # A folder is listed with a trailing slash.
        path = expect_scalar(data, "path", str, fallback="").rstrip("/")
        if not path or path in files or path in folders:
            raise ValueError(
                Declared(
                    "handoff archive manifest members must have unique non-empty paths",
                    RETURNED_RUN_FOLDER,
                ).refusal(found_text(path))
            )
        member_type = expect_scalar(data, "type", str)
        if member_type == "file":
            files[path] = FileHash(
                expect_int(data.get("bytes"), f"archive manifest {path!r} bytes"),
                expect_scalar(data, "sha256", str),
            )
        elif member_type == "directory":
            folders.add(path)
        else:
            raise ValueError(
                Declared(
                    f"handoff archive manifest member {path} type is invalid",
                    RETURNED_RUN_FOLDER,
                ).refusal(found_text(member_type, "file or directory"))
            )
    return _ManifestMembers(files, folders)


def _validate_manifest_inputs(
    file_members: dict[str, FileHash],
    handoff_metadata: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    """Require each sealed input hash to identify an exact regular archive member."""
    manifest_input_hashes = extract_hash_map(
        expect_list(manifest.get("input_hashes"), "archive manifest input_hashes")
    )
    handoff_input_hashes = extract_hash_map(
        expect_list(handoff_metadata.get("hashes"), "handoff metadata hashes")
    )
    for path, expected in handoff_input_hashes.items():
        if manifest_input_hashes.get(path) != expected:
            raise ValueError(
                Declared(
                    f"archive manifest input hash mismatch for {path}",
                    RETURNED_RUN_FOLDER,
                ).refusal(found_text(manifest_input_hashes.get(path), expected))
            )
        if file_members.get(path) != expected:
            raise ValueError(
                Declared("archive manifest", RETURNED_RUN_FOLDER).refusal(
                    f"must declare input {path} as an exact regular file"
                )
            )
