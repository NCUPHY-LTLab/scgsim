"""Check what a handoff declares about Palace and what its config dry-run observed.

``palace_identity`` in the handoff states how the solver is identified and that the config must pass a native
dry-run before the solve; the runtime-compatibility record holds what that dry-run observed."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    RUNTIME_COMPATIBILITY,
    RUNTIME_COMPATIBILITY_SCHEMA,
    sha256,
)
from scgsim.palace.results.artifacts import expect_mapping, expect_scalar
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared, found_text


def validate_palace_identity(payload: Mapping[str, Any]) -> None:
    """Validate solver provenance without introducing version-based eligibility policy."""
    if not payload:
        raise ValueError(
            Declared(
                "palace_identity must be a non-empty mapping", RETURNED_RUN_FOLDER
            ).refusal(found_text(payload))
        )
    expect_scalar(payload, "config_schema", str)
    probe = payload.get("config_compatibility_probe")
    if probe is None:
        expect_scalar(payload, "runtime", str)
        return
    if probe != "native_dry_run":
        raise ValueError(
            Declared(
                "palace_identity config compatibility probe is invalid",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(probe, "native_dry_run"))
        )
    semantics = payload.get("config_compatibility_semantics")
    if semantics != "required_before_solve":
        raise ValueError(
            Declared(
                "palace_identity must require config compatibility before solving",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(semantics, "required_before_solve"))
        )
    semantics = payload.get("runtime_identity_semantics")
    if semantics != "observed_provenance_only":
        raise ValueError(
            Declared(
                "palace_identity must treat runtime identity as observed provenance only",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(semantics, "observed_provenance_only"))
        )
    if (
        payload.get("runtime") is not None
        or payload.get("runtime_git_commit") is not None
    ):
        raise ValueError(
            Declared(
                "palace_identity must not declare a runtime version or Git eligibility Gate",
                RETURNED_RUN_FOLDER,
            ).refusal(
                found_text(
                    {
                        "runtime": payload.get("runtime"),
                        "runtime_git_commit": payload.get("runtime_git_commit"),
                    }
                )
            )
        )


def validate_runtime_compatibility(
    payload: Mapping[str, Any], palace_identity: Mapping[str, Any], *, root: Path
) -> None:
    """Bind successful native dry-run observations to the exact sealed config bytes."""
    _validate_dry_run(payload, palace_identity, root)
    binaries = _observed_binaries(payload)
    _validate_probe_command_record(payload, binaries)


def _validate_dry_run(
    payload: Mapping[str, Any], palace_identity: Mapping[str, Any], root: Path
) -> None:
    """The record has the current schema, names the sealed config bytes, and says Palace accepted them."""
    if payload.get("schema") != RUNTIME_COMPATIBILITY_SCHEMA:
        raise ValueError(
            Declared(
                f"Palace runtime compatibility schema in {RUNTIME_COMPATIBILITY} is invalid",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(payload.get("schema"), RUNTIME_COMPATIBILITY_SCHEMA))
        )
    config = expect_mapping(payload.get("config"), "runtime compatibility config")
    expected_config = {
        "path": CONFIG,
        "bytes": (root / CONFIG).stat().st_size,
        "sha256": sha256(root / CONFIG),
        "declared_schema": expect_scalar(palace_identity, "config_schema", str),
    }
    if config != expected_config:
        raise ValueError(
            Declared(
                "Palace runtime compatibility probe does not bind the sealed config",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(config, expected_config))
        )
    compatibility = expect_mapping(
        payload.get("compatibility"), "runtime compatibility result"
    )
    if compatibility != {
        "method": "native_dry_run",
        "probe_exit_code": 0,
        "verified": True,
    }:
        raise ValueError(
            Declared(
                "Palace did not accept the sealed config during dry-run; read the dry-run log in "
                f"{RUNTIME_COMPATIBILITY}",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(compatibility))
        )


class _ObservedBinaries(NamedTuple):
    """The binaries a runtime record identifies: the configured binary, and the one a wrapper announced."""

    configured: str | None
    announced: str | None


def _observed_binaries(payload: Mapping[str, Any]) -> _ObservedBinaries:
    """The observed Palace version, the executable's SHA-256, and each binary as a basename with its SHA-256.

    ``executable_sha256`` and the ``announced_binary_*`` pair are absent from a record written before SCGSim
    recorded them; absent reads as null.
    """
    observed = expect_mapping(
        payload.get("observed_identity"), "runtime observed identity"
    )
    _validate_observed_version(observed)
    executable_sha256 = observed.get("executable_sha256")
    if executable_sha256 is not None and not _is_sha256(executable_sha256):
        raise ValueError(
            Declared(
                "Palace runtime executable SHA-256 is not 64 hex digits",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(executable_sha256))
        )
    return _ObservedBinaries(
        configured=_binary_identity(observed, "runtime_binary"),
        announced=_binary_identity(observed, "announced_binary"),
    )


def check_observed_digests(payload: Mapping[str, Any]) -> None:
    """Refuse a digest of the Palace found that is no SHA-256, in a record whose probe may not have passed."""
    observed = expect_mapping(
        payload.get("observed_identity"), "runtime observed identity"
    )
    for name in (
        "executable_sha256",
        "runtime_binary_sha256",
        "announced_binary_sha256",
    ):
        digest = observed.get(name)
        if digest is not None and not _is_sha256(digest):
            raise ValueError(
                Declared(
                    f"{name} of {RUNTIME_COMPATIBILITY} is not 64 hex digits",
                    RETURNED_RUN_FOLDER,
                ).refusal(found_text(digest))
            )


def _binary_identity(observed: Mapping[str, Any], prefix: str) -> str | None:
    """One binary of the record: ``<prefix>_identity``, a basename, and ``<prefix>_sha256``, both or neither."""
    identity = observed.get(f"{prefix}_identity")
    digest = observed.get(f"{prefix}_sha256")
    if (identity is None) != (digest is None):
        raise ValueError(
            Declared(
                f"Palace {prefix} provenance must be complete or absent",
                RETURNED_RUN_FOLDER,
            ).refusal(
                found_text({f"{prefix}_identity": identity, f"{prefix}_sha256": digest})
            )
        )
    if identity is None:
        return None
    if not isinstance(identity, str) or not identity or Path(identity).name != identity:
        raise ValueError(
            Declared(
                f"Palace {prefix} identity must be a basename", RETURNED_RUN_FOLDER
            ).refusal(found_text(identity))
        )
    if not _is_sha256(digest):
        raise ValueError(
            Declared(
                f"Palace {prefix} SHA-256 is not 64 hex digits", RETURNED_RUN_FOLDER
            ).refusal(found_text(digest))
        )
    return identity


def _is_sha256(value: Any) -> bool:
    """Whether ``value`` is a SHA-256 as the recorder writes it: 64 lowercase hex digits."""
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _validate_probe_command_record(
    payload: Mapping[str, Any], binaries: _ObservedBinaries
) -> None:
    """The probe's command: a known style, a basename executable, and each binary only for its style.

    The configured binary is recorded only for ``command_style`` ``binary``, and an announced binary only for a
    wrapper, whose announcement is the only statement of what it runs.
    """
    command = expect_mapping(payload.get("command"), "runtime compatibility command")
    if command.get("command_style") not in {"binary", "wrapper"}:
        raise ValueError(
            Declared(
                "Palace runtime compatibility command style is invalid",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(command.get("command_style"), "binary or wrapper"))
        )
    executable_identity = expect_scalar(command, "executable_identity", str)
    if Path(executable_identity).name != executable_identity:
        raise ValueError(
            Declared(
                "Palace runtime executable must be a basename", RETURNED_RUN_FOLDER
            ).refusal(found_text(executable_identity))
        )
    if binaries.configured is not None and command.get("command_style") != "binary":
        raise ValueError(
            Declared(
                "Palace runtime binary SHA may describe only the configured binary",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(command.get("command_style"), "binary"))
        )
    if binaries.announced is not None and command.get("command_style") != "wrapper":
        raise ValueError(
            Declared(
                "Palace announced binary may describe only a wrapper's binary",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(command.get("command_style"), "wrapper"))
        )


def _validate_observed_version(observed: Any) -> None:
    """Validate optional native version observations without making them an execution Gate."""
    native_git_tag = observed.get("native_git_tag")
    if native_git_tag is not None and (
        not isinstance(native_git_tag, str) or not native_git_tag
    ):
        raise ValueError(
            Declared(
                "Palace observed native GitTag must be a non-empty string",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(native_git_tag))
        )
    native_schema_version = observed.get("native_schema_version")
    if native_schema_version is not None and (
        not isinstance(native_schema_version, str) or not native_schema_version
    ):
        raise ValueError(
            Declared(
                "Palace observed native schema version must be non-empty text or null",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(native_schema_version))
        )
    version_probe_exit_code = observed.get("version_probe_exit_code")
    if version_probe_exit_code is not None and (
        isinstance(version_probe_exit_code, bool)
        or not isinstance(version_probe_exit_code, int)
    ):
        raise ValueError(
            Declared(
                "Palace version probe exit code must be an integer or null",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(version_probe_exit_code))
        )
