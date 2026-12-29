"""What an input package holds: the exact files of each problem and route, and the record that lists them.

A package holds data only.  Its files are named here one by one, never by a folder or a pattern, and each is
there because Palace, the handoff or the reading of a result reads it, because the check compares the others with
it, or because it is the record the config stage keeps of its materials, ports and numerical controls.  The layout,
the geometry files, the reports and the logs of the run folder stay where it was meshed.

``input_package.json`` (``PackageRecord``) names the problem, the route, the SCGSim that wrote the package, the
model summary (``summary``) and every other file with its size and SHA-256.  It has one form, the canonical JSON of
its content, and the input id is the SHA-256 of its bytes.
"""

from __future__ import annotations

import re
from typing import Any, TypedDict

from scgsim.contracts.palace_reused_mesh import REUSED_MESH_SOURCES
from scgsim.contracts.palace_run_folder import (
    CONFIG,
    CONFIG_SCHEMA,
    CONVERGENCE_PLAN,
    DRIVEN,
    EIGENMODE,
    ELECTROSTATIC,
    INDEX_MAP,
    MATERIAL_RESOLUTION,
    MESH,
    MESH_INPUTS,
    MESH_MANIFEST,
    NUMERICAL_CONTROLS,
    PORT_INFORMATION,
    PROBLEMS,
    REUSED_MESH_RECORD,
    SURFACE_EPR_CORRECTION,
    ProblemName,
    canonical_sha256,
    geometry_sidecar,
    route_provenance,
)
from scgsim.refusal import found_text

from .problems import Problems
from .summary import ConvergenceSummary

PACKAGE_RECORD = "input_package.json"
PACKAGE_SCHEMA = "scgsim.palace.input-package.v1"

_ALWAYS = (CONFIG, MESH_MANIFEST, INDEX_MAP, MATERIAL_RESOLUTION, NUMERICAL_CONTROLS)
_VERSION = re.compile(r"[0-9]{1,6}\.[0-9]{1,6}\.[0-9]{1,6}[a-z0-9.+]{0,64}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class PackagedFile(TypedDict):
    """One file of a package: its path in the run folder, its size and its SHA-256."""

    path: str
    bytes: int
    sha256: str


class PackageRecord(TypedDict):
    """The content of ``input_package.json``; ``files`` lists every other file, sorted by path.

    ``size`` holds the fields of an ``InputPackageSize``, and ``convergence`` is None when none is declared.
    """

    schema: str
    problem: ProblemName
    route: str
    scgsim_version: str
    config_schema: str
    size: dict[str, int | None]
    convergence: ConvergenceSummary | None
    files: list[PackagedFile]


def package_id(record: PackageRecord) -> str:
    """The input id: the SHA-256 of the record's file, which covers every file it lists."""
    return canonical_sha256(record)


def required_files(problem: str, route: str) -> set[str]:
    """The files every package of ``problem`` on ``route`` holds, besides its mesh.

    The geometry sidecar is what the check compares the other records with (``geometry_records``).  An
    Electrostatic result reads its Surface-EPR conductors from it, and ``reuse_mesh()`` the groups of a
    returned mesh.
    """
    files = {*_ALWAYS, route_provenance(route), geometry_sidecar(route)}
    if problem in {EIGENMODE.name, DRIVEN.name}:
        files.add(PORT_INFORMATION)
    return files


def optional_files(problem: str) -> set[str]:
    """The records a package of ``problem`` holds only when the simulation set what they record."""
    files = {CONVERGENCE_PLAN}
    if problem == ELECTROSTATIC.name:
        files.add(SURFACE_EPR_CORRECTION)
    if problem in REUSED_MESH_SOURCES:
        files.add(REUSED_MESH_RECORD)
    return files


def note_other_files(record: PackageRecord, problems: Problems) -> None:
    """Note each file ``record`` lists that such a package may not hold, and each it must list and does not."""
    problem, route = record["problem"], record["route"]
    required = required_files(problem, route)
    may_hold = required | optional_files(problem) | set(MESH_INPUTS)
    listed = {file["path"] for file in record["files"]}
    for path in sorted(listed - may_hold):
        problems.add(
            path,
            "unexpected_file",
            f"is not a file an input package may hold (problem {problem}, Route {route})",
        )
    meshes = sorted(listed & set(MESH_INPUTS))
    for path in sorted(required - listed) + ([] if meshes else [MESH]):
        problems.add(path, "missing_file", f"is not listed in {PACKAGE_RECORD}")
    if len(meshes) > 1:
        problems.add(
            f"{PACKAGE_RECORD}#/files",
            "inconsistent_records",
            f"lists {len(meshes)} meshes, and only one can be solved",
            ids=meshes,
        )


def package_record(payload: dict[str, Any], problems: Problems) -> PackageRecord:
    """``payload`` once each field but the summary has its one strict form, so it can be shown or copied.

    The summary is compared with the package's files instead.

    A record of another schema, or with a field of another form, stops the check: the files are read by it.
    """
    if payload.get("schema") != PACKAGE_SCHEMA:
        problems.stop(
            f"{PACKAGE_RECORD}#/schema",
            "unsupported_version",
            f"the installed SCGSim reads only this schema: {found_text(payload.get('schema'), PACKAGE_SCHEMA)}",
        )
    fields = PackageRecord.__required_keys__
    if payload.keys() != fields:
        problems.stop(
            PACKAGE_RECORD,
            "invalid_record",
            f"must have exactly its fields: {found_text(sorted(payload), sorted(fields))}",
        )
    if payload["config_schema"] != CONFIG_SCHEMA:
        problems.stop(
            f"{PACKAGE_RECORD}#/config_schema",
            "unsupported_version",
            "the installed SCGSim runs configs of one Palace schema: "
            + found_text(payload["config_schema"], CONFIG_SCHEMA),
        )
    forms = {
        "problem": (payload["problem"] in tuple(PROBLEMS), f"one of {tuple(PROBLEMS)}"),
        "route": (payload["route"] in ("A", "B"), "'A' or 'B'"),
        "scgsim_version": (
            is_version(payload["scgsim_version"]),
            "a version number",
        ),
        "files": (
            _are_packaged_files(payload["files"]),
            "the path, bytes and sha256 of each file, once and sorted by path",
        ),
    }
    for field, (holds, form) in forms.items():
        if not holds:
            problems.add(
                f"{PACKAGE_RECORD}#/{field}",
                "invalid_record",
                f"must be {form}; {found_text(payload[field])}",
            )
    problems.refuse_any()
    return PackageRecord(**payload)


def is_sha256(value: object) -> bool:
    """Whether ``value`` is a SHA-256 as SCGSim writes one: 64 lowercase hex digits."""
    return _matches(_SHA256, value)


def is_version(value: object) -> bool:
    """Whether ``value`` is the version of an SCGSim."""
    return _matches(_VERSION, value)


def _are_packaged_files(value: object) -> bool:
    if not isinstance(value, list) or not all(map(_is_packaged_file, value)):
        return False
    paths = [file["path"] for file in value]
    return paths == sorted(set(paths))


def _is_packaged_file(value: object) -> bool:
    return (
        isinstance(value, dict)
        and value.keys() == PackagedFile.__required_keys__
        and isinstance(value["path"], str)
        and type(value["bytes"]) is int
        and value["bytes"] >= 0
        and is_sha256(value["sha256"])
    )


def _matches(pattern: re.Pattern[str], value: object) -> bool:
    return isinstance(value, str) and pattern.fullmatch(value) is not None


__all__ = [
    "PACKAGE_RECORD",
    "PACKAGE_SCHEMA",
    "PackageRecord",
    "PackagedFile",
    "is_sha256",
    "is_version",
    "note_other_files",
    "optional_files",
    "package_id",
    "package_record",
    "required_files",
]
