"""Check a handoff package another computer prepared, without writing a file and without Palace.

``check_handoff_package`` reads the archive in memory and holds every record in it against the others: the
resource record names the archive's bytes, the archive holds exactly what its manifest lists, the handoff id is
the hash of the sealed inputs, and the config, the index map and the mesh manifest describe one model.  Most of
these are the checks a returned run folder passes (``results``), made on the archive instead of a folder; what
only a package needs is here: that nobody ran it, that this SCGSim reads its records, and that ``config.json``
names no file outside the run folder.

Nothing of the package is executed, and none of its settings is used: ``HandoffPackage.prepare_handoff`` takes
the caller's.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from typing import Any

from scgsim.contracts.palace_convergence import (
    PLAN_SCHEMA,
    PLAN_SCHEMA_VERSION,
    ConvergencePlan,
)
from scgsim.contracts.palace_run_folder import (
    ARCHIVE_MANIFEST,
    CONFIG,
    CONFIG_SCHEMA,
    CONVERGENCE_DECISION,
    CONVERGENCE_PLAN,
    EXPECTED_PALACE,
    FIELD_MANIFEST,
    GEOMETRY_DIR,
    HANDOFF_METADATA,
    INDEX_MAP,
    INDEX_MAP_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION,
    MATERIAL_RESOLUTION,
    MESH_DIR,
    MESH_MANIFEST,
    NODE_CHECK_RECORD,
    NUMERICAL_CONTROLS,
    OUTPUT_DIR,
    PORT_INFORMATION,
    RESOURCE_RECORD,
    RETURNED_RECEIPT,
    REUSED_MESH_RECORD,
    REUSED_MESH_SCHEMA,
    RUN_METADATA,
    RUN_RECORD_SCHEMA_VERSION,
    RUNTIME_COMPATIBILITY,
    SEALED_WHEN_PRESENT,
    SOURCE_HANDOFF_RECORD,
    SURFACE_EPR_CORRECTION,
    mesh_input,
    palace_problem,
    route_provenance,
    sealed_inputs,
    solver_log,
)
from scgsim.contracts.sgb_sidecar import SIDECAR_SCHEMA
from scgsim.palace.mesh.summary import recorded_mesh_summary
from scgsim.palace.results.artifacts import (
    FileHash,
    expect_list,
    expect_mapping,
    expect_scalar,
    extract_hash_map,
)
from scgsim.palace.results.convergence import passes_allowed
from scgsim.palace.results.index_contract import (
    RouteConsistency,
    validate_config_index_correspondence,
    validate_config_problem,
)
from scgsim.palace.results.provenance_contract import (
    recorded_archive,
    validate_archive_content,
    validate_archive_hash,
    validate_execution_identity,
    validate_handoff_id,
    validate_hashes,
    validate_metadata_headers,
    validate_resource_identity,
    validate_scalar_identity,
)
from scgsim.palace.results.tables import count_index_entries
from scgsim.palace.run.archive import (
    ArchiveContent,
    read_archive,
)
from scgsim.palace.run.handoff import mesh_route
from scgsim.refusal import Declared, found_text
from scgsim.semantics.surface_correction_seal import (
    SEALED_SURFACE_CORRECTION_SCHEMA,
    SealedSurfaceCorrection,
)

from .config_paths import require_own_paths
from .package import HandoffPackage, RequestedExecution
from .run_folder import PackageFiles

WHERE_PACKAGE = "the handoff package: ask whoever prepared it for the archive and the resource record again"
"""Where a refused package is set right: nobody edits one."""

_REQUIRED_RECORDS = (
    HANDOFF_METADATA,
    RUN_METADATA,
    ARCHIVE_MANIFEST,
    MESH_MANIFEST,
    INDEX_MAP,
    CONFIG,
)
_ROUTE_PROVENANCES = (route_provenance("A"), route_provenance("B"))
_READ_RECORDS = (*_REQUIRED_RECORDS, *_ROUTE_PROVENANCES, *SEALED_WHEN_PRESENT)
_CARRIED_RECORDS = {
    MESH_MANIFEST,
    *_ROUTE_PROVENANCES,
    REUSED_MESH_RECORD,
    INDEX_MAP,
    MATERIAL_RESOLUTION,
    PORT_INFORMATION,
    NUMERICAL_CONTROLS,
    CONVERGENCE_PLAN,
    SURFACE_EPR_CORRECTION,
}
"""The records under ``metadata/`` the new run folder gets.  It is a list of what SCGSim's mesh and config stages
write, not of what to leave out: Python would import any other ``.py`` file beside the scripts there."""
_RUN_OUTPUTS = {
    RETURNED_RECEIPT,
    RUNTIME_COMPATIBILITY,
    CONVERGENCE_DECISION,
    NODE_CHECK_RECORD,
    FIELD_MANIFEST,
}


def check_handoff_package(
    archive: str | Path, resource_record: str | Path, *, expected_handoff_id: str
) -> HandoffPackage:
    """Check a handoff package another computer prepared, and return what it holds and asks for.

    ``archive`` is the ``.tar.gz`` that ``prepare_handoff()`` wrote beside the run folder and ``resource_record``
    the ``metadata/palace_resource_record.json`` it wrote inside; either file may have another name now.
    ``expected_handoff_id`` is the handoff id you were given apart from the two files.  Nothing is written, and
    neither Palace nor Gmsh is needed.

    ``HandoffPackage.prepare_handoff(...)`` then prepares the run folder for this computer.

    Raises:
        FileNotFoundError: one of the two files is not there.
        ValueError, TypeError: the package is not the one expected, is incomplete, changed or already run, holds
            a link or a path outside its run folder, or has records this SCGSim does not read.
    """
    if not isinstance(expected_handoff_id, str) or not expected_handoff_id:
        raise ValueError(
            Declared(
                "expected_handoff_id", "the call to check_handoff_package"
            ).refusal(
                f"must be the handoff_id that prepare_handoff() returned; {found_text(expected_handoff_id)}"
            )
        )
    archive = Path(archive).expanduser().resolve()
    resource_record = Path(resource_record).expanduser().resolve()
    try:
        return _checked_package(archive, resource_record, expected_handoff_id)
    except (TypeError, ValueError) as error:
        error.add_note(
            f"Handoff package {archive} with resource record {resource_record}, expected handoff "
            f"{expected_handoff_id!r}. Nothing was written."
        )
        raise


@dataclass(frozen=True)
class _PackageRecords:
    """The archive's content and the JSON records in it, with the resource record that came beside it."""

    content: ArchiveContent
    resource: dict[str, Any]
    records: Mapping[str, dict[str, Any]]

    def __getitem__(self, path: str) -> dict[str, Any]:
        """The record at ``path``, which the package must hold."""
        if path not in self.records:
            raise ValueError(
                Declared("handoff package", WHERE_PACKAGE).refusal(f"holds no {path}")
            )
        return self.records[path]

    def get(self, path: str) -> dict[str, Any] | None:
        """The record at ``path``, None when the package holds none."""
        return self.records.get(path)

    def file(self, path: str) -> FileHash:
        """The size and SHA-256 of a file of the run folder, as every check of ``results`` looks files up."""
        found = self.content.files.get(path)
        return FileHash(None, None) if found is None else FileHash(*found)


def _checked_package(
    archive: Path, resource_record: Path, expected_handoff_id: str
) -> HandoffPackage:
    """Read the two files once and check them, the archive's bytes before anything in it is read."""
    record_bytes = resource_record.read_bytes()
    resource = _json_object(record_bytes, RESOURCE_RECORD)
    with archive.open("rb") as handle:
        archive_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
        try:
            _require_not_run(resource, "resource record", "not_submitted")
            validate_archive_hash(resource, archive_sha256, archive.name)
            package = _read_package(read_archive(handle, _READ_RECORDS), resource)
            _check_state(package)
            _check_versions(package)
            mesh = _check_identity(package, expected_handoff_id)
            _check_model(package, mesh)
            return _handoff_package(
                package,
                archive=archive,
                archive_sha256=archive_sha256,
                resource_record=resource_record,
                resource_record_sha256=hashlib.sha256(record_bytes).hexdigest(),
                mesh=mesh,
            )
        except (AttributeError, IndexError, KeyError) as error:
            # A check that reads a nested field meets another shape than SCGSim writes there.
            raise ValueError(
                Declared("handoff package", WHERE_PACKAGE).refusal(
                    f"has a record SCGSim did not write: {type(error).__name__} {error}"
                )
            ) from error


def _json_object(data: bytes, path: str) -> dict[str, Any]:
    """The JSON object in ``data``; a key given twice is refused, since readers differ on which one counts."""

    def once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        found = dict(pairs)
        if len(found) != len(pairs):
            raise ValueError("a key is given twice")
        return found

    try:
        record = json.loads(data.decode("utf-8"), object_pairs_hook=once)
    except (ValueError, RecursionError) as error:
        raise ValueError(
            Declared(path, WHERE_PACKAGE).refusal(f"is not readable JSON ({error})")
        ) from error
    return expect_mapping(record, path)


def _read_package(content: ArchiveContent, resource: dict[str, Any]) -> _PackageRecords:
    """The archive's content with each of its known records parsed."""
    return _PackageRecords(
        content,
        resource,
        {path: _json_object(data, path) for path, data in content.texts.items()},
    )


def _check_state(package: _PackageRecords) -> None:
    """The package is as ``prepare_handoff()`` left it: not run, and not itself made from another package."""
    _require_not_run(package[HANDOFF_METADATA], "handoff metadata", "prepared")
    _require_not_run(package[RUN_METADATA], "run metadata", "not_run")
    outputs = [
        path
        for path in package.content.files
        if path in _RUN_OUTPUTS
        or path.startswith(f"{OUTPUT_DIR}/")
        or fnmatchcase(path, solver_log("*"))
    ]
    if outputs:
        raise _already_run(f"it holds {min(outputs)}")
    if SOURCE_HANDOFF_RECORD in package.content.files:
        raise ValueError(
            Declared("handoff package", WHERE_PACKAGE).refusal(
                f"was itself prepared from another handoff package ({SOURCE_HANDOFF_RECORD}); submit that "
                "original package instead"
            )
        )


def _require_not_run(record: dict[str, Any], label: str, status: str) -> None:
    """The record's status is the one a handoff nobody has run has."""
    if record.get("status") != status:
        raise _already_run(f"the {label} says {record.get('status')!r}, not {status!r}")


def _already_run(why: str) -> ValueError:
    """The refusal of a package that has been run."""
    return ValueError(
        Declared("handoff package", WHERE_PACKAGE).refusal(
            f"has already been run ({why}); only a package as prepare_handoff() left it is taken"
        )
    )


def _check_versions(package: _PackageRecords) -> None:
    """Every record is of the contract version this SCGSim reads; the refusal says what to prepare it again with."""
    handoff = package[HANDOFF_METADATA]
    mesh_source = expect_mapping(
        package[MESH_MANIFEST].get("source"), f"{MESH_MANIFEST} source"
    )
    declared: list[tuple[str, object, object]] = [
        *(
            (label, record.get("schema_version"), RUN_RECORD_SCHEMA_VERSION)
            for label, record in (
                (RESOURCE_RECORD, package.resource),
                (HANDOFF_METADATA, handoff),
                (RUN_METADATA, package[RUN_METADATA]),
                (ARCHIVE_MANIFEST, package[ARCHIVE_MANIFEST]),
            )
        ),
        (
            MESH_MANIFEST,
            package[MESH_MANIFEST].get("schema_version"),
            MANIFEST_SCHEMA_VERSION,
        ),
        ("geometry sidecar", mesh_source.get("sidecar_schema"), SIDECAR_SCHEMA),
        (INDEX_MAP, package[INDEX_MAP].get("schema_version"), INDEX_MAP_SCHEMA_VERSION),
        (
            CONFIG,
            expect_mapping(
                handoff.get("palace_identity"), "handoff palace_identity"
            ).get("config_schema"),
            CONFIG_SCHEMA,
        ),
    ]
    if (plan := package.get(CONVERGENCE_PLAN)) is not None:
        declared.append(
            (
                CONVERGENCE_PLAN,
                (plan.get("schema"), plan.get("schema_version")),
                (PLAN_SCHEMA, PLAN_SCHEMA_VERSION),
            )
        )
    if (correction := package.get(SURFACE_EPR_CORRECTION)) is not None:
        declared.append(
            (
                SURFACE_EPR_CORRECTION,
                correction.get("schema_version"),
                SEALED_SURFACE_CORRECTION_SCHEMA,
            )
        )
    if (reused := package.get(REUSED_MESH_RECORD)) is not None:
        declared.append((REUSED_MESH_RECORD, reused.get("schema"), REUSED_MESH_SCHEMA))
    # repr tells 1 from True and from 1.0.
    if other := [row for row in declared if repr(row[1]) != repr(row[2])]:
        record, found, expected = other[0]
        raise ValueError(
            Declared(f"the format of {record}", WHERE_PACKAGE).refusal(
                f"is not the one SCGSim {version('scgsim')} on this computer reads "
                f"({found_text(found, expected)}); the package was prepared with SCGSim "
                f"{_prepared_with(handoff)}. Prepare it again with SCGSim {version('scgsim')}"
            )
        )


def _prepared_with(handoff: dict[str, Any]) -> str:
    """The SCGSim version that prepared the package."""
    revisions = expect_mapping(
        handoff.get("source_revisions"), "handoff source_revisions"
    )
    found = expect_scalar(revisions, "scgsim", str, fallback="")
    if not found:
        raise ValueError(
            Declared("handoff source_revisions", WHERE_PACKAGE).refusal(
                "do not say which SCGSim prepared the package"
            )
        )
    return found


def _check_identity(package: _PackageRecords, expected_handoff_id: str) -> str:
    """The records name one handoff, the expected one, and the archive holds the files they hash.

    Returns the mesh input, which the reused-mesh record names when there is one.
    """
    handoff, run = package[HANDOFF_METADATA], package[RUN_METADATA]
    reused = package.get(REUSED_MESH_RECORD)
    mesh = mesh_input(reused)
    validate_metadata_headers(handoff, package.resource, run)
    archive_path = expect_scalar(recorded_archive(package.resource), "path", str)
    validate_archive_content(
        package.content,
        package[ARCHIVE_MANIFEST],
        package.resource,
        handoff,
        folder=PurePosixPath(archive_path).name.removesuffix(".tar.gz"),
        mesh=mesh,
    )
    validate_scalar_identity(handoff, run)
    validate_execution_identity(package.file, handoff)
    validate_handoff_id(handoff, expected_handoff_id)
    validate_resource_identity(package.resource, handoff)
    validate_hashes(package.file, handoff, "handoff", mesh=mesh)
    validate_hashes(package.file, run, "run", mesh=mesh)
    _check_sealed(package, mesh)
    if reused is not None and reused["mesh"].get("sha256") != package.file(mesh).sha256:
        raise ValueError(
            Declared(REUSED_MESH_RECORD, WHERE_PACKAGE).refusal(
                f"names a mesh {mesh} with another SHA-256 than the one in the package"
            )
        )
    return mesh


def _check_sealed(package: _PackageRecords, mesh: str) -> None:
    """The handoff id covers every input it must and nothing else.

    A convergence plan or correction record that is in the archive but was not sealed would change the new run
    without being part of the id the package was approved by.
    """
    expected = {
        *sealed_inputs(mesh),
        *(path for path in SEALED_WHEN_PRESENT if path in package.content.files),
    }
    sealed = extract_hash_map(
        expect_list(package[HANDOFF_METADATA].get("hashes"), "handoff metadata hashes")
    ).keys()
    if sealed != expected:
        raise ValueError(
            Declared("the inputs the handoff id covers", WHERE_PACKAGE).refusal(
                found_text(sorted(sealed), sorted(expected))
            )
        )


def _check_model(package: _PackageRecords, mesh: str) -> None:
    """The mesh, the index map, the config and the declared records describe one model of one problem."""
    handoff, config = package[HANDOFF_METADATA], package[CONFIG]
    index_map, manifest = package[INDEX_MAP], package[MESH_MANIFEST]
    problem = palace_problem(handoff.get("problem")).name
    # The new handoff reads the route from these two records, so they must say what this handoff says.
    route = mesh_route(
        package[route_provenance(expect_scalar(handoff, "route", str))], manifest
    ).route
    index_counts = count_index_entries(index_map)
    RouteConsistency(
        route,
        package[RUN_METADATA],
        handoff,
        manifest,
        index_map,
        index_counts,
        problem,
    ).validate()
    validate_config_problem(config, problem, mesh=mesh)
    require_own_paths(config, mesh=mesh)
    validate_config_index_correspondence(config, index_map, index_counts, problem)
    plan = _convergence_plan(package)
    if plan is not None and plan.problem != problem:
        raise ValueError(
            Declared(CONVERGENCE_PLAN, WHERE_PACKAGE).refusal(
                f"is a plan for {plan.problem}, and the package is {problem}"
            )
        )
    if (correction := package.get(SURFACE_EPR_CORRECTION)) is not None:
        SealedSurfaceCorrection.from_payload(correction)


def _convergence_plan(package: _PackageRecords) -> ConvergencePlan | None:
    """The convergence the package declares, None when it declares none."""
    payload = package.get(CONVERGENCE_PLAN)
    return None if payload is None else ConvergencePlan.from_payload(payload)


def _handoff_package(  # noqa: PLR0913 -- the two files, each with its hash, and what they hold
    package: _PackageRecords,
    *,
    archive: Path,
    archive_sha256: str,
    resource_record: Path,
    resource_record_sha256: str,
    mesh: str,
) -> HandoffPackage:
    """What the checked package holds and asks for."""
    handoff, config = package[HANDOFF_METADATA], package[CONFIG]
    problem = handoff["problem"]
    summary = recorded_mesh_summary(
        package[MESH_MANIFEST], handoff=handoff, config=config, problem=problem
    )
    statistics = (summary["meshing"] or {}).get("statistics", {})
    files = package.content.files
    carried = {
        path: files[path]
        for path in sorted(files)
        if path in {CONFIG, mesh}
        or path in _CARRIED_RECORDS
        or path.startswith((f"{GEOMETRY_DIR}/", f"{MESH_DIR}/"))
    }
    return HandoffPackage(
        archive=archive,
        archive_sha256=archive_sha256,
        resource_record=resource_record,
        resource_record_sha256=resource_record_sha256,
        handoff_id=handoff["handoff_id"],
        scgsim_version=_prepared_with(handoff),
        problem=problem,
        route=handoff["route"],
        mesh_nodes=statistics.get("node_count"),
        mesh_elements=statistics.get("element_count"),
        finite_element_order=summary["finite_element_order"],
        passes_allowed=passes_allowed(config),
        convergence=_convergence_plan(package),
        requested=RequestedExecution(
            profile=handoff["profile"],
            executable=handoff["command"]["executable_identity"],
            resources=handoff["requested_resources"],
            setup_commands=tuple(handoff["setup_commands"]),
            petsc_options=tuple(handoff["petsc_options"]),
            node_check=handoff.get("node_check"),
            expected_palace=handoff.get(EXPECTED_PALACE),
        ),
        files_not_carried=tuple(sorted(files.keys() - carried.keys())),
        files=PackageFiles(
            archive=archive,
            archive_sha256=archive_sha256,
            folder=package.content.folder,
            carried=carried,
        ),
    )


__all__ = ["check_handoff_package"]
