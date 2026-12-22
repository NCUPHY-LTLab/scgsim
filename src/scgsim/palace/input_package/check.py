"""Check an input package someone sent, without writing a file and without Palace or Gmsh.

``check_input_package`` reads the archive once.  Its files must be exactly the ones its record lists and its
problem and route allow (``contents``), each with the listed size and SHA-256, and the record must have the
expected id.  Then the content: every record is JSON of a version this SCGSim reads, the mesh is one
(``mesh_file``), and ``config.json`` names no file but the run folder's own (``config_values``).  Last, the records
must describe one model of one problem, by the checks a returned run folder passes (``results``), so that a package
which passes is not refused when its result is read, and the model summary must be the one of these files
(``summary``).  ``geometry_records`` compares the geometry sidecar with the records made from it.

Every problem found is noted, and all are raised together as one ``InputPackageError``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_convergence import (
    PLAN_SCHEMA,
    PLAN_SCHEMA_VERSION,
)
from scgsim.contracts.palace_run_folder import (
    CONFIG,
    CONVERGENCE_PLAN,
    INDEX_MAP,
    INDEX_MAP_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION,
    MATERIAL_RESOLUTION,
    MESH,
    MESH_INPUTS,
    MESH_MANIFEST,
    PORT_INFORMATION,
    REUSED_MESH_RECORD,
    REUSED_MESH_SCHEMA,
    SURFACE_EPR_CORRECTION,
    canonical_json,
    geometry_sidecar,
    mesh_input,
    route_provenance,
)
from scgsim.contracts.sgb_sidecar import SIDECAR_SCHEMA
from scgsim.palace.results.index_contract import (
    RouteConsistency,
    validate_config_index_correspondence,
    validate_config_problem,
)
from scgsim.palace.results.surface_correction import require_record_fits_index_map
from scgsim.palace.results.tables import count_index_entries
from scgsim.palace.run.handoff import mesh_route
from scgsim.refusal import Declared, found_text
from scgsim.semantics.surface_correction_seal import (
    SEALED_SURFACE_CORRECTION_SCHEMA,
    SealedSurfaceCorrection,
)

from .archive import (
    RECORDS_LIMIT,
    ArchiveEntry,
    json_object,
    listed_files,
    open_archive,
    read_record,
    too_large,
)
from .config_values import note_config_values
from .contents import (
    PACKAGE_RECORD,
    PackageRecord,
    is_sha256,
    note_other_files,
    optional_files,
    package_id,
    required_files,
)
from .geometry_records import note_geometry_records
from .mesh_file import MeshCounts, mesh_counts
from .package import InputPackage
from .problems import MOST_PROBLEMS, Problems, require_equal
from .summary import (
    InputPackageSize,
    convergence_summary,
    declared_convergence,
    package_size,
)

_WHERE_CALL = "the call to check_input_package"


def check_input_package(
    archive: str | Path, *, expected_input_id: str, max_problems: int = MOST_PROBLEMS
) -> InputPackage:
    """Check an input package someone sent, and return what it holds.

    ``archive`` is the file ``sim.write_input_package()`` wrote, under any name, and ``expected_input_id`` the
    input id you were given apart from it.  Nothing is written and nothing in the package is run; neither Palace
    nor Gmsh is needed.  ``InputPackage.prepare_handoff(...)`` then prepares the run folder for this computer.

    Raises:
        InputPackageError: the package is refused; ``problems`` lists the first ``max_problems`` problems, each
            with its ``path``, ``code``, ``message`` and ``ids``, and ``problem_count`` says how many there are.
        ValueError: ``expected_input_id`` or ``max_problems`` is not one.
        OSError: ``archive`` cannot be opened.
    """
    if not is_sha256(expected_input_id):
        raise ValueError(
            Declared("expected_input_id", _WHERE_CALL).refusal(
                "must be the input_id of the package sim.write_input_package() returned, 64 lowercase hex "
                f"digits; {found_text(expected_input_id)}"
            )
        )
    if type(max_problems) is not int or max_problems < 1:
        raise ValueError(
            Declared("max_problems", _WHERE_CALL).refusal(
                f"must be a positive integer; {found_text(max_problems)}"
            )
        )
    problems = Problems(max_problems)
    try:
        return checked_package(
            Path(archive).expanduser().resolve(), expected_input_id, problems
        )
    except RecursionError:
        problems.stop(
            "", "invalid_json", "a record is nested far deeper than SCGSim writes one"
        )


def checked_package(
    archive: Path, expected_input_id: str, problems: Problems
) -> InputPackage:
    """The package in ``archive``; its ``problems`` are raised together when it has any."""
    with open_archive(archive, problems) as entries:
        record = read_record(entries, problems)
        if (found := package_id(record)) != expected_input_id:
            problems.add(
                "",
                "input_id_mismatch",
                f"has the input id {found}, not the expected {expected_input_id}",
            )
        note_other_files(record, problems)
        records, counts = _read_files(entries, record, problems)
    _note_versions(records, problems)
    meshes = [file["path"] for file in record["files"] if file["path"] in MESH_INPUTS]
    mesh = meshes[0] if meshes else MESH
    if CONFIG in records:
        note_config_values(
            records[CONFIG], record["problem"], mesh=mesh, problems=problems
        )
    # The checks across the records say nothing useful of a package that is not whole.
    problems.refuse_any()
    _note_model(record, records, mesh, problems)
    _note_mesh_records(record, records, mesh, counts, problems)
    problems.refuse_any()
    size = _summarized_size(record, records, mesh, counts, problems)
    problems.refuse_any()
    return InputPackage(
        archive=archive,
        input_id=package_id(record),
        scgsim_version=record["scgsim_version"],
        problem=record["problem"],
        route=record["route"],
        size=size,
        convergence=declared_convergence(records),
    )


def _read_files(
    entries: Iterator[ArchiveEntry], record: PackageRecord, problems: Problems
) -> tuple[dict[str, dict[str, Any]], MeshCounts]:
    """The JSON records of the package by path, and the counts of its mesh, which is read in blocks."""
    known = required_files(record["problem"], record["route"])
    known |= optional_files(record["problem"])
    records: dict[str, dict[str, Any]] = {}
    counts = MeshCounts(
        nodes=None, tetrahedra=0
    )  # A mesh that cannot be counted is a problem.
    # The package's own record is in memory already, so it counts too.
    room = RECORDS_LIMIT - len(canonical_json(record))
    for entry in listed_files(entries, record, problems):
        if entry.name in MESH_INPUTS:
            try:
                counts = mesh_counts(entry.name, entry.blocks)
            except ValueError as error:
                problems.add(entry.name, "not_a_mesh", str(error))
        elif entry.name in known:
            if entry.size > room:
                problems.add(
                    entry.name,
                    "too_large",
                    too_large(RECORDS_LIMIT - room + entry.size),
                )
                continue
            room -= entry.size
            try:
                records[entry.name] = json_object(b"".join(entry.blocks))
            except ValueError as error:
                problems.add(entry.name, "invalid_json", str(error))
    return records, counts


_VERSIONS: dict[str, dict[str, object]] = {
    MESH_MANIFEST: {"schema_version": MANIFEST_SCHEMA_VERSION},
    INDEX_MAP: {"schema_version": INDEX_MAP_SCHEMA_VERSION},
    MATERIAL_RESOLUTION: {"schema_version": 1},
    PORT_INFORMATION: {"schema_version": 1},
    CONVERGENCE_PLAN: {"schema": PLAN_SCHEMA, "schema_version": PLAN_SCHEMA_VERSION},
    SURFACE_EPR_CORRECTION: {"schema_version": SEALED_SURFACE_CORRECTION_SCHEMA},
    REUSED_MESH_RECORD: {"schema": REUSED_MESH_SCHEMA},
    geometry_sidecar("A"): {"schema": SIDECAR_SCHEMA},
    geometry_sidecar("B"): {"schema": SIDECAR_SCHEMA},
}
"""The version each record must state.  The route provenance and the numerical controls state none."""


def _note_versions(
    records: Mapping[str, Mapping[str, Any]], problems: Problems
) -> None:
    """Note each record of a version the installed SCGSim does not read."""
    for path, record in records.items():
        for field, expected in _VERSIONS.get(path, {}).items():
            # repr tells 1 from True and from 1.0.
            if repr(record.get(field)) != repr(expected):
                problems.add(
                    f"{path}#/{field}",
                    "unsupported_version",
                    "is not the version the installed SCGSim reads: "
                    + found_text(record.get(field), expected),
                )


def _note_model(
    package: PackageRecord,
    records: Mapping[str, dict[str, Any]],
    mesh: str,
    problems: Problems,
) -> None:
    """Note where the index map, the config and the declared records do not describe one model."""
    problem, route = package["problem"], package["route"]
    config, index_map, manifest = (
        records[CONFIG],
        records[INDEX_MAP],
        records[MESH_MANIFEST],
    )
    # What the handoff metadata of a returned run says, which these checks compare with the records.
    identity: dict[str, Any] = {"route": route, "problem": problem}
    with problems.noted(route_provenance(route)):
        film = mesh_route(records[route_provenance(route)], manifest).thin_film
        if film is not None:
            identity["route_a_thin_film"] = film
    with problems.noted(CONFIG):
        validate_config_problem(config, problem, mesh=mesh)
    with problems.noted(INDEX_MAP):
        counts = count_index_entries(index_map)
        RouteConsistency(
            route, identity, identity, manifest, index_map, counts, problem
        ).validate()
        validate_config_index_correspondence(config, index_map, counts, problem)
    with problems.noted(CONVERGENCE_PLAN):
        if (plan := declared_convergence(records)) is not None:
            require_equal("problem", plan.problem, problem)
            convergence_summary(plan)  # Refuses a name that cannot be shown.
    if (payload := records.get(SURFACE_EPR_CORRECTION)) is not None:
        with problems.noted(SURFACE_EPR_CORRECTION):
            correction = SealedSurfaceCorrection.from_payload(payload)
            require_record_fits_index_map(index_map, correction.record, PACKAGE_RECORD)


def _note_mesh_records(
    package: PackageRecord,
    records: Mapping[str, dict[str, Any]],
    mesh: str,
    counts: MeshCounts,
    problems: Problems,
) -> None:
    """Note a record that names another mesh, or another geometry, than the package holds."""
    files = {file["path"]: file for file in package["files"]}
    reused = records.get(REUSED_MESH_RECORD)
    with problems.noted(MESH_MANIFEST):
        # Its counts are of this mesh; a mesh Palace refined from it is named by the reused-mesh record.
        require_equal("mesh_file", records[MESH_MANIFEST]["mesh_file"], MESH)
    with problems.noted(REUSED_MESH_RECORD if reused is not None else mesh):
        require_equal("the mesh to solve", mesh, mesh_input(reused))
        if reused is not None:
            require_equal("mesh", reused["mesh"], dict(files[mesh]))
            stated = reused["source"]["mesh_elements"]
            # It is None when the returned run kept no record of the pass.  For palace.msh it is what Palace
            # solved on, more than the file holds when Palace refined it at a conductor sheet as it read it.
            if stated is not None and mesh != MESH:
                require_equal("source.mesh_elements", stated, counts.tetrahedra)
    sidecar = geometry_sidecar(package["route"])
    if sidecar in records:
        note_geometry_records(records, sidecar, files[sidecar]["sha256"], problems)


def _summarized_size(
    package: PackageRecord,
    records: Mapping[str, dict[str, Any]],
    mesh: str,
    counts: MeshCounts,
    problems: Problems,
) -> InputPackageSize:
    """The size of the calculation; where the model summary says something else than these files is noted."""
    mesh_bytes = {file["path"]: file["bytes"] for file in package["files"]}[mesh]
    size = package_size(records[CONFIG], mesh_bytes, counts)
    convergence = convergence_summary(declared_convergence(records))
    for field, stated, derived in (
        ("size", package["size"], asdict(size)),
        ("convergence", package["convergence"], convergence),
    ):
        # Compared as JSON, which tells 1 from 1.0 and from true.
        if canonical_json(stated) != canonical_json(derived):
            problems.add(
                f"{PACKAGE_RECORD}#/{field}",
                "summary_mismatch",
                f"is not what the package's files give: {found_text(stated, derived)}",
            )
    return size


__all__ = ["check_input_package", "checked_package"]
