"""Check an input package someone sent, without writing a file and without Palace or Gmsh.

``check_input_package`` reads the archive once.  Its files must be exactly the ones its record lists and its
problem and route allow (``contents``), each with the listed size and SHA-256, and the record must have the
expected id.  Then the content: every record is JSON of a version this SCGSim reads, the mesh is one
(``mesh_file``), ``config.json`` names no file but the run folder's own (``config_values``), and no record names a
folder of another computer (``record_texts``).  Last, the records
must describe one model of one problem, by the checks a returned run folder passes (``results``), so that a package
which passes is not refused when its result is read, and the model summary must be the one of these files
(``summary``).  ``mesh_records`` compares the mesh with the records of it; ``geometry_records`` and
``config_records`` write again what ``mesh()`` and ``write_config()`` make from the geometry sidecar, and compare it;
``config_settings`` applies the checks of ``write_config()`` to the settings only the config has.  A declared
convergence must be one of this config.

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
    ConvergencePlan,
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
    route_provenance,
)
from scgsim.contracts.sgb_sidecar import SIDECAR_SCHEMA
from scgsim.palace.config.convergence_plan import (
    PlanContext,
    require_plan_of_config,
)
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
from .config_records import note_config_records
from .config_settings import note_config_settings, require_countable_sweep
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
from .mesh_file import MeshContents, mesh_contents
from .mesh_records import note_mesh_records
from .package import InputPackage
from .problems import MOST_PROBLEMS, Problems, differences, require_equal
from .record_texts import note_local_paths
from .summary import (
    ConvergenceSummary,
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
            Another input id than the expected one is the only problem listed: nothing more is read then.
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
            # Not the package that was approved: nothing else in it matters, and no more of the file is read.
            problems.stop(
                "",
                "input_id_mismatch",
                f"has the input id {found}, not the expected {expected_input_id}",
            )
        note_other_files(record, problems)
        records, contents = _read_files(entries, record, problems)
    _note_versions(records, problems)
    files = {file["path"]: file for file in record["files"]}
    mesh = next((path for path in files if path in MESH_INPUTS), MESH)
    if CONFIG in records:
        note_config_values(
            records[CONFIG], record["problem"], mesh=mesh, problems=problems
        )
    note_local_paths(records, problems)
    # The checks across the records say nothing useful of a package that is not whole.
    problems.refuse_any()
    plan = None
    with problems.noted(CONVERGENCE_PLAN):
        plan = declared_convergence(records)
    problems.refuse_any()
    _note_model(record, records, mesh, plan, problems)
    note_config_settings(records, record["problem"], problems)
    note_mesh_records(records, files[mesh], contents, problems)
    route = record["route"]
    sidecar_sha256 = files[geometry_sidecar(route)]["sha256"]
    groups = note_geometry_records(records, route, sidecar_sha256, problems)
    if groups is not None:
        note_config_records(records, record["problem"], groups, plan, problems)
    problems.refuse_any()
    size = package_size(records[CONFIG], files[mesh]["bytes"], contents)
    convergence = convergence_summary(plan)
    _note_summary(record, size, convergence, problems)
    problems.refuse_any()
    return InputPackage(
        archive=archive,
        input_id=package_id(record),
        scgsim_version=record["scgsim_version"],
        problem=record["problem"],
        route=record["route"],
        size=size,
        convergence=plan,
    )


def _read_files(
    entries: Iterator[ArchiveEntry], record: PackageRecord, problems: Problems
) -> tuple[dict[str, dict[str, Any]], MeshContents]:
    """The JSON records of the package by path, and the contents of its mesh, which is read in blocks."""
    known = required_files(record["problem"], record["route"])
    known |= optional_files(record["problem"])
    records: dict[str, dict[str, Any]] = {}
    contents = MeshContents(None, 0, {})  # Without a mesh, the package has a problem.
    # The package's own record is in memory already, so it counts too.
    room = RECORDS_LIMIT - len(canonical_json(record))
    for entry in listed_files(entries, record, problems):
        if entry.name in MESH_INPUTS:
            try:
                contents = mesh_contents(entry.name, entry.blocks)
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
    return records, contents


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
    plan: ConvergencePlan | None,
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
        if plan is not None:
            require_equal("problem", plan.problem, problem)
            stated = records[CONVERGENCE_PLAN]
            for name, here, there in differences(stated, plan.to_payload()):
                raise ValueError(f"{name}: {found_text(here, there)}")
            require_countable_sweep(config)
            require_plan_of_config(plan, PlanContext.of(config, index_map))
            convergence_summary(plan)  # Refuses a name that cannot be shown.
    if (payload := records.get(SURFACE_EPR_CORRECTION)) is not None:
        with problems.noted(SURFACE_EPR_CORRECTION):
            correction = SealedSurfaceCorrection.from_payload(payload)
            require_record_fits_index_map(index_map, correction.record, PACKAGE_RECORD)


def _note_summary(
    package: PackageRecord,
    size: InputPackageSize,
    convergence: ConvergenceSummary | None,
    problems: Problems,
) -> None:
    """Note where the model summary says something else than the package's files give."""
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


__all__ = ["check_input_package", "checked_package"]
