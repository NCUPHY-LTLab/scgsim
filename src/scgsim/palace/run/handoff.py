"""Write the run script, metadata and archive that hand a meshed and configured run folder to a manual Palace run.

Portions adapted from gsim portable fixes, revision 8cf5fa79fa3abb176940dbfc520ff34a44f4770e; see NOTICE.
"""

from __future__ import annotations

import shutil
import tarfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal, NamedTuple

from scgsim.contracts.palace_run_folder import (
    ARCHIVE_MANIFEST,
    CONFIG,
    CONFIG_SCHEMA,
    CONVERGENCE_DECISION,
    CONVERGENCE_PLAN,
    CONVERGENCE_RUNNER,
    DIRECT_LOCAL_SCRIPT,
    EXPECTED_PALACE,
    HANDOFF_METADATA,
    INDEX_MAP,
    LOGS_DIR,
    MESH_MANIFEST,
    METADATA_DIR,
    NODE_CHECK_PROBES,
    NODE_CHECK_RECORD,
    NODE_CHECK_SCRIPT,
    OUTPUT_DIR,
    RECORDER,
    RESOURCE_RECORD,
    RETURNED_RECEIPT,
    REUSED_MESH_RECORD,
    RUN_LOCK,
    RUN_METADATA,
    RUN_RECORD_SCHEMA_VERSION,
    RUNTIME_COMPATIBILITY,
    SEALED_WHEN_PRESENT,
    SLURM_SCRIPT,
    SOURCE_INPUT_RECORD,
    HandoffIdentity,
    mesh_input,
    read_json,
    route_provenance,
    script_name,
    sealed_inputs,
    sha256,
    solver_log,
    write_json,
)
from scgsim.refusal import ENVIRONMENT, Declared, found_text

from ..mesh.manifest import SGB_RUNTIME_AUTHORITY
from . import convergence_runner, node_check, returned_receipt
from .archive import (
    read_back_archive,
    run_archive_arcname,
    sibling_run_archive_path,
    sibling_run_archive_relative,
)
from .script import render_script
from .settings import ExecutionSettings, HandoffProfile
from .standalone_copy import write_standalone

_WHERE_MESH_THEN_CONFIG = (
    "the run folder: call mesh() and write_config() before prepare_handoff()"
)

_WHERE_CONFIG_AGAIN = "the run folder: call write_config() again"

_WHERE_REUSED_MESH = (
    "the run folder: call reuse_mesh() and write_config() again, into an empty folder"
)

PORTABLE_HANDOFF_SHA = "8cf5fa79fa3abb176940dbfc520ff34a44f4770e"


@dataclass(frozen=True)
class HandoffPlan:
    """Prepared, manual-only files. This library never executes or submits them."""

    profile: HandoffProfile
    status: Literal["prepared"]
    kind: Literal["manual_handoff"]
    handoff_id: str
    run_dir: Path
    script_path: Path
    metadata_path: Path
    run_metadata_path: Path
    resource_record_path: Path
    manifest_path: Path
    archive_path: Path
    returned_receipt_path: Path
    returned_receipt_recorder_path: Path


@dataclass(frozen=True)
class _HandoffPaths:
    """Where one handoff reads and writes in its run folder, from the run-folder contract."""

    run_dir: Path
    config: Path
    mesh: Path
    mesh_manifest: Path
    index_map: Path
    script: Path
    metadata: Path
    run_metadata: Path
    resource_record: Path
    archive_manifest: Path
    archive: Path
    returned_receipt: Path
    recorder: Path
    runner: Path
    node_check: Path

    @classmethod
    def of(cls, run_dir: Path, profile: str) -> _HandoffPaths:
        """The paths of a handoff of the run folder ``run_dir`` for ``profile``; only a reused-mesh record is read."""
        reused_mesh = run_dir / REUSED_MESH_RECORD
        mesh = mesh_input(read_json(reused_mesh) if reused_mesh.is_file() else None)
        return cls(
            run_dir=run_dir,
            config=run_dir / CONFIG,
            mesh=run_dir / mesh,
            mesh_manifest=run_dir / MESH_MANIFEST,
            index_map=run_dir / INDEX_MAP,
            script=run_dir / script_name(profile),
            metadata=run_dir / HANDOFF_METADATA,
            run_metadata=run_dir / RUN_METADATA,
            resource_record=run_dir / RESOURCE_RECORD,
            archive_manifest=run_dir / ARCHIVE_MANIFEST,
            archive=sibling_run_archive_path(run_dir),
            returned_receipt=run_dir / RETURNED_RECEIPT,
            recorder=run_dir / RECORDER,
            runner=run_dir / CONVERGENCE_RUNNER,
            node_check=run_dir / NODE_CHECK_SCRIPT,
        )

    @property
    def convergence_declared(self) -> bool:
        """Whether the config stage wrote a convergence plan, so the solver runs through the runner."""
        return (self.run_dir / CONVERGENCE_PLAN).is_file()

    @property
    def from_input_package(self) -> bool:
        """Whether the run folder was prepared from an input package, which its record names."""
        return (self.run_dir / SOURCE_INPUT_RECORD).is_file()

    @property
    def asks_for_parmetis(self) -> bool:
        """Whether the config names the ParMETIS column ordering, which not every Palace is built with."""
        solver = read_json(self.run_dir / CONFIG).get("Solver", {})
        return solver.get("Linear", {}).get("ColumnOrdering") == "ParMETIS"

    def relative(self, path: Path) -> str:
        """``path`` as a POSIX path relative to the run folder."""
        return path.relative_to(self.run_dir).as_posix()


@dataclass(frozen=True)
class _PreparedArtifacts:
    """What the handoff binds before it writes its records: the identities its id is the hash of."""

    route: str
    thin_film: dict[str, Any] | None
    hashes: list[dict[str, str | int]]
    source_revisions: dict[str, Any]
    palace_identity: dict[str, Any]
    execution_identity: dict[str, Any]
    handoff_id: str

    def thin_film_field(self) -> dict[str, Any]:
        """The ``route_a_thin_film`` field of a record, empty for Route B."""
        return {} if self.thin_film is None else {"route_a_thin_film": self.thin_film}


def write_handoff(
    run_dir: Path, *, problem: str, execution: ExecutionSettings
) -> HandoffPlan:
    """Write the run script, metadata, receipt recorder and archive of the meshed and configured ``run_dir``.

    ``execution`` is what ``execution_settings`` made of the caller's settings.  Nothing here starts Palace.
    """
    paths = _HandoffPaths.of(run_dir, execution.profile)
    inputs = _bound_inputs(paths)
    _prepare_run_folder(paths)
    artifacts = _prepare_artifacts(execution, problem, paths, inputs)
    _write_handoff_metadata(artifacts, execution, problem, paths)
    paths.resource_record.unlink(missing_ok=True)
    paths.archive.unlink(missing_ok=True)
    _create_archive(artifacts, execution, problem, paths)
    return handoff_plan(run_dir, execution.profile, artifacts.handoff_id)


def _bound_inputs(paths: _HandoffPaths) -> list[dict[str, str | int]]:
    """The sealed inputs with their hashes; nothing in the run folder is changed before they are all there.

    The config must name the mesh that is sealed, for Palace reads the one it names.  A reused mesh must be the one its
    record names: the record says which run solved on it.
    """
    if not paths.config.is_file() or not paths.mesh.is_file():
        raise FileNotFoundError(
            Declared("handoff", _WHERE_MESH_THEN_CONFIG).refusal(
                f"requires existing {CONFIG} and {paths.mesh.name}"
            )
        )
    if not paths.index_map.is_file():
        raise FileNotFoundError(
            Declared("handoff", _WHERE_MESH_THEN_CONFIG).refusal(
                f"requires {INDEX_MAP}"
            )
        )
    solved = read_json(paths.config).get("Model", {}).get("Mesh")
    if solved != paths.mesh.name:
        raise ValueError(
            Declared(f"Model.Mesh of {CONFIG}", _WHERE_CONFIG_AGAIN).refusal(
                f"is not the mesh of the run folder: {found_text(solved, paths.mesh.name)}"
            )
        )
    always = [paths.run_dir / path for path in sealed_inputs(paths.mesh.name)]
    optional = [paths.run_dir / path for path in SEALED_WHEN_PRESENT]
    hashes = _hashes(paths, [*always, *(path for path in optional if path.is_file())])
    reused_mesh = paths.run_dir / REUSED_MESH_RECORD
    if reused_mesh.is_file():
        found = next(row["sha256"] for row in hashes if row["path"] == paths.mesh.name)
        recorded = read_json(reused_mesh)["mesh"]["sha256"]
        if found != recorded:
            raise ValueError(
                Declared(f"the mesh {paths.mesh.name}", _WHERE_REUSED_MESH).refusal(
                    f"changed since reuse_mesh() copied it: {found_text(found, recorded)}"
                )
            )
    return hashes


def handoff_plan(
    run_dir: Path, profile: HandoffProfile, handoff_id: str
) -> HandoffPlan:
    """The plan of the handoff ``handoff_id`` that ``write_handoff`` wrote in ``run_dir`` for ``profile``."""
    paths = _HandoffPaths.of(run_dir, profile)
    return HandoffPlan(
        profile=profile,
        status="prepared",
        kind="manual_handoff",
        handoff_id=handoff_id,
        run_dir=paths.run_dir,
        script_path=paths.script,
        metadata_path=paths.metadata,
        run_metadata_path=paths.run_metadata,
        resource_record_path=paths.resource_record,
        manifest_path=paths.archive_manifest,
        archive_path=paths.archive,
        returned_receipt_path=paths.returned_receipt,
        returned_receipt_recorder_path=paths.recorder,
    )


def _prepare_run_folder(paths: _HandoffPaths) -> None:
    """Create the run folder's folders and remove what an earlier handoff or run left.

    A new manual handoff cannot reuse outputs, a receipt or the other profile's script from an earlier one.
    """
    run_dir = paths.run_dir
    for directory in (LOGS_DIR, OUTPUT_DIR, METADATA_DIR):
        (run_dir / directory).mkdir(parents=True, exist_ok=True)
    for stale in {DIRECT_LOCAL_SCRIPT, SLURM_SCRIPT} - {paths.script.name}:
        (run_dir / stale).unlink(missing_ok=True)
    paths.returned_receipt.unlink(missing_ok=True)
    (run_dir / RUNTIME_COMPATIBILITY).unlink(missing_ok=True)
    (run_dir / CONVERGENCE_DECISION).unlink(missing_ok=True)
    (run_dir / NODE_CHECK_RECORD).unlink(missing_ok=True)
    shutil.rmtree(run_dir / NODE_CHECK_PROBES, ignore_errors=True)
    results_path = run_dir / OUTPUT_DIR
    if results_path.exists():
        shutil.rmtree(results_path)
    results_path.mkdir(parents=True, exist_ok=True)
    for log_path in run_dir.glob(solver_log("*")):
        log_path.unlink()


def _prepare_artifacts(
    execution: ExecutionSettings,
    problem: str,
    paths: _HandoffPaths,
    hashes: list[dict[str, str | int]],
) -> _PreparedArtifacts:
    """Prepare the standalone script and recorder before metadata, and bind the inputs with these ``hashes``."""
    route, thin_film = _recorded_route(paths)
    source_revisions = _identity()
    palace_identity = {
        "config_schema": CONFIG_SCHEMA,
        "config_compatibility_probe": "native_dry_run",
        "config_compatibility_semantics": "required_before_solve",
        "runtime_identity_semantics": "observed_provenance_only",
    }

    write_standalone(returned_receipt, paths.recorder)
    if paths.convergence_declared:
        write_standalone(convergence_runner, paths.runner)
    else:
        paths.runner.unlink(missing_ok=True)
    if execution.node_check["enabled"]:
        write_standalone(node_check, paths.node_check)
    else:
        paths.node_check.unlink(missing_ok=True)
    paths.script.write_text(
        render_script(
            execution,
            convergence_declared=paths.convergence_declared,
            from_input_package=paths.from_input_package,
            asks_for_parmetis=paths.asks_for_parmetis,
            mesh=paths.mesh.name,
        )
        + "\n",
        encoding="utf-8",
    )
    paths.script.chmod(paths.script.stat().st_mode | 0o755)

    execution_identity = _execution_identity(execution, paths)
    handoff_id = HandoffIdentity(
        profile=execution.profile,
        route=route,
        problem=problem,
        source_revisions=source_revisions,
        palace_identity=palace_identity,
        hashes=list(hashes),
        execution_identity=execution_identity,
        route_a_thin_film=thin_film,
    ).digest()
    return _PreparedArtifacts(
        route,
        thin_film,
        hashes,
        source_revisions,
        palace_identity,
        execution_identity,
        handoff_id,
    )


def _write_handoff_metadata(
    artifacts: _PreparedArtifacts,
    execution: ExecutionSettings,
    problem: str,
    paths: _HandoffPaths,
) -> None:
    """Write the prepared and not-run records after script identities are known."""
    returned_receipt_relative = paths.relative(paths.returned_receipt)
    write_json(
        paths.metadata,
        {
            "schema_version": RUN_RECORD_SCHEMA_VERSION,
            "status": "prepared",
            "kind": "manual_handoff",
            "manual_intent": True,
            "profile": execution.profile,
            "route": artifacts.route,
            **artifacts.thin_film_field(),
            "problem": problem,
            "handoff_id": artifacts.handoff_id,
            "returned_receipt_path": returned_receipt_relative,
            "returned_receipt_recorder": paths.relative(paths.recorder),
            **(
                {"convergence_runner": paths.relative(paths.runner)}
                if paths.convergence_declared
                else {}
            ),
            "node_check": execution.node_check,
            **(
                {"node_check_script": paths.relative(paths.node_check)}
                if execution.node_check["enabled"]
                else {}
            ),
            "palace_identity": artifacts.palace_identity,
            "source_revisions": artifacts.source_revisions,
            "execution_identity": artifacts.execution_identity,
            **_pin_field(execution),
            "command": _redacted_command(execution),
            "setup_commands": list(execution.setup_commands),
            "petsc_options": list(execution.petsc_options),
            "requested_resources": execution.resources,
            "resolved_resources": execution.resources,
            "script": paths.script.name,
            "config": paths.config.name,
            "mesh": paths.mesh.name,
            "hashes": artifacts.hashes,
        },
    )
    write_json(
        paths.run_metadata,
        {
            "schema_version": RUN_RECORD_SCHEMA_VERSION,
            "status": "not_run",
            "kind": "manual_handoff",
            "route": artifacts.route,
            **artifacts.thin_film_field(),
            "problem": problem,
            "handoff_id": artifacts.handoff_id,
            "returned_receipt_path": returned_receipt_relative,
            "palace_identity": artifacts.palace_identity,
            "source_revisions": artifacts.source_revisions,
            "execution_identity": artifacts.execution_identity,
            "hashes": artifacts.hashes,
        },
    )


def _create_archive(
    artifacts: _PreparedArtifacts,
    execution: ExecutionSettings,
    problem: str,
    paths: _HandoffPaths,
) -> None:
    """Create the archive and record its digest after all archived inputs settle."""
    run_dir = paths.run_dir
    archive_relative = sibling_run_archive_relative(run_dir)
    # The resource record holds the archive's SHA-256, so it cannot be in the archive; it travels beside it.
    # The lock file is there when this folder has run before; a run makes its own.
    lock = run_dir / RUN_LOCK
    excluded = {paths.resource_record, lock}
    members = _members(run_dir, exclude=excluded | {paths.archive_manifest})
    write_json(
        paths.archive_manifest,
        {
            "schema_version": RUN_RECORD_SCHEMA_VERSION,
            "archive": archive_relative,
            "input_hashes": artifacts.hashes,
            "members": members,
            "archive_members_excluded_from_self_listing": [
                paths.relative(paths.archive_manifest)
            ],
            "archive_members_excluded": [
                paths.relative(paths.resource_record),
                *([paths.relative(lock)] if lock.exists() else []),
            ],
        },
    )
    with tarfile.open(paths.archive, "w:gz") as archive:
        for path in _paths_below(run_dir, exclude=excluded):
            archive.add(
                path,
                arcname=run_archive_arcname(run_dir, path),
                recursive=False,
            )
    readback = _read_back(artifacts, members, paths)
    write_json(
        paths.resource_record,
        {
            "schema_version": RUN_RECORD_SCHEMA_VERSION,
            "status": "not_submitted",
            "kind": "manual_handoff",
            "profile": execution.profile,
            "route": artifacts.route,
            **artifacts.thin_film_field(),
            "problem": problem,
            "handoff_id": artifacts.handoff_id,
            "source_revisions": artifacts.source_revisions,
            "palace_identity": artifacts.palace_identity,
            "execution_identity": artifacts.execution_identity,
            "requested_resources": execution.resources,
            "resolved_resources": execution.resources,
            "archive": {
                "path": archive_relative,
                "sha256": sha256(paths.archive),
                "readback": readback,
            },
        },
    )


def _read_back(
    artifacts: _PreparedArtifacts,
    members: Sequence[Mapping[str, str | int]],
    paths: _HandoffPaths,
) -> dict[str, Any]:
    """Read the archive back and require every recorded file, the mesh input among them, to be in it as recorded.

    The recorded files are the archive manifest's members and the sealed inputs; a sealed input's hash is
    the one taken before the archive was written.  An archive that does not match is removed, so no handoff
    is left holding it.  Returns the ``readback`` field of the resource record's ``archive``.
    """
    recorded = {
        str(member["path"]): str(member["sha256"])
        for member in members
        if member["type"] == "file"
    }
    recorded[paths.relative(paths.archive_manifest)] = sha256(paths.archive_manifest)
    recorded.update({str(row["path"]): str(row["sha256"]) for row in artifacts.hashes})
    try:
        checked = read_back_archive(paths.archive, paths.run_dir.name, recorded)
    except ValueError:
        paths.archive.unlink(missing_ok=True)
        raise
    mesh = paths.relative(paths.mesh)
    return {
        "status": "matched",
        "files_checked": checked,
        "mesh": {"path": mesh, "sha256": recorded[mesh]},
    }


def _redacted_command(execution: ExecutionSettings) -> dict[str, Any]:
    """The solver command as the records show it: the script, the executable's name, the launcher."""
    profile = execution.profile
    return {
        "manual_only": True,
        "script": script_name(profile),
        "executable_identity": Path(execution.executable).name,
        "launcher": execution.resources.get(
            "launcher", "local" if profile == "direct-local" else "srun"
        ),
        "arguments": ["[executable]", CONFIG],
    }


def _identity() -> dict[str, Any]:
    try:
        scgsim = version("scgsim")
    except PackageNotFoundError as exc:
        raise RuntimeError(
            Declared(
                "Cannot prepare handoff without installed scgsim package metadata",
                ENVIRONMENT,
            ).refusal(
                "install SCGSim (uv sync, or pip install -e .) rather than running it from a source tree"
            )
        ) from exc
    return {
        "scgsim": scgsim,
        "candidate_state": "converging",
        "gsim_portable_handoff": PORTABLE_HANDOFF_SHA,
        "scgsim_sgb": SGB_RUNTIME_AUTHORITY,
    }


def _execution_identity(
    execution: ExecutionSettings, paths: _HandoffPaths
) -> dict[str, Any]:
    """Bind the generated execution surface without recording an absolute path."""
    return {
        "profile": execution.profile,
        "resources": dict(execution.resources),
        "setup_commands": list(execution.setup_commands),
        "petsc_options": list(execution.petsc_options),
        "command": _redacted_command(execution),
        "script": {"path": paths.script.name, "sha256": sha256(paths.script)},
        "recorder": {"path": RECORDER, "sha256": sha256(paths.recorder)},
        **(
            {
                "runner": {
                    "path": CONVERGENCE_RUNNER,
                    "sha256": sha256(paths.runner),
                }
            }
            if paths.convergence_declared
            else {}
        ),
        "node_check": execution.node_check,
        **(
            {
                "node_check_script": {
                    "path": NODE_CHECK_SCRIPT,
                    "sha256": sha256(paths.node_check),
                }
            }
            if execution.node_check["enabled"]
            else {}
        ),
        **_pin_field(execution),
    }


def _pin_field(execution: ExecutionSettings) -> dict[str, Any]:
    """The ``expected_palace`` field of a record, empty when the handoff pins no Palace."""
    pin = execution.expected_palace
    return {} if pin is None else {EXPECTED_PALACE: pin}


def _paths_below(root: Path, *, exclude: set[Path]) -> list[Path]:
    """Every file and folder below ``root`` in order, without those in ``exclude`` and what is in them."""
    return [
        path
        for path in sorted(root.rglob("*"))
        if exclude.isdisjoint((path, *path.parents))
    ]


def _members(root: Path, *, exclude: set[Path]) -> list[dict[str, str | int]]:
    members: list[dict[str, str | int]] = []
    for path in _paths_below(root, exclude=exclude):
        relative = path.relative_to(root).as_posix()
        if path.is_dir():
            members.append({"path": relative + "/", "type": "directory"})
        elif path.is_file():
            members.append(
                {
                    "path": relative,
                    "type": "file",
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    return members


def _hashes(paths: _HandoffPaths, files: Sequence[Path]) -> list[dict[str, str | int]]:
    """The run-folder path, size and SHA-256 of each sealed input, in the order given."""
    return [
        {
            "path": paths.relative(path),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in files
    ]


class MeshRoute(NamedTuple):
    """The route a mesh was built on, and the identity of its thin film, None on Route B."""

    route: str
    thin_film: dict[str, Any] | None


def _recorded_route(paths: _HandoffPaths) -> MeshRoute:
    """The route of the run folder's mesh, read from its manifest and the provenance of that route."""
    manifest = read_json(paths.mesh_manifest)
    provenance = paths.run_dir / route_provenance(str(manifest.get("route")))
    return mesh_route(read_json(provenance) if provenance.is_file() else {}, manifest)


def mesh_route(provenance: Mapping[str, Any], manifest: Mapping[str, Any]) -> MeshRoute:
    """The route and thin film a mesh's provenance and manifest both record; records that disagree are refused."""
    route = provenance.get("route")
    if route not in {"A", "B"} or manifest.get("route") != route:
        raise ValueError(
            Declared(
                "mesh provenance and manifest must carry the same Route, A or B",
                _WHERE_MESH_THEN_CONFIG,
            ).refusal(found_text(route, manifest.get("route")))
        )
    provenance_film = provenance.get("route_a_thin_film")
    manifest_film = manifest.get("route_a_thin_film")
    if route == "B":
        if provenance_film is not None or manifest_film is not None:
            raise ValueError(
                Declared(
                    "Route B mesh metadata must not define route_a_thin_film",
                    _WHERE_MESH_THEN_CONFIG,
                ).refusal(
                    found_text(
                        {"provenance": provenance_film, "manifest": manifest_film}
                    )
                )
            )
        return MeshRoute(route, None)
    if not isinstance(provenance_film, Mapping) or provenance_film != manifest_film:
        raise ValueError(
            Declared(
                "Route A mesh provenance and manifest require identical thin-film identity",
                _WHERE_MESH_THEN_CONFIG,
            ).refusal(found_text(provenance_film, manifest_film))
        )
    return MeshRoute(route, dict(provenance_film))


__all__ = ["HandoffPlan", "MeshRoute", "handoff_plan", "mesh_route", "write_handoff"]
