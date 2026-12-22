"""``HandoffPackage``: what a checked handoff package holds and asks for, and how it becomes a run folder here."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_convergence import ConvergencePlan
from scgsim.contracts.palace_run_folder import (
    SOURCE_HANDOFF_SCHEMA,
    NodeCheckSetting,
    PalacePin,
    SourceHandoff,
)
from scgsim.palace.run.handoff import HandoffPlan
from scgsim.palace.run.node_check import SLOWDOWN_LIMIT
from scgsim.palace.run.settings import WHERE_HANDOFF_CALL, execution_settings
from scgsim.refusal import Declared, found_text

from .run_folder import PackageFiles, write_run_folder


@dataclass(frozen=True)
class RequestedExecution:
    """How the package was prepared to run where it came from; shown to a person, never used as a default.

    ``executable`` is the name of the executable, without its folder.  ``node_check`` and ``expected_palace``
    are None when the package's handoff says nothing about them.
    """

    profile: str
    executable: str
    resources: Mapping[str, Any]
    setup_commands: tuple[str, ...]
    petsc_options: tuple[str, ...]
    node_check: NodeCheckSetting | None
    expected_palace: PalacePin | None


@dataclass(frozen=True)
class HandoffPackage:
    """A checked handoff package of another computer; ``print(package)`` shows it to a person.

    ``mesh_nodes`` and ``mesh_elements`` are None for a package that reuses a mesh Palace refined, whose counts
    no record holds.  ``passes_allowed`` counts the solves the config allows, the first one included, and
    ``convergence`` is the declared convergence that can end them earlier, None when none is declared.
    ``requested`` is what the package was prepared with, which this computer decides for itself.
    ``files_not_carried`` are the files of the package a new run folder does not get: its scripts, its handoff
    records and its logs.  ``files`` is what ``prepare_handoff`` extracts.
    """

    archive: Path
    archive_sha256: str
    resource_record: Path
    resource_record_sha256: str
    handoff_id: str
    scgsim_version: str
    problem: str
    route: str
    mesh_nodes: int | None
    mesh_elements: int | None
    finite_element_order: int | None
    passes_allowed: int | None
    convergence: ConvergencePlan | None
    requested: RequestedExecution
    files_not_carried: tuple[str, ...]
    files: PackageFiles = field(repr=False)

    def prepare_handoff(  # noqa: PLR0913 -- the settings of the established public handoff API
        self,
        output_dir: str | Path,
        *,
        profile: str,
        executable: str,
        resources: Mapping[str, Any] | None = None,
        setup_commands: Sequence[str] = (),
        petsc_options: Sequence[str] = (),
        node_check: bool | None = None,
        node_check_slowdown_limit: float = SLOWDOWN_LIMIT,
        expected_palace: Mapping[str, str] | None = None,
    ) -> HandoffPlan:
        """Write a run folder for this computer from the package, with a handoff id of its own.

        The settings are those of a simulation's ``prepare_handoff`` and all come from this call.  The scripts
        come from the SCGSim installed here, and nothing the package brings is run.  ``petsc_options`` change
        what is solved, so they must be exactly the package's (``package.requested.petsc_options``), and be
        given here when it has any.

        ``output_dir`` is a new or an empty folder.  A refused or failed call leaves nothing behind.  The new
        folder's ``metadata/source_handoff.json`` names the package, and ``resolve_palace_result`` reads it back
        as ``result.source_handoff``.

        Raises:
            ValueError: a setting is refused, ``output_dir`` is not free, or the package changed since it was
                checked.
        """
        if tuple(petsc_options) != self.requested.petsc_options:
            raise ValueError(
                Declared("petsc_options", WHERE_HANDOFF_CALL).refusal(
                    "must be exactly those the package was prepared with, since they change what is solved; "
                    + found_text(tuple(petsc_options), self.requested.petsc_options)
                )
            )
        execution = execution_settings(
            profile=profile,
            executable=executable,
            resources=resources,
            setup_commands=setup_commands,
            petsc_options=petsc_options,
            node_check=node_check,
            node_check_slowdown_limit=node_check_slowdown_limit,
            expected_palace=expected_palace,
        )
        source = SourceHandoff(
            schema=SOURCE_HANDOFF_SCHEMA,
            handoff_id=self.handoff_id,
            scgsim_version=self.scgsim_version,
            archive_sha256=self.archive_sha256,
            resource_record_sha256=self.resource_record_sha256,
        )
        return write_run_folder(
            self.files, source, output_dir, problem=self.problem, execution=execution
        )

    def __str__(self) -> str:
        """What a person reads before approving the package.

        The texts the package brings are shown quoted, so none of them can pass for a line of this summary.
        """
        requested = self.requested
        order = self.finite_element_order
        mesh = (
            "a mesh Palace refined, whose size is not recorded"
            if self.mesh_nodes is None or self.mesh_elements is None
            else f"{self.mesh_nodes:,} nodes, {self.mesh_elements:,} elements"
        )
        passes = "not recorded" if self.passes_allowed is None else self.passes_allowed
        convergence = (
            "none declared"
            if self.convergence is None
            else ", ".join(repr(item.label) for item in self.convergence.criteria)
        )
        lines = [
            f"Handoff package {self.handoff_id}",
            f"  problem: {self.problem}, Route {self.route}",
            f"  prepared with: SCGSim {self.scgsim_version!r}",
            f"  mesh: {mesh}; finite-element order {order}",
            f"  solves at most: {passes}",
            f"  convergence: {convergence}",
            f"  archive SHA-256: {self.archive_sha256}",
            f"  resource record SHA-256: {self.resource_record_sha256}",
            "  requested where it was prepared (not used here):",
            f"    profile: {requested.profile!r}",
            f"    executable: {requested.executable!r}",
            f"    resources: {dict(requested.resources)!r}",
            f"    setup commands: {list(requested.setup_commands)!r}",
            f"  PETSc options (give exactly these): {list(requested.petsc_options)!r}",
        ]
        return "\n".join(lines)


__all__ = ["HandoffPackage", "RequestedExecution"]
