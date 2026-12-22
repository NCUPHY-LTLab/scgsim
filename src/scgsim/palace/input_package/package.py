"""``InputPackage``: what a checked input package holds, and how it becomes a run folder on this computer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_convergence import ConvergencePlan
from scgsim.contracts.palace_run_folder import SOURCE_INPUT_SCHEMA, SourceInput
from scgsim.palace.run.handoff import HandoffPlan
from scgsim.palace.run.node_check import SLOWDOWN_LIMIT
from scgsim.palace.run.settings import execution_settings

from .run_folder import write_run_folder
from .summary import (
    ConvergenceSummary,
    InputPackageSize,
    convergence_summary,
)


@dataclass(frozen=True)
class InputPackage:
    """A checked input package; ``print(package)`` shows it to a person.

    ``input_id`` is the SHA-256 of the package's ``input_package.json``, which lists every other file.  Written
    again from the same meshed simulation with the same settings and SCGSim, a package has the same id; ``mesh()``
    run again gives a new one, since the mesh manifest names the quality report, which holds the time it took.
    ``size`` holds the numbers of the model summary in that file.  ``convergence`` is the declared convergence that
    can end the run before ``size.max_refinement_passes``, None when none is declared.
    """

    archive: Path
    input_id: str
    scgsim_version: str
    problem: str
    route: str
    size: InputPackageSize
    convergence: ConvergencePlan | None

    def prepare_handoff(  # noqa: PLR0913 -- the settings of the established public handoff API
        self,
        output_dir: str | Path,
        *,
        profile: str,
        executable: str,
        resources: Mapping[str, Any] | None = None,
        setup_commands: Sequence[str] = (),
        node_check: bool | None = None,
        node_check_slowdown_limit: float = SLOWDOWN_LIMIT,
        expected_palace: Mapping[str, str] | None = None,
    ) -> HandoffPlan:
        """Write a run folder for this computer from the package, with a handoff id of its own.

        The settings are those of a simulation's ``prepare_handoff`` and all come from this call; the scripts come
        from the SCGSim installed here.  A package takes no PETSc options, which would change what is solved.

        ``output_dir`` must not exist yet.  A refused or failed call leaves nothing behind.  The new
        folder's ``metadata/source_input.json`` names the package, and ``resolve_palace_result`` reads it back as
        ``result.source_input``.

        Raises:
            InputPackageError: the package's file changed since it was checked.
            FileNotFoundError: the package's file is no longer there.
            ValueError: a setting is refused, or ``output_dir`` is not free.
        """
        execution = execution_settings(
            profile=profile,
            executable=executable,
            resources=resources,
            setup_commands=setup_commands,
            node_check=node_check,
            node_check_slowdown_limit=node_check_slowdown_limit,
            expected_palace=expected_palace,
        )
        source = SourceInput(
            schema=SOURCE_INPUT_SCHEMA,
            input_id=self.input_id,
            scgsim_version=self.scgsim_version,
        )
        return write_run_folder(
            self.archive, source, output_dir, problem=self.problem, execution=execution
        )

    def __str__(self) -> str:
        """What a person reads before deciding to run the package."""
        size = self.size
        nodes = "" if size.mesh_nodes is None else f"{size.mesh_nodes:,} nodes, "
        return "\n".join(
            [
                f"Input package {self.input_id}",
                f"  problem: {self.problem}, Route {self.route}",
                f"  written with: SCGSim {self.scgsim_version}",
                f"  mesh: {size.mesh_bytes:,} bytes, {nodes}{size.mesh_tetrahedra:,} tetrahedra",
                f"  finite-element order: {size.finite_element_order}",
                f"  refinement passes at most: {size.max_refinement_passes}",
                *_convergence_lines(convergence_summary(self.convergence)),
            ]
        )


def _convergence_lines(declared: ConvergenceSummary | None) -> list[str]:
    """The declared convergence, a line per criterion."""
    if declared is None:
        return ["  convergence: none declared"]
    lines = [
        f"  convergence: ends when these hold at {declared['minimum_converged_passes']} passes in a row"
    ]
    for criterion in declared["criteria"]:
        change = criterion["measure"] == "change_from_previous_pass"
        unit = "" if criterion["unit"] == "1" else f" {criterion['unit']}"
        # repr is the shortest decimal that reads back as the same number, the one input_package.json has.
        relation = "less than" if criterion["relation"] == "<" else "at most"
        limit = f"{relation} {criterion['limit']!r}{unit}"
        lines.append(
            f"    {criterion['quantity']}: {'changes by ' if change else ''}{limit}"
        )
    return lines


__all__ = ["InputPackage"]
