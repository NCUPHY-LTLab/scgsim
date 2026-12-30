"""The Electrostatic problem: terminals, grounds, the boundary policies and the Electrostatic config.

Everything else (the plan with its vacuum, Surface EPR and lumped elements, route, mesh controls, ``mesh()``,
``simulation_drc``, the summaries and the handoff) is ``PalaceSimulation`` in ``core``; this file shows only what
the Electrostatic problem adds.  It realizes none of the plan's lumped elements: the capacitance matrix is the
conductors', with every lumped element open, and says so (``scgsim.palace.source.lumped_elements``).  Each
element's sheet is still cut to the open rectangle Eigenmode models, so both build the same metal and bands.  It
writes the plan's sealed Surface-EPR correction record beside its config (``SURFACE_EPR_CORRECTION``), which the
handoff seals and ``electrostatic_result()`` of the run applies.  ``reuse_mesh()`` takes a returned Eigenmode or
Electrostatic run's mesh in place of ``mesh()`` (``reuse``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

from scgsim.contracts.palace_run_folder import (
    INDEX_MAP,
    MATERIAL_RESOLUTION,
    NUMERICAL_CONTROLS,
    SURFACE_EPR_CORRECTION,
)
from scgsim.geometry.source.plan_snapshot import GeometryPlanSnapshot
from scgsim.palace.reports.resolved_result import ResolvedPalaceResult

from ..config.config import build_electrostatic_config
from ..config.config_records import (
    ElectrostaticConfigBuildResult,
    ElectrostaticSettings,
    TerminalBinding,
)
from ..config.files import MetadataFile
from ..config.numerical import (
    PROBLEM_DEFAULT,
    PROBLEM_DEFAULTS,
    NumericalControls,
    ProblemDefault,
    ProblemDefaults,
)
from ..input_package.reused_grounds import require_grounds_cut_in_file
from ..results.surface_correction import require_record_fits_index_map
from ..source.lumped_elements import (
    electrostatic_realization,
    electrostatic_report,
    summarized_elements,
)
from ..source.transforms import validate_nonempty_string
from .core import PalaceSimulation, index_map

_WHERE_PLAN_RECORD = (
    "the record given to GeometryPlan.set_surface_epr_correction, or the plan's Surface-EPR specs "
    "(GeometryPlan.set_surface_epr): use a record computed for the plan's films and margins"
)


@dataclass
class ElectrostaticSim(PalaceSimulation):
    """Prepare explicit SGB geometry and manual Palace electrostatic handoff files.

    The calls run in this order; each later call needs the earlier ones::

        plan.set_surface_epr(specs)  # optional, on the plan: without it, no Surface EPR
        sim = ElectrostaticSim()
        sim.set_plan(plan.prepare())
        sim.set_output_dir("runs/pads")
        sim.set_route("B")  # optional: Route B is the default
        sim.add_terminal("pad", net_id="pad")
        sim.add_ground(net_id="ground")
        sim.set_electrostatic(save_fields="all")  # optional: save each terminal's field
        sim.mesh()
        sim.write_config()
        sim.prepare_handoff(
            profile="direct-local", executable="palace", resources={"processes": 1}
        )
    """

    terminals: list[TerminalBinding] = field(default_factory=list)
    ground_net_ids: list[str] = field(default_factory=list)
    save_fields: int | Literal["all"] = 0
    unassigned_conductor_policy: Literal["ground", "error"] = "ground"
    exterior_boundary_policy: Literal["none", "ground"] = "none"

    problem = "Electrostatic"
    numerical_defaults: ClassVar[ProblemDefaults] = PROBLEM_DEFAULTS[problem]

    def add_terminal(self, name: str, *, net_id: str) -> None:
        """Bind one exact conductor net to a named Electrostatic terminal; a repeated name replaces it.

        Raises:
            ValueError: ``name`` or ``net_id`` is empty.
        """
        binding = TerminalBinding(
            name=validate_nonempty_string(name, "terminal name"),
            net_id=validate_nonempty_string(net_id, "net_id"),
        )
        self.terminals = [item for item in self.terminals if item.name != binding.name]
        self.terminals.append(binding)
        self._fall_back("add_terminal")

    def add_ground(self, *, net_id: str) -> None:
        """Bind exact SGB conductor-net identity to physical Palace Ground.

        Raises:
            ValueError: ``net_id`` is empty.
        """
        ground_net_id = validate_nonempty_string(net_id, "net_id")
        if ground_net_id not in self.ground_net_ids:
            self.ground_net_ids.append(ground_net_id)
        self._fall_back("add_ground")

    def set_electrostatic(
        self,
        *,
        save_fields: int | Literal["all"] = 0,
        unassigned_conductor_policy: Literal["ground", "error"] = "ground",
        exterior_boundary_policy: Literal["none", "ground"] = "none",
    ) -> None:
        """Set Electrostatic boundary policies and saved-field controls.

        ``save_fields="all"`` saves the field of every terminal, which ``electrostatic_field_basis()`` reads;
        ``write_config()`` writes it as ``Solver.Electrostatic.Save`` = the number of terminals, with ParaView
        output on.  0 saves none.  A count of some terminals but not all is refused by ``write_config()``.
        All values are checked (``ElectrostaticSettings``) before any is stored.

        Raises:
            ValueError: a policy is not one of its values, an exterior ground is asked for while
                unassigned conductors are grounded, or ``save_fields`` is negative or a text other than "all".
            TypeError: ``save_fields`` is not an integer or "all".
        """
        settings = ElectrostaticSettings(
            save_fields=save_fields,
            unassigned_conductor_policy=unassigned_conductor_policy,
            exterior_boundary_policy=exterior_boundary_policy,
        )
        self.save_fields = settings.save_fields
        self.unassigned_conductor_policy = settings.unassigned_conductor_policy
        self.exterior_boundary_policy = settings.exterior_boundary_policy
        self._fall_back("set_electrostatic")

    def set_numerical(  # noqa: PLR0913 -- the public keyword controls of set_numerical
        self,
        *,
        order: int = 1,
        tolerance: float = 1e-6,
        max_iterations: int = 400,
        solver_type: str = "Default",
        preconditioner: str = "Default",
        device: str = "CPU",
        ksp_type: str | None = None,
        column_ordering: str | None = None,
        amr_max_passes: int = 0,
        amr_nonconformal: bool = False,
        amr_nc_levels: int | None = None,
        amr_max_unknowns: int | None = None,
        amr_tolerance: float | None | ProblemDefault = PROBLEM_DEFAULT,
        amr_update_fraction: float | None = None,
        save_adapt_iterations: bool | None = None,
        save_adapt_mesh: bool | None = None,
        estimator_mg: bool | None = None,
        output_paraview: bool | None = None,
        output_grid_function: bool | None = None,
    ) -> None:
        """Set solver, FEM, AMR, and output controls for the next config write; stored as ``NumericalControls``.

        ``amr_max_passes`` is Palace ``MaxIts``. ``amr_nonconformal`` is Palace
        ``Model.Refinement.Nonconformal`` and defaults to ``False``. Set
        ``True`` only to opt into nonconformal AMR.
        ``amr_nc_levels`` sets native ``MaxNCLevels``; zero means no limit.
        ``amr_max_unknowns`` sets native ``MaxSize``: no further refinement once a solved pass had more
        unknowns; zero means no limit.  ``column_ordering`` sets how the direct solver orders the matrix, in
        Palace's spelling (``"METIS"``, ``"ParMETIS"``, ``"AMD"``); omitted, the solver's own.
        Omitted Krylov and nonconformal-level controls retain current choices.
        Explicit ``ksp_type="Default"`` uses Palace's problem-specific default.

        How it differs from ``EigenmodeSim.set_numerical``: here an omitted ``amr_max_passes``,
        ``amr_nonconformal``, ``amr_max_unknowns``, ``amr_tolerance`` or ``amr_update_fraction`` takes its default
        (0, False, None, 0.01, None); there each keeps its current value.  With ``set_convergence`` the declared criteria end the
        run: leave ``amr_tolerance`` out, and its default is set aside.

        Raises:
            ValueError: a control is out of its range or choices.
            TypeError: a control has the wrong type.
        """
        current = self.numerical
        self._set_numerical(
            NumericalControls(
                order=order,
                tolerance=tolerance,
                max_iterations=max_iterations,
                solver_type=solver_type,
                preconditioner=preconditioner,
                device=device,
                ksp_type=current.ksp_type if ksp_type is None else ksp_type,
                column_ordering=column_ordering,
                amr_max_passes=amr_max_passes,
                amr_nonconformal=amr_nonconformal,
                amr_nc_levels=current.amr_nc_levels
                if amr_nc_levels is None
                else amr_nc_levels,
                amr_max_unknowns=amr_max_unknowns,
                amr_tolerance=amr_tolerance,
                amr_update_fraction=amr_update_fraction,
                save_adapt_iterations=save_adapt_iterations,
                save_adapt_mesh=save_adapt_mesh,
                estimator_mg=estimator_mg,
                output_paraview=output_paraview,
                output_grid_function=output_grid_function,
            )
        )

    def reuse_mesh(self, source: ResolvedPalaceResult, *, pass_number: int) -> Path:
        """Use the mesh ``source`` solved at pass ``pass_number`` in place of ``mesh()``, to solve it for capacitance.

        ``source`` is ``resolve_palace_result(...)`` of a completed Eigenmode or Electrostatic run.  The bound plan
        must build that run's model: the same layout, stack, materials, Nets, vacuum region, lumped-element
        sheets in the same order, Surface-EPR specs and route.  Only the R, L and C of its lumped elements may
        differ, and which of them are open: Electrostatic uses no value.  For an Eigenmode run's mesh every port
        sheet of the layout must carry a lumped element in both plans: Eigenmode leaves out a sheet without one,
        and Electrostatic cuts it.

        The run folder gets what ``EigenmodeSim.reuse_mesh`` writes: the returned run's geometry and mesh records,
        the mesh of the pass and ``metadata/reused_mesh.json``, whose ``changed_values`` are always empty here.
        A pass after the first needs a returned run that saved its meshes, with
        ``set_numerical(save_adapt_mesh=True)``, and not ``save_adapt_iterations=False`` for a pass before its last.
        The run does not refine the mesh: ``write_config()`` refuses ``amr_max_passes`` other than 0.

        A mesh Palace refined is solved cell for cell.  For that, on Route A, ``write_config()`` refuses a ground at
        which a mesh of conforming refinement, the default of Electrostatic, is not cut open: a conductor that was a
        terminal of the run that refined it.  Palace would cut the mesh again there and could add cells.
        ``palace.msh``, pass 1 of a run that was meshed, every run prepares for itself, as after ``mesh()``: on
        Route A its cells can be more or fewer than the source's at a conductor about one cell wide that is a ground
        in one run (as all are in Eigenmode) and a terminal in the other.  ``result.cost.mesh_elements`` against
        ``mesh_elements`` of the record's ``source`` shows it.

        Returns:
            The path of the mesh input in the output folder.

        Raises:
            TypeError: ``source`` is not a resolved result, or ``pass_number`` is not an integer.
            ValueError: no plan is bound or no output folder is set; ``source`` is not a completed Eigenmode or
                Electrostatic run; the pass is not one it solved or it saved no mesh of it; the saved mesh
                disagrees with the pass's ``palace.json``; the run itself reused a refined mesh and solved on other
                cells than it has; the plan builds other geometry, or leaves a sheet
                without an element for an Eigenmode run's mesh; ``source`` is an Electrostatic run from before
                SCGSim 5.2 with port sheets, whose geometry cannot be compared; its ``Model.L0`` is not this
                SCGSim's; or the output folder is not empty or overlaps the returned run.
        """
        return self._reuse_pass_mesh(source, pass_number)

    def write_config(self) -> Path:
        """Write ``config.json`` and its metadata for the current mesh, terminals, grounds and policies.

        A plan with a Surface-EPR correction record (``GeometryPlan.set_surface_epr_correction``) has it written
        beside them, sealed with its conductors' facts; the handoff seals that file with the config, and
        ``electrostatic_result()`` of the run applies the record.  A record whose film of a type is not the run's,
        or whose margins are not those a banded face is cut at, is refused here, as the reading would refuse it.

        Returns:
            The path of the written ``config.json``.

        Raises:
            ValueError: ``mesh()`` has not built the current mesh, AMR is left open (or, on a reused mesh, set
                to refine), a ground is one at which Palace would cut the reused mesh again (``reuse_mesh``) or that mesh
                is not the one that was copied, the config refuses the bindings, ``save_fields`` saves the fields of
                some terminals and not the others', or the plan's correction record does not fit the run's films or
                margins.
            FileNotFoundError: a file of the current mesh is gone from the run folder.
        """
        common = self._start_config()
        result = build_electrostatic_config(
            common,
            terminals=self.terminals,
            ground_net_ids=self.ground_net_ids,
            electrostatic=self._electrostatic_settings(),
        )
        mesh = self._require("write_config", self._mesh_result)
        # Without sheets nothing is cut, and the mesh, which can take seconds to read, is not read.
        if mesh.reused_mesh_record is not None and self.route == "A":
            require_grounds_cut_in_file(
                result.config,
                mesh.mesh_path,
                mesh.groups,
                recorded_sha256=mesh.reused_mesh_record["mesh"]["sha256"],
            )
        metadata = self._metadata(result)
        correction = self._require("write_config", self._plan).surface_epr_correction
        if correction is not None:
            # The check the reading of the run makes, made now, so no run is handed off with a record it refuses.
            require_record_fits_index_map(
                metadata[0].payload, correction.record, _WHERE_PLAN_RECORD
            )
            metadata = (
                *metadata,
                MetadataFile(SURFACE_EPR_CORRECTION, correction.to_payload()),
            )
        return self._finish_config(
            result.config,
            metadata,
            removed=(SURFACE_EPR_CORRECTION,) if correction is None else (),
        )

    def _electrostatic_settings(self) -> ElectrostaticSettings:
        """The saved fields and policies as the config reads them, checked again in case an attribute was assigned."""
        return ElectrostaticSettings(
            save_fields=self.save_fields,
            unassigned_conductor_policy=self.unassigned_conductor_policy,
            exterior_boundary_policy=self.exterior_boundary_policy,
        )

    def _metadata(
        self, result: ElectrostaticConfigBuildResult
    ) -> tuple[MetadataFile, ...]:
        """The metadata files written with ``config.json``, by run-folder path, in the order they are written."""
        return (
            MetadataFile(
                INDEX_MAP,
                index_map(
                    result.index_entries,
                    ground_boundary=result.ground_boundary_resolution,
                ),
            ),
            MetadataFile(
                MATERIAL_RESOLUTION,
                {"schema_version": 1, "solution_volumes": result.material_resolution},
            ),
            MetadataFile(NUMERICAL_CONTROLS, self.numerical.to_payload()),
        )

    # ---- The core's questions ------------------------------------------------------------------------

    def _lumped_ports(self, plan: GeometryPlanSnapshot) -> None:  # noqa: ARG002 -- the core asks every problem
        """None: an Electrostatic model cuts no lumped ports; each lumped element's sheet is cut to its open rectangle."""
        return None

    def _lumped_element_report(self, plan: GeometryPlanSnapshot) -> tuple[str, ...]:
        """Each lumped element of ``plan``, realized by none: its sheet is cut, and the capacitance has it open."""
        return electrostatic_report(plan)

    def _problem_summary(self, plan: GeometryPlanSnapshot) -> dict[str, Any]:
        """The lumped elements (none realized), the terminals, grounds, saved fields and boundary policies."""
        return {
            "lumped_elements": summarized_elements(plan, electrostatic_realization),
            "terminals": [
                {"name": item.name, "net_id": item.net_id} for item in self.terminals
            ],
            "ground_net_ids": list(self.ground_net_ids),
            "save_fields": self.save_fields,
            "unassigned_conductor_policy": self.unassigned_conductor_policy,
            "exterior_boundary_policy": self.exterior_boundary_policy,
        }


__all__ = ["ElectrostaticSim"]
