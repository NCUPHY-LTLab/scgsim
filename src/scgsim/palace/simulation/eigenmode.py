"""The Eigenmode problem: the plan's lumped elements as ports, the EPR selection, the mode controls and the Eigenmode config.

Everything else (the plan with its vacuum, Surface EPR and lumped elements, route, mesh controls, ``mesh()``,
``simulation_drc``, the summaries and the handoff) is ``PalaceSimulation`` in ``core``; this file shows only what
the Eigenmode problem adds, ``reuse_mesh()`` among it: a returned run's mesh in place of ``mesh()``, to solve
again with other lumped R, L and C (``reuse``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, ClassVar

from scgsim.contracts.palace_run_folder import (
    INDEX_MAP,
    MATERIAL_RESOLUTION,
    NUMERICAL_CONTROLS,
    PORT_INFORMATION,
)
from scgsim.geometry.source.plan_snapshot import GeometryPlanSnapshot
from scgsim.palace.reports.resolved_result import ResolvedPalaceResult
from scgsim.refusal import Declared

from ..config.config import build_eigenmode_config
from ..config.config_records import EigenmodeSettings, PortConfigBuildResult
from ..config.files import MetadataFile
from ..config.index import EprRequest, check_epr_request
from ..config.numerical import PROBLEM_DEFAULTS, ProblemDefaults
from ..source.lumped_elements import (
    eigenmode_ports,
    eigenmode_realization,
    eigenmode_report,
    summarized_elements,
)
from ..source.ports import RequestedPort
from .core import PalaceSimulation, index_map


@dataclass
class EigenmodeSim(PalaceSimulation):
    """Prepare an SGB-authored Eigenmode mesh, config, and manual handoff.

    The lumped elements are the plan's: each with a value is a Palace ``LumpedPort``, and so is an excitation port,
    as its impedance.  An open one is only its sheet in the mesh (``scgsim.palace.source.lumped_elements``).
    The calls run in this order; each later call needs the earlier ones::

        plan.set_surface_epr(specs)  # optional, on the plan: without it, no Surface EPR
        plan.set_lumped_elements([LumpedElement("chip/P1", inductance_h=10e-9)])
        sim = EigenmodeSim()
        sim.set_plan(plan.prepare())
        sim.set_output_dir("runs/xmon")
        sim.set_route("B")  # optional: Route B is the default
        sim.set_eigenmode(num_modes=2, target=4e9)
        sim.set_numerical(amr_max_passes=0)
        sim.mesh()
        sim.write_config()
        sim.prepare_handoff(
            profile="direct-local", executable="palace", resources={"processes": 1}
        )
    """

    epr_request: EprRequest | None = None
    num_modes: int = 10
    target_hz: float | None = None
    eigenmode_tolerance: float = 1e-6
    save_fields: int = 0

    problem = "Eigenmode"
    numerical_defaults: ClassVar[ProblemDefaults] = PROBLEM_DEFAULTS[problem]

    def set_epr_request(
        self,
        *,
        surface_interfaces: Sequence[str] | None = None,
        bulk_domain_ids: Sequence[str] | None = None,
        port_names: Sequence[str] | None = None,
    ) -> None:
        """Select reported EPR quantities without changing the physical solve; stored as an ``EprRequest``.

        ``write_config()`` refuses a selection that names a binding the config does not have, such as an open element.

        Raises:
            TypeError: a selection is not a sequence of IDs.
            ValueError: a selection holds an empty or repeated ID, or an interface other than MA, MS, SA.
        """
        self.epr_request = EprRequest.selected(
            surface_interfaces=surface_interfaces,
            bulk_domain_ids=bulk_domain_ids,
            port_names=port_names,
        )
        self._fall_back("set_epr_request")

    def set_eigenmode(
        self,
        *,
        num_modes: int = 10,
        target: float | None = None,
        tolerance: float = 1e-6,
        save: int = 0,
    ) -> None:
        """Set the number of modes, the target frequency (Hz), the solver tolerance and the saved fields.

        ``write_config()`` needs a ``target``: Palace finds the modes whose frequency is above it.  Each call sets all
        four, so one that changes another setting gives the target again.

        All values are checked (``EigenmodeSettings``) before any is stored.

        Raises:
            ValueError: a value is not positive (``save``: negative).
            TypeError: ``save`` is not an integer.
        """
        settings = EigenmodeSettings(
            num_modes=num_modes, target_hz=target, tolerance=tolerance, save_fields=save
        )
        self.num_modes = settings.num_modes
        self.target_hz = settings.target_hz
        self.eigenmode_tolerance = settings.tolerance
        self.save_fields = settings.save_fields
        self._fall_back("set_eigenmode")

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
        amr_max_passes: int | None = None,
        amr_nonconformal: bool | None = None,
        amr_nc_levels: int | None = None,
        amr_max_unknowns: int | None = None,
        amr_tolerance: float | None = None,
        amr_update_fraction: float | None = None,
        save_adapt_iterations: bool | None = None,
        save_adapt_mesh: bool | None = None,
        estimator_mg: bool | None = None,
        output_paraview: bool | None = None,
        output_grid_function: bool | None = None,
    ) -> None:
        """Set solver, FEM, AMR, and output controls for the next config write; stored as ``NumericalControls``.

        ``amr_max_passes`` is Palace ``MaxIts``. ``amr_nonconformal`` is Palace
        ``Model.Refinement.Nonconformal``. Omitted AMR controls retain their
        settings. New Eigenmode requests use NC and require explicit case
        controls before config generation; max passes zero disables AMR.
        ``amr_nc_levels`` sets native ``MaxNCLevels``; zero means no limit.
        ``amr_max_unknowns`` sets native ``MaxSize``: no further refinement once a solved pass had more
        unknowns; zero means no limit.  ``column_ordering`` sets how the direct solver orders the matrix, in
        Palace's spelling (``"METIS"``, ``"ParMETIS"``, ``"AMD"``); omitted, the solver's own.
        Omitted Krylov and nonconformal-level controls retain current choices.
        Explicit ``ksp_type="Default"`` uses Palace's problem-specific default.

        How it differs from ``ElectrostaticSim.set_numerical``: here an omitted ``amr_max_passes``,
        ``amr_nonconformal``, ``amr_max_unknowns``, ``amr_tolerance`` or ``amr_update_fraction`` keeps its
        current value; there each takes its default (0, False, None, 0.01, None).

        Raises:
            ValueError: a control is out of its range or choices.
            TypeError: a control has the wrong type.
        """
        self._set_numerical(
            self.numerical.with_given(
                order=order,
                tolerance=tolerance,
                max_iterations=max_iterations,
                solver_type=solver_type,
                preconditioner=preconditioner,
                device=device,
                ksp_type=ksp_type,
                column_ordering=column_ordering,
                amr_max_passes=amr_max_passes,
                amr_nonconformal=amr_nonconformal,
                amr_nc_levels=amr_nc_levels,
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
        """Use the mesh ``source`` solved at pass ``pass_number`` in place of ``mesh()``, to solve it again.

        ``source`` is ``resolve_palace_result(...)`` of a completed Eigenmode run.  The bound plan may differ
        from that run's only in the R, L and C of its lumped elements, an open one among them: the same layout,
        stack, materials, Nets, vacuum region, lumped-element sheets, Surface-EPR specs and route.  Nothing is
        built or meshed and no Gmsh runs: the output folder, which must be empty and outside the returned run,
        gets the returned run's geometry and mesh records and the chosen mesh, ``palace.msh`` for pass 1 and the
        adapted mesh Palace saved for a later pass (``palace.meshgz``), with ``metadata/reused_mesh.json``: the
        returned run's handoff id, the pass, the mesh's SHA-256, the Palace that wrote it and each lumped value
        that changed.

        A pass after the first needs a returned run that saved its meshes, with
        ``set_numerical(save_adapt_mesh=True)``, and not ``save_adapt_iterations=False`` for a pass before its last.
        The run does not refine the mesh: ``write_config()`` refuses ``amr_max_passes`` other than 0.  It reports its
        own status, convergence and cost.

        Returns:
            The path of the mesh input in the output folder.

        Raises:
            TypeError: ``source`` is not a resolved result, or ``pass_number`` is not an integer.
            ValueError: no plan is bound or no output folder is set; ``source`` is not a completed Eigenmode
                run; the pass is not one it solved or it saved no mesh of it; the saved mesh disagrees with
                the pass's ``palace.json``; the run itself reused a refined mesh and solved on other cells than it
                has; the plan builds other geometry; the returned run's ``Model.L0`` is not this SCGSim's; or the
                output folder is not empty or overlaps the returned run.
        """
        return self._reuse_pass_mesh(source, pass_number)

    def write_config(self) -> Path:
        """Write ``config.json`` and its metadata for the current mesh, ports and Eigenmode settings.

        Returns:
            The path of the written ``config.json``.

        Raises:
            ValueError: ``mesh()`` has not built the current mesh, AMR is left open (or, on a reused mesh, set
                to refine), ``set_eigenmode(target=...)`` was not called, the config refuses the bindings, or the
                EPR request names a binding the config does not have.
            FileNotFoundError: a file of the current mesh is gone from the run folder.
        """
        common = self._start_config()
        # Palace requires a target, and which modes it finds depends on it: SCGSim has none to assume.
        if self.target_hz is None:
            raise ValueError(
                Declared(
                    "the simulation",
                    "the call order: call set_eigenmode(target=...), in hertz, before write_config(), and give the "
                    "target again in each later call, which sets all of its settings",
                ).refusal("has no target frequency to search for modes from")
            )
        result = build_eigenmode_config(
            common, ports=self._resolved_ports, eigenmode=self._eigenmode_settings()
        )
        open_elements = {
            port.name for port in self._resolved_ports if port.open_circuit
        }
        check_epr_request(self.epr_request, result.index_entries, open_elements)
        return self._finish_config(result.config, self._metadata(result))

    def _eigenmode_settings(self) -> EigenmodeSettings:
        """The mode controls as the config reads them, checked again in case an attribute was assigned."""
        return EigenmodeSettings(
            num_modes=self.num_modes,
            target_hz=self.target_hz,
            tolerance=self.eigenmode_tolerance,
            save_fields=self.save_fields,
        )

    def _metadata(self, result: PortConfigBuildResult) -> tuple[MetadataFile, ...]:
        """The metadata files written with ``config.json``, by run-folder path, in the order they are written."""
        extra = (
            {}
            if self.epr_request is None
            else {"epr_request": self.epr_request.to_payload()}
        )
        return (
            MetadataFile(INDEX_MAP, index_map(result.index_entries, **extra)),
            MetadataFile(
                MATERIAL_RESOLUTION,
                {"schema_version": 1, "solution_volumes": result.material_resolution},
            ),
            MetadataFile(
                PORT_INFORMATION,
                {"schema_version": 1, "ports": result.port_information},
            ),
            MetadataFile(NUMERICAL_CONTROLS, self.numerical.to_payload()),
        )

    # ---- The core's questions ------------------------------------------------------------------------

    def _lumped_ports(self, plan: GeometryPlanSnapshot) -> list[RequestedPort]:
        """Every lumped element of ``plan``, in its number's order: element n is ``P<n>``."""
        return eigenmode_ports(plan)

    def _lumped_element_report(self, plan: GeometryPlanSnapshot) -> tuple[str, ...]:
        """Each element as a ``LumpedPort``, or as open, and each authored sheet that carries none as not modeled."""
        return eigenmode_report(plan)

    def _problem_summary(self, plan: GeometryPlanSnapshot) -> dict[str, Any]:
        """The lumped elements as Eigenmode realizes them, the EPR selection and the mode controls."""
        return {
            "lumped_elements": summarized_elements(plan, eigenmode_realization),
            "epr_request": None
            if self.epr_request is None
            else asdict(self.epr_request),
            "num_modes": self.num_modes,
            "target_hz": self.target_hz,
            "eigenmode_tolerance": self.eigenmode_tolerance,
            "save_fields": self.save_fields,
        }


__all__ = ["EigenmodeSim"]
