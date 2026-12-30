"""What every Palace simulation shares: the plan it is bound to, the geometry settings, ``mesh()`` and the handoff.

``PalaceSimulation`` is the base of ``EigenmodeSim``, ``ElectrostaticSim`` and ``DrivenSim``.  It owns the calls that do
not depend on the problem: binding a plan, the output folder, the route, the mesh controls, the
convergence declaration, ``input_summary()``, ``mesh()``, ``simulation_drc``, ``mesh_summary()`` and
``prepare_handoff()``.  The vacuum region, the Surface-EPR specs and the lumped elements are the plan's: the
simulation reads them from the snapshot it is bound to.
A problem class adds its own setters, its numerical defaults and ``write_config()``, and answers what the
core asks of it: the class attributes and methods under "What a problem adds" below.

Which call needs which stage, and how far each call falls back, is the table in ``lifecycle``; this module
only applies it.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal, TypeVar

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    CONVERGENCE_PLAN,
    INDEX_MAP,
    INDEX_MAP_SCHEMA_VERSION,
    REUSED_MESH_RECORD,
    ProblemName,
    read_json,
)
from scgsim.geometry.models.physical import ApproximationProfile
from scgsim.geometry.source.plan import GeometryPlan, simulation_plan
from scgsim.geometry.source.plan_snapshot import GeometryPlanSnapshot
from scgsim.geometry.source.summary import InputSummary, summarize_geometry_input
from scgsim.meshing import Budgets, MesherOptions, SizingRecipe
from scgsim.palace.reports.resolved_result import ResolvedPalaceResult
from scgsim.refusal import Declared, found_text

from ..config.config_keys import require_known_keys
from ..config.config_records import ConfigInput
from ..config.controls_fit import check_controls_fit
from ..config.convergence import ConvergenceDeclaration, Criterion, CriterionGroup
from ..config.convergence_plan import PlanContext, convergence_plan
from ..config.files import MetadataFile, persist_problem_files
from ..config.index import IndexEntry
from ..config.mesh_attributes import require_attributes_in_mesh
from ..config.numerical import (
    PROBLEM_DEFAULT,
    NumericalControls,
    ProblemDefault,
    ProblemDefaults,
)
from ..input_package.package import InputPackage
from ..input_package.problems import differences
from ..input_package.write import write_input_package
from ..mesh.build import (
    MeshBuildResult,
    RouteGeometry,
    build_route_geometry,
    mesh_route_geometry,
)
from ..mesh.controls import MeshControls
from ..mesh.summary import MeshSummary, summary_from_files
from ..run.handoff import HandoffPlan, write_handoff
from ..run.node_check import SLOWDOWN_LIMIT
from ..run.settings import execution_settings
from ..source.inputs import stack_materials
from ..source.layout_ports import LayoutGeometryRequest, layout_geometry_request
from ..source.ports import LayoutPortBinding, RequestedPort
from ..source.surface_epr import SurfaceEprSpecs
from ..source.workflow import (
    SET_ROUTE,
    SIMULATION_DRC,
    GeometrySettings,
    RouteCall,
    checked_route_setting,
    route_profile,
)
from .drc import SimulationDrcReport, check_meshing_stage, run_stages
from .lifecycle import CALLS, Call, Stage
from .reuse import reused_pass_mesh

_WHERE_MESH_AGAIN = "the run folder: call mesh() or reuse_mesh() again"
_WHERE_REUSE_AGAIN = "the run folder: call reuse_mesh() again, into an empty folder"
_WHERE_NUMERICAL_ARG = "the numerical argument of the simulation"
_WHERE_SET_CONVERGENCE = "the call to set_convergence"

_WHERE_SET_OUTPUT_DIR = "the call to set_output_dir"
_WHERE_SET_PLAN = "the call to set_plan"

_Output = TypeVar("_Output")


@dataclass
class PalaceSimulation(ABC):
    """The shared lifecycle of a Palace simulation; use ``EigenmodeSim``, ``ElectrostaticSim`` or ``DrivenSim``.

    The simulation prepares geometry, mesh, config and manual handoff files; it never runs Palace.
    """

    output_dir: Path | None = None
    route: Literal["A", "B"] = "B"
    approximation_profile: ApproximationProfile | None = None
    mesh_controls: MeshControls = field(default_factory=MeshControls)
    # Filled with the problem's ``numerical_defaults`` on construction and by every ``set_numerical``.
    numerical: NumericalControls = field(default_factory=NumericalControls)
    convergence: ConvergenceDeclaration | None = field(default=None, init=False)
    config_path: Path | None = field(default=None, init=False)
    handoff_plan: HandoffPlan | None = field(default=None, init=False)
    _stage: Stage = field(default=Stage.UNBOUND, init=False, repr=False)
    _plan: GeometryPlanSnapshot | None = field(default=None, init=False, repr=False)
    # The materials the config is checked against: the bound stack's, then those of the stack ``mesh()``
    # prepared.
    _materials: dict[str, Mapping[str, Any]] | None = field(
        default=None, init=False, repr=False
    )
    _mesh_result: MeshBuildResult | None = field(default=None, init=False, repr=False)
    _resolved_ports: list[LayoutPortBinding] = field(
        default_factory=list, init=False, repr=False
    )
    # Whether ``amr_tolerance`` was given rather than filled from the problem's default: with a convergence
    # declaration a given tolerance is refused, a default one is set aside.
    _amr_tolerance_stated: bool = field(default=False, init=False, repr=False)

    # ---- What a problem adds ------------------------------------------------------------------------

    problem: ClassVar[ProblemName]
    """The Palace ``Problem.Type`` this class writes; the mesh summary and the handoff record it."""

    numerical_defaults: ClassVar[ProblemDefaults]
    """The AMR defaults of this problem, for every control a ``NumericalControls`` leaves to the problem."""

    @abstractmethod
    def _lumped_ports(self, plan: GeometryPlanSnapshot) -> list[RequestedPort] | None:
        """The plan's lumped elements as the ports the geometry cuts, or None for a problem that cuts none."""

    @abstractmethod
    def _lumped_element_report(self, plan: GeometryPlanSnapshot) -> tuple[str, ...]:
        """What the problem does with each lumped element of ``plan``, one line each, for ``simulation_drc``."""

    @abstractmethod
    def _problem_summary(self, plan: GeometryPlanSnapshot) -> dict[str, Any]:
        """The problem's own settings and lumped elements, as ``input_summary()`` shows them beside the shared ones."""

    @abstractmethod
    def write_config(self) -> Path:
        """Write ``config.json`` and its metadata for the current mesh; see the problem class."""

    def __post_init__(self) -> None:
        """Check the route setting the constructor was given, and fill the problem's numerical defaults.

        The constructor states a route setting as ``set_route`` does, so it is checked by the same rule
        and a refusal names the constructor.

        Raises:
            ValueError: ``route`` is not ``"A"`` or ``"B"``.
            TypeError: ``approximation_profile`` is neither None nor an ``ApproximationProfile``, or
                ``numerical`` is not a ``NumericalControls``.
        """
        self.route, self.approximation_profile = checked_route_setting(
            self.route,
            self.approximation_profile,
            RouteCall(type(self).__name__, "route={route}"),
        )
        self.numerical = self._with_problem_defaults(self.numerical)

    # ---- Binding and geometry settings --------------------------------------------------------------

    def set_plan(self, snapshot: GeometryPlanSnapshot) -> None:
        """Bind the prepared ``GeometryPlan`` snapshot every later call builds from.

        The snapshot brings the plan's vacuum region and Surface-EPR specs
        (``GeometryPlan.set_vacuum_region``, ``GeometryPlan.set_surface_epr``).

        Raises:
            TypeError: ``snapshot`` is not a ``GeometryPlanSnapshot``.
        """
        if not isinstance(snapshot, GeometryPlanSnapshot):
            raise TypeError(
                Declared(
                    "set_plan() takes a GeometryPlanSnapshot: pass plan.prepare(), not the GeometryPlan",
                    _WHERE_SET_PLAN,
                ).refusal(found_text(type(snapshot).__name__))
            )
        self._plan = snapshot
        self._materials = stack_materials(snapshot.stack)
        self._fall_back("set_plan")
        self._stage = Stage.BOUND

    def set_output_dir(self, path: str | Path) -> None:
        """Select the run folder ``mesh()`` (or ``reuse_mesh()``) writes into; it must be empty then.

        Raises:
            TypeError: ``path`` is not a string or ``Path``.
        """
        if not isinstance(path, (str, Path)):
            raise TypeError(
                Declared(
                    "set_output_dir() takes a path string or Path",
                    _WHERE_SET_OUTPUT_DIR,
                ).refusal(found_text(type(path).__name__))
            )
        self.output_dir = Path(path).expanduser().resolve()
        self._fall_back("set_output_dir")

    def set_route(
        self,
        route: Literal["A", "B"],
        *,
        approximation_profile: ApproximationProfile | None = None,
    ) -> None:
        """Choose how the conductors are modelled: Route ``"A"`` (films as zero-thickness sheets) or ``"B"`` (3D volumes).

        A simulation that never calls ``set_route`` is Route B.  One call states the whole route setting: it
        replaces the route and ``approximation_profile`` together, so nothing survives from an earlier call or
        the constructor.

        ``approximation_profile`` is the ``ApproximationProfile`` the preparation interprets the plan's
        physical layers with, used as given.  Without one, each route has its default:

        * ``set_route("A")`` uses ``thin_film`` (no parameters): the film's thickness is removed and what is
          above it moves down.
        * ``set_route("A", approximation_profile=profile)`` uses ``substrate_face`` or
          ``metal_gap_equivalent`` with their ``film_bindings``.
        * ``set_route("B")`` uses the identity profile ``route_b``, which is also what no call gives.

        Calling it again discards the mesh, config and handoff.

        Raises:
            ValueError: ``route`` is not ``"A"`` or ``"B"``.
            TypeError: ``approximation_profile`` is not an ``ApproximationProfile``.
        """
        self._set_route(route, approximation_profile, SET_ROUTE)

    def _set_route(
        self,
        route: Any,
        approximation_profile: Any,
        call: RouteCall,
    ) -> None:
        """Store the route setting ``call`` states; a refusal names ``call``, where the setting is changed."""
        # Check every value before storing any, so a refused call leaves the earlier setting whole.
        self.route, self.approximation_profile = checked_route_setting(
            route, approximation_profile, call
        )
        self._fall_back("set_route")

    @property
    def surface_epr_specs(self) -> SurfaceEprSpecs | None:
        """The Surface-EPR specs of the bound plan (``GeometryPlan.set_surface_epr``), None when it has none or none is bound.

        With specs, ``mesh()`` cuts their inset margins into the model as bands and ``write_config()`` writes
        their Surface-EPR rows; without them, neither.
        """
        return None if self._plan is None else SurfaceEprSpecs.of_plan(self._plan)

    def set_mesh(
        self,
        *,
        recipe: SizingRecipe | None = None,
        mesher: MesherOptions | None = None,
        budgets: Budgets | None = None,
        quality_threshold: float | None = None,
    ) -> None:
        """Set geometry-mesh controls; every omitted value retains its setting.

        These are the controls of ``scgsim.meshing.mesh_sgb``: ``recipe`` (``FeatureRecipe``,
        ``GlobalSizeRecipe``, ``UniformBoundaryRecipe`` or the report-only ``GmshDefaultRecipe``) chooses
        the initial element sizes, ``mesher`` (``MesherOptions``) the Gmsh algorithms and the geometry
        order, ``budgets`` when the repair loop gives up, and ``quality_threshold`` the minimum signed
        inverse condition number (minSICN) of every tetrahedron (default 0.01).  A mesh that cannot reach
        the threshold raises ``MeshRepairError`` from ``mesh()``, except with ``GmshDefaultRecipe``, whose
        mesh is delivered with its quality reported, not enforced.  Geometry order is independent of
        ``set_numerical(order=...)``.  An unchanged setting keeps the current mesh.
        """
        controls = self.mesh_controls.updated(
            recipe=recipe,
            mesher=mesher,
            budgets=budgets,
            quality_threshold=quality_threshold,
        )
        if controls != self.mesh_controls:
            self.mesh_controls = controls
            self._fall_back("set_mesh")

    def set_convergence(
        self,
        *criteria: Criterion | CriterionGroup | None,
        minimum_converged_passes: int = 1,
    ) -> None:
        """Declare when the run has converged: every criterion holds in ``minimum_converged_passes`` passes in a row.

        Each criterion is a quantity and its threshold (``Capacitance``, ``ModeFrequency``, ``SurfaceEpr``,
        ``ErrorIndicator``; see ``scgsim.palace.config.convergence``).  A pass is one Palace solve: pass 1
        solves the input mesh, and a change criterion compares a pass with the one before it, so it holds
        from pass 2 on.  A call replaces the whole declaration; ``set_convergence(None)`` removes it.  This
        is a problem setting: it keeps the mesh and discards the config and handoff.

        ``write_config()`` then writes the plan the declaration becomes
        (``metadata/palace_convergence_plan.json``), writes Palace's ``Tol`` so small that only
        ``amr_max_passes`` ends the run, and saves every pass.  It refuses a criterion that names a terminal,
        mode, interface kind or margin the config does not have, a stated ``amr_tolerance``,
        ``save_adapt_iterations=False``, and an ``amr_max_passes`` too small for the declaration to hold.
        Palace runs every pass up to ``amr_max_passes``; result reading and the trust report say at which
        pass the run had converged.

        Raises:
            ValueError: no criterion is given, ``None`` comes with criteria, an argument is not a criterion,
                a quantity does not fit this simulation, or ``minimum_converged_passes`` is not an integer of
                at least 1.
        """
        if criteria == (None,):
            self.convergence = None
        elif None in criteria:
            raise ValueError(
                Declared(
                    f"{type(self).__name__}.set_convergence(None, ...)",
                    _WHERE_SET_CONVERGENCE,
                ).refusal(
                    "removes the declaration and declares criteria at once: call set_convergence(None) alone, "
                    "or pass only criteria"
                )
            )
        else:
            self.convergence = ConvergenceDeclaration.declared(
                [item for item in criteria if item is not None],
                minimum_converged_passes=minimum_converged_passes,
                problem=self.problem,
                simulation=type(self).__name__,
            )
        self._fall_back("set_convergence")

    # ---- Inspecting the input -----------------------------------------------------------------------

    def input_summary(self) -> InputSummary:
        """Show the input ``mesh()`` builds from, and the Palace settings, before mesh work.

        The source half is the geometry input and stack ``mesh()`` prepares from the bound plan, so it holds the
        plan's vacuum region, its lumped elements as ports and the route's conductors as the simulation was given them.
        The Palace half shows the route and the approximation profile the preparation uses (the route's default
        included) and the plan's Surface-EPR specs, ``None`` (shown as "not requested") when the plan has none.
        A setup ``mesh()`` refuses while preparing is refused here with the same error, a plan with no vacuum
        included.  Nothing is built or written, and the simulation is left as it was.

        Raises:
            ValueError: no plan is bound, or the preparation refuses the setup.
        """
        plan = self._require("input_summary", self._plan)
        prepared = self._geometry_request(plan).source
        data = summarize_geometry_input(
            prepared.geometry_input, prepared_stack=prepared.stack
        ).data
        data["backend"] = {
            "name": "palace",
            "route": self.route,
            "approximation_profile": route_profile(
                self.route, self.approximation_profile
            ).to_payload(),
            "surface_epr_specs": None
            if self.surface_epr_specs is None
            else self.surface_epr_specs.to_payload(),
            **self._problem_summary(plan),
            "numerical": self.numerical.to_payload(),
            "mesh": self.mesh_controls.to_payload(),
        }
        return InputSummary(data)

    # ---- Meshing ------------------------------------------------------------------------------------

    def mesh(self) -> Path:
        """Discard prior derived state, prepare the source, build the geometry, check it, and mesh it.

        Surface EPR is geometry: ``mesh()`` cuts the inset margins of the plan's Surface-EPR specs into the
        model as bands.  A plan without specs gets no bands.

        Before the mesher starts, the built model goes through the meshing stage of ``simulation_drc``: a
        refusing fine edge or face raises :class:`~scgsim.palace.SimulationDrcError` carrying the same
        report, and the geometry stays in the output folder; warnings do not stop the mesh.

        Returns:
            The path of the written ``palace.msh``.

        Raises:
            ValueError: no plan is bound, no output folder is set, or the preparation or geometry build
                refuses the setup.
            SimulationDrcError: the meshing stage refuses the built model.
        """
        self._fall_back("mesh")
        plan = self._require("mesh", self._plan)
        output_dir = self._output_dir_for("mesh()")
        request = self._geometry_request(plan)
        geometry = build_route_geometry(request.source, output_dir=output_dir)
        check_meshing_stage(geometry, self._lumped_element_report(plan))
        return self._meshed(request, mesh_route_geometry(geometry, self.mesh_controls))

    def _reuse_pass_mesh(self, source: ResolvedPalaceResult, pass_number: int) -> Path:
        """The ``reuse_mesh()`` of the problems that have one: ``mesh()`` with a returned run's mesh for a build."""
        self._fall_back("reuse_mesh")
        plan = self._require("reuse_mesh", self._plan)
        output_dir = self._output_dir_for("reuse_mesh()")
        request = self._geometry_request(plan)
        mesh = reused_pass_mesh(
            source,
            pass_number,
            problem=self.problem,
            request=request,
            output_dir=output_dir,
        )
        return self._meshed(request, mesh)

    def _output_dir_for(self, call: str) -> Path:
        """The output folder ``call`` writes the run folder into; refused when none is set."""
        if self.output_dir is None:
            raise ValueError(
                Declared(
                    "No output folder to mesh into", _WHERE_SET_OUTPUT_DIR
                ).refusal(f"call set_output_dir() before {call}")
            )
        return self.output_dir

    def _meshed(self, request: LayoutGeometryRequest, mesh: MeshBuildResult) -> Path:
        """Hold ``mesh`` with the resolved ports and materials of ``request``: the ``MESHED`` stage ``mesh()`` reaches.

        ``reuse_mesh()`` reaches the same stage with a reused mesh.  Returns the mesh input's path.
        """
        if request.materials is not None:
            self._materials = request.materials
        self._mesh_result = mesh
        self._resolved_ports = request.ports
        self._stage = Stage.MESHED
        return mesh.mesh_path

    @classmethod
    def simulation_drc(
        cls,
        plan: GeometryPlan,
        *,
        route: Literal["A", "B"] = "B",
        approximation_profile: ApproximationProfile | None = None,
    ) -> SimulationDrcReport:
        """Check that this simulation can model and mesh ``plan``, in two stages, and return their report.

        ``plan`` is the ``GeometryPlan`` the simulation will be given, unprepared: the check prepares it, as
        ``set_plan(plan.prepare())`` is given it, and leaves the caller's plan as it was.  Its Nets,
        instances, coupon padding, vacuum region, Surface-EPR specs, port sheets and lumped elements are used
        as the simulation uses them; the check adds none of its own.  A plan without its own vacuum is refused
        with the error ``mesh()`` raises for it.

        The geometry stage runs the preparation and SGB geometry build of ``mesh()`` on the route the
        simulation will use: ``route`` and ``approximation_profile`` are the arguments of ``set_route``, with
        its defaults and refusals, and a refusal names this call.  Without them the check is Route B.
        ``EigenmodeSim`` and ``DrivenSim`` cut the sheet of every lumped element of the plan as its port and
        leave out an authored sheet that carries none, and ``DrivenSim`` refuses a plan that declares no
        ``LumpedPort``; ``ElectrostaticSim`` adds no terminals, which are not needed before meshing, and cuts the
        sheet of each lumped element to the rectangle Eigenmode cuts, left open.  A plan it refuses raises the error
        ``mesh()`` raises, unchanged.
        The bands of the plan's Surface-EPR specs are cut as ``mesh()`` cuts them; a plan without specs gets
        no bands.  The report's ``lumped_elements`` says, one line each, what the simulation does with each
        lumped element of the plan, in the report returned and in the one a refusal carries.

        Only a model that built goes to the meshing stage, ``scgsim.meshing.check_fine_structure``: the fine
        edges and faces the mesher cannot use, each with its location, size, owner and fix.  A refusal there
        raises :class:`~scgsim.palace.SimulationDrcError` carrying both stages; otherwise the
        :class:`~scgsim.palace.SimulationDrcReport` is returned, warnings included.  Nothing is meshed, and
        the geometry is written to a temporary folder that is removed.  ``mesh()`` runs the same meshing
        stage on the model it builds, before the mesher starts.

        A pass means the plan can be modeled on the route and profile checked.  It does not promise that other
        settings (another route or profile, terminals) will model; run that simulation's own ``mesh()`` for
        that.  Route C is
        not a Palace route, so it is refused here as ``set_route`` refuses it.

        Args:
            plan: The ``GeometryPlan`` the simulation will be given, before ``prepare()``.
            route: ``"A"`` or ``"B"``, as ``set_route`` takes it.
            approximation_profile: The ``ApproximationProfile`` ``set_route`` takes; None for the route's
                default (``thin_film`` for Route A, ``route_b`` for Route B).

        Raises:
            TypeError: ``plan`` is not a ``GeometryPlan``, or ``approximation_profile`` is not an
                ``ApproximationProfile``.
            ValueError: ``route`` is not ``"A"`` or ``"B"``.
        """
        plan = simulation_plan(plan, f"{cls.__name__}.simulation_drc")
        sim = cls()
        # The route is checked before the plan is prepared, so a refused route costs no preparation.
        sim._set_route(route, approximation_profile, SIMULATION_DRC)  # noqa: SLF001 -- the check is a classmethod of the same class
        snapshot = plan.prepare()
        sim.set_plan(snapshot)
        return run_stages(
            sim._build_geometry,  # noqa: SLF001 -- the check is a classmethod of the same class
            sim._lumped_element_report(snapshot),  # noqa: SLF001 -- the check is a classmethod of the same class
        )

    def _build_geometry(self, output_dir: str | Path) -> RouteGeometry:
        """Run the preparation and SGB geometry build of ``mesh()`` into ``output_dir``, then stop.

        This is the modeling path ``mesh()`` shares, used by ``simulation_drc``.  The simulation's own
        output folder and mesh state are left as they were.
        """
        plan = self._require("mesh", self._plan)
        return build_route_geometry(
            self._geometry_request(plan).source, output_dir=output_dir
        )

    def _geometry_request(self, plan: GeometryPlanSnapshot) -> LayoutGeometryRequest:
        """Resolve ports and prepare the geometry input of ``plan``, everything before the SGB build.

        ``mesh()``, ``simulation_drc`` and ``input_summary()`` read this one request; it changes no simulation state.
        """
        return layout_geometry_request(
            plan=plan,
            ports=self._lumped_ports(plan),
            settings=GeometrySettings(
                route=self.route,
                approximation_profile=self.approximation_profile,
            ),
        )

    def mesh_summary(self) -> MeshSummary:
        """Detach actual mesh observations and the current FEM topology estimate.

        Raises:
            RuntimeError: ``mesh()`` has not built the current mesh.
        """
        mesh = self._require("mesh_summary", self._mesh_result)
        order = self.numerical.order
        # The constructor and every set_numerical fill the problem's defaults, the FEM order among them.
        assert not isinstance(order, ProblemDefault)
        return summary_from_files(
            mesh.mesh_path,
            mesh.mesh_manifest_path,
            problem=self.problem,
            fem_order=order,
        )

    # ---- Config and handoff -------------------------------------------------------------------------

    def _set_numerical(self, controls: NumericalControls) -> None:
        """Store the controls a ``set_numerical`` call built; the mesh stays, the config is discarded."""
        self.numerical = self._with_problem_defaults(controls)
        self._fall_back("set_numerical")

    def _with_problem_defaults(self, controls: NumericalControls) -> NumericalControls:
        """``controls`` with the problem's defaults filled in: the one place the constructor and ``set_numerical`` share.

        It also records whether ``amr_tolerance`` was given, which a convergence declaration needs to know
        after the default has filled it.
        """
        if not isinstance(controls, NumericalControls):
            raise TypeError(
                Declared("numerical", _WHERE_NUMERICAL_ARG).refusal(
                    f"must be NumericalControls: pass {type(self).__name__}(numerical=NumericalControls(...)) or call set_numerical(...)"
                )
            )
        self._amr_tolerance_stated = controls.amr_tolerance not in (
            PROBLEM_DEFAULT,
            None,
        )
        return controls.with_defaults(self.numerical_defaults)

    def _start_config(self) -> ConfigInput:
        """Discard the previous config and return the shared input of a new config of the current mesh.

        Raises:
            ValueError: ``mesh()`` has not built the current mesh, or the numerical controls do not fit the run
                (``check_controls_fit``).
            FileNotFoundError: a file of that mesh is gone from the run folder.
        """
        self._fall_back("write_config")
        mesh = self._require("write_config", self._mesh_result)
        materials = self._require("write_config", self._materials)
        _check_mesh_files(mesh)
        check_controls_fit(
            self.numerical,
            self.problem,
            convergence=self.convergence,
            amr_tolerance_stated=self._amr_tolerance_stated,
            reuses_mesh=mesh.reused_mesh_record is not None,
        )
        return ConfigInput(
            problem=self.problem,
            groups=mesh.groups,
            mesh_path=mesh.mesh_path,
            materials=materials,
            surface_epr_specs=self.surface_epr_specs,
            numerical=self.numerical,
            convergence_declared=self.convergence is not None,
        )

    def _finish_config(
        self,
        config: Mapping[str, Any],
        metadata: Sequence[MetadataFile],
        removed: Sequence[str] = (),
    ) -> Path:
        """Plan the declared convergence, write each metadata file in order, then ``config.json`` last.

        The plan is derived from the config and the index map in ``metadata`` before anything is written, so a
        criterion the config cannot satisfy leaves the run folder as it was.  Without a declaration an earlier plan is
        removed, and so is each of ``removed``, a file an earlier config of the problem wrote and this one does
        not.  The simulation then reaches ``CONFIG_WRITTEN``.

        Raises:
            ValueError: the config names an attribute that is not a physical group of the mesh in the
                dimension its section needs.
        """
        mesh = self._require("write_config", self._mesh_result)
        config_path = mesh.output_dir / CONFIG
        # Before anything is written: the one point every problem's config goes through.
        require_known_keys(config, self.problem)
        require_attributes_in_mesh(
            config, json.loads(mesh.mesh_manifest_path.read_text(encoding="utf-8"))
        )
        payloads = {item.relative: item.payload for item in metadata}
        plan = (
            None
            if self.convergence is None
            else convergence_plan(
                self.convergence, PlanContext.of(config, payloads[INDEX_MAP])
            )
        )
        self.config_path = persist_problem_files(
            run_folder=mesh.output_dir,
            metadata_files=metadata
            if plan is None
            else (*metadata, MetadataFile(CONVERGENCE_PLAN, plan.to_payload())),
            config_path=config_path,
            config=config,
            removed=(*removed, *((CONVERGENCE_PLAN,) if plan is None else ())),
        )
        self._stage = Stage.CONFIG_WRITTEN
        return config_path

    def prepare_handoff(  # noqa: PLR0913 -- established public handoff API
        self,
        *,
        profile: str,
        executable: str,
        resources: Mapping[str, Any] | None = None,
        setup_commands: tuple[str, ...] = (),
        petsc_options: tuple[str, ...] = (),
        node_check: bool | None = None,
        node_check_slowdown_limit: float = SLOWDOWN_LIMIT,
        expected_palace: Mapping[str, str] | None = None,
    ) -> HandoffPlan:
        """Write the run script, metadata and ``.tar.gz`` archive that hand the run folder to a manual Palace run.

        ``node_check`` turns the check of the job's nodes before the solve on or off; None leaves it to the
        profile, on for both Slurm profiles.  Each rank needs about 1 GiB of memory for it.  A rank fails it when it
        takes more than ``node_check_slowdown_limit`` times its reference: the time of the fastest quarter of the
        ranks, for the memory copies adjusted to how many ranks share its node.

        ``expected_palace`` pins the Palace the script may start, by SHA-256: ``binary_sha256`` of the binary that
        solves and, with ``command_style="wrapper"``, ``executable_sha256`` of the ``palace`` script.  The script
        compares both before the solve and starts no Palace that differs (exit code 4); None pins none.

        Raises:
            ValueError: ``write_config()`` has not written the config of the current mesh, a handoff
                argument is invalid, ``config.json`` names another mesh, or a reused mesh or its record changed since
                ``reuse_mesh()`` wrote it.
            FileNotFoundError: ``config.json``, the mesh, its manifest or the record of a reused mesh is gone from the
                run folder.
        """
        mesh = self._require("prepare_handoff", self._mesh_result)
        self._require("prepare_handoff", self.config_path)
        _check_mesh_files(mesh)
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
        self.handoff_plan = write_handoff(
            mesh.output_dir, problem=self.problem, execution=execution
        )
        self._stage = Stage.HANDED_OFF
        return self.handoff_plan

    def write_input_package(self, path: str | Path) -> InputPackage:
        """Write the run's inputs as one file of data only, for another computer to solve.

        ``path`` is the new ``.tar.gz``.  It holds the mesh, ``config.json`` and their records, and no script,
        setting, local path or name of a person or computer, so no profile, executable or resources are given
        here: whoever runs it gives them, after ``check_input_package(path, expected_input_id=...)``.

        Give them the file and, apart from it, the ``input_id`` of the package this returns.

        Raises:
            ValueError: ``write_config()`` has not written the config of the current mesh, or the record of a reused
                mesh is not the one ``reuse_mesh()`` wrote.
            FileNotFoundError: the mesh, its manifest or the record of a reused mesh is gone from the run folder.
            FileExistsError: ``path`` is there already.
            InputPackageError: a package cannot carry something of this simulation, such as a sweep of more than
                1,048,576 frequencies; nothing is written.
        """
        self._require("write_input_package", self.config_path)
        mesh = self._require("write_input_package", self._mesh_result)
        _check_mesh_files(mesh)
        return write_input_package(mesh.output_dir, path, problem=self.problem)

    # ---- The lifecycle table, applied ---------------------------------------------------------------

    def _require(self, call: Call, output: _Output | None) -> _Output:
        """Return ``output``, held by the stage ``call`` needs; refuse ``call`` if that stage is not reached.

        The stage is the rule; the None test only tells the type checker what the stage guarantees.
        """
        rule = CALLS[call]
        if self._stage < rule.needs or output is None:
            raise rule.error(rule.refusal)
        return output

    def _fall_back(self, call: Call) -> None:
        """Discard every output of a stage after the one ``call`` falls back to."""
        keep = CALLS[call].falls_back_to
        if keep is None or self._stage <= keep:
            return
        if keep < Stage.MESHED:
            self._mesh_result = None
            self._resolved_ports = []
        if keep < Stage.CONFIG_WRITTEN:
            self.config_path = None
        self.handoff_plan = None
        self._stage = keep


def _check_mesh_files(mesh: MeshBuildResult) -> None:
    """Refuse a mesh whose mesh input, mesh manifest or reused-mesh record is gone from the run folder or no longer reads.

    The config is written beside the mesh and the handoff seals both with the manifest, so a run folder
    changed after ``mesh()`` or ``reuse_mesh()`` is refused before anything is written into it.  The record must be
    the one ``reuse_mesh()`` wrote: what reads the folder later cannot tell a missing or another valid one.  It names
    the SHA-256 of the mesh, which the handoff and the input package compare with the file.
    """
    reused = mesh.reused_mesh_record
    record_path = mesh.output_dir / REUSED_MESH_RECORD
    paths = [mesh.mesh_path, mesh.mesh_manifest_path]
    for path in paths if reused is None else [*paths, record_path]:
        if not path.is_file():
            raise FileNotFoundError(
                Declared(f"The current {path.name}", _WHERE_MESH_AGAIN).refusal(
                    f"is missing from {mesh.output_dir}: call mesh() or reuse_mesh() again"
                )
            )
    # Only a check: parsing refuses a manifest that no longer reads as JSON; its content is not needed here.
    json.loads(mesh.mesh_manifest_path.read_text(encoding="utf-8"))
    if reused is not None:
        _require_record_of_reuse(record_path, reused)


def _require_record_of_reuse(path: Path, written: Mapping[str, Any]) -> None:
    """Refuse a reused-mesh record at ``path`` with another content than ``reuse_mesh()`` has ``written``."""
    changed = {
        place: (found, expected)
        for place, found, expected in differences(read_json(path), written)
    }
    if changed:
        # The pass says most to the user, where it is another one.
        place = "source.pass" if "source.pass" in changed else next(iter(changed))
        raise ValueError(
            Declared(f"The current {path.name}", _WHERE_REUSE_AGAIN).refusal(
                f"is not the one reuse_mesh() wrote: {place}: {found_text(*changed[place])}"
            )
        )


def index_map(entries: Sequence[IndexEntry], **extra: Any) -> dict[str, Any]:
    """The ``palace_index_map.json`` payload: the schema, the entries, then the problem's ``extra`` records."""
    return {
        "schema_version": INDEX_MAP_SCHEMA_VERSION,
        "entries": [entry.to_payload() for entry in entries],
        **extra,
    }


__all__ = ["PalaceSimulation"]
