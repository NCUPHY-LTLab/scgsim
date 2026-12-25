"""Run a Palace simulation from a prepared plan to a run folder, and read the run Palace returns.

One folder per stage, in the order the work flows:

- ``simulation``: the stage a user drives, the three simulation classes and their lifecycle.
- ``source``: from a bound plan to the input of the geometry build.
- ``mesh``: from that input to ``palace.msh`` with its physical groups and manifest.
- ``config``: from the mesh's groups and the problem's settings to ``config.json`` and the index map.
- ``run``: the run folder handed to Palace, and what Palace returns.
- ``results``: from a returned run folder to the checked records of the run and the detached results it yields:
  an Electrostatic run's capacitance matrices and field basis, an Eigenmode run's EPR and mode fields, a Driven
  run's S-parameters, and two fields compared at one sampling.
- ``result_summary``: a run's outcome as one JSON file (``result.write_summary``), for a program without SCGSim.
- ``reports``: the result a user holds (``resolve_palace_result``, or ``read_unfinished_run`` for a run that did not
  complete) and the notebook views of it.
- ``input_package``: the inputs of a run as one file of data only, which another computer checks and solves.

A public entry point refuses state it cannot run from (no bound plan, a stage called out of order, a name that
binds nothing) with an error that says which call fixes it.  A setting with a documented default, such as Route B
and the numerical controls, keeps that default until the caller sets it.
"""

from scgsim.contracts.palace_convergence import (
    ConvergenceCheck,
    ConvergencePlan,
    ConvergenceVerdict,
)
from scgsim.semantics.s_parameters import SParameterPort, SParameters

from .config.convergence import (
    Capacitance,
    Criterion,
    CriterionGroup,
    ErrorIndicator,
    ModeFrequency,
    SMatrix,
    SurfaceEpr,
)
from .config.driven_sweep import Linear, Log, Points
from .input_package.check import check_input_package
from .input_package.package import InputPackage
from .input_package.problems import InputPackageError
from .reports.driven import DrivenPhysicsReport, DrivenTrustReport
from .reports.epr import show_epr
from .reports.reports import inspect_run_trustworthiness
from .reports.resolved_result import ResolvedPalaceResult, resolve_palace_result
from .reports.trust import PalaceTrustReport
from .reports.unfinished_run import UnfinishedPalaceRun, read_unfinished_run
from .reports.views import PhysicsQuantitiesReport, SimulationBenchmarkReport
from .result_summary.write import write_result_summary
from .results.convergence import SolverEnd
from .results.driven_records import (
    AdaptiveSampling,
    DrivenSurfaceEpr,
    PalaceDrivenResult,
)
from .results.eigenmode_fields import EigenmodeFieldSet
from .results.electrostatic_energy import TerminalEnergies
from .results.electrostatic_fields import ElectrostaticFieldBasis
from .results.electrostatic_records import (
    CapacitanceMatrix,
    GroundReference,
    PalaceElectrostaticResult,
    RegionCapacitance,
    Terminal,
    TerminalBasis,
)
from .results.energy_regions import DomainSelection, EnergyRegion, SurfaceSelection
from .results.epr import epr_result, reanalyze_epr, resolve_epr_result
from .results.epr_records import PalaceEprResult
from .results.field_comparison import FieldComparison, compare_fields
from .results.field_map import FieldMap
from .results.field_sampling import FieldSamples, FieldSampling
from .results.inspection_records import (
    PalaceFailureDiagnosis,
    PalaceResultSelection,
    PassCostRecord,
    SurfaceMarginEprRecord,
    SurfaceMarginEprSeriesSnapshot,
)
from .results.resolved_records import (
    PalaceCost,
    PalacePerformance,
    PalaceProvenance,
    PalaceReturnedReceipt,
    ParsedTable,
)
from .results.surface_correction_flags import UnitFlags
from .results.surface_correction_records import (
    AppliedSurfaceCorrection,
    CorrectedSurfaceEpr,
    SurfaceUnit,
    TypeCorrection,
    UnitCorrection,
)
from .results.surface_correction_report import SurfaceCorrectionReport
from .simulation.drc import SimulationDrcError, SimulationDrcReport, StageResult
from .simulation.driven import DrivenSim
from .simulation.eigenmode import EigenmodeSim
from .simulation.electrostatic import ElectrostaticSim

__all__ = [
    "AdaptiveSampling",
    "AppliedSurfaceCorrection",
    "Capacitance",
    "CapacitanceMatrix",
    "ConvergenceCheck",
    "ConvergencePlan",
    "ConvergenceVerdict",
    "CorrectedSurfaceEpr",
    "Criterion",
    "CriterionGroup",
    "DrivenPhysicsReport",
    "DrivenSim",
    "DrivenSurfaceEpr",
    "DrivenTrustReport",
    "DomainSelection",
    "EigenmodeFieldSet",
    "EigenmodeSim",
    "ElectrostaticFieldBasis",
    "ElectrostaticSim",
    "EnergyRegion",
    "ErrorIndicator",
    "FieldComparison",
    "FieldMap",
    "FieldSamples",
    "FieldSampling",
    "GroundReference",
    "InputPackage",
    "InputPackageError",
    "Linear",
    "Log",
    "ModeFrequency",
    "SMatrix",
    "PalaceCost",
    "PalaceDrivenResult",
    "PalaceElectrostaticResult",
    "PalaceEprResult",
    "PalaceFailureDiagnosis",
    "PalacePerformance",
    "PalaceProvenance",
    "PalaceResultSelection",
    "PalaceReturnedReceipt",
    "PalaceTrustReport",
    "ParsedTable",
    "PassCostRecord",
    "PhysicsQuantitiesReport",
    "Points",
    "RegionCapacitance",
    "ResolvedPalaceResult",
    "SParameterPort",
    "SParameters",
    "SimulationBenchmarkReport",
    "SimulationDrcError",
    "SimulationDrcReport",
    "SolverEnd",
    "StageResult",
    "SurfaceEpr",
    "SurfaceMarginEprRecord",
    "SurfaceMarginEprSeriesSnapshot",
    "SurfaceCorrectionReport",
    "SurfaceSelection",
    "SurfaceUnit",
    "Terminal",
    "TerminalBasis",
    "TerminalEnergies",
    "TypeCorrection",
    "UnfinishedPalaceRun",
    "UnitCorrection",
    "UnitFlags",
    "check_input_package",
    "compare_fields",
    "epr_result",
    "inspect_run_trustworthiness",
    "read_unfinished_run",
    "reanalyze_epr",
    "resolve_epr_result",
    "resolve_palace_result",
    "show_epr",
    "write_result_summary",
]
