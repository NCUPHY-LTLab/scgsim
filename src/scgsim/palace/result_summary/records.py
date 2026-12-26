"""The definition of the result summary ``scgsim.palace.result-summary.v2``: every record, as a ``TypedDict``.

Owns the shape of the file and the meaning of each field; the JSON Schema is derived from it (:mod:`.schema`) and
the writer's records are of these types.  Four rules hold in the whole file:

- A quantity is in its SI unit, and its field's name ends in the unit (``capacitance_farad``).  The convergence
  criteria are the one exception: what they track differs from one to the next, so each names its unit beside
  its numbers (``value_unit``, ``threshold_unit``) with the same words.
- A number is the one SCGSim's result objects give, digit for digit.
- A field that has no value is null, and the record it is in says why in ``null_reasons``.
- No text names a computer, a person or a folder outside the run: names are those of the layout and the plan,
  and every other text is SCGSim's own.

A change of the meaning of a field raises the version, as a change of its name or type does.
"""

from __future__ import annotations

from typing import Annotated, Final, Literal, TypedDict

from scgsim.contracts.palace_convergence import Quantity, Test
from scgsim.contracts.palace_run_folder import ExecutionStage
from scgsim.contracts.record_schema.markers import (
    Doc,
    ExclusiveMinimum,
    Minimum,
    MinProperties,
    Pattern,
)
from scgsim.palace.results.inspection_records import FailureCategory

ResultSummaryVersion = Literal["scgsim.palace.result-summary.v2"]
"""The type of a summary's ``schema`` field: the one value a file of this definition carries."""

RESULT_SUMMARY_SCHEMA: Final[ResultSummaryVersion] = "scgsim.palace.result-summary.v2"

Sha256 = Annotated[str, Pattern("^[0-9a-f]{64}$")]
PALACE_VERSION_PATTERN: Final = (
    r"^(v?[0-9]+\.[0-9]+\.[0-9]+(-[0-9]+-g[0-9a-f]{7,40})?|[0-9a-f]{7,40})(-dirty)?$"
)
"""A release number, a commit, or a commit after a release, as ``git describe`` writes them and Palace prints them."""
Count = Annotated[int, Minimum(0)]
Positive = Annotated[float, ExclusiveMinimum(0)]
NonNegative = Annotated[float, Minimum(0)]
Matrix = list[list[float]]

Problem = Literal["Electrostatic", "Eigenmode", "Driven"]
Route = Literal["A", "B"]
InterfaceType = Literal["MA", "MS", "SA"]
CorrectionStatus = Literal["corrected", "replaced", "kept_raw"]
RunStatus = Literal["completed", "failed", "not_recorded"]
Verdict = Literal["converged", "not_converged", "not_declared"]
ValueUnit = Literal["farad", "hertz", "dimensionless"]
ThresholdUnit = Literal["percent", "farad", "hertz", "dimensionless"]
SummaryStopReason = Literal[
    "converged",
    "pass_limit_reached",
    "ended_before_pass_limit",
    "time_limit",
    "cancelled",
    "run_failed",
    "stop_escalated",
    "reason_not_recorded",
    "not_started",
]


class _Nullable(TypedDict, total=False):
    """A record with a field that can be null; ``null_reasons`` is there only when one is."""

    null_reasons: Annotated[
        dict[str, str],
        MinProperties(1),
        Doc("Why each null field of this record is null, by the field's name."),
    ]


class ResultSummary(_Nullable):
    """What one Palace run gave, for a reader without SCGSim.

    Quantities are in SI units, named in the field. A null field has its reason in null_reasons of the same record.
    """

    schema: ResultSummaryVersion
    scgsim_version: Annotated[str, Doc("The SCGSim that wrote this file.")]
    source: SummarySource
    palace: SummaryPalace
    run: SummaryRun
    convergence: SummaryConvergence
    physics: Annotated[
        ElectrostaticPhysics | EigenmodePhysics | DrivenPhysics | None,
        Doc(
            "The results of the calculation source.problem names; null for a run that did not complete, and for "
            "a Driven run whose adaptive sweep did not converge."
        ),
    ]
    last_finished_pass: Annotated[
        FinishedPassPhysics | None,
        Doc(
            "The last pass that a run finished which did not complete. It is not the run's result: the run may "
            "have been going to refine the mesh further. Null for a completed run."
        ),
    ]
    benchmark: Annotated[
        SummaryBenchmark | None,
        Doc("What the run cost; null for a run that did not complete."),
    ]


# ---- Where the run came from and how it ended -------------------------------------------------------------


class SummarySource(_Nullable):
    """What was calculated, by the ids that tie the file to its inputs."""

    problem: Problem
    route: Annotated[
        Route,
        Doc("How conductors are modeled: A as sheets, B as solids with thickness."),
    ]
    handoff_id: Annotated[
        str, Doc("The id prepare_handoff() gave the prepared run folder.")
    ]
    handoff_scgsim_version: Annotated[
        str, Doc("The SCGSim that prepared the run folder.")
    ]
    input_id: Annotated[
        Sha256 | None,
        Doc(
            "The id of the input package the run was prepared from; null without a package."
        ),
    ]
    input_scgsim_version: Annotated[
        str | None,
        Doc("The SCGSim that wrote the input package; null without a package."),
    ]


class SummaryPalace(_Nullable):
    """The Palace the run script found, as it was recorded before the solve."""

    version: Annotated[
        str | None,
        Pattern(PALACE_VERSION_PATTERN),
        Doc(
            "The release number or commit Palace printed as its version; null when it printed anything else."
        ),
    ]
    upstream_release: Annotated[
        str | None,
        Doc("The Palace release that version is, when SCGSim recognizes it."),
    ]
    executable_sha256: Annotated[
        Sha256 | None,
        Doc("The program the run script started: Palace's wrapper or its binary."),
    ]
    binary_sha256: Annotated[Sha256 | None, Doc("The Palace binary that solves.")]


class SummaryRun(_Nullable):
    """How the run ended."""

    status: Annotated[
        RunStatus,
        Doc(
            "not_recorded: the folder has no record of an end. The run was not started, has not ended, or was "
            "ended (a cancelled job) before its script could record it."
        ),
    ]
    stage: Annotated[
        ExecutionStage | None,
        Doc(
            "The last stage the run reached: the check of the nodes, the check that Palace takes the "
            "configuration, or the solve."
        ),
    ]
    solve_started: Annotated[bool | None, Doc("Whether Palace was started to solve.")]
    failure: Annotated[RunFailure | None, Doc("Why a failed run failed.")]


class RunFailure(_Nullable):
    """Why a run failed."""

    cause: FailureCategory
    exit_code: Annotated[
        int | None,
        Minimum(1),
        Doc(
            "The exit code of the step that failed: the check, Palace, or the program that writes Palace's output "
            "to the log. For convergence_stop it is Palace's, also when the program that watches the convergence "
            "failed itself. Null when no step ended with an error, or when Palace's own code is not known."
        ),
    ]
    explanation: Annotated[str, Doc("The cause as a sentence.")]


# ---- Convergence ------------------------------------------------------------------------------------------


class SummaryConvergence(_Nullable):
    """The convergence the user declared, what each pass gave, and why the run stopped."""

    verdict: Annotated[
        Verdict | None,
        Doc(
            "converged: every criterion held for enough passes in a row. not_converged: criteria were declared "
            "and that did not happen. not_declared: the user declared none."
        ),
    ]
    stop_reason: Annotated[
        SummaryStopReason | None, Doc("Why no further pass was solved.")
    ]
    converged_at_pass: Annotated[
        int | None, Doc("The pass at which the criteria had held for enough passes.")
    ]
    passes_allowed: Annotated[
        Count | None, Doc("How many passes the run's pass limit allows.")
    ]
    passes_in_a_row: Annotated[
        Count | None, Doc("How many passes in a row every criterion must hold.")
    ]
    criteria: list[SummaryCriterion]
    passes: Annotated[
        list[SummaryPass],
        Doc(
            "The passes solved, in order: one for a run without refinement, none for a run that solved nothing "
            "or has no record of an end. The results are those of the last one."
        ),
    ]


class SummaryCriterion(TypedDict):
    """One declared criterion. It holds when what test measures is at most the threshold.

    For the quantity s_matrix, it holds when that is below the threshold.
    """

    name: str
    quantity: Quantity
    value_unit: Annotated[ValueUnit, Doc("The unit of the tracked values.")]
    test: Annotated[
        Test,
        Doc(
            "percent_change: the change from the pass before, in percent of the value. absolute_change: that "
            "change in the value's unit. at_most: the value itself."
        ),
    ]
    threshold: Positive
    threshold_unit: Annotated[
        ThresholdUnit, Doc("The unit of threshold and of each measured number.")
    ]


class SummaryPass(_Nullable):
    """One pass: a solve on one mesh. Each later pass has a finer mesh."""

    number: Annotated[int, Minimum(1), Doc("1 is the solve on the prepared mesh.")]
    mesh_elements: Annotated[Count | None, Doc("The mesh elements.")]
    degrees_of_freedom: Annotated[Count | None, Doc("The unknowns Palace solved for.")]
    tracked: Annotated[
        list[TrackedCriterion] | None,
        Doc(
            "What each declared criterion read, in the order of criteria; null for a pass without a record."
        ),
    ]


class TrackedCriterion(TypedDict):
    """One criterion at one pass."""

    criterion: Annotated[str, Doc("The name of the criterion in criteria.")]
    holds: bool
    values: list[TrackedValue]


class TrackedValue(_Nullable):
    """One number a criterion reads. For s_matrix, the value is the largest magnitude in the sweep."""

    name: str
    value: Annotated[float | None, Doc("In the criterion's value_unit.")]
    measured: Annotated[
        float | None,
        Doc("What is compared with the threshold, in the criterion's threshold_unit."),
    ]
    holds: bool


# ---- Electrostatic ----------------------------------------------------------------------------------------


class ElectrostaticPhysics(_Nullable):
    """The capacitance between the terminals."""

    conventions: CapacitanceConventions
    terminals: Annotated[
        list[SummaryTerminal], Doc("The rows and columns of every matrix, in order.")
    ]
    reference: ZeroVoltReference
    capacitance_farad: Annotated[
        Matrix, Doc("The Maxwell capacitance matrix, as solved.")
    ]
    surface_correction: Annotated[
        SurfaceCorrection | None,
        Doc(
            "The Surface-EPR correction applied to the surfaces; null when none was applied."
        ),
    ]


class CapacitanceConventions(TypedDict):
    """How to read a matrix: entry [i][j] is the charge on terminal i per volt on terminal j, the others at 0 V."""

    matrix: Literal["maxwell"]
    matrix_axes: list[Literal["charge_terminal", "voltage_terminal"]]


class SummaryTerminal(TypedDict):
    """One terminal."""

    name: str
    net: Annotated[str, Doc("The net whose conductors the terminal is.")]


class ZeroVoltReference(TypedDict):
    """What is held at 0 V, which every voltage is measured from."""

    nets: list[str]
    conductors: list[str]
    outer_boundary: Annotated[
        bool, Doc("Whether the outer faces of the model are held at 0 V too.")
    ]


class SurfaceCorrection(TypedDict):
    """Each surface's energy as solved and as corrected.

    For terminal voltages v, 1/2 v^T M v is the electric energy in the surface with its matrix M, and that over
    1/2 v^T C v, with C the Maxwell matrix, is its participation.
    """

    record_sha256: Annotated[Sha256, Doc("The correction record, by its content.")]
    surfaces: list[CorrectedSurface]


class CorrectedSurface(_Nullable):
    """One surface, before and after the correction."""

    name: str
    interface: InterfaceType
    status: Annotated[
        CorrectionStatus,
        Doc(
            "corrected: the factor was applied. replaced: the corrected surfaces of its conductor already "
            "count it. kept_raw: the solved value stays."
        ),
    ]
    factor: Annotated[
        float | None, Doc("The correction factor; null for a surface kept as solved.")
    ]
    solved_energy_matrix_farad: Matrix
    corrected_energy_matrix_farad: Annotated[
        Matrix | None, Doc("Null for a replaced surface.")
    ]


# ---- Eigenmode --------------------------------------------------------------------------------------------


class EigenmodePhysics(TypedDict):
    """The resonant modes."""

    modes: list[SummaryMode]


class SummaryMode(_Nullable):
    """One mode."""

    mode: Annotated[int, Minimum(1), Doc("Palace's number of the mode.")]
    frequency_hertz: Positive
    quality_factor: Annotated[
        Positive | None,
        Doc(
            "Q from the losses the model solves; null for a mode that loses nothing. Surface films are not in it."
        ),
    ]
    junctions: list[JunctionParticipation]
    interfaces: list[InterfaceParticipation]


class JunctionParticipation(TypedDict):
    """The energy in the inductance of one junction, or other inductive sheet, over the mode's electric energy."""

    name: str
    participation: Annotated[
        float, Doc("With Palace's sign, which follows the direction of the sheet.")
    ]


class InterfaceParticipation(_Nullable):
    """The share of the mode's electric energy in one surface's thin film, as solved."""

    name: str
    interface: InterfaceType
    margin_meter: Annotated[
        NonNegative,
        Doc(
            "How far from the gap edges the counted part starts; 0 is the whole surface. The parts of one surface "
            "overlap and are not added."
        ),
    ]
    participation: NonNegative
    film_thickness_meter: Positive
    film_relative_permittivity: Positive
    film_loss_tangent: Annotated[NonNegative | None, Doc("Null when none was given.")]


# ---- Driven -----------------------------------------------------------------------------------------------


class DrivenPhysics(TypedDict):
    """The S-parameters, in the names and axes of scnsim.scattering."""

    conventions: ScatteringConventions
    ports: Annotated[
        list[ScatteringPort], Doc("The rows and columns of the S-matrix, in order.")
    ]
    frequencies_hertz: list[Positive]
    s_real: Annotated[list[Matrix], Doc("s_real[f][i][j]: into port j, out of port i.")]
    s_imag: Annotated[list[Matrix], Doc("s_imag[f][i][j]: into port j, out of port i.")]


class ScatteringConventions(TypedDict):
    """How to read the S-matrix. With this time dependence, the phase of a delay falls with frequency."""

    time_dependence: Literal["exp(+i*omega*t)"]
    matrix_axes: list[Literal["frequency", "output_port", "input_port"]]
    waves: Literal["power waves, real reference impedance per port"]
    s_unit: Literal["dimensionless"]


class ScatteringPort(_Nullable):
    """One port."""

    id: str
    reference_impedance_ohm: Annotated[
        Positive | None,
        Doc("Null for a port that has no single reference impedance (a wave port)."),
    ]


# ---- A run that did not complete --------------------------------------------------------------------------


class FinishedPassPhysics(_Nullable):
    """What the last finished pass gave."""

    number: Annotated[int, Minimum(1), Doc("The number of the pass in convergence.")]
    physics: Annotated[
        ElectrostaticPhysics | EigenmodePhysics | DrivenPhysics | None,
        Doc(
            "The numbers of that pass, in the form of the physics of a completed run; null for a Driven pass "
            "whose adaptive sweep did not converge, or whose log does not say whether it did."
        ),
    ]


# ---- Cost -------------------------------------------------------------------------------------------------


class SummaryBenchmark(TypedDict):
    """What the run cost."""

    solve_time_second: Annotated[
        NonNegative,
        Doc(
            "From the start of Palace to the end of the last pass, all passes together."
        ),
    ]
    peak_node_memory_byte: Annotated[
        NonNegative,
        Doc("The peak memory of one computer, of the one where it was highest."),
    ]
    peak_process_memory_byte: Annotated[
        NonNegative,
        Doc("The peak memory of one process, of the one where it was highest."),
    ]
    process_count: Annotated[int, Minimum(1)]
    threads_per_process: Annotated[int, Minimum(1)]
