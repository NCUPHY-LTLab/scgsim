"""The physics part of the summary: each problem's results, as its detached result object holds them.

``run_physics`` asks the run for the result of its problem (``electrostatic_result``, ``epr_result``,
``driven_result``) and writes that result's numbers.  A length is the one other unit the results state: a margin
in micrometers, written in meters.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any, assert_never, cast

from scgsim.palace.results.driven import (
    SamplingNotRecordedError,
    SweepNotConvergedError,
    driven_result,
)
from scgsim.palace.results.driven_records import PalaceDrivenResult
from scgsim.palace.results.electrostatic import electrostatic_result
from scgsim.palace.results.electrostatic_records import PalaceElectrostaticResult
from scgsim.palace.results.epr import epr_result
from scgsim.palace.results.resolved_records import ResolvedRunData
from scgsim.palace.results.surface_correction_records import (
    KEPT_RAW,
    REPLACED,
    AppliedSurfaceCorrection,
    SurfaceUnit,
)
from scgsim.semantics.s_parameters import SParameterPort

from .null_reasons import NullReasons
from .records import (
    CorrectedSurface,
    CorrectionStatus,
    DrivenPhysics,
    EigenmodePhysics,
    ElectrostaticPhysics,
    InterfaceParticipation,
    InterfaceType,
    Matrix,
    Problem,
    ScatteringPort,
    SummaryMode,
    SurfaceCorrection,
)


def pass_physics(
    run: ResolvedRunData, why: NullReasons
) -> ElectrostaticPhysics | EigenmodePhysics | DrivenPhysics | None:
    """``run_physics`` of a pass finished by a run that did not complete; also null when the run's log was cut short.

    Such a run may have failed because its log could not be written, and is summarized all the same.
    """
    try:
        return run_physics(run, why)
    except SamplingNotRecordedError as refusal:
        return why.null("physics", str(refusal))


def run_physics(
    run: ResolvedRunData, why: NullReasons
) -> ElectrostaticPhysics | EigenmodePhysics | DrivenPhysics | None:
    """The results of a run; null when a Driven run's adaptive sweep did not converge.

    The S-parameters of such a run are in its folder and are not a result: ``driven_result`` refuses them, and the
    refusal, which names the port and the setting to raise, is the reason written.
    """
    problem = cast(Problem, run.problem)
    match problem:
        case "Electrostatic":
            return _electrostatic(electrostatic_result(run))
        case "Eigenmode":
            return {"modes": [_mode(row) for row in epr_result(run).rows]}
        case "Driven":
            try:
                result = driven_result(run)
            except SweepNotConvergedError as refusal:
                return why.null("physics", str(refusal))
            return _driven(result)
        case _:
            assert_never(problem)


# ---- Electrostatic ----------------------------------------------------------------------------------------


def _electrostatic(result: PalaceElectrostaticResult) -> ElectrostaticPhysics:
    """The Maxwell matrix over the terminals, with the corrected surfaces when the run has a correction."""
    why = NullReasons()
    applied = result.surface_correction
    physics: ElectrostaticPhysics = {
        "conventions": {
            "matrix": "maxwell",
            "matrix_axes": ["charge_terminal", "voltage_terminal"],
        },
        "terminals": [
            {"name": terminal.name, "net": terminal.net_id}
            for terminal in result.terminals
        ],
        "reference": {
            "nets": list(result.reference.net_ids),
            "conductors": list(result.reference.conductor_component_ids),
            "outer_boundary": result.reference.exterior_boundary,
        },
        "capacitance_farad": _matrix(result.capacitance.values_f),
        "surface_correction": why.null(
            "surface_correction",
            # A sealed record that could not be applied left its reason in the provenance.
            result.provenance.get(
                "surface_correction", "the run has no Surface-EPR correction"
            ),
        )
        if applied is None
        else _surface_correction(result, applied),
    }
    return why.attached(physics)


def _surface_correction(
    result: PalaceElectrostaticResult, applied: AppliedSurfaceCorrection
) -> SurfaceCorrection:
    """Each surface's energy matrix as solved and as corrected."""
    return {
        "record_sha256": applied.record_sha256,
        "surfaces": [_corrected_surface(result, unit) for unit in applied.units],
    }


def _corrected_surface(
    result: PalaceElectrostaticResult, unit: SurfaceUnit
) -> CorrectedSurface:
    """One surface before and after; what the correction did not do, it says why."""
    why = NullReasons()
    surface: CorrectedSurface = {
        "name": unit.name,
        "interface": cast(InterfaceType, unit.interface_type),
        "status": cast(CorrectionStatus, unit.status),
        "factor": why.null("factor", unit.reason or "")
        if unit.status == KEPT_RAW
        else unit.factor,
        "solved_energy_matrix_farad": _matrix(
            result.region_capacitance(unit.region).values_f
        ),
        "corrected_energy_matrix_farad": why.null(
            "corrected_energy_matrix_farad", unit.reason or ""
        )
        if unit.status == REPLACED
        else _matrix(result.corrected_capacitance(unit.region).values_f),
    }
    return why.attached(surface)


def _matrix(values: Sequence[Sequence[float]]) -> Matrix:
    return [list(row) for row in values]


# ---- Eigenmode --------------------------------------------------------------------------------------------


def _mode(row: Mapping[str, Any]) -> SummaryMode:
    """One mode: its frequency, its Q, and its participation in each junction and surface film."""
    why = NullReasons()
    mode: SummaryMode = {
        "mode": row["mode"],
        "frequency_hertz": row["frequency_hz"],
        # Palace writes an infinite Q, which JSON has no number for.
        "quality_factor": why.null(
            "quality_factor", "the model loses no energy in this mode, so Q is infinite"
        )
        if math.isinf(row["q"])
        else row["q"],
        "junctions": [
            {"name": item["port_name"], "participation": item["participation"]}
            for item in row["junction"]
        ],
        "interfaces": [_interface(item) for item in row["surface"]],
    }
    return why.attached(mode)


def _interface(item: Mapping[str, Any]) -> InterfaceParticipation:
    """One surface film's participation, with the film it was solved for."""
    film = item["assumptions"]
    why = NullReasons()
    interface: InterfaceParticipation = {
        "name": item["name"],
        "interface": item["interface_kind"],
        "margin_meter": _meters(item["margin_um"]),
        "participation": item["participation"],
        "film_thickness_meter": film["film_thickness_m"],
        "film_relative_permittivity": film["film_relative_permittivity"],
        "film_loss_tangent": why.null(
            "film_loss_tangent", "no loss tangent was given for this film"
        )
        if film["loss_tangent"] is None
        else film["loss_tangent"],
    }
    return why.attached(interface)


def _meters(micrometers: float) -> float:
    """The same decimal number moved six places, so 0.3 um is 3e-07 m and not 2.9999999999999997e-07 m."""
    return float(Decimal(repr(float(micrometers))).scaleb(-6))


# ---- Driven -----------------------------------------------------------------------------------------------


def _driven(result: PalaceDrivenResult) -> DrivenPhysics:
    """The S-matrix at every frequency, in the names and axes of ``scnsim.scattering``."""
    numbers = range(1, len(result.ports) + 1)
    # result.s gives one entry at every frequency; the file has every entry at one frequency.
    entries = [[result.s(output, excited) for excited in numbers] for output in numbers]
    frequencies = range(len(result.frequencies_hz))
    return {
        "conventions": {
            "time_dependence": "exp(+i*omega*t)",
            "matrix_axes": ["frequency", "output_port", "input_port"],
            "waves": "power waves, real reference impedance per port",
            "s_unit": "dimensionless",
        },
        "ports": [_port(port) for port in result.ports],
        "frequencies_hertz": list(result.frequencies_hz),
        "s_real": [
            [[entry[k].real for entry in row] for row in entries] for k in frequencies
        ],
        "s_imag": [
            [[entry[k].imag for entry in row] for row in entries] for k in frequencies
        ],
    }


def _port(port: SParameterPort) -> ScatteringPort:
    """One port; every port SCGSim solves today is a lumped one, with one real reference impedance."""
    return {"id": port.name, "reference_impedance_ohm": port.impedance_ohm}
