"""Terminal voltages, and their electric energy in total and per region, from a run's named matrices.

``terminal_voltage_vector`` holds the voltage rules every use of terminal voltages shares: the energies here,
``PalaceElectrostaticResult.capacitive_energy_j`` and the field a field basis builds.  Every terminal needs a
finite real or complex voltage, none is taken as 0 V, and complex voltages are peak phasors.

For terminal voltages v over a run's terminals, the electric energy of the whole model is ½ vᴴ C v with the
Maxwell matrix C, and the part of it in one region is ½ vᴴ Cp v with that region's participation-weighted matrix
Cp.  The participation of a region is their ratio, vᴴ Cp v ÷ vᴴ C v.  The denominator is the finite-element
energy alone: a lumped capacitance outside the model is the caller's to add, to its own circuit energy.

Real voltages give ½ vᵀ C v.  Complex voltages are peak phasors and give the conjugate form ½ vᴴ C v; the
time-averaged energy of such a phasor is half of that, and a participation, being a ratio, is the same either
way.  Only the real part of vᴴ M v is energy: for a symmetric M the form is real, and the antisymmetric part of a
matrix a solver wrote, which is round-off, adds only an imaginary part.
"""

from __future__ import annotations

import cmath
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from scgsim.palace.results.energy_regions import EnergyRegion
from scgsim.palace.results.surface_correction_records import CorrectedSurfaceEpr
from scgsim.refusal import Declared, found_text

_WHERE_ENERGIES = "the voltages passed to PalaceElectrostaticResult.energies"


@dataclass(frozen=True)
class TerminalEnergies:
    """The electric energy of one set of terminal voltages: in total, in each region, and each region's share.

    ``voltages_v`` are the voltages evaluated, by terminal name in the run's order.  ``total_energy_j`` is
    ½ vᴴ C v with the Maxwell matrix; ``region_energy_j[region]`` is ½ vᴴ Cp v with the region's matrix, and
    ``participation[region]`` their ratio.  Regions are separate evaluations: overlapping regions (the margins of
    one surface) are each counted whole, so their energies do not add up to anything.  ``surface_correction`` is
    the Surface EPR corrected by the result's edge correction record, beside the participation as solved, or None
    when the result was read without one.
    """

    voltages_v: Mapping[str, float | complex]
    total_energy_j: float
    region_energy_j: Mapping[EnergyRegion, float]
    participation: Mapping[EnergyRegion, float]
    surface_correction: CorrectedSurfaceEpr | None = None


def terminal_energies(
    names: Sequence[str],
    maxwell_f: np.ndarray,
    region_matrices_f: Sequence[tuple[EnergyRegion, np.ndarray]],
    voltages: Mapping[str, complex],
) -> TerminalEnergies:
    """The energies of ``voltages`` from the Maxwell matrix and each region's matrix, all over ``names``.

    Raises:
        ValueError: ``voltages`` leaves out a terminal, names one the run does not have, or holds a value that is
            not a finite number; or the total energy is not positive, so no participation is defined.
    """
    voltage = terminal_voltage_vector(names, voltages, where=_WHERE_ENERGIES)
    total = half_form(maxwell_f, voltage)
    if total <= 0.0:
        raise ValueError(
            Declared("terminal voltages", _WHERE_ENERGIES).refusal(
                f"give a total electric energy ½ vᴴ C v of {total!r} J, which is not positive, so no "
                "participation, a share of it, is defined"
            )
        )
    region_energy = {
        region: half_form(matrix, voltage) for region, matrix in region_matrices_f
    }
    return TerminalEnergies(
        voltages_v=MappingProxyType(
            {name: voltage[position].item() for position, name in enumerate(names)}
        ),
        total_energy_j=total,
        region_energy_j=MappingProxyType(region_energy),
        participation=MappingProxyType(
            {region: energy / total for region, energy in region_energy.items()}
        ),
    )


def terminal_voltage_vector(
    names: Sequence[str], voltages: Mapping[str, complex], *, where: str
) -> np.ndarray:
    """The voltages as a vector over ``names``: real when every voltage is real, complex otherwise.

    ``voltages`` maps each terminal name to its voltage in volts.  Every terminal needs a voltage.  One left out
    is refused, not taken as 0 V: a floating terminal, or one a circuit eliminates, has a voltage of its own,
    which only the caller knows.  ``where`` names the call the voltages were passed to, for the refusal.

    Raises:
        ValueError: ``voltages`` is not a mapping, leaves out a terminal, names one ``names`` does not have, or
            holds a value that is not a finite real or complex number.
    """
    if not isinstance(voltages, Mapping):
        raise ValueError(
            Declared("terminal voltages", where).refusal(
                f"must map each terminal name to its voltage; {found_text(voltages)}"
            )
        )
    unknown = [name for name in voltages if name not in names]
    missing = [name for name in names if name not in voltages]
    if unknown or missing:
        raise ValueError(
            Declared("terminal voltages", where).refusal(
                f"must give one voltage for each terminal of the run, {list(names)}; unknown {unknown}, "
                f"missing {missing}: a terminal left out is not taken as 0 V"
            )
        )
    malformed = {
        name: value
        for name, value in voltages.items()
        if isinstance(value, bool)
        or not isinstance(value, numbers.Complex)
        or not cmath.isfinite(complex(value))
    }
    if malformed:
        raise ValueError(
            Declared("terminal voltages", where).refusal(
                f"must be finite real or complex numbers; {found_text(malformed)}"
            )
        )
    real = all(isinstance(voltages[name], numbers.Real) for name in names)
    return np.array(
        [voltages[name] for name in names], dtype=float if real else complex
    )


def half_form(matrix_f: np.ndarray, voltage: np.ndarray) -> float:
    """½ Re(vᴴ M v) in joules, for M in farads and v in volts."""
    return 0.5 * float(np.real(np.conj(voltage) @ matrix_f @ voltage))
