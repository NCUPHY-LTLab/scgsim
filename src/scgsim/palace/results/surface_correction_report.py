"""The report of a Surface-EPR edge correction over several modes: mode × unit and mode × interface type.

Each mode is a set of terminal voltages, such as a circuit mode's.  For each one the report lists every corrected
unit and every unit kept raw, then each interface type's total, with the columns the correction is judged by:
Band0 [0, x₀/2), Sidewall, their sum Sidewall + Band0 (the 3D values replaced), Band1 [x₀/2, x₀), the factor F,
F × Band1 (what replaces them), the interior (≥ x₀), before, after, their absolute and relative difference, and
the run's own ratio (Band0 + Band1 + Sidewall) ÷ Band1.  Sidewall and Band0 stay separate columns.  A unit's flags
(its narrowest width w and gap g in µm, whether either is below the 10 µm of the paper, whether it is a junction
lead) and the reason a unit is kept raw are columns too.  The correction's own block says where the record came
from (``origin``: sealed in the run folder, or passed as an argument).  An MA side-wall
row on no gap edge is a unit kept raw (``side wall on no gap edge``), and a type's total gives the sum of those
rows apart (``sidewall_no_gap``), inside ``kept_raw``.  Every value is a participation, a share of the mode's
½ vᴴ C v.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from scgsim.palace.results.detached import plain
from scgsim.palace.results.electrostatic_energy import TerminalEnergies
from scgsim.palace.results.surface_correction_records import (
    AppliedSurfaceCorrection,
    TypeCorrection,
    UnitCorrection,
)

SURFACE_CORRECTION_REPORT_SCHEMA = "scgsim.palace.surface-correction-report.v5"
"""The schema of a report's JSON payload.  v5: an SA unit's bands are measured from the edges of every lumped
sheet beside it too, a port's or an R, L and C's, so its Band0 and Band1 beside a port cover other areas than
v4's, with no change of field (#361).  v4: an SA unit's bands are measured from the edges of its junction
sheets too, so its Band0 and Band1 cover other areas than v3's, with no change of field (#359).  v3: a unit row gives its narrowest width and gap apart
(``narrowest_w_um``, ``narrowest_g_um``) in place of v2's one ``narrowest_w_or_g_um``, and the correction block
its ``origin`` and ``sealed_record_sha256`` (#330).  v2: a type row's ``sidewall_no_gap`` replaces the side-wall
faces on no gap edge that v1 listed on unit and type rows (#336)."""

_COLUMNS = (
    "band0",
    "sidewall",
    "sidewall_plus_band0",
    "band1",
    "factor",
    "factor_times_band1",
    "interior",
    "before",
    "after",
    "absolute_difference",
    "relative_difference",
    "run_ratio",
)


@dataclass(frozen=True)
class SurfaceCorrectionReport:
    """The corrected Surface EPR of several modes, from one result and its applied correction.

    ``modes`` are the energies of each mode's terminal voltages, by mode name, each with its
    ``surface_correction``; ``correction`` is the applied correction, and ``provenance`` the result's.  ``rows()``
    gives one flat row per mode and unit and per mode and type, ``to_payload()`` the whole report as JSON values.
    """

    correction: AppliedSurfaceCorrection
    modes: Mapping[str, TerminalEnergies]
    provenance: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "modes", MappingProxyType(dict(self.modes)))

    def rows(self) -> list[dict[str, Any]]:
        """One row per mode and unit, then per mode and interface type, as plain values."""
        rows: list[dict[str, Any]] = []
        for mode, energies in self.modes.items():
            corrected = energies.surface_correction
            if corrected is None:
                continue
            rows.extend(_unit_row(mode, item) for item in corrected.units.values())
            rows.extend(_type_row(mode, item) for item in corrected.by_type.values())
        return rows

    def to_payload(self) -> dict[str, Any]:
        """The report as JSON values, under ``SURFACE_CORRECTION_REPORT_SCHEMA``."""
        record = self.correction.record
        return {
            "schema_version": SURFACE_CORRECTION_REPORT_SCHEMA,
            "values": "participation",
            "correction": {
                "definition": record.definition,
                "record_sha256": self.correction.record_sha256,
                "origin": self.correction.origin,
                "sealed_record_sha256": self.correction.sealed_record_sha256,
                "factors": [
                    {
                        "interface_type": item.interface_type,
                        "inner_margin_um": item.inner_margin_um,
                        "outer_margin_um": item.outer_margin_um,
                        "factor": item.factor,
                        "scope": item.scope,
                    }
                    for item in record.factors
                ],
                "producer": plain(record.producer),
                "conductor_check": self.correction.conductor_check,
            },
            "result": {
                key: plain(self.provenance.get(key))
                for key in ("handoff_id", "result_folder", "solver_git_tag")
            },
            "modes": [
                {
                    "mode": mode,
                    "voltages_v": {
                        name: _voltage(value)
                        for name, value in energies.voltages_v.items()
                    },
                    "total_energy_j": energies.total_energy_j,
                }
                for mode, energies in self.modes.items()
            ],
            "rows": self.rows(),
        }


def _unit_row(mode: str, item: UnitCorrection) -> dict[str, Any]:
    unit = item.unit
    return {
        "mode": mode,
        "row": "unit",
        "unit": unit.name,
        "interface_type": unit.interface_type,
        "status": unit.status,
        "reason": unit.reason,
        "sidewalls": [wall.name for wall in unit.sidewalls],
        **_columns(item),
        "narrowest_w_um": unit.flags.narrowest_w_um,
        "narrowest_g_um": unit.flags.narrowest_g_um,
        "narrowest_w_or_g": unit.flags.narrowest_w_or_g,
        "junction_lead": unit.flags.junction_lead,
    }


def _type_row(mode: str, item: TypeCorrection) -> dict[str, Any]:
    return {
        "mode": mode,
        "row": "type",
        "interface_type": item.interface_type,
        "corrected_units": list(item.corrected_units),
        "sidewalls": list(item.sidewalls),
        "kept_raw_units": list(item.kept_raw_units),
        **_columns(item),
        "kept_raw": item.kept_raw,
        "sidewall_no_gap": item.sidewall_no_gap,
    }


def _columns(item: UnitCorrection | TypeCorrection) -> dict[str, Any]:
    return {column: getattr(item, column) for column in _COLUMNS}


def _voltage(value: float | complex) -> float | dict[str, float]:
    """A voltage as JSON: a number, or a complex peak phasor as its real and imaginary parts."""
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    return float(value)
