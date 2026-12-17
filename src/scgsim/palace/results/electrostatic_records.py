"""The detached result of a Palace Electrostatic run: its capacitance matrices over named terminals.

``PalaceElectrostaticResult`` holds the run's terminals as the simulation named them, in Palace's order (their
native ``Index``), the reference their voltages are measured from, the Maxwell capacitance matrix in farads over
them, and the regions whose energy the run integrates, with each region's participation-weighted matrix when the
Palace that ran wrote them.  It holds Python and numpy values only and no handle on the run folder:
``to_payload()`` gives JSON values and ``from_payload()`` reads them back, checked.

The Maxwell matrix is Palace's ``terminal-C``: with terminal j at 1 V and every other terminal and the reference
at 0 V, C[i][j] is the charge on terminal i per volt.  A diagonal entry is a terminal's capacitance to everything
else; an off-diagonal entry is minus the capacitance between two terminals, so it is negative or zero.  The
electric energy of terminal voltages v is ½ vᵀ C v, and a region's matrix Cp gives the part of it in that
region, ½ vᵀ Cp v (``PalaceElectrostaticResult.energies``).

A result read with a Surface-EPR edge correction record holds it applied (``surface_correction``): each unit's
corrected Cp (``corrected_capacitance``), the corrected participation of each set of voltages beside the solved
one, and a report over several modes (``surface_correction_report``).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, ClassVar

import numpy as np

from scgsim.palace.results.detached import frozen, plain
from scgsim.palace.results.electrostatic_energy import (
    TerminalEnergies,
    half_form,
    terminal_energies,
    terminal_voltage_vector,
)
from scgsim.palace.results.energy_regions import (
    EnergyRegion,
    region_from_payload,
    region_payload,
)
from scgsim.palace.results.surface_correction_payload import (
    surface_correction_from_payload,
)
from scgsim.palace.results.surface_correction_records import (
    REPLACED,
    AppliedSurfaceCorrection,
    corrected_surface_epr,
)
from scgsim.palace.results.surface_correction_report import SurfaceCorrectionReport
from scgsim.refusal import Declared, found_text

ELECTROSTATIC_RESULT_SCHEMA = "scgsim.palace.electrostatic-result.v7"
"""Version 7 measures the SA bands beside every lumped sheet, a port's or an R, L and C's, from the sheet's edges
too, and cuts each such sheet to the open rectangle Eigenmode models, so a band region beside a port covers other
areas than in version 6, with no change of field (#361).  Version 6 measures the SA bands beside a junction from
the edges of its sheet too, so a band region covers other areas than in version 5, with no change of field
(#359).  Version 5 records where the applied Surface-EPR correction record came from (``origin``), the record
sealed in the run folder with the facts of its plan's conductors, each unit's conductors, and each unit's
narrowest width and gap apart in place of version 4's one value (#330); version 4 records on each surface region
whether its MA side walls lie on a gap edge (``sidewall_edge``) and keeps a conductor's side walls on no gap edge
in a region of their own (#336); version 3 added the applied Surface-EPR correction, version 2 the energy regions
and their matrices.
An older payload is refused."""

CP_AVAILABLE = "available"
"""``cp_status`` of a result holding a participation-weighted matrix for each of its regions."""

CP_ABSENT = "absent: "
"""How ``cp_status`` of a result without those matrices begins; the reason follows."""

_WHERE_PAYLOAD = "the payload passed to PalaceElectrostaticResult.from_payload"
_WHERE_NAMES = "the terminal names passed to the result: use its terminals.names"
_WHERE_REGIONS = "the region passed to the result: use one of its regions"
_WHERE_CAPACITIVE_ENERGY = (
    "the voltages passed to PalaceElectrostaticResult.capacitive_energy_j"
)
_WHERE_CP_RUN = "the run the result was read from: run a handoff this SCGSim prepared with a Palace that writes Cp"
_WHERE_CORRECTION = (
    "the call to electrostatic_result: pass surface_correction=<a correction record>, or set one on the plan "
    "(GeometryPlan.set_surface_epr_correction) before the run is prepared"
)
_WHERE_MODES = "the modes passed to PalaceElectrostaticResult.surface_correction_report"


@dataclass(frozen=True)
class Terminal:
    """One terminal: Palace's native ``Index`` for it, the name ``add_terminal`` gave it, and its Net."""

    index: int
    name: str
    net_id: str


@dataclass(frozen=True)
class TerminalBasis:
    """A run's terminals in Palace's order, by ascending native ``Index``: the rows and columns of its matrices.

    ``basis["pad"]`` is the terminal named ``pad``; ``basis.names`` lists the names in order.

    Raises on build:
        ValueError: there is no terminal, or a name or an index is repeated, or the indices are not ascending
            positive integers.
    """

    terminals: tuple[Terminal, ...]

    def __post_init__(self) -> None:
        terminals = tuple(self.terminals)
        indices = [terminal.index for terminal in terminals]
        names = [terminal.name for terminal in terminals]
        texts = names + [terminal.net_id for terminal in terminals]
        if (
            not terminals
            or any(type(index) is not int or index <= 0 for index in indices)
            or indices != sorted(set(indices))
            or any(not isinstance(text, str) or not text for text in texts)
            or len(set(names)) != len(names)
        ):
            raise ValueError(
                Declared("terminal basis", _WHERE_PAYLOAD).refusal(
                    "needs at least one terminal, each with a distinct name, a Net and a distinct positive "
                    f"Index, in ascending Index; {found_text(list(zip(indices, names, strict=True)))}"
                )
            )
        object.__setattr__(self, "terminals", terminals)

    @property
    def names(self) -> tuple[str, ...]:
        """The terminals' names, in the basis order."""
        return tuple(terminal.name for terminal in self.terminals)

    def __len__(self) -> int:
        return len(self.terminals)

    def __iter__(self) -> Iterator[Terminal]:
        return iter(self.terminals)

    def __contains__(self, name: object) -> bool:
        return name in self.names

    def __getitem__(self, name: str) -> Terminal:
        """The terminal named ``name``.

        Raises:
            KeyError: no terminal has that name.
        """
        return self.terminals[self.position(name)]

    def position(self, name: str) -> int:
        """The row and column of terminal ``name`` in the matrices over this basis, from 0.

        Raises:
            KeyError: no terminal has that name.
        """
        if name not in self.names:
            raise KeyError(
                Declared(f"terminal {name!r}", _WHERE_NAMES).refusal(
                    f"is not a terminal of this run; its terminals are {list(self.names)}"
                )
            )
        return self.names.index(name)

    def positions(self, order: Sequence[str]) -> tuple[int, ...]:
        """The position of each name of ``order`` in this basis; ``order`` names every terminal exactly once.

        A terminal left out is refused rather than dropped: a matrix without its row and column is the matrix
        of another problem, with that terminal held at 0 V.

        Raises:
            ValueError: ``order`` repeats a name, names no terminal of the run, or leaves one out.
        """
        if isinstance(order, str) or not isinstance(order, Sequence):
            raise ValueError(
                Declared("terminal order", _WHERE_NAMES).refusal(
                    f"must be a sequence of terminal names; {found_text(order)}"
                )
            )
        names = tuple(order)
        repeated = sorted({name for name in names if names.count(name) > 1})
        unknown = [name for name in names if name not in self.names]
        missing = [name for name in self.names if name not in names]
        if repeated or unknown or missing:
            raise ValueError(
                Declared("terminal order", _WHERE_NAMES).refusal(
                    f"must name each terminal of the run once, {list(self.names)}; "
                    f"repeated {repeated}, unknown {unknown}, missing {missing}"
                )
            )
        return tuple(self.names.index(name) for name in names)


@dataclass(frozen=True)
class GroundReference:
    """What the terminal voltages are measured from: everything the run holds at 0 V, which is in no terminal.

    ``net_ids`` are the Nets whose conductors are held at 0 V: those ``add_ground`` named (``requested_net_ids``)
    and, under ``unassigned_conductor_policy="ground"``, the Nets of conductors in no terminal;
    ``conductor_component_ids`` are those conductors.  ``exterior_boundary`` is whether the outer faces of the
    model are held at 0 V too (``exterior_boundary_policy="ground"``).  When nothing is held at 0 V, each column
    of the matrix is still the charge with one terminal at 1 V and the others at 0 V, and its entries sum to
    zero, as no charge has anywhere else to go.
    """

    net_ids: tuple[str, ...]
    requested_net_ids: tuple[str, ...]
    conductor_component_ids: tuple[str, ...]
    exterior_boundary: bool

    def __post_init__(self) -> None:
        for field in ("net_ids", "requested_net_ids", "conductor_component_ids"):
            values = tuple(getattr(self, field))
            if any(not isinstance(value, str) or not value for value in values):
                raise ValueError(
                    Declared(f"ground reference {field}", _WHERE_PAYLOAD).refusal(
                        f"must hold non-empty names; {found_text(values)}"
                    )
                )
            object.__setattr__(self, field, values)
        if not isinstance(self.exterior_boundary, bool):
            raise ValueError(
                Declared("ground reference exterior_boundary", _WHERE_PAYLOAD).refusal(
                    f"must be true or false; {found_text(self.exterior_boundary)}"
                )
            )


@dataclass(frozen=True)
class _TerminalMatrix:
    """A matrix in farads over a terminal basis, read by terminal name.

    ``values_f[i][j]`` is the entry for the terminals at positions i and j of ``terminals``;
    ``matrix["island", "reservoir"]`` reads one entry by name, and ``matrix_f(order=...)`` the whole matrix as a
    numpy array with its rows and columns in the order asked for.

    Raises on build:
        ValueError: the values are not a square matrix over the basis of finite numbers.
    """

    terminals: TerminalBasis
    values_f: tuple[tuple[float, ...], ...]

    unit: ClassVar[str] = "F"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "values_f", _square_matrix(self.values_f, len(self.terminals))
        )

    def __getitem__(self, pair: tuple[str, str]) -> float:
        """The entry [row][column] in farads, the terminals given by name.

        Raises:
            KeyError: a name is not a terminal of the run.
        """
        row, column = pair
        return self.values_f[self.terminals.position(row)][
            self.terminals.position(column)
        ]

    def matrix_f(self, order: Sequence[str] | None = None) -> np.ndarray:
        """The matrix in farads as a new numpy array, its rows and columns in ``order`` (the basis order by default).

        Raises:
            ValueError: ``order`` does not name every terminal exactly once.
        """
        positions = (
            tuple(range(len(self.terminals)))
            if order is None
            else self.terminals.positions(order)
        )
        values = np.array(self.values_f, dtype=float)
        return values[np.ix_(positions, positions)]


@dataclass(frozen=True)
class CapacitanceMatrix(_TerminalMatrix):
    """The Maxwell capacitance matrix of a run, in farads, over its terminal basis.

    ``values_f[i][j]`` is C[i][j] for the terminals at positions i and j of ``terminals``;
    ``matrix["island", "reservoir"]`` reads one entry by name, and ``matrix_f(order=...)`` the whole matrix as a
    numpy array with its rows and columns in the order asked for.

    Raises on build:
        ValueError: the values are not a square matrix over the basis of finite numbers.
    """

    convention: ClassVar[str] = "maxwell"


@dataclass(frozen=True)
class RegionCapacitance(_TerminalMatrix):
    """The participation-weighted capacitance matrix Cp of one region, in farads, over the run's terminal basis.

    For terminal voltages v, ½ vᵀ Cp v is the electric energy in ``region``, as ½ vᵀ C v is the energy of the
    whole model.  A diagonal entry over the Maxwell C[i][i] is the region's participation with terminal i alone
    at 1 V.  The entries are signed: an off-diagonal entry is the cross term of two terminals' fields in the
    region, positive or negative, and is not a capacitance between them.  A surface region's energy is the
    Surface-EPR thin film's, evaluated beside the model and not part of C.

    ``matrix["island", "reservoir"]`` reads one entry by name, ``matrix_f(order=...)`` the whole matrix.

    Raises on build:
        ValueError: the values are not a square matrix over the basis of finite numbers.
    """

    region: EnergyRegion


@dataclass(frozen=True)
class PalaceElectrostaticResult:
    """The named capacitance matrices of one Palace Electrostatic run, with where they came from.

    ``terminals`` are the run's terminals in Palace's order; ``reference`` is what their voltages are measured
    from; ``capacitance`` is the Maxwell matrix in farads over ``terminals``.  ``regions`` are the domain and
    surface regions whose energy the run integrates.  ``cp_status`` is ``"available"`` when the run holds each
    region's participation-weighted matrix (``region_capacitance``), and otherwise ``"absent: <reason>"``, such as
    a Palace that writes no such matrix; ``region_capacitances`` are those matrices, one per region in order, or
    none.  ``provenance`` names the run (its handoff, route and Palace), the folder the values were read from (the
    run's result or one adaptive pass) and the receipt's record of every file read.  ``surface_correction`` is the
    Surface-EPR edge correction record applied to the run's units, or None when the result was read without one.

    Raises on build:
        ValueError: a matrix is over another basis than ``terminals``, the regions repeat, ``cp_status`` and the
            region matrices disagree, ``provenance`` names no handoff, or a surface correction is there without
            the Cp it applies to or names a region the result does not have.
    """

    terminals: TerminalBasis
    reference: GroundReference
    capacitance: CapacitanceMatrix
    regions: tuple[EnergyRegion, ...]
    cp_status: str
    region_capacitances: tuple[RegionCapacitance, ...]
    provenance: Mapping[str, Any]
    surface_correction: AppliedSurfaceCorrection | None = None

    def __post_init__(self) -> None:
        if self.capacitance.terminals != self.terminals:
            raise ValueError(
                Declared("capacitance matrix", _WHERE_PAYLOAD).refusal(
                    f"is over terminals {list(self.capacitance.terminals.names)}, not the result's "
                    f"{list(self.terminals.names)}"
                )
            )
        object.__setattr__(self, "regions", _distinct_regions(self.regions))
        object.__setattr__(
            self,
            "region_capacitances",
            _region_matrices(
                self.cp_status, self.regions, self.region_capacitances, self.terminals
            ),
        )
        if not isinstance(self.provenance, Mapping) or not isinstance(
            self.provenance.get("handoff_id"), str
        ):
            raise ValueError(
                Declared("result provenance", _WHERE_PAYLOAD).refusal(
                    f"must name the run's handoff_id; {found_text(self.provenance)}"
                )
            )
        object.__setattr__(self, "provenance", frozen(self.provenance))
        if self.surface_correction is not None:
            self._require_cp()
            named = {
                region
                for unit in self.surface_correction.units
                for region in (unit.region, unit.inner, unit.outer, *unit.sidewalls)
                if region is not None
            }
            if not named <= set(self.regions):
                raise ValueError(
                    Declared("surface correction", _WHERE_PAYLOAD).refusal(
                        "names regions the result does not have: "
                        + found_text(
                            sorted(region.name for region in named - set(self.regions))
                        )
                    )
                )

    def region_capacitance(self, region: EnergyRegion) -> RegionCapacitance:
        """The participation-weighted matrix of ``region``, one of ``regions``, in farads over ``terminals``.

        Raises:
            KeyError: ``region`` is not one of this result's regions.
            ValueError: the result holds no such matrix; ``cp_status`` says why.  No matrix is estimated, from
                the diagonal or otherwise, and none is filled with zeros.
        """
        if region not in self.regions:
            raise KeyError(
                Declared(
                    f"energy region {getattr(region, 'name', region)!r}", _WHERE_REGIONS
                ).refusal(
                    f"is not a region of this run; its regions are {[item.name for item in self.regions]}"
                )
            )
        self._require_cp()
        return self.region_capacitances[self.regions.index(region)]

    def energies(self, voltages: Mapping[str, complex]) -> TerminalEnergies:
        """The electric energy of terminal voltages ``voltages``, in total, in each region and each region's share.

        ``voltages`` maps every terminal name to its voltage in volts, measured from ``reference``.  The total is
        ½ vᴴ C v with the Maxwell matrix, the finite-element energy alone; a region's energy is ½ vᴴ Cp v and its
        participation vᴴ Cp v ÷ vᴴ C v.  Real voltages give ½ vᵀ C v.  Complex voltages are peak phasors: the
        conjugate form gives the peak-phasor energy, twice the time average, and a participation is the same
        either way.

        Raises:
            ValueError: the result holds no region matrices (``cp_status`` says why); ``voltages`` leaves out a
                terminal (none is taken as 0 V), names one the run does not have, or holds a value that is not a
                finite number; or the total energy is not positive, so no participation is defined.
        """
        self._require_cp()
        energies = terminal_energies(
            self.terminals.names,
            self.capacitance.matrix_f(),
            tuple((item.region, item.matrix_f()) for item in self.region_capacitances),
            voltages,
        )
        if self.surface_correction is None:
            return energies
        return replace(
            energies,
            surface_correction=corrected_surface_epr(
                self.surface_correction, energies.participation
            ),
        )

    def corrected_capacitance(self, region: EnergyRegion) -> RegionCapacitance:
        """The corrected Cp of the unit whose whole-surface region is ``region``, in farads over ``terminals``.

        Cp(≥ x₀) + F · [Cp(≥ x₀/2) − Cp(≥ x₀)] for a corrected unit, and its own Cp for a unit kept raw: for terminal
        voltages v, ½ vᴴ Cp v of it is the unit's corrected energy.  ``region_capacitance(region)`` stays the
        solved Cp.

        Raises:
            ValueError: the result was read without a correction record, or ``region`` is an MA side wall the
                correction replaces, whose value is part of its conductor's corrected MA units.
            KeyError: ``region`` is no whole-surface unit of the result.
        """
        if self.surface_correction is None:
            raise ValueError(
                Declared("corrected Cp", _WHERE_CORRECTION).refusal(
                    "is not in a result read without a Surface-EPR correction record"
                )
            )
        unit = self.surface_correction.unit(region)
        if unit.status == REPLACED:
            raise ValueError(
                Declared(f"corrected Cp of {unit.name!r}", _WHERE_REGIONS).refusal(
                    f"is not a matrix of its own: the side wall is {unit.reason}"
                )
            )
        values = sum(
            (
                weight * self.region_capacitance(term).matrix_f()
                for term, weight in unit.corrected_terms()
            ),
            start=np.zeros((len(self.terminals), len(self.terminals))),
        )
        return RegionCapacitance(
            self.terminals,
            tuple(tuple(float(value) for value in row) for row in values),
            region,
        )

    def surface_correction_report(
        self, modes: Mapping[str, Mapping[str, complex]]
    ) -> SurfaceCorrectionReport:
        """The corrected Surface EPR of several modes, each a set of terminal voltages by mode name.

        ``modes`` maps each mode's name to its terminal voltages, by the rules of ``energies``.  The report lists,
        for each mode, every unit and each interface type before and after the correction (``rows()``,
        ``to_payload()``).

        Raises:
            ValueError: the result was read without a correction record; ``modes`` is empty or not a mapping; or
                a mode's voltages are refused by ``energies``.
        """
        if self.surface_correction is None:
            raise ValueError(
                Declared("surface correction report", _WHERE_CORRECTION).refusal(
                    "needs a result read with a Surface-EPR correction record"
                )
            )
        if not isinstance(modes, Mapping) or not modes:
            raise ValueError(
                Declared("modes", _WHERE_MODES).refusal(
                    f"must map at least one mode name to its terminal voltages; {found_text(modes)}"
                )
            )
        return SurfaceCorrectionReport(
            correction=self.surface_correction,
            modes={
                str(name): self.energies(voltages) for name, voltages in modes.items()
            },
            provenance=self.provenance,
        )

    def capacitive_energy_j(self, voltages: Mapping[str, complex]) -> float:
        """The electric energy ½ Re(vᴴ C v) of terminal voltages ``voltages``, in joules, from the Maxwell matrix.

        ``voltages`` maps every terminal name to its voltage in volts, measured from ``reference``, by the rules of
        ``energies``: none is taken as 0 V, and complex voltages are peak phasors, which give the peak-phasor
        energy, twice the time average.  It is the finite-element energy alone and needs no region matrix, so a
        run without Cp gives it too.

        Raises:
            ValueError: ``voltages`` leaves out a terminal, names one the run does not have, or holds a value that
                is not a finite number.
        """
        voltage = terminal_voltage_vector(
            self.terminals.names, voltages, where=_WHERE_CAPACITIVE_ENERGY
        )
        return half_form(self.capacitance.matrix_f(), voltage)

    def _require_cp(self) -> None:
        """Refuse a use of the region matrices when the result has none, saying why."""
        if self.cp_status != CP_AVAILABLE:
            raise ValueError(
                Declared(
                    "participation-weighted capacitance (Cp)", _WHERE_CP_RUN
                ).refusal(
                    f"is not in this result, {self.cp_status}; no value is estimated or filled with zeros"
                )
            )

    def to_payload(self) -> dict[str, Any]:
        """The result as JSON values, under ``ELECTROSTATIC_RESULT_SCHEMA``."""
        return {
            "schema_version": ELECTROSTATIC_RESULT_SCHEMA,
            "terminals": [
                {"index": item.index, "name": item.name, "net_id": item.net_id}
                for item in self.terminals
            ],
            "reference": {
                "net_ids": list(self.reference.net_ids),
                "requested_net_ids": list(self.reference.requested_net_ids),
                "conductor_component_ids": list(self.reference.conductor_component_ids),
                "exterior_boundary": self.reference.exterior_boundary,
            },
            "capacitance": {
                "convention": CapacitanceMatrix.convention,
                "unit": CapacitanceMatrix.unit,
                "values": [list(row) for row in self.capacitance.values_f],
            },
            "regions": [region_payload(region) for region in self.regions],
            "region_capacitance": {
                "status": self.cp_status,
                "unit": RegionCapacitance.unit,
                "values": [
                    [list(row) for row in matrix.values_f]
                    for matrix in self.region_capacitances
                ],
            },
            "provenance": plain(self.provenance),
            "surface_correction": None
            if self.surface_correction is None
            else self.surface_correction.to_payload(),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> PalaceElectrostaticResult:
        """Read a result ``to_payload`` wrote, checking its schema, its conventions and every value.

        Raises:
            ValueError: the payload is of another schema or convention, or a part of it is missing or malformed.
        """
        payload = _checked_payload(payload)
        terminals = TerminalBasis(
            tuple(
                Terminal(
                    index=_field(item, "index", int, "terminal"),
                    name=_field(item, "name", str, "terminal"),
                    net_id=_field(item, "net_id", str, "terminal"),
                )
                for item in _list(payload["terminals"], "terminals")
            )
        )
        reference = _mapping(payload["reference"], "reference")
        capacitance = _mapping(payload["capacitance"], "capacitance")
        if (capacitance.get("convention"), capacitance.get("unit")) != (
            CapacitanceMatrix.convention,
            CapacitanceMatrix.unit,
        ):
            raise ValueError(
                Declared("capacitance convention and unit", _WHERE_PAYLOAD).refusal(
                    found_text(
                        (capacitance.get("convention"), capacitance.get("unit")),
                        (CapacitanceMatrix.convention, CapacitanceMatrix.unit),
                    )
                )
            )
        regions = tuple(
            region_from_payload(item) for item in _list(payload["regions"], "regions")
        )
        return cls(
            terminals=terminals,
            reference=GroundReference(
                net_ids=tuple(_list(reference.get("net_ids"), "reference net_ids")),
                requested_net_ids=tuple(
                    _list(reference.get("requested_net_ids"), "reference requested")
                ),
                conductor_component_ids=tuple(
                    _list(
                        reference.get("conductor_component_ids"),
                        "reference conductors",
                    )
                ),
                exterior_boundary=_field(
                    reference, "exterior_boundary", bool, "reference"
                ),
            ),
            capacitance=CapacitanceMatrix(
                terminals, _square_matrix(capacitance.get("values"), len(terminals))
            ),
            regions=regions,
            **_region_capacitance_payload(
                payload["region_capacitance"], regions, terminals
            ),
            provenance=payload["provenance"],
            surface_correction=None
            if payload["surface_correction"] is None
            else surface_correction_from_payload(
                payload["surface_correction"], regions
            ),
        )


def _distinct_regions(regions: Any) -> tuple[EnergyRegion, ...]:
    """``regions`` as a tuple, when each is an ``EnergyRegion`` and no kind and Index repeats."""
    items = tuple(regions)
    keys = [
        (getattr(item, "kind", None), getattr(item, "index", None)) for item in items
    ]
    if any(not isinstance(item, EnergyRegion) for item in items) or len(
        set(keys)
    ) != len(keys):
        raise ValueError(
            Declared("energy regions", _WHERE_PAYLOAD).refusal(
                f"must be distinct regions, one per kind and Index; {found_text(keys)}"
            )
        )
    return items


def _region_matrices(
    status: Any,
    regions: tuple[EnergyRegion, ...],
    matrices: Any,
    terminals: TerminalBasis,
) -> tuple[RegionCapacitance, ...]:
    """The region matrices, when they agree with ``status``: one per region in order, or none when absent."""
    items = tuple(matrices)
    if status == CP_AVAILABLE:
        agrees = (
            bool(regions)
            and all(isinstance(item, RegionCapacitance) for item in items)
            and tuple(item.region for item in items) == regions
            and all(item.terminals == terminals for item in items)
        )
    else:
        agrees = (
            isinstance(status, str)
            and status.startswith(CP_ABSENT)
            and bool(status.removeprefix(CP_ABSENT).strip())
            and not items
        )
    if not agrees:
        raise ValueError(
            Declared("region capacitance", _WHERE_PAYLOAD).refusal(
                f"status {status!r} must be {CP_AVAILABLE!r}, with one matrix over the result's terminals for "
                f"each region in order, or {CP_ABSENT!r} and a reason, with none; found {len(items)} matrices "
                f"for {len(regions)} regions"
            )
        )
    return items


def _region_capacitance_payload(
    value: Any, regions: tuple[EnergyRegion, ...], terminals: TerminalBasis
) -> dict[str, Any]:
    """The ``cp_status`` and ``region_capacitances`` of a payload's ``region_capacitance`` part."""
    part = _mapping(value, "region_capacitance")
    status = _field(part, "status", str, "region_capacitance")
    if part.get("unit") != RegionCapacitance.unit:
        raise ValueError(
            Declared("region capacitance unit", _WHERE_PAYLOAD).refusal(
                found_text(part.get("unit"), RegionCapacitance.unit)
            )
        )
    values = _list(part.get("values"), "region_capacitance values")
    if len(values) not in {0, len(regions)}:
        raise ValueError(
            Declared("region capacitance values", _WHERE_PAYLOAD).refusal(
                f"must hold one matrix per region or none; found {len(values)} for {len(regions)} regions"
            )
        )
    return {
        "cp_status": status,
        "region_capacitances": tuple(
            RegionCapacitance(terminals, _square_matrix(matrix, len(terminals)), region)
            for region, matrix in zip(regions, values, strict=False)
        ),
    }


def _checked_payload(payload: Any) -> Mapping[str, Any]:
    """The payload, when it is of this schema with exactly its keys."""
    keys = {
        "schema_version",
        "terminals",
        "reference",
        "capacitance",
        "regions",
        "region_capacitance",
        "provenance",
        "surface_correction",
    }
    if not isinstance(payload, Mapping):
        raise ValueError(
            Declared("Palace Electrostatic payload", _WHERE_PAYLOAD).refusal(
                f"must be a mapping; {found_text(type(payload).__name__)}"
            )
        )
    if payload.get("schema_version") != ELECTROSTATIC_RESULT_SCHEMA:
        raise ValueError(
            Declared(
                f"Palace Electrostatic payload schema {payload.get('schema_version')!r}",
                _WHERE_PAYLOAD,
            ).refusal(f"is not readable: only {ELECTROSTATIC_RESULT_SCHEMA!r} is read")
        )
    if set(payload) != keys:
        raise ValueError(
            Declared("Palace Electrostatic payload", _WHERE_PAYLOAD).refusal(
                found_text(sorted(payload), sorted(keys))
            )
        )
    return payload


def _square_matrix(values: Any, size: int) -> tuple[tuple[float, ...], ...]:
    """``values`` as a size × size tuple of finite floats."""
    rows = tuple(tuple(row) for row in values) if isinstance(values, Sequence) else ()
    if len(rows) != size or any(
        len(row) != size
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in row
        )
        for row in rows
    ):
        raise ValueError(
            Declared("terminal matrix", _WHERE_PAYLOAD).refusal(
                f"must be {size} rows of {size} finite numbers, one per terminal; {found_text(values)}"
            )
        )
    return tuple(tuple(float(value) for value in row) for row in rows)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    """Payload part ``name``, when it is a mapping."""
    if not isinstance(value, Mapping):
        raise ValueError(
            Declared(f"payload {name}", _WHERE_PAYLOAD).refusal(
                f"must be a mapping; {found_text(value)}"
            )
        )
    return value


def _list(value: Any, name: str) -> list[Any]:
    """Payload part ``name``, when it is a list."""
    if not isinstance(value, (list, tuple)):
        raise ValueError(
            Declared(f"payload {name}", _WHERE_PAYLOAD).refusal(
                f"must be a list; {found_text(value)}"
            )
        )
    return list(value)


def _field(item: Any, key: str, kind: type, owner: str) -> Any:
    """The value of ``key`` in payload part ``owner``, when it is of type ``kind`` exactly."""
    value = _mapping(item, owner).get(key)
    if type(value) is not kind:
        raise ValueError(
            Declared(f"payload {owner} {key}", _WHERE_PAYLOAD).refusal(
                found_text(value, kind.__name__)
            )
        )
    return value
