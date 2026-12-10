"""A field on Palace's own grid: the electric field of terminal voltages or of one mode, its energy and samples.

``FieldMap`` holds the field an ``ElectrostaticFieldBasis`` builds from terminal voltages, or the field of one
mode an ``EigenmodeFieldSet`` reads, at the nodes Palace wrote, with no resampling: each cell its own nodes, a
field that jumps between cells keeping each cell's value.  ``energy_j()`` integrates ½ ∫ ε |E|² exactly over
the cells (``tetra_cells``), with each cell's permittivity looked up by its mesh attribute in the run's
``config.json``; ``sample(sampling)`` evaluates the field at a sampling's points on this grid; ``write(path)``
writes the field as a VTU file for ParaView, outside the run folder.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from scgsim.palace.results.field_sampling import (
    FieldSamples,
    FieldSampling,
    sample_statuses,
)
from scgsim.palace.results.tetra_cells import TetraCells, tetra_cells
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import ENVIRONMENT, Declared, found_text

VACUUM_PERMITTIVITY_F_PER_M = 1.0 / (1.25663706127e-6 * 299_792_458.0**2)
"""ε0 as Palace 0.18.1 computes it, 1 / (μ0 c0²) with μ0 = 1.256 637 061 27e-6 H/m (``utils/constants.hpp``)."""

MICROMETRE_M = 1e-6
"""A sampling's unit, the micrometre, in metres."""

_WHERE_WRITE = "the path passed to FieldMap.write: a .vtu file outside the run folder"
_WHERE_CONFIG = "the run's config.json, which write_config() writes: prepare and run the handoff again"


@dataclass(frozen=True, eq=False)
class FieldGrid:
    """Palace's own grid of a cycle's field files: each cell's nodes, its VTK type and its mesh attribute.

    ``points`` are in the model's length unit, ``length_unit_m`` metres (``Model.L0``); ``connectivity`` lists
    each cell's nodes in turn, ``offsets[c]`` is where cell c's end, as in VTK.  The arrays are not changed
    after the grid is built, so its cells are found once and kept.
    """

    points: np.ndarray
    connectivity: np.ndarray
    offsets: np.ndarray
    cell_types: np.ndarray
    attributes: np.ndarray
    length_unit_m: float
    _kept: dict[str, TetraCells] = field(default_factory=dict, init=False, repr=False)

    def cells(self, where: str) -> TetraCells:
        """The straight Lagrange tetrahedra of this grid, for exact integrals and point values; ``where`` names it.

        Raises:
            ValueError: a cell is not a straight Lagrange tetrahedron.
        """
        if "cells" not in self._kept:
            self._kept["cells"] = tetra_cells(
                self.points,
                self.connectivity,
                self.offsets,
                self.cell_types,
                self.length_unit_m,
                where,
            )
        return self._kept["cells"]

    def cell_permittivity(
        self, permittivity_f_per_m: Mapping[int, float]
    ) -> np.ndarray:
        """The permittivity of each cell in F/m, by its attribute.

        Raises:
            ValueError: a cell's attribute has no permittivity.
        """
        attributes = np.unique(self.attributes)
        missing = [
            int(item) for item in attributes if int(item) not in permittivity_f_per_m
        ]
        if missing:
            raise ValueError(
                Declared(
                    "the run's config.json Domains.Materials", _WHERE_CONFIG
                ).refusal(
                    f"gives no permittivity for the mesh attributes {missing} of the field's cells; "
                    f"it covers {sorted(permittivity_f_per_m)}"
                )
            )
        lookup = np.array([permittivity_f_per_m[int(item)] for item in attributes])
        return lookup[np.searchsorted(attributes, self.attributes)]


@dataclass(frozen=True, eq=False)
class FieldMap:
    """The electric field of one run's saved fields at the nodes of Palace's grid: of terminal voltages, or of a mode.

    An Electrostatic field has ``voltages_v``, the terminal voltages it is the field of, and ``potential_v``,
    one value per node; an Eigenmode field has ``mode``, the mode number m as ``eig.csv`` numbers it, and no
    potential.  ``electric_field_v_per_m`` has one row per node of ``grid`` and three columns: real for real
    voltages, complex peak phasors for complex voltages and for a mode (Palace's ``E_real`` and ``E_imag``, at
    the amplitude and phase Palace normalized the mode to).  ``permittivity_f_per_m`` is the permittivity of each
    mesh attribute, from the run's config.  ``run_dir`` is the run folder the fields were read from, which
    ``write`` refuses to write into; ``provenance`` is the provenance of the basis or field set it came from.
    """

    grid: FieldGrid
    electric_field_v_per_m: np.ndarray
    permittivity_f_per_m: Mapping[int, float]
    run_dir: Path
    provenance: Mapping[str, Any]
    voltages_v: Mapping[str, float | complex] | None = None
    mode: int | None = None
    potential_v: np.ndarray | None = None

    def __post_init__(self) -> None:
        if (self.voltages_v is None) == (self.mode is None):
            raise ValueError(
                Declared("a field map", RETURNED_RUN_FOLDER).refusal(
                    "is the field of terminal voltages or of one mode, never both nor neither; "
                    + found_text({"voltages_v": self.voltages_v, "mode": self.mode})
                )
            )

    def energy_j(self) -> float:
        """The electric energy ½ ∫ ε E · Ē dV of the field, in joules, integrated exactly over Palace's cells.

        For real voltages it is ½ ∫ ε |E|²; for complex voltages and for a mode, peak phasors, it is the
        peak-phasor energy, twice the time average, as ``PalaceElectrostaticResult.capacitive_energy_j`` gives
        it and as Palace's ``domain-E.csv`` gives a mode's ``E_elec``.

        Raises:
            ValueError: a cell is not a straight Lagrange tetrahedron, or its attribute has no permittivity.
        """
        field = self.electric_field_v_per_m
        return 0.5 * float(np.real(self.integral(field, field)))

    def integral(self, first: np.ndarray, second: np.ndarray) -> complex:
        """∫ ε first · conj(second) dV over Palace's cells, for two fields on this map's grid.

        ``first`` and ``second`` hold one row per node of the grid, such as this map's field scaled or rotated;
        pass ``np.conj(field)`` as ``second`` for the unconjugated ∫ ε E · E.

        Raises:
            ValueError: a cell is not a straight Lagrange tetrahedron, or its attribute has no permittivity.
        """
        cells = self.grid.cells(self._where())
        weights = self.grid.cell_permittivity(self.permittivity_f_per_m)
        return complex(np.sum(weights * cells.cell_products(first, second)))

    def sample(self, sampling: FieldSampling) -> FieldSamples:
        """The field at the points of ``sampling``, evaluated on this field's own grid.

        A point inside one cell takes that cell's interpolant of the field there, exact for the values Palace
        wrote, and the cell's mesh attribute.  A point on a face, edge or corner of two or more cells takes no
        value: the field may jump there, so it is ``"shared"``, neither averaged nor given one side's value.  A
        point outside the grid is ``"outside"``.  No field is moved between grids.

        Raises:
            TypeError: ``sampling`` is not a ``FieldSampling``.
            ValueError: a cell is not a straight Lagrange tetrahedron.
        """
        if not isinstance(sampling, FieldSampling):
            raise TypeError(
                Declared("sampling", "the call to FieldMap.sample").refusal(
                    "must be a FieldSampling, from FieldSampling.points, .line or .plane; "
                    + found_text(type(sampling).__name__)
                )
            )
        cells = self.grid.cells(self._where())
        located = cells.locate(
            sampling.points_um * (MICROMETRE_M / self.grid.length_unit_m)
        )
        found = located.cell >= 0
        attribute = np.zeros(len(located.cell), dtype=np.int64)
        attribute[found] = self.grid.attributes[located.cell[found]]
        return FieldSamples(
            sampling=sampling,
            electric_field_v_per_m=cells.values_at(
                self.electric_field_v_per_m, located
            ),
            status=sample_statuses(located.holding),
            attribute=attribute,
            source=self.source(),
        )

    def source(self) -> dict[str, Any]:
        """Which field this is, as JSON: its run, the folder and field manifest it was read from, its voltages or mode.

        Each voltage is ``[real, imaginary]`` in volts.
        """
        provenance = self.provenance
        return {
            "problem": provenance.get("problem"),
            "handoff_id": provenance.get("handoff_id"),
            "result_folder": provenance.get("result_folder"),
            "palace_native_iteration": provenance.get("palace_native_iteration"),
            "solver_git_tag": provenance.get("solver_git_tag"),
            "field_manifest_sha256": provenance.get("field_manifest_sha256"),
            "voltages_v": None
            if self.voltages_v is None
            else {
                name: [float(np.real(value)), float(np.imag(value))]
                for name, value in self.voltages_v.items()
            },
            "mode": self.mode,
        }

    def write(self, path: str | Path) -> Path:
        """Write the field as a VTU file for ParaView at ``path``, outside the run folder; return its path.

        The file holds Palace's grid in the model's length unit, the cell array ``attribute``, and the point
        arrays ``E`` (V/m) and ``V`` (V), or ``E_real``, ``E_imag``, ``V_real`` and ``V_imag`` for complex
        voltages; a mode's file holds ``E_real`` and ``E_imag``.  It needs ``scgsim[visualization]`` (pyvista).

        Raises:
            ValueError: ``path`` is inside the run folder, whose files the receipt seals, or is not a ``.vtu``.
            RuntimeError: pyvista is not installed.
        """
        target = Path(path).expanduser().resolve()
        if target.is_relative_to(self.run_dir.resolve()) or target.suffix != ".vtu":
            raise ValueError(
                Declared(f"field map path {target}", _WHERE_WRITE).refusal(
                    f"must be a .vtu file outside the run folder {self.run_dir}: a file written there is "
                    "not one Palace returned"
                )
            )
        try:
            import pyvista  # noqa: PLC0415 -- optional visualization dependency, needed only to write a file
        except ImportError as error:
            raise RuntimeError(
                Declared("FieldMap.write", ENVIRONMENT).refusal(
                    "requires scgsim[visualization]"
                )
            ) from error
        grid = self.grid
        counts = np.diff(np.concatenate([[0], grid.offsets]))
        cells = np.insert(
            grid.connectivity, np.concatenate([[0], grid.offsets[:-1]]), counts
        )
        mesh = pyvista.UnstructuredGrid(cells, grid.cell_types, grid.points)
        mesh.cell_data["attribute"] = grid.attributes
        for name, values in (
            ("E", self.electric_field_v_per_m),
            ("V", self.potential_v),
        ):
            if values is None:
                continue
            if np.iscomplexobj(values):
                mesh.point_data[f"{name}_real"] = np.real(values)
                mesh.point_data[f"{name}_imag"] = np.imag(values)
            else:
                mesh.point_data[name] = values
        target.parent.mkdir(parents=True, exist_ok=True)
        mesh.save(target)
        return target

    def _where(self) -> str:
        """The field's grid as a refusal names it."""
        return f"handoff {self.provenance.get('handoff_id')}"


def permittivity_by_attribute(config: Mapping[str, Any]) -> dict[int, float]:
    """The permittivity of each mesh attribute in F/m, ε0 times the ``Permittivity`` of its material row.

    SCGSim writes one scalar relative permittivity per ``Domains.Materials`` row; a row of another form (a
    tensor, ``MaterialAxes``) is not one it writes and is refused rather than read as a scalar.

    Raises:
        ValueError: a row is not a list of attributes with a scalar permittivity, or an attribute repeats.
    """
    rows = config.get("Domains", {}).get("Materials")
    result: dict[int, float] = {}
    for row in rows if isinstance(rows, list) else [rows]:
        attributes = row.get("Attributes") if isinstance(row, Mapping) else None
        relative = row.get("Permittivity") if isinstance(row, Mapping) else None
        if (
            not isinstance(attributes, list)
            or isinstance(relative, bool)
            or not isinstance(relative, (int, float))
            or "MaterialAxes" in row
            or any(item in result for item in attributes)
        ):
            raise ValueError(
                Declared(
                    "the run's config.json Domains.Materials", _WHERE_CONFIG
                ).refusal(
                    "must be rows of distinct Attributes, each with one scalar Permittivity, as SCGSim writes "
                    f"them; {found_text(row)}"
                )
            )
        result.update(
            dict.fromkeys(
                (int(item) for item in attributes),
                float(relative) * VACUUM_PERMITTIVITY_F_PER_M,
            )
        )
    return result


def model_length_unit_m(config: Mapping[str, Any]) -> float:
    """The length unit of the mesh and of Palace's field files, in metres: the config's ``Model.L0``.

    Raises:
        ValueError: ``Model.L0`` is not a positive number.
    """
    unit = config.get("Model", {}).get("L0")
    if isinstance(unit, bool) or not isinstance(unit, (int, float)) or not unit > 0:
        raise ValueError(
            Declared("the run's config.json Model.L0", RETURNED_RUN_FOLDER).refusal(
                f"must be a positive length in metres; {found_text(unit)}"
            )
        )
    return float(unit)
