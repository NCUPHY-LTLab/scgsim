"""The field basis of a resolved Electrostatic run: each terminal's saved field per volt, bound to its matrix.

Palace solves an Electrostatic run one terminal at a time: that terminal at its excitation voltage V_inc, every
other terminal and the reference at 0 V.  V_inc is not 1 V but the voltage unit of Palace's own units (about
19.4 V in 0.18.1), which Palace writes in ``terminal-V``, and the field it saves (``save_fields="all"``) is the
field at V_inc.  The basis field of terminal i is that field divided by V_inc,i: its field per volt.  The solve
is linear, so the field of terminal voltages v is Σ vᵢ Eᵢ / V_inc,i and its potential Σ vᵢ Vᵢ / V_inc,i
(``ElectrostaticFieldBasis.field``).  The Gram matrix ∫ ε Eᵢ · Eⱼ dV of the per-volt fields is the Maxwell
capacitance matrix of the same solution, up to the rounding of the Float32 values Palace writes (``gram_f``).

The fields are read where the run's capacitance matrix is: the run's result, or pass N with
``palace_iteration=N``.  Only files the run's field manifest records are read, and the manifest only when the
receipt records it; each file is hashed again when it is opened (``saved_fields``), so its bytes are the ones
the run returned.

``field_status`` is ``"available"``, or ``"absent: <reason>"``: the run saved no field or not every terminal's,
wrote no ParaView file, was prepared before SCGSim recorded saved fields, or its manifest lacks a terminal's
cycle.  An absent basis holds no field; ``field`` and ``gram_f`` refuse it and say why.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from scgsim.contracts.palace_field_manifest import writes_paraview_fields
from scgsim.contracts.palace_run_folder import ELECTROSTATIC
from scgsim.palace.results.detached import frozen
from scgsim.palace.results.electrostatic import (
    MAXWELL_TABLE,
    require_electrostatic,
    terminal_basis,
)
from scgsim.palace.results.electrostatic_energy import terminal_voltage_vector
from scgsim.palace.results.electrostatic_records import TerminalBasis
from scgsim.palace.results.field_map import (
    FieldGrid,
    FieldMap,
    model_length_unit_m,
    permittivity_by_attribute,
)
from scgsim.palace.results.resolved_records import ResolvedRunData
from scgsim.palace.results.result_folder import (
    iteration_run,
    result_provenance,
    table_folder,
)
from scgsim.palace.results.saved_fields import (
    FIELD_ABSENT,
    FIELD_AVAILABLE,
    SavedFields,
    check_field_status,
    domain_collection,
    field_grid,
    no_manifest_reason,
    on_grid,
    read_cycle,
    read_only,
    saved_cycle,
    sealed_manifest,
)
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared, found_text

VOLTAGE_TABLE = "terminal-V"
"""The table of each terminal's excitation voltage, ``V_inc[i] (V)``, by its ``Index`` ``i``."""

DOMAIN_COLLECTION = "electrostatic"
"""The ParaView collection of an Electrostatic run's fields in its volume (Palace's ``OutputFolderName``)."""

_CALL = "electrostatic_field_basis"
_WHERE_FIELD = "the voltages passed to ElectrostaticFieldBasis.field"
_WHERE_SAVE = (
    "the run the basis was read from: prepare it with set_electrostatic(save_fields='all') and run it with a "
    "Palace that writes ParaView files"
)
_COMPONENTS = {"E": 3, "V": 1}
"""The point fields a terminal's cycle must hold, with their numbers of components."""


@dataclass(frozen=True, eq=False)
class ElectrostaticFieldBasis:
    """The saved field of each terminal of one Electrostatic run, per volt, with where it came from.

    ``terminals`` are the run's terminals in Palace's order, the same basis as ``electrostatic_result()``'s;
    ``excitation_v[name]`` is the voltage V_inc Palace excited terminal ``name`` at, from ``terminal-V``.
    ``field_status`` is ``"available"`` or ``"absent: <reason>"``.  ``provenance`` has the shape of the result's
    provenance, with ``field_manifest_sha256`` (None without a manifest) and ``field_files``, the manifest's
    record of every field file the basis reads.  ``saved`` says where the fields are, keyed by terminal name;
    None when absent.

    ``field(voltages)`` is the field of terminal voltages; ``gram_f()`` the Gram matrix of the per-volt fields.
    The fields are read once, on the first call that needs them.
    """

    terminals: TerminalBasis
    excitation_v: Mapping[str, float]
    field_status: str
    provenance: Mapping[str, Any]
    saved: SavedFields | None = field(default=None, repr=False)
    _read: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        check_field_status(self.field_status, self.saved)
        object.__setattr__(
            self, "excitation_v", MappingProxyType(dict(self.excitation_v))
        )
        object.__setattr__(self, "provenance", frozen(self.provenance))

    def field(self, voltages: Mapping[str, complex]) -> FieldMap:
        """The field Σ vᵢ Eᵢ / V_inc,i of terminal voltages ``voltages``, and its potential, on Palace's grid.

        ``voltages`` maps every terminal name to its voltage in volts, measured from the run's reference, by the
        rules of ``PalaceElectrostaticResult.energies``: none is taken as 0 V, and complex voltages are peak
        phasors, which give a complex field.  The field is at the nodes Palace wrote, not resampled.

        Raises:
            ValueError: the basis holds no fields (``field_status`` says why); ``voltages`` leaves out a terminal,
                names one the run does not have, or holds a value that is not a finite number; or a field file
                is not the one the manifest records.
        """
        saved = self._require_fields()
        voltage = terminal_voltage_vector(
            self.terminals.names, voltages, where=_WHERE_FIELD
        )
        grid, fields, potentials = self._per_volt()
        names = self.terminals.names
        return FieldMap(
            voltages_v=MappingProxyType(
                {name: voltage[position].item() for position, name in enumerate(names)}
            ),
            grid=grid,
            electric_field_v_per_m=sum(
                (voltage[k] * fields[name] for k, name in enumerate(names)),
                start=np.zeros_like(fields[names[0]], dtype=voltage.dtype),
            ),
            potential_v=sum(
                (voltage[k] * potentials[name] for k, name in enumerate(names)),
                start=np.zeros_like(potentials[names[0]], dtype=voltage.dtype),
            ),
            permittivity_f_per_m=saved.permittivity_f_per_m,
            run_dir=saved.run_dir,
            provenance=self.provenance,
        )

    def gram_f(self, order: Sequence[str] | None = None) -> np.ndarray:
        """The Gram matrix ∫ ε Eᵢ · Eⱼ dV of the per-volt fields, in farads, rows and columns in ``order``.

        ``order`` names every terminal once; the basis order by default.  Each entry is integrated exactly over
        Palace's cells (``FieldMap.energy_j``).  Palace's Maxwell matrix is the same integral of the same
        solution, so the two differ only by the rounding of the Float32 values Palace writes into its field files.

        Raises:
            ValueError: the basis holds no fields (``field_status`` says why), ``order`` does not name every
                terminal once, a field file is not the one the manifest records, or a cell cannot be integrated.
        """
        saved = self._require_fields()
        positions = (
            tuple(range(len(self.terminals)))
            if order is None
            else self.terminals.positions(order)
        )
        grid, fields, _ = self._per_volt()
        cells = grid.cells(f"handoff {self.provenance['handoff_id']}")
        weights = grid.cell_permittivity(saved.permittivity_f_per_m)
        names = self.terminals.names
        gram = np.zeros((len(names), len(names)))
        for i, first in enumerate(names):
            for j in range(i, len(names)):
                value = np.sum(
                    weights * cells.cell_products(fields[first], fields[names[j]])
                )
                gram[i, j] = gram[j, i] = float(np.real(value))
        return gram[np.ix_(positions, positions)]

    def _require_fields(self) -> SavedFields:
        """The saved fields; refuse a basis without them, saying why."""
        if self.saved is None:
            raise ValueError(
                Declared("the Electrostatic field basis", _WHERE_SAVE).refusal(
                    f"is not in this run, {self.field_status}; no field is estimated or filled with zeros"
                )
            )
        return self.saved

    def _per_volt(
        self,
    ) -> tuple[FieldGrid, dict[str, np.ndarray], dict[str, np.ndarray]]:
        """The grid, and each terminal's field and potential per volt; read once and kept, read-only."""
        if not self._read:
            saved = self._require_fields()
            cycles = {
                name: read_cycle(saved.run_dir, saved.pieces[name], _COMPONENTS)
                for name in self.terminals.names
            }
            grid = field_grid(cycles[self.terminals.names[0]], saved.length_unit_m)
            for name, cycle in cycles.items():
                if not on_grid(grid, cycle):
                    raise ValueError(
                        Declared(
                            f"the field files of terminal {name!r}", RETURNED_RUN_FOLDER
                        ).refusal(
                            f"hold another grid than those of terminal {self.terminals.names[0]!r}: one "
                            "Electrostatic solve writes every terminal's field on one mesh"
                        )
                    )
            self._read.update(
                grid=grid,
                fields={
                    name: read_only(cycle.point_fields["E"] / self.excitation_v[name])
                    for name, cycle in cycles.items()
                },
                potentials={
                    name: read_only(
                        cycle.point_fields["V"][:, 0] / self.excitation_v[name]
                    )
                    for name, cycle in cycles.items()
                },
            )
        return self._read["grid"], self._read["fields"], self._read["potentials"]


def electrostatic_field_basis(
    run: ResolvedRunData, *, palace_iteration: int | None = None
) -> ElectrostaticFieldBasis:
    """The field basis of a resolved Electrostatic run, from the folder its capacitance matrix is read from.

    That is the run's result, the top level of ``results/palace`` or the last pass of a run stopped at
    convergence; ``palace_iteration=N`` reads the sealed folder of adaptive pass N instead.  The manifest is
    read and hashed again now; the field files when ``field`` or ``gram_f`` first needs them.

    Raises:
        TypeError: ``run`` is not a resolved Palace Electrostatic run.
        ValueError: ``palace_iteration`` is not a pass the receipt seals, ``terminal-V`` does not give each
            terminal a positive voltage, or the field manifest is not the one the receipt records or not one this
            SCGSim writes.
    """
    require_electrostatic(run, _CALL)
    source = "verified_final_palace_fields"
    if palace_iteration is not None:
        run = iteration_run(run, palace_iteration, f"the call to {_CALL}").run
        source = "verified_iteration_palace_fields"
    terminals = terminal_basis(run.provenance.index_map)
    folder = table_folder(run, MAXWELL_TABLE)
    manifest = sealed_manifest(run)
    status, pieces = _saved_cycles(
        run, terminals, folder, None if manifest is None else manifest.payload
    )
    config = run.provenance.config
    return ElectrostaticFieldBasis(
        terminals=terminals,
        excitation_v=_excitation_voltages(run, terminals),
        field_status=status,
        provenance={
            **result_provenance(run, source, (MAXWELL_TABLE, VOLTAGE_TABLE)),
            "field_manifest_sha256": None if manifest is None else manifest.sha256,
            "field_files": [record for name in pieces for record in pieces[name]],
        },
        saved=SavedFields(
            run_dir=run.run_dir,
            pieces=MappingProxyType(pieces),
            permittivity_f_per_m=MappingProxyType(permittivity_by_attribute(config)),
            length_unit_m=model_length_unit_m(config),
        )
        if status == FIELD_AVAILABLE
        else None,
    )


def _excitation_voltages(
    run: ResolvedRunData, terminals: TerminalBasis
) -> dict[str, float]:
    """Each terminal's excitation voltage V_inc in volts, from ``terminal-V`` by its ``Index``."""
    table = run.tables[VOLTAGE_TABLE]
    by_index = {int(row["i"]): float(row["V_inc[i] (V)"]) for row in table.rows}
    voltages = {item.name: by_index.get(item.index, float("nan")) for item in terminals}
    if any(not value > 0.0 for value in voltages.values()):
        raise ValueError(
            Declared(
                f"{VOLTAGE_TABLE}.csv of the run's result", RETURNED_RUN_FOLDER
            ).refusal(
                f"must give each terminal a positive excitation voltage by Index; {found_text(voltages)}"
            )
        )
    return voltages


def _saved_cycles(
    run: ResolvedRunData,
    terminals: TerminalBasis,
    folder: str,
    manifest: Mapping[str, Any] | None,
) -> tuple[str, dict[str, tuple[Mapping[str, Any], ...]]]:
    """``field_status`` and, when available, the records of each terminal's pieces in ``folder``."""
    reason = _unsaved_reason(run.provenance.config, len(terminals))
    if reason is not None:
        return FIELD_ABSENT + reason, {}
    if manifest is None:
        return FIELD_ABSENT + no_manifest_reason(), {}
    collection = domain_collection(manifest, folder, DOMAIN_COLLECTION)
    if isinstance(collection, str):
        return FIELD_ABSENT + collection, {}
    pieces = {}
    for terminal in terminals:
        cycle = saved_cycle(
            collection,
            "excitation",
            terminal.index,
            label=f"terminal {terminal.name!r} (Index {terminal.index})",
            arrays=tuple(_COMPONENTS),
        )
        if isinstance(cycle, str):
            return FIELD_ABSENT + cycle, {}
        pieces[terminal.name] = cycle
    return FIELD_AVAILABLE, pieces


def _unsaved_reason(config: Mapping[str, Any], terminals: int) -> str | None:
    """Why the config saved no field basis: no field, not every terminal's, or no ParaView file; None if it did."""
    save = config.get("Solver", {}).get(ELECTROSTATIC.name, {}).get("Save", 0)
    if save == 0:
        return (
            "the run saved no field (Solver.Electrostatic.Save 0); prepare it with "
            "set_electrostatic(save_fields='all')"
        )
    if not writes_paraview_fields(dict(config)):
        return "the run wrote no ParaView file (Problem.OutputFormats.Paraview false)"
    if save < terminals:
        return (
            f"the run saved the fields of only the first {save} of its {terminals} terminals "
            f"(Solver.Electrostatic.Save {save}); a basis needs every terminal's: set_electrostatic(save_fields='all')"
        )
    return None
