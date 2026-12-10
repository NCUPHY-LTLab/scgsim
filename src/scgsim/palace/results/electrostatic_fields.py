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
receipt records it; each file is hashed again when it is opened, so its bytes are the ones the run returned.

``field_status`` is ``"available"``, or ``"absent: <reason>"``: the run saved no field or not every terminal's,
wrote no ParaView file, was prepared before SCGSim recorded saved fields, or its manifest lacks a terminal's
cycle.  An absent basis holds no field; ``field`` and ``gram_f`` refuse it and say why.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from scgsim.contracts.palace_field_manifest import (
    FIELD_MANIFEST_SCHEMA,
    writes_paraview_fields,
)
from scgsim.contracts.palace_run_folder import (
    ELECTROSTATIC,
    FIELD_MANIFEST,
    confined_path,
)
from scgsim.palace.results.detached import frozen
from scgsim.palace.results.electrostatic import (
    MAXWELL_TABLE,
    require_electrostatic,
    result_provenance,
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
from scgsim.palace.results.paraview_pieces import (
    FieldPiece,
    joined_pieces,
    read_piece,
    same_grid,
)
from scgsim.palace.results.resolved_records import ResolvedRunData
from scgsim.palace.results.result_folder import (
    iteration_run,
    output_record,
    table_folder,
)
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared, found_text

FIELD_AVAILABLE = "available"
"""``field_status`` of a basis holding the saved field of every terminal."""

FIELD_ABSENT = "absent: "
"""How ``field_status`` of a basis without fields begins; the reason follows."""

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


@dataclass(frozen=True, eq=False)
class SavedFields:
    """Where a basis's fields are: the run folder, the manifest's record of each terminal's pieces, the units.

    ``pieces[name]`` are the run-folder records (path, size, SHA-256) of the pieces of terminal ``name``'s cycle,
    in the order its ``.pvtu`` names them; ``permittivity_f_per_m`` is each mesh attribute's permittivity and
    ``length_unit_m`` the model's length unit, both from the run's config.
    """

    run_dir: Path
    pieces: Mapping[str, tuple[Mapping[str, Any], ...]]
    permittivity_f_per_m: Mapping[int, float]
    length_unit_m: float


@dataclass(frozen=True, eq=False)
class ElectrostaticFieldBasis:
    """The saved field of each terminal of one Electrostatic run, per volt, with where it came from.

    ``terminals`` are the run's terminals in Palace's order, the same basis as ``electrostatic_result()``'s;
    ``excitation_v[name]`` is the voltage V_inc Palace excited terminal ``name`` at, from ``terminal-V``.
    ``field_status`` is ``"available"`` or ``"absent: <reason>"``.  ``provenance`` has the shape of the result's
    provenance, with ``field_manifest_sha256`` (None without a manifest) and ``field_files``, the manifest's
    record of every field file the basis reads.  ``saved`` says where the fields are; None when absent.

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
        available = self.field_status == FIELD_AVAILABLE
        absent = (
            isinstance(self.field_status, str)
            and self.field_status.startswith(FIELD_ABSENT)
            and bool(self.field_status.removeprefix(FIELD_ABSENT).strip())
        )
        if not (available or absent) or available != (self.saved is not None):
            raise ValueError(
                Declared("field basis status", RETURNED_RUN_FOLDER).refusal(
                    f"must be {FIELD_AVAILABLE!r} with saved fields, or {FIELD_ABSENT!r} and a reason "
                    f"without; {found_text(self.field_status)}"
                )
            )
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
        integrals = grid.integrals(f"handoff {self.provenance['handoff_id']}")
        weights = grid.cell_permittivity(saved.permittivity_f_per_m)
        names = self.terminals.names
        gram = np.zeros((len(names), len(names)))
        for i, first in enumerate(names):
            for j in range(i, len(names)):
                value = np.sum(
                    weights * integrals.cell_products(fields[first], fields[names[j]])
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
                name: _cycle_fields(saved.run_dir, saved.pieces[name])
                for name in self.terminals.names
            }
            first = cycles[self.terminals.names[0]]
            for name, cycle in cycles.items():
                if not same_grid(first, cycle):
                    raise ValueError(
                        Declared(
                            f"the field files of terminal {name!r}", RETURNED_RUN_FOLDER
                        ).refusal(
                            f"hold another grid than those of terminal {self.terminals.names[0]!r}: one "
                            "Electrostatic solve writes every terminal's field on one mesh"
                        )
                    )
            self._read.update(
                grid=_grid(first, saved.length_unit_m),
                fields={
                    name: _read_only(cycle.point_fields["E"] / self.excitation_v[name])
                    for name, cycle in cycles.items()
                },
                potentials={
                    name: _read_only(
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
    manifest = _sealed_manifest(run)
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


@dataclass(frozen=True)
class _SealedManifest:
    """The field manifest, as the receipt records it, and its SHA-256."""

    payload: Mapping[str, Any]
    sha256: str


def _sealed_manifest(run: ResolvedRunData) -> _SealedManifest | None:
    """The run's field manifest, hashed again against the receipt; None when the receipt records none.

    Raises:
        ValueError: the manifest's bytes are not the ones the receipt records, or it is not a manifest of this
            run of the schema this SCGSim writes.
    """
    record = output_record(run, FIELD_MANIFEST)
    if record is None or record.get("present") is not True:
        return None
    data = _verified_bytes(run.run_dir, record)
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(
            Declared(FIELD_MANIFEST, RETURNED_RUN_FOLDER).refusal(
                f"is not JSON: {error}"
            )
        ) from error
    expected = (
        FIELD_MANIFEST_SCHEMA,
        run.returned_receipt.handoff_id,
        ELECTROSTATIC.name,
    )
    found = tuple(
        payload.get(key) if isinstance(payload, dict) else None
        for key in ("schema", "handoff_id", "problem")
    )
    if found != expected or not isinstance(payload.get("folders"), list):
        raise ValueError(
            Declared(FIELD_MANIFEST, RETURNED_RUN_FOLDER).refusal(
                f"must be this run's {FIELD_MANIFEST_SCHEMA} manifest with its folders: schema, handoff and "
                f"problem {found_text(found, expected)}"
            )
        )
    return _SealedManifest(payload, record["sha256"])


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
        return (
            f"{FIELD_ABSENT}the run's receipt records no field manifest ({FIELD_MANIFEST}): a handoff prepared "
            "before SCGSim recorded saved fields has none, so no field file is read",
            {},
        )
    collection = _domain_collection(manifest, folder)
    if isinstance(collection, str):
        return FIELD_ABSENT + collection, {}
    pieces = {}
    for terminal in terminals:
        cycle = _terminal_cycle(collection, terminal.name, terminal.index)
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


def _domain_collection(
    manifest: Mapping[str, Any], folder: str
) -> Mapping[str, Any] | str:
    """The manifest's ``electrostatic`` collection in output folder ``folder``, or why there is none."""
    entry = next(
        (
            item
            for item in manifest["folders"]
            if isinstance(item, dict) and item.get("folder") == folder
        ),
        None,
    )
    if entry is None:
        return f"the field manifest records no output folder {folder}"
    if entry.get("error"):
        return f"the recorder could not list the ParaView files of {folder}: {entry['error']}"
    collection = next(
        (
            item
            for item in entry.get("collections", [])
            if isinstance(item, dict) and item.get("name") == DOMAIN_COLLECTION
        ),
        None,
    )
    if collection is None:
        return f"Palace wrote no ParaView collection {DOMAIN_COLLECTION!r} in {folder}"
    if collection.get("error"):
        return f"the recorder could not read the {DOMAIN_COLLECTION!r} collection of {folder}: {collection['error']}"
    return collection


def _terminal_cycle(
    collection: Mapping[str, Any], name: str, index: int
) -> tuple[Mapping[str, Any], ...] | str:
    """The records of the pieces of terminal ``name``'s excitation cycle, or why it has no complete one."""
    cycles = [
        item
        for item in collection.get("cycles", [])
        if isinstance(item, dict)
        and item.get("kind") == "excitation"
        and item.get("series_index") == index
    ]
    where = f"the {DOMAIN_COLLECTION!r} collection of {collection.get('pvd', {}).get('path')}"
    if len(cycles) != 1:
        return f"the field manifest records {len(cycles)} excitation cycles of terminal {name!r} (Index {index}) in {where}, not one"
    cycle = cycles[0]
    pieces = tuple(cycle.get("pieces", []))
    missing = [
        record.get("path")
        for record in (cycle.get("pvtu", {}), *pieces)
        if not isinstance(record, dict) or record.get("present") is not True
    ]
    if not pieces or missing:
        return f"the cycle of terminal {name!r} (Index {index}) in {where} was incomplete when the run returned: missing {missing or 'its pieces'}"
    lacking = [
        array for array in ("E", "V") if array not in cycle.get("point_arrays", [])
    ]
    if lacking:
        return f"the cycle of terminal {name!r} (Index {index}) in {where} holds no point field {lacking}"
    return pieces


def _cycle_fields(run_dir: Path, pieces: Sequence[Mapping[str, Any]]) -> FieldPiece:
    """A terminal's cycle read from its pieces, each hashed again against the manifest as it is opened."""
    cycle = joined_pieces(
        [
            read_piece(_verified_bytes(run_dir, record), record["path"])
            for record in pieces
        ]
    )
    shapes = {
        name: cycle.point_fields[name].shape[1:]
        for name in ("E", "V")
        if name in cycle.point_fields
    }
    if shapes != {"E": (3,), "V": (1,)}:
        raise ValueError(
            Declared(
                f"the field files {pieces[0]['path']}, ...", RETURNED_RUN_FOLDER
            ).refusal(
                f"must hold the point fields E (3 components) and V (1); {found_text(shapes)}"
            )
        )
    return cycle


def _verified_bytes(run_dir: Path, record: Mapping[str, Any]) -> bytes:
    """The bytes of run-folder file ``record['path']``, when its size and SHA-256 are still the recorded ones."""
    path = confined_path(run_dir, record["path"])
    data = path.read_bytes() if path.is_file() else None
    if (
        data is None
        or len(data) != record.get("bytes")
        or hashlib.sha256(data).hexdigest() != record.get("sha256")
    ):
        raise ValueError(
            Declared(str(record["path"]), RETURNED_RUN_FOLDER).refusal(
                "is missing or changed since the run returned: its size and SHA-256 are not the recorded "
                f"{record.get('bytes')} bytes and {record.get('sha256')}"
            )
        )
    return data


def _grid(cycle: FieldPiece, length_unit_m: float) -> FieldGrid:
    """The grid of a cycle, its arrays read-only, in a model unit of ``length_unit_m`` metres."""
    return FieldGrid(
        points=_read_only(cycle.points),
        connectivity=_read_only(cycle.connectivity),
        offsets=_read_only(cycle.offsets),
        cell_types=_read_only(cycle.cell_types),
        attributes=_read_only(cycle.attributes),
        length_unit_m=length_unit_m,
    )


def _read_only(values: np.ndarray) -> np.ndarray:
    """``values`` as a float64 or integer array no caller can change in place, so the kept basis stays as read."""
    array = (
        np.array(values, dtype=float) if values.dtype.kind == "f" else np.array(values)
    )
    array.flags.writeable = False
    return array
