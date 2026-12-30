"""The saved mode fields of a resolved Eigenmode run: each mode's complex electric field, bound to its tables.

An Eigenmode run prepared with ``set_eigenmode(target=..., save=N)`` saves the fields of its first N modes, as ``eig.csv``
numbers them, m = 1 to N (fewer when Palace reports fewer).  Palace writes mode m as cycle m of its
``eigenmode`` ParaView collection, with the real and imaginary parts of the electric field (``E_real``,
``E_imag``) at the amplitude Palace normalized the mode to, unit energy in its own units, and at the phase
Palace's ``NormalizePhase`` chose from the solver's coefficients, which depends on the mesh and has no physical
meaning.  ``EigenmodeFieldSet.field(m)`` is that complex field on Palace's grid; a comparison
(``compare_fields``) aligns its phase by its own rule, never by Palace's.

The fields are read where the run's ``eig.csv`` is: the run's result, or pass N with ``palace_iteration=N``.
Only files the run's field manifest records are read, and each is hashed again when it is opened
(``saved_fields``).  ``palace_electric_energy_j[m]`` is Palace's own electric energy of mode m, ``E_elec`` in
``domain-E.csv``.  From 0.20.0 on that is the time average, half of ``field(m).energy_j()``, which is ½ ∫ ε |E|² of the
amplitude; up to 0.18.1 the two were equal.  A reader compares them to check the field read.

``field_status`` is ``"available"``, or ``"absent: <reason>"``: the run saved no field, wrote no ParaView file,
was prepared before SCGSim recorded saved fields, or its manifest lacks a mode's cycle.  An absent set holds no
field; ``field`` refuses it and says why.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from scgsim.contracts.palace_field_manifest import writes_paraview_fields
from scgsim.contracts.palace_run_folder import DRIVEN, EIGENMODE, ELECTROSTATIC
from scgsim.palace.results.detached import frozen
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

MODE_TABLE = "eig"
"""The table of each mode's frequency, one row per mode ``m``."""

ENERGY_TABLE = "domain-E"
"""The table of each mode's energies; ``E_elec (J)`` is its electric energy in the model's volumes."""

DOMAIN_COLLECTION = "eigenmode"
"""The ParaView collection of an Eigenmode run's fields in its volume (Palace's ``OutputFolderName``)."""

_CALL = "eigenmode_fields"
_WHERE_FIELD = "the mode passed to EigenmodeFieldSet.field"
_WHERE_SAVE = (
    "the run the fields were read from: prepare it with set_eigenmode(target=..., save=N) and run it with a "
    "Palace that writes ParaView files"
)
_COMPONENTS = {"E_real": 3, "E_imag": 3}
"""The point fields a mode's cycle must hold, with their numbers of components."""


@dataclass(frozen=True, eq=False)
class EigenmodeFieldSet:
    """The saved field of each saved mode of one Eigenmode run, with where it came from.

    ``modes`` are the saved modes' numbers m, as ``eig.csv`` numbers them, in order; empty when absent.
    ``palace_electric_energy_j[m]`` is each mode's ``E_elec`` from ``domain-E.csv``, in joules.
    ``field_status`` is ``"available"`` or ``"absent: <reason>"``.  ``provenance`` has the shape of the result's
    provenance, with ``field_manifest_sha256`` (None without a manifest) and ``field_files``, the manifest's
    record of every field file the set reads.  ``saved`` says where the fields are, keyed by mode; None when
    absent.

    ``field(m)`` is mode m's field.  A mode's files are read on the first call that needs them, and kept.
    """

    modes: tuple[int, ...]
    palace_electric_energy_j: Mapping[int, float]
    field_status: str
    provenance: Mapping[str, Any]
    saved: SavedFields | None = field(default=None, repr=False)
    _read: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        check_field_status(self.field_status, self.saved)
        object.__setattr__(
            self,
            "palace_electric_energy_j",
            MappingProxyType(dict(self.palace_electric_energy_j)),
        )
        object.__setattr__(self, "provenance", frozen(self.provenance))

    def field(self, mode: int) -> FieldMap:
        """Mode ``mode``'s complex electric field E_real + i E_imag on Palace's grid, at Palace's amplitude and phase.

        Raises:
            ValueError: the set holds no fields (``field_status`` says why), ``mode`` is not a saved mode, or a
                field file is not the one the manifest records.
        """
        saved = self._require_fields()
        if type(mode) is not int or mode not in self.modes:
            raise ValueError(
                Declared("mode", _WHERE_FIELD).refusal(
                    f"must be a saved mode's number m; {found_text(mode, list(self.modes))}"
                )
            )
        grid, electric = self._mode(saved, mode)
        return FieldMap(
            mode=mode,
            grid=grid,
            electric_field_v_per_m=electric,
            permittivity_f_per_m=saved.permittivity_f_per_m,
            run_dir=saved.run_dir,
            provenance=self.provenance,
        )

    def _require_fields(self) -> SavedFields:
        """The saved fields; refuse a set without them, saying why."""
        if self.saved is None:
            raise ValueError(
                Declared("the Eigenmode fields", _WHERE_SAVE).refusal(
                    f"are not in this run, {self.field_status}; no field is estimated or filled with zeros"
                )
            )
        return self.saved

    def _mode(self, saved: SavedFields, mode: int) -> tuple[FieldGrid, np.ndarray]:
        """The grid and mode ``mode``'s complex field, read once and kept, read-only; every mode on one grid."""
        fields: dict[int, np.ndarray] = self._read.setdefault("fields", {})
        if mode not in fields:
            cycle = read_cycle(saved.run_dir, saved.pieces[mode], _COMPONENTS)
            if "grid" not in self._read:
                self._read.update(
                    grid=field_grid(cycle, saved.length_unit_m), grid_mode=mode
                )
            elif not on_grid(self._read["grid"], cycle):
                raise ValueError(
                    Declared(
                        f"the field files of mode {mode}", RETURNED_RUN_FOLDER
                    ).refusal(
                        f"hold another grid than those of mode {self._read['grid_mode']}: one Eigenmode solve "
                        "writes every mode's field on one mesh"
                    )
                )
            fields[mode] = read_only(
                cycle.point_fields["E_real"].astype(float)
                + 1j * cycle.point_fields["E_imag"].astype(float)
            )
        return self._read["grid"], fields[mode]


def eigenmode_fields(
    run: ResolvedRunData, *, palace_iteration: int | None = None
) -> EigenmodeFieldSet:
    """The saved mode fields of a resolved Eigenmode run, from the folder its ``eig.csv`` is read from.

    That is the run's result, the top level of ``results/palace`` or the last pass of a run stopped at
    convergence; ``palace_iteration=N`` reads the sealed folder of adaptive pass N instead.  The manifest is
    read and hashed again now; a mode's field files when ``field`` first needs them.

    Raises:
        TypeError: ``run`` is not a resolved Palace Eigenmode run.
        ValueError: ``palace_iteration`` is not a pass the receipt seals, or the field manifest is not the one
            the receipt records or not one this SCGSim writes.
    """
    _require_eigenmode(run)
    source = "verified_final_palace_fields"
    if palace_iteration is not None:
        run = iteration_run(run, palace_iteration, f"the call to {_CALL}").run
        source = "verified_iteration_palace_fields"
    manifest = sealed_manifest(run)
    status, pieces = _saved_cycles(
        run,
        table_folder(run, MODE_TABLE),
        None if manifest is None else manifest.payload,
    )
    config = run.provenance.config
    return EigenmodeFieldSet(
        modes=tuple(pieces),
        palace_electric_energy_j={
            int(row["m"]): float(row["E_elec (J)"])
            for row in run.tables[ENERGY_TABLE].rows
        },
        field_status=status,
        provenance={
            **result_provenance(run, source, (MODE_TABLE, ENERGY_TABLE)),
            "field_manifest_sha256": None if manifest is None else manifest.sha256,
            "field_files": [record for mode in pieces for record in pieces[mode]],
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


def _require_eigenmode(run: object) -> None:
    """Refuse anything but a resolved Eigenmode run, naming what the other problems hold."""
    if not isinstance(run, ResolvedRunData) or run.problem != EIGENMODE.name:
        problem = getattr(run, "problem", type(run).__name__)
        detail = found_text(problem, EIGENMODE.name)
        if problem == ELECTROSTATIC.name:
            detail += (
                "; an Electrostatic run's fields are in electrostatic_field_basis()"
            )
        elif problem == DRIVEN.name:
            detail += "; SCGSim reads no Driven field"
        raise TypeError(
            Declared(
                f"{_CALL} requires a resolved Palace Eigenmode run",
                f"the call to {_CALL}",
            ).refusal(detail)
        )


def _saved_cycles(
    run: ResolvedRunData, folder: str, manifest: Mapping[str, Any] | None
) -> tuple[str, dict[int, tuple[Mapping[str, Any], ...]]]:
    """``field_status`` and, when available, the records of each saved mode's pieces in ``folder``.

    The saved modes are those ``eig.csv`` lists up to ``Solver.Eigenmode.Save``: Palace saves the first Save
    modes it reports.
    """
    config = run.provenance.config
    save = config.get("Solver", {}).get(EIGENMODE.name, {}).get("Save", 0)
    if save == 0:
        return (
            f"{FIELD_ABSENT}the run saved no field (Solver.Eigenmode.Save 0); prepare it with "
            "set_eigenmode(target=..., save=N)",
            {},
        )
    if not writes_paraview_fields(dict(config)):
        return (
            f"{FIELD_ABSENT}the run wrote no ParaView file (Problem.OutputFormats.Paraview false)",
            {},
        )
    if manifest is None:
        return FIELD_ABSENT + no_manifest_reason(), {}
    collection = domain_collection(manifest, folder, DOMAIN_COLLECTION)
    if isinstance(collection, str):
        return FIELD_ABSENT + collection, {}
    modes = sorted(int(row["m"]) for row in run.tables[MODE_TABLE].rows)
    pieces = {}
    for mode in (item for item in modes if item <= save):
        cycle = saved_cycle(
            collection, "mode", mode, label=f"mode {mode}", arrays=tuple(_COMPONENTS)
        )
        if isinstance(cycle, str):
            return FIELD_ABSENT + cycle, {}
        pieces[mode] = cycle
    return FIELD_AVAILABLE, pieces
