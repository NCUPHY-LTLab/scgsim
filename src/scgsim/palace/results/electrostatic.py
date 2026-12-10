"""Detach the named capacitance matrices of a resolved Palace Electrostatic run.

Rows and columns are bound to terminals by Palace's native ``Index``, never by position: the index map names the
terminal with each ``Index`` (the name ``add_terminal`` gave it and its Net), and row ``i`` and column
``C[i][j] (F)`` of ``terminal-C`` are the terminals with ``Index`` i and j.  The reference is the index map's
Ground record.  ``terminal-Cm`` and ``terminal-Cinv`` are not read: SCGSim states no convention for them.

A region's participation-weighted matrix is bound the same way, and to its region by the region's ``Index``:
column ``Cp_elec[k][i][j] (F)`` of ``domain-Cp`` belongs to the domain energy row with ``Index`` k, and
``Cp_surf[k][i][j] (F)`` of ``surface-Cp`` to the Surface-EPR row with ``Index`` k.  Those tables are read only
when the run's receipt records them; a Palace that does not write them leaves the result's Cp absent, and the
status says why.

A Surface-EPR edge correction record passed to ``electrostatic_result`` is applied when the run is read
(``surface_correction``): it needs the run's Cp, and is refused when it does not fit the run.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from scgsim.contracts.palace_index_map import TERMINAL_SECTION
from scgsim.contracts.palace_run_folder import (
    ELECTROSTATIC,
    NATIVE_METADATA_NAME,
    table_name,
)
from scgsim.palace.results.electrostatic_records import (
    CP_ABSENT,
    CP_AVAILABLE,
    CapacitanceMatrix,
    GroundReference,
    PalaceElectrostaticResult,
    RegionCapacitance,
    Terminal,
    TerminalBasis,
)
from scgsim.palace.results.energy_regions import EnergyRegion, energy_regions
from scgsim.palace.results.resolved_records import ParsedTable, ResolvedRunData
from scgsim.palace.results.result_folder import (
    iteration_run,
    native_iteration,
    output_record,
    table_folder,
)
from scgsim.palace.results.surface_correction import bind_surface_correction
from scgsim.palace.results.surface_correction_records import AppliedSurfaceCorrection
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared, found_text
from scgsim.semantics.surface_correction import SurfaceEprCorrection

_WHERE_CALL = "the call to electrostatic_result"

MAXWELL_TABLE = "terminal-C"
"""The table of the Maxwell capacitance matrix, one row and one ``C[i][j] (F)`` column per terminal."""


def electrostatic_result(
    run: ResolvedRunData,
    *,
    palace_iteration: int | None = None,
    surface_correction: SurfaceEprCorrection | None = None,
) -> PalaceElectrostaticResult:
    """The capacitance matrices of a resolved Electrostatic run over its named terminals, detached.

    The values are those of the run's result: the top level of ``results/palace``, or the last pass of a run
    stopped at convergence.  ``palace_iteration=N`` reads the sealed folder of adaptive pass N instead.  The
    Maxwell matrix is always there; the region matrices are there when the Palace that ran wrote them and the
    receipt records them (``cp_status``).  ``surface_correction`` applies a Surface-EPR edge correction record to
    the run's surface units; the solved values stay as they are.

    Raises:
        TypeError: ``run`` is not a resolved Palace Electrostatic run, or ``surface_correction`` is not a
            ``SurfaceEprCorrection``.
        ValueError: ``palace_iteration`` is not a pass the receipt seals, or a matrix's rows or columns do not
            match the index map's terminals; or the correction needs a Cp the run does not hold, or does not fit
            the run's films, margins or conductor.
    """
    require_electrostatic(run, "electrostatic_result")
    source = "verified_final_palace_tables"
    if palace_iteration is not None:
        run = iteration_run(run, palace_iteration, _WHERE_CALL).run
        source = "verified_iteration_palace_tables"
    terminals = terminal_basis(run.provenance.index_map)
    capacitance = CapacitanceMatrix(
        terminals, terminal_matrix(run, MAXWELL_TABLE, terminals, "C[i][{j}] (F)")
    )
    regions = energy_regions(run.provenance.index_map)
    status = cp_status(run, regions)
    region_capacitances = (
        tuple(
            RegionCapacitance(
                terminals,
                terminal_matrix(run, region.table, terminals, region.column),
                region,
            )
            for region in regions
        )
        if status == CP_AVAILABLE
        else ()
    )
    return PalaceElectrostaticResult(
        terminals=terminals,
        reference=ground_reference(run.provenance.index_map),
        capacitance=capacitance,
        regions=regions,
        cp_status=status,
        region_capacitances=region_capacitances,
        provenance=result_provenance(
            run,
            source,
            (
                MAXWELL_TABLE,
                *(_cp_tables(regions) if status == CP_AVAILABLE else ()),
            ),
        ),
        surface_correction=None
        if surface_correction is None
        else _applied_correction(run, regions, status, surface_correction),
    )


def _applied_correction(
    run: ResolvedRunData,
    regions: tuple[EnergyRegion, ...],
    status: str,
    record: SurfaceEprCorrection,
) -> AppliedSurfaceCorrection:
    """``record`` applied to the run, which must hold every region's Cp: the correction is a sum of Cp matrices."""
    if not isinstance(record, SurfaceEprCorrection):
        raise TypeError(
            Declared("surface_correction", _WHERE_CALL).refusal(
                "must be a SurfaceEprCorrection, such as read_surface_epr_correction(path) reads; "
                + found_text(type(record).__name__)
            )
        )
    if status != CP_AVAILABLE:
        raise ValueError(
            Declared("Surface-EPR correction", _WHERE_CALL).refusal(
                f"needs each region's participation-weighted capacitance (Cp), and the run's is {status}"
            )
        )
    return bind_surface_correction(run, regions, record)


def require_electrostatic(run: object, call: str) -> None:
    """Refuse anything but a resolved Electrostatic run for ``call``, naming what to call for the other problems."""
    if not isinstance(run, ResolvedRunData) or run.problem != ELECTROSTATIC.name:
        raise TypeError(
            Declared(
                f"{call} requires a resolved Palace Electrostatic run",
                f"the call to {call}",
            ).refusal(
                found_text(
                    getattr(run, "problem", type(run).__name__), ELECTROSTATIC.name
                )
                + "; an Eigenmode run's results are in epr_result(), a Driven run's in driven_result()"
            )
        )


def cp_status(run: ResolvedRunData, regions: tuple[EnergyRegion, ...]) -> str:
    """``"available"`` when the receipt binds the Cp table of each kind of region the run has; otherwise why not.

    A Palace that writes Cp (upstream pull request 1123) writes ``domain-Cp`` when the run has domain regions and
    ``surface-Cp`` when it has surface regions; Palace 0.18.1 writes neither.  A table in the result folder that
    the receipt does not record is named in the reason and not read: its bytes are not the ones the receipt
    sealed.
    """
    expected = _cp_tables(regions)
    if not expected:
        return f"{CP_ABSENT}the run integrates the energy of no region"
    missing = [family for family in expected if family not in run.tables]
    if not missing:
        return CP_AVAILABLE
    folder = table_folder(run, MAXWELL_TABLE)
    unrecorded = [
        table_name(family)
        for family in missing
        if (run.run_dir / folder / table_name(family)).is_file()
    ]
    if unrecorded:
        one = len(unrecorded) == 1
        return (
            f"{CP_ABSENT}{' and '.join(unrecorded)} in {folder} {'is' if one else 'are'} not among the files "
            f"the run's receipt records, so no value is read from {'it' if one else 'them'}; a handoff "
            "prepared before SCGSim recorded Cp does not record them"
        )
    written = [table_name(family) for family in expected if family in run.tables]
    return (
        f"{CP_ABSENT}Palace {run.provenance.palace_json.get('GitTag')} wrote no "
        f"{' or '.join(table_name(family) for family in missing)} in {folder}"
        + (f", beside its {' and '.join(written)}" if written else "")
    )


def _cp_tables(regions: tuple[EnergyRegion, ...]) -> tuple[str, ...]:
    """The Cp tables a Palace that writes Cp writes for ``regions``: one per kind of region, domain first."""
    return tuple(
        table
        for table in ("domain-Cp", "surface-Cp")
        if any(region.table == table for region in regions)
    )


def terminal_basis(index_map: Mapping[str, Any]) -> TerminalBasis:
    """The index map's terminals, by ascending native ``Index``, with their names and Nets."""
    entries = sorted(
        (
            entry
            for entry in index_map["entries"]
            if entry["section"] == TERMINAL_SECTION
        ),
        key=lambda entry: entry["index"],
    )
    return TerminalBasis(
        tuple(
            Terminal(
                index=entry["index"],
                name=entry["terminal_name"],
                net_id=entry["net_id"],
            )
            for entry in entries
        )
    )


def ground_reference(index_map: Mapping[str, Any]) -> GroundReference:
    """What the index map's Ground record holds at 0 V: Nets, their conductors and the outer boundary."""
    ground = index_map["ground_boundary"]
    return GroundReference(
        net_ids=tuple(ground["physical_net_ids"]),
        requested_net_ids=tuple(ground["requested_net_ids"]),
        conductor_component_ids=tuple(ground["conductor_component_ids"]),
        exterior_boundary=bool(ground["exterior_attributes"]),
    )


def terminal_matrix(
    run: ResolvedRunData, family: str, terminals: TerminalBasis, column: str
) -> tuple[tuple[float, ...], ...]:
    """A terminal matrix of table ``family`` over ``terminals``, each row and column found by native ``Index``.

    ``column`` is the column's header with ``{j}`` for the column terminal's ``Index``.
    """
    table = _bound_table(run, family)
    rows = {int(row["i"]): row for row in table.rows}
    indices = [terminal.index for terminal in terminals]
    headers = [column.format(j=index) for index in indices]
    missing = [header for header in headers if header not in table.headers]
    if sorted(rows) != indices or missing:
        raise ValueError(
            Declared(
                f"{table_name(family)} of the run's result", RETURNED_RUN_FOLDER
            ).refusal(
                f"does not match the index map's terminals {list(terminals.names)} by Index: rows "
                f"{found_text(sorted(rows), indices)}; columns missing {missing}"
            )
        )
    return tuple(
        tuple(float(rows[index][header]) for header in headers) for index in indices
    )


def _bound_table(run: ResolvedRunData, family: str) -> ParsedTable:
    """The resolved table ``family``, which the resolver read only because the receipt binds it."""
    table = run.tables.get(family)
    if table is None:
        raise ValueError(
            Declared(f"{table_name(family)}", RETURNED_RUN_FOLDER).refusal(
                "is not among the result's tables bound by the receipt, so no value is read from it"
            )
        )
    return table


def result_provenance(
    run: ResolvedRunData, source: str, families: tuple[str, ...]
) -> dict[str, Any]:
    """The run, the folder ``families`` were read from, the Palace that wrote them and the receipt's record of each file."""
    folder = table_folder(run, families[0])
    read = [f"{folder}/{table_name(family)}" for family in families]
    metadata = f"{folder}/{NATIVE_METADATA_NAME}"
    palace_json = output_record(run, metadata)
    compatibility = run.provenance.returned_receipt.get("runtime_compatibility")
    observed = (
        compatibility.get("observed_identity")
        if isinstance(compatibility, Mapping)
        else None
    )
    palace_identity = run.provenance.handoff_metadata.get("palace_identity")
    return {
        "solver": "Palace",
        "problem": ELECTROSTATIC.name,
        "handoff_id": run.returned_receipt.handoff_id,
        "route": run.route,
        "source": source,
        "result_folder": folder,
        "palace_native_iteration": native_iteration(run),
        "palace_json_sha256": None if palace_json is None else palace_json["sha256"],
        "solver_git_tag": run.provenance.palace_json.get("GitTag"),
        "runtime_identity": observed,
        "runtime_identity_semantics": palace_identity.get("runtime_identity_semantics")
        if isinstance(palace_identity, Mapping)
        else None,
        "receipt_timestamp_utc": run.returned_receipt.timestamp_utc,
        "input_files": list(run.returned_receipt.input_hashes),
        "output_files": [
            record
            for record in run.returned_receipt.output_files
            if record.get("path") in {*read, metadata}
        ],
    }
