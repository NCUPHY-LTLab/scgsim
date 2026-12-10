"""Read native Palace CSV tables and validate their problem-specific rows and units."""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_index_map import (
    DIELECTRIC_SECTION,
    ENERGY_SECTION,
    LUMPED_PORT_SECTION,
    TERMINAL_SECTION,
)
from scgsim.contracts.palace_run_folder import EIGENMODE, palace_problem
from scgsim.palace.results.artifacts import (
    expect_int,
    expect_list,
    expect_mapping,
    expect_scalar,
    optional_dict,
)
from scgsim.palace.results.resolved_records import ParsedTable
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared, found_text, internal


def output_families(
    problem: str, config: Mapping[str, Any], index_counts: dict[str, int]
) -> tuple[str, ...]:
    """The native result families of ``problem``: its port tables by the ports' circuits, ``surface-Q`` by the index map."""
    return palace_problem(problem).written_families(
        lumped_ports=lumped_ports(config),
        surfaces=bool(index_counts["surface"]),
    )


def lumped_ports(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The ``Boundaries.LumpedPort`` rows of a sealed config, whose R and L decide which port tables Palace writes."""
    boundaries = optional_dict(config.get("Boundaries")) or {}
    return [
        expect_mapping(port, "config.Boundaries.LumpedPort row")
        for port in expect_list(
            boundaries.get("LumpedPort", []),
            "config.Boundaries.LumpedPort",
            allow_empty=True,
        )
    ]


def validate_table(
    problem: str,
    table: ParsedTable,
    index_counts: dict[str, int],
    config: dict[str, Any],
) -> None:
    """Dispatch row validation by solver problem while preserving native table-family rules."""
    if not table.rows:
        raise ValueError(
            Declared(f"{table.path}", RETURNED_RUN_FOLDER).refusal("has no result rows")
        )

    if palace_problem(problem).solves_modes:
        _validate_eigenmode_table(table, index_counts, config)
    else:
        _validate_electrostatic_table(table, index_counts, config)


def _validate_matrix_table(
    table: ParsedTable,
    prefix: str,
    expected_count: int,
    *,
    include_index: bool = True,
) -> None:
    """Require a square indexed capacitance matrix with the exact native header prefix."""
    if len(table.rows) != expected_count:
        raise ValueError(
            Declared(f"{table.path}", RETURNED_RUN_FOLDER).refusal(
                f"must contain {expected_count} data rows; found {len(table.rows)}"
            )
        )
    expected_cols = expected_count + 1
    if len(table.headers) != expected_cols:
        raise ValueError(
            Declared(f"{table.path}", RETURNED_RUN_FOLDER).refusal(
                f"has {len(table.headers)} columns; expected {expected_cols}"
            )
        )

    if include_index and table.headers[0] != "i":
        raise ValueError(
            Declared(f"{table.path} row index column", RETURNED_RUN_FOLDER).refusal(
                "must be named 'i'"
            )
        )

    suffixes = {"C[i][": " (F)", "C_m[i][": " (F)", "C⁻¹[i][": " (1/F)"}
    suffix = suffixes.get(prefix)
    if suffix is None:
        raise ValueError(internal(f"unsupported native matrix prefix {prefix!r}"))
    expected_headers = (
        "i",
        *(f"{prefix}{column}]{suffix}" for column in range(1, expected_count + 1)),
    )
    if table.headers != expected_headers:
        raise ValueError(
            Declared(
                f"{table.path} native matrix headers", RETURNED_RUN_FOLDER
            ).refusal("are malformed")
        )

    for row in table.rows:
        _require_finite_data(row)
        if include_index:
            _require_positive_index(row.get("i"))
    _require_ordered_index(table, "i", expected_count)


def _validate_terminal_voltage_table(table: ParsedTable, terminal_count: int) -> None:
    """Require ordered terminal-voltage rows with the configured terminal count."""
    if len(table.rows) != terminal_count:
        raise ValueError(
            Declared(f"{table.path}", RETURNED_RUN_FOLDER).refusal(
                f"must contain {terminal_count} terminal voltage rows; found {len(table.rows)}"
            )
        )
    if len(table.headers) != 2 or table.headers[0] != "i":
        raise ValueError(
            Declared(
                f"{table.path} terminal voltage headers", RETURNED_RUN_FOLDER
            ).refusal("are malformed")
        )
    if table.headers[1] != "V_inc[i] (V)":
        raise ValueError(
            Declared(
                f"{table.path} terminal voltage header", RETURNED_RUN_FOLDER
            ).refusal("must be V_inc[i]")
        )
    for row in table.rows:
        _require_finite_data(row)
        _require_positive_index(row.get("i"))
    _require_ordered_index(table, "i", terminal_count)


def _validate_eig_table(table: ParsedTable, expected_modes: int) -> None:
    """Require ordered mode rows and native frequency, Q and error observations."""
    if tuple(table.headers) != (
        "m",
        "Re{f} (GHz)",
        "Im{f} (GHz)",
        "Q",
        "Error (Bkwd.)",
        "Error (Abs.)",
    ):
        raise ValueError(
            Declared(f"{table.path} eig header", RETURNED_RUN_FOLDER).refusal(
                "does not match current Palace native schema"
            )
        )
    for row in table.rows:
        _require_finite_data(
            {
                key: value
                for key, value in row.items()
                if not (key == "Q" and value == math.inf)
            }
        )
    if len(table.rows) != expected_modes:
        raise ValueError(
            Declared(f"{table.path}", RETURNED_RUN_FOLDER).refusal(
                f"must contain {expected_modes} eig rows; found {len(table.rows)}"
            )
        )
    _require_ordered_index(table, "m", expected_modes)


def _validate_port_table(
    table: ParsedTable, columns: tuple[int, ...], expected_modes: int
) -> None:
    """Validate a port table by mode: one column group per port with a column in it, headed by its ``Index``.

    ``port-EPR`` has a participation ``p[n]``, ``port-Q`` a coupling Q and rate, ``Q_ext[n]`` and
    ``κ_ext[n] (GHz)``, and ``port-I`` and ``port-V`` the real and imaginary part of the port current and voltage.
    """
    if not columns:
        raise ValueError(
            Declared(f"{table.path}", RETURNED_RUN_FOLDER).refusal(
                f"is present, but no lumped port of the config has a column in {table.name}"
            )
        )
    expected_headers = (
        "m",
        *(
            header.format(n=n)
            for n in columns
            for header in _PORT_COLUMN_HEADERS[table.name]
        ),
    )
    if len(table.headers) != len(expected_headers):
        raise ValueError(
            Declared(f"{table.path}", RETURNED_RUN_FOLDER).refusal(
                f"has {len(table.headers)} columns; expected {len(expected_headers)}"
            )
        )
    if table.headers != expected_headers:
        raise ValueError(
            Declared(f"{table.path} {table.name} headers", RETURNED_RUN_FOLDER).refusal(
                "are malformed"
            )
        )
    if table.name == "port-Q":
        for row in table.rows:
            _require_coupling_q_data(row)
    else:
        for row in table.rows:
            _require_finite_data(row)
    if len(table.rows) != expected_modes:
        raise ValueError(
            Declared(f"{table.path}", RETURNED_RUN_FOLDER).refusal(
                f"must contain {expected_modes} mode rows; found {len(table.rows)}"
            )
        )
    _require_ordered_index(table, "m", expected_modes)


# The header of each column port n has in a port table, as Palace 0.18.1 writes it.
_PORT_COLUMN_HEADERS = {
    "port-EPR": ("p[{n}]",),
    "port-Q": ("Q_ext[{n}]", "κ_ext[{n}] (GHz)"),
    "port-I": ("Re{{I[{n}]}} (A)", "Im{{I[{n}]}} (A)"),
    "port-V": ("Re{{V[{n}]}} (V)", "Im{{V[{n}]}} (V)"),
}


def _validate_domain_table(
    table: ParsedTable, domain_count: int, expected_rows: int
) -> None:
    """Validate total and per-domain energy columns against configured energy indices."""
    if domain_count <= 0:
        raise ValueError(
            Declared(
                "the index map configures no energy domain, but the domain-E table is present",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(domain_count))
        )
    expected = 1 + 4 + 4 * domain_count
    if len(table.headers) != expected:
        raise ValueError(
            Declared(f"{table.path}", RETURNED_RUN_FOLDER).refusal(
                f"must contain {expected} columns for {domain_count} domains; found {len(table.headers)}"
            )
        )
    index_name = table.headers[0]
    if index_name not in {"i", "m"}:
        raise ValueError(
            Declared(f"{table.path}", RETURNED_RUN_FOLDER).refusal(
                "has an invalid domain index column"
            )
        )
    expected_headers = [index_name, "E_elec (J)", "E_mag (J)", "E_cap (J)", "E_ind (J)"]
    for index in range(1, domain_count + 1):
        expected_headers.extend(
            (
                f"E_elec[{index}] (J)",
                f"p_elec[{index}]",
                f"E_mag[{index}] (J)",
                f"p_mag[{index}]",
            )
        )
    if table.headers != tuple(expected_headers):
        raise ValueError(
            Declared(
                f"{table.path} domain energy headers", RETURNED_RUN_FOLDER
            ).refusal("are malformed")
        )
    if len(table.rows) != expected_rows:
        raise ValueError(
            Declared(f"{table.path}", RETURNED_RUN_FOLDER).refusal(
                f"must contain {expected_rows} rows; found {len(table.rows)}"
            )
        )
    for row in table.rows:
        _require_finite_data(row)
    _require_ordered_index(table, index_name, expected_rows)


def validate_surface_table(
    table: ParsedTable, surface_count: int, expected_rows: int
) -> None:
    """Validate baseline surface participation, keeping native lossless Q distinct from invalid data."""
    if surface_count <= 0:
        raise ValueError(
            Declared(
                "the index map configures no Surface-EPR row, but the surface-Q table is present",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(surface_count))
        )
    expected = 1 + 2 * surface_count
    if len(table.headers) != expected:
        raise ValueError(
            Declared(f"{table.path}", RETURNED_RUN_FOLDER).refusal(
                f"must contain {expected} columns for {surface_count} surfaces; found {len(table.headers)}"
            )
        )
    index_name = table.headers[0]
    if index_name not in {"i", "m"}:
        raise ValueError(
            Declared(f"{table.path}", RETURNED_RUN_FOLDER).refusal(
                "has an invalid surface index column"
            )
        )
    expected_headers = [index_name]
    for index in range(1, surface_count + 1):
        expected_headers.extend((f"p_surf[{index}]", f"Q_surf[{index}]"))
    if table.headers != tuple(expected_headers):
        raise ValueError(
            Declared(f"{table.path} surface Q headers", RETURNED_RUN_FOLDER).refusal(
                "are malformed"
            )
        )
    if len(table.rows) != expected_rows:
        raise ValueError(
            Declared(f"{table.path}", RETURNED_RUN_FOLDER).refusal(
                f"must contain {expected_rows} rows; found {len(table.rows)}"
            )
        )
    for row in table.rows:
        _require_surface_q_data(row)
    _require_ordered_index(table, index_name, expected_rows)


def _validate_error_indicators(table: ParsedTable) -> None:
    """Require the native scalar AMR-indicator table shape and finite values."""
    if tuple(table.headers) != ("Norm", "Minimum", "Maximum", "Mean"):
        raise ValueError(
            Declared(
                f"{table.path} error-indicators header", RETURNED_RUN_FOLDER
            ).refusal("is malformed")
        )
    for row in table.rows:
        _require_finite_data(row)
    if len(table.rows) != 1:
        raise ValueError(
            Declared(f"{table.path}", RETURNED_RUN_FOLDER).refusal(
                "must contain exactly one error indicator row"
            )
        )


def read_csv_table(path: Path) -> ParsedTable:
    """Parse a native CSV artifact into typed cells without changing header or row order."""
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle, skipinitialspace=True)
        rows = list(reader)

    if not rows:
        raise ValueError(
            Declared(f"{path}", RETURNED_RUN_FOLDER).refusal("has no header row")
        )

    raw_headers = tuple(cell.strip() for cell in rows[0])
    if not raw_headers or any(cell == "" for cell in raw_headers):
        raise ValueError(
            Declared(f"{path}", RETURNED_RUN_FOLDER).refusal(
                "must declare non-empty headers"
            )
        )
    if len(set(raw_headers)) != len(raw_headers):
        raise ValueError(
            Declared(f"{path}", RETURNED_RUN_FOLDER).refusal("has duplicate headers")
        )

    parsed_rows: list[dict[str, Any]] = []
    for row in rows[1:]:
        values = tuple(cell.strip() for cell in row)
        if not any(values):
            continue
        if len(values) != len(raw_headers):
            raise ValueError(
                Declared(f"{path}", RETURNED_RUN_FOLDER).refusal(
                    f"contains malformed row with {len(values)} cells; expected {len(raw_headers)}"
                )
            )
        parsed: dict[str, Any] = {}
        for name, value in zip(raw_headers, values, strict=False):
            parsed[name] = _parse_cell(value)
        parsed_rows.append(parsed)

    if not parsed_rows:
        raise ValueError(
            Declared(f"{path}", RETURNED_RUN_FOLDER).refusal("has no data rows")
        )
    return ParsedTable(
        name=path.stem, path=path, headers=raw_headers, rows=tuple(parsed_rows)
    )


# Palace writes one row per converged eigenpair in these tables, in mode order.
_MODE_FAMILIES = frozenset(
    {"eig", "port-EPR", "port-Q", "port-I", "port-V", "domain-E", "surface-Q"}
)


def read_result_table(
    path: Path,
    problem: str,
    index_counts: dict[str, int],
    config: dict[str, Any],
) -> ParsedTable:
    """Read one native result table as the sealed config and index map describe it."""
    table = read_csv_table(path)
    if palace_problem(problem).solves_modes and table.name in _MODE_FAMILIES:
        table = requested_modes(table, eigenmode_count(config))
    validate_table(problem, table, index_counts, config)
    return table


def requested_modes(table: ParsedTable, mode_count: int) -> ParsedTable:
    """Keep the requested modes of an Eigenmode table that reports every converged one.

    Palace solves for ``Solver.Eigenmode.N`` modes and reports each eigenpair that
    converged, so a mode table may hold more rows than were requested.  Only modes
    1..N belong to the result, so the rest are dropped unread.  The index must still
    be the complete ordered sequence over every reported row: a table that repeats or
    skips a mode is returned whole for the validator to refuse.
    """
    if len(table.rows) <= mode_count or table.headers[:1] != ("m",):
        return table
    if [row.get("m") for row in table.rows] != list(range(1, len(table.rows) + 1)):
        return table
    return replace(table, rows=table.rows[:mode_count])


def read_requested_modes(path: Path, mode_count: int) -> ParsedTable:
    """Read an Eigenmode mode table as exactly the requested modes.

    For a reader that takes columns without a family validator: once the modes
    nobody requested are dropped, the index must be 1..N.  A table that repeats,
    skips, reorders or lacks a requested mode is refused, never read by position.
    """
    table = requested_modes(read_csv_table(path), mode_count)
    _require_ordered_index(table, "m", mode_count)
    return table


def configured_mode_count(config: Mapping[str, Any] | None) -> int | None:
    """Read the requested mode count of a config that an inspection may lack."""
    solver = config.get("Solver") if isinstance(config, Mapping) else None
    eigenmode = solver.get(EIGENMODE.name) if isinstance(solver, Mapping) else None
    count = eigenmode.get("N") if isinstance(eigenmode, Mapping) else None
    return count if type(count) is int and count >= 1 else None


_COUNTED_SECTIONS = {
    TERMINAL_SECTION: "terminal",
    LUMPED_PORT_SECTION: "lumped_port",
    ENERGY_SECTION: "domain",
    DIELECTRIC_SECTION: "surface",
}
"""The key ``count_index_entries`` counts each index-map section under."""


def count_index_entries(index_map: dict[str, Any]) -> dict[str, int]:
    """Count configured terminals, ports, energy domains and dielectric surfaces by index section."""
    entries = expect_list(index_map.get("entries"), "palace_index_map.entries")
    counts = dict.fromkeys(_COUNTED_SECTIONS.values(), 0)
    for entry in entries:
        data = expect_mapping(entry, "palace_index_map.entry")
        section = expect_scalar(data, "section", str, fallback="")
        if section in _COUNTED_SECTIONS:
            counts[_COUNTED_SECTIONS[section]] += 1
    return counts


def _parse_cell(value: str) -> Any:
    """Retain integer-looking indices, floating measurements and nonnumeric native text."""
    if value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return value


def _require_finite_data(
    row: Mapping[str, Any],
    *,
    allow_infinite: bool = False,
    allow_non_numeric: bool = False,
) -> None:
    """Reject missing, boolean or nonfinite numerical row values outside explicit exclusions."""
    for key, value in row.items():
        if value is None:
            raise ValueError(
                Declared(
                    f"result row has a missing entry in column {key!r}",
                    RETURNED_RUN_FOLDER,
                ).refusal(found_text(dict(row)))
            )
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            if not allow_non_numeric:
                raise ValueError(
                    Declared(
                        f"result value in column {key!r}", RETURNED_RUN_FOLDER
                    ).refusal("is not numeric")
                )
            continue
        if math.isnan(value) or (not allow_infinite and not math.isfinite(value)):
            raise ValueError(
                Declared(
                    f"result value in column {key!r}", RETURNED_RUN_FOLDER
                ).refusal("is non-finite")
            )


def _require_surface_q_data(row: Mapping[str, Any]) -> None:
    """Permit only native lossless-Q infinities; all participation stays finite."""

    for key, value in row.items():
        if (
            value is None
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
        ):
            raise ValueError(
                Declared(
                    f"result value in column {key!r}", RETURNED_RUN_FOLDER
                ).refusal("is not numeric")
            )
        if math.isnan(value):
            raise ValueError(
                Declared(
                    f"result value in column {key!r}", RETURNED_RUN_FOLDER
                ).refusal("is non-finite")
            )
        if math.isinf(value) and (
            value < 0 or not (key == "Q" or key.startswith("Q_surf["))
        ):
            raise ValueError(
                Declared(
                    "only a positive solver-native Q", RETURNED_RUN_FOLDER
                ).refusal(f"may contain infinity; got {key!r}")
            )


def _require_coupling_q_data(row: Mapping[str, Any]) -> None:
    """Permit a coupling Q of +inf, for a mode a port does not load (its κ is 0); every Q must be positive.

    Palace writes Q_ext = Re f / |κ_ext|, so a Q at or below zero is not one it wrote.
    """
    _require_finite_data(
        {
            key: value
            for key, value in row.items()
            if not (key.startswith("Q_ext[") and value == math.inf)
        }
    )
    for key, value in row.items():
        if key.startswith("Q_ext[") and value <= 0:
            raise ValueError(
                Declared(f"coupling Q in column {key!r}", RETURNED_RUN_FOLDER).refusal(
                    f"must be positive; got {value!r}"
                )
            )


def _require_ordered_index(
    table: ParsedTable, column: str, expected_count: int
) -> None:
    """Require the table index to be the complete ordered sequence from 1 through N."""
    values = [row.get(column) for row in table.rows]
    expected = list(range(1, expected_count + 1))
    if values != expected:
        raise ValueError(
            Declared(f"{table.path} {column!r} values", RETURNED_RUN_FOLDER).refusal(
                f"must be ordered 1..{expected_count}"
            )
        )


def _require_positive_index(value: Any) -> None:
    """Require a positive integer native mode or excitation index."""
    if not isinstance(value, (int, float)) or value != int(value) or value <= 0:
        raise ValueError(
            Declared(
                "matrix row index must be a positive integer", RETURNED_RUN_FOLDER
            ).refusal(found_text(value))
        )


def eigenmode_count(config: dict[str, Any]) -> int:
    """Read the positive requested mode count from the sealed Eigenmode solver config."""
    solver = expect_mapping(config.get("Solver"), "config.Solver")
    eigenmode = expect_mapping(
        solver.get(EIGENMODE.name), f"config.Solver.{EIGENMODE.name}"
    )
    count = expect_int(eigenmode.get("N"), "config Solver.Eigenmode.N")
    if count is None or count < 1:
        raise ValueError(
            Declared(
                "config Solver.Eigenmode.N must be positive", RETURNED_RUN_FOLDER
            ).refusal(found_text(count))
        )
    return count


def _validate_electrostatic_table(
    table: ParsedTable, index_counts: dict[str, int], config: dict[str, Any]
) -> None:
    """Validate the named native table family without changing row order."""
    expected_rows = index_counts["terminal"]
    if table.name == "terminal-C":
        _validate_matrix_table(table, "C[i][", index_counts["terminal"])
    elif table.name == "terminal-Cm":
        _validate_matrix_table(table, "C_m[i][", index_counts["terminal"])
    elif table.name == "terminal-Cinv":
        _validate_matrix_table(table, "C⁻¹[i][", index_counts["terminal"])
    elif table.name == "terminal-V":
        _validate_terminal_voltage_table(table, index_counts["terminal"])
    elif table.name == "domain-E":
        _validate_domain_table(table, index_counts["domain"], expected_rows)
    elif table.name == "surface-Q":
        validate_surface_table(table, index_counts["surface"], expected_rows)
    elif table.name == "error-indicators":
        _validate_error_indicators(table)
    elif table.name in _REGION_MATRIX_COLUMNS:
        _validate_region_matrix_table(table, index_counts)


# Palace pull request 1123 (head 1736ad5, ``ElectrostaticSolver::PostprocessTerminals``): for each region k
# of its kind, ascending, and each terminal j, ascending, the column ``<name>[k][i][j] (F)``.  ``k`` is the
# Energy Index of a domain (that of ``E_elec[k]``) or the Dielectric Index of a surface (``p_surf[k]``).
_REGION_MATRIX_COLUMNS = {
    "domain-Cp": ("Cp_elec", "domain"),
    "surface-Cp": ("Cp_surf", "surface"),
}


def _validate_region_matrix_table(
    table: ParsedTable, index_counts: dict[str, int]
) -> None:
    """Require one row per terminal and one column per region and terminal, each named by its Palace index.

    The regions and terminals are the index map's, numbered 1..K and 1..N, so a header naming another index
    is refused: no column is bound by its place.
    """
    name, kind = _REGION_MATRIX_COLUMNS[table.name]
    regions, terminals = index_counts[kind], index_counts["terminal"]
    if regions <= 0:
        raise ValueError(
            Declared(
                f"the index map configures no {kind} region, but the {table.name} table is present",
                RETURNED_RUN_FOLDER,
            ).refusal(found_text(regions))
        )
    expected_headers = (
        "i",
        *(
            f"{name}[{k}][i][{j}] (F)"
            for k in range(1, regions + 1)
            for j in range(1, terminals + 1)
        ),
    )
    if table.headers != expected_headers:
        raise ValueError(
            Declared(f"{table.path} {table.name} headers", RETURNED_RUN_FOLDER).refusal(
                f"must be 'i' and {name}[k][i][j] (F) for the index map's {regions} {kind} regions k and "
                f"{terminals} terminals j; found {len(table.headers)} columns starting "
                f"{list(table.headers[:3])}"
            )
        )
    if len(table.rows) != terminals:
        raise ValueError(
            Declared(f"{table.path}", RETURNED_RUN_FOLDER).refusal(
                f"must contain {terminals} terminal rows; found {len(table.rows)}"
            )
        )
    for row in table.rows:
        _require_finite_data(row)
    _require_ordered_index(table, "i", terminals)


def _validate_eigenmode_table(
    table: ParsedTable, index_counts: dict[str, int], config: dict[str, Any]
) -> None:
    """Validate the named native table family without changing row order."""
    expected_rows = eigenmode_count(config)
    if table.name == "eig":
        _validate_eig_table(table, expected_rows)
    elif table.name in _PORT_COLUMN_HEADERS:
        _validate_port_table(
            table,
            EIGENMODE.port_columns(table.name, lumped_ports(config)),
            expected_rows,
        )
    elif table.name == "domain-E":
        _validate_domain_table(table, index_counts["domain"], expected_rows)
    elif table.name == "surface-Q":
        validate_surface_table(table, index_counts["surface"], expected_rows)
    elif table.name == "error-indicators":
        _validate_error_indicators(table)
