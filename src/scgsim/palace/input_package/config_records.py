"""Whether ``write_config()`` would write the config and the records of an input package.

``write_config()`` makes them all at once from the physical groups of the mesh and from what the caller set.  The
groups are in the geometry sidecar.  What the caller set is in the package too, each in one place: the numerical
settings in their record, the names and Nets of the terminals and the films of the surfaces in the index map, and the
constants, circuits and solver settings in the config.  So the builders of ``write_config()`` write everything again
here, and each file is compared whole.  A field that is stated twice, or that follows from the model, cannot be left
out; what the caller chose is equal to itself, and only the input id tells that it is the expected one.  The values
``reuse_mesh()`` changed are of the same ports, so their record is written again here too.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from scgsim.contracts.palace_convergence import ConvergencePlan
from scgsim.contracts.palace_index_map import ENERGY_SECTION, TERMINAL_SECTION
from scgsim.contracts.palace_run_folder import (
    CONFIG,
    DRIVEN,
    EIGENMODE,
    ELECTROSTATIC,
    INDEX_MAP,
    MATERIAL_RESOLUTION,
    NUMERICAL_CONTROLS,
    PORT_INFORMATION,
    REUSED_MESH_RECORD,
    ProblemName,
)
from scgsim.geometry.source.surface_epr_specs import normalize_surface_epr_specs
from scgsim.geometry.source.vacuum import VACUUM_MATERIAL, VACUUM_MATERIAL_ID
from scgsim.palace.config.config import (
    build_driven_config,
    build_eigenmode_config,
    build_electrostatic_config,
    solve_sections,
)
from scgsim.palace.config.config_records import (
    ConfigInput,
    EigenmodeSettings,
    ElectrostaticSettings,
    TerminalBinding,
)
from scgsim.palace.config.controls_fit import check_controls_fit
from scgsim.palace.config.driven_sweep import DrivenSweep, Points
from scgsim.palace.config.index import IndexEntry
from scgsim.palace.config.numerical import PROBLEM_DEFAULTS, NumericalControls
from scgsim.palace.mesh.physical_groups import Groups
from scgsim.palace.results.surface_contract import entry_rows, surface_epr_entries
from scgsim.palace.source.lumped_elements import PALACE_CIRCUIT_KEYS
from scgsim.palace.source.ports import CIRCUIT_UNITS, LayoutPortBinding
from scgsim.palace.source.surface_epr import SurfaceEprSpecs
from scgsim.palace.source.transforms import validate_positive_number
from scgsim.refusal import found_text

from .problems import Problems, differences, require_equal

_CRACKING = "CrackInternalBoundaryElements"
_VACUUM = {"material_id": VACUUM_MATERIAL_ID, "kind": VACUUM_MATERIAL["kind"]}
"""The material of the automatic vacuum region, as the index map names it."""
_SPEC_FIELDS_OF_THE_ROWS = ("film_thickness_m", "model_l0_m", "schema_version")
"""What the index map adds to a Surface-EPR spec; it states the thickness in both units."""

_OPEN_ELEMENT: Mapping[str, Any] = {"Excitation": False}
"""What stands for the config row an open element does not have: no circuit value and no excitation."""

_ANY_SWEEP = DrivenSweep([Points([1e9])])

Records = Mapping[str, dict[str, Any]]


def note_config_records(
    records: Records,
    problem: ProblemName,
    groups: Groups,
    plan: ConvergencePlan | None,
    problems: Problems,
) -> None:
    """Note each file ``write_config()`` would write otherwise, for the mesh with ``groups`` and the convergence ``plan``."""
    controls = None
    with problems.noted(NUMERICAL_CONTROLS):
        controls = _checked_controls(records, problem, plan)
        _require_solve_sections(records[CONFIG], problem, plan, controls)
    config, index_map = records[CONFIG], records[INDEX_MAP]
    ports = None
    with problems.noted(CONFIG):  # Electrostatic leaves every port sheet open.
        sheets = {} if problem == ELECTROSTATIC.name else groups["port_surfaces"]
        ports = _ports(config, sheets)
    if controls is None or ports is None:
        return
    written = None
    with problems.noted(INDEX_MAP):
        materials = _materials(config, index_map)
        common = ConfigInput(
            problem=problem,
            groups=groups,
            mesh_path=Path(config["Model"]["Mesh"]),
            materials=materials,
            surface_epr_specs=_surface_epr_specs(index_map, materials),
            numerical=controls,
            convergence_declared=plan is not None,
        )
        if problem == ELECTROSTATIC.name:
            written = _electrostatic_again(common, config, index_map)
        else:
            written = _ports_again(common, ports)
    if (reused := records.get(REUSED_MESH_RECORD)) is not None:
        with problems.noted(REUSED_MESH_RECORD):
            _require_changed_values(reused["changed_values"], ports)
    if written is None:
        return
    with problems.noted(CONFIG):
        for section in ("Boundaries", "Domains"):
            found = {section: config[section]}
            _require_as_written(found, {section: written.config[section]})
    for path, record in written.records.items():
        with problems.noted(path):
            found = {**records[path]}
            del found["schema_version"]  # ``check`` compares it.
            if (path, problem) == (INDEX_MAP, EIGENMODE.name):
                found.pop("epr_request", None)  # ``config_settings`` checks it.
            _require_as_written(found, record)


# ---- The numerical settings --------------------------------------------------------------------------------


def _checked_controls(
    records: Records, problem: ProblemName, plan: ConvergencePlan | None
) -> NumericalControls:
    """The numerical settings of the record, which a simulation of ``problem`` takes."""
    controls = NumericalControls(**records[NUMERICAL_CONTROLS])
    _require_as_written(records[NUMERICAL_CONTROLS], controls.to_payload())
    # Where a convergence is declared, write_config() refuses a tolerance that was given; the default is one
    # nobody gave.
    default = PROBLEM_DEFAULTS[problem].amr_tolerance
    check_controls_fit(
        controls,
        problem,
        convergence=plan,
        amr_tolerance_stated=controls.amr_tolerance != default,
        reuses_mesh=REUSED_MESH_RECORD in records,
    )
    return controls


def _require_solve_sections(
    config: Mapping[str, Any],
    problem: ProblemName,
    plan: ConvergencePlan | None,
    controls: NumericalControls,
) -> None:
    """The config has the sections ``write_config()`` writes with these ``controls``."""
    model = dict(config["Model"])
    # Written, as true, only for the rows of a conductor sheet; results.surface_contract compares it with them.
    if model.get(_CRACKING) is True:
        del model[_CRACKING]
    expected = solve_sections(
        controls,
        problem,
        config["Solver"][problem],
        mesh=model["Mesh"],
        convergence_declared=plan is not None,
    )
    found = {
        "Problem": config["Problem"],
        "Model": model,
        "Solver": config["Solver"],
    }
    _require_as_written(found, expected)


# ---- What the caller set, from the one place that states it ---------------------------------------------------


def _ports(
    config: Mapping[str, Any], sheets: Mapping[str, Mapping[str, Any]]
) -> list[LayoutPortBinding]:
    """The ports of the port ``sheets`` in the mesh, each with the circuit and the excitation its config row has.

    A sheet without a row is an open element's, which only Eigenmode takes: it is in the mesh, and nothing is on it.
    Only an excited port may point against its sheet: from its signal conductor to its reference, which no other
    record states.
    """
    rows = config["Boundaries"].get("LumpedPort", [])  # A model may have none.
    row_of = {row["Index"]: row for row in rows}
    drawn = sorted(sheets.values(), key=lambda sheet: sheet["port_index"])
    require_equal(
        "the Index of each LumpedPort",
        [row["Index"] for row in rows],
        [
            sheet["port_index"]
            for sheet in drawn
            if config["Problem"]["Type"] != EIGENMODE.name
            or sheet["port_index"] in row_of
        ],
    )
    ports = []
    for sheet in drawn:
        row = row_of.get(sheet["port_index"], _OPEN_ELEMENT)
        x, y, z = (float(value) for value in sheet["direction"])
        excited = row["Excitation"] is not False
        ports.append(
            LayoutPortBinding(
                index=sheet["port_index"],
                name=sheet["source_name"],
                target_layer=sheet["target_layer"],
                source_layer=sheet["source_layer"],
                direction=(x, y, z),
                circuit={
                    key: row[key] for key in PALACE_CIRCUIT_KEYS.values() if key in row
                },
                excited=excited,
                reverses_direction=excited
                and tuple(row["Direction"]) == (0.0 - x, 0.0 - y, 0.0 - z),
                open_circuit=sheet["port_index"] not in row_of,
            )
        )
    return ports


def _require_changed_values(
    changed: Sequence[Mapping[str, Any]], ports: Sequence[LayoutPortBinding]
) -> None:
    """Each changed value is one ``reuse_mesh`` writes for these ports; only the value before is stated here alone."""
    before = {(value["index"], value["key"]): value["from"] for value in changed}
    for value in before.values():
        if value is not None:  # The element did not have it.
            validate_positive_number(value, "changed_values.from")
    expected = [
        {
            "element": port.name,
            "index": port.index,
            "key": key,
            "unit": unit,
            "from": before[port.index, key],
            "to": port.circuit.get(key),
        }
        for port in ports
        for key, unit in CIRCUIT_UNITS.items()
        if (port.index, key) in before
        and before[port.index, key] != port.circuit.get(key)
    ]
    require_equal("changed_values", changed, expected)


def _materials(
    config: Mapping[str, Any], index_map: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """The constants the config gives the material of each volume.

    ``GeometryPlan.set_vacuum_region`` gives the material ``vacuum`` its constants.  No record of a package tells such
    a region from a stack's own, so that material has them in every package.
    """
    volumes = [
        entry["metadata"]["material"]
        for entry in index_map["entries"]
        if entry["section"] == ENERGY_SECTION
    ]
    rows = config["Domains"]["Materials"]
    require_equal("the number of volumes", len(volumes), len(rows))
    materials: dict[str, dict[str, Any]] = {}
    for material, row in zip(volumes, rows, strict=True):
        constants = {
            "kind": material["kind"],
            "permittivity": row["Permittivity"],
            "loss_tangent": row["LossTan"],
        }
        materials.setdefault(material["material_id"], constants)
        if material == _VACUUM:
            require_equal(
                f"the material {VACUUM_MATERIAL_ID!r} of Domains.Materials",
                constants,
                dict(VACUUM_MATERIAL),
            )
    return materials


def _surface_epr_specs(
    index_map: Mapping[str, Any], materials: Mapping[str, Mapping[str, Any]]
) -> SurfaceEprSpecs | None:
    """The films and margins the rows of each interface type were written with, by the rules of ``set_surface_epr``.

    A film that names a material has the constants of that material, so of the volumes with it in ``materials``.
    """
    specs: dict[str, dict[str, Any]] = {}
    films: dict[str, Mapping[str, Any]] = {}
    for entry in surface_epr_entries(index_map):
        spec = dict(entry["epr_spec"])
        for field in _SPEC_FIELDS_OF_THE_ROWS:
            del spec[field]
        if "material_id" in spec:
            constants = {
                "kind": "dielectric",
                "permittivity": spec.pop("permittivity"),
            }
            films.setdefault(spec["material_id"], constants)
        specs.setdefault(entry_rows(entry)[0]["interface_type"], spec)
    if not specs:
        return None
    return SurfaceEprSpecs.of_normalized(
        normalize_surface_epr_specs(specs, materials={**films, **materials})
    )


# ---- The files written again ----------------------------------------------------------------------------------


class _Written(NamedTuple):
    """The config and, by path, the records ``write_config()`` writes with it, but for what each says of itself."""

    config: Mapping[str, Any]
    records: Mapping[str, Mapping[str, Any]]


def _electrostatic_again(
    common: ConfigInput, config: Mapping[str, Any], index_map: Mapping[str, Any]
) -> _Written:
    """With the terminals and the grounded Nets of the index map.

    Where the outer faces are grounded, ``write_config()`` requires every conductor to be named; elsewhere a
    conductor nobody named is ground, as the default is.
    """
    ground = index_map["ground_boundary"]
    outer = bool(ground["exterior_attributes"])
    built = build_electrostatic_config(
        common,
        terminals=[
            TerminalBinding(entry["entry_name"], entry["net_id"])
            for entry in index_map["entries"]
            if entry["section"] == TERMINAL_SECTION
        ],
        ground_net_ids=ground["requested_net_ids"],
        electrostatic=ElectrostaticSettings(
            save_fields=config["Solver"][common.problem]["Save"],
            unassigned_conductor_policy="error" if outer else "ground",
            exterior_boundary_policy="ground" if outer else "none",
        ),
    )
    return _Written(
        built.config,
        {
            INDEX_MAP: {
                "entries": _payloads(built.index_entries),
                "ground_boundary": built.ground_boundary_resolution,
            },
            MATERIAL_RESOLUTION: {"solution_volumes": built.material_resolution},
        },
    )


def _ports_again(common: ConfigInput, ports: Sequence[LayoutPortBinding]) -> _Written:
    """With the ``ports`` of the config.

    The modes and the sweep are in ``Solver`` alone, which ``config_settings`` checks, so any do here.  Those of the
    package are not listed: a made-up sweep can state more frequencies than fit in memory.
    """
    if common.problem == DRIVEN.name:
        built = build_driven_config(common, ports=ports, sweep=_ANY_SWEEP)
    else:
        built = build_eigenmode_config(
            common, ports=ports, eigenmode=EigenmodeSettings()
        )
    return _Written(
        built.config,
        {
            INDEX_MAP: {"entries": _payloads(built.index_entries)},
            MATERIAL_RESOLUTION: {"solution_volumes": built.material_resolution},
            PORT_INFORMATION: {"ports": built.port_information},
        },
    )


def _payloads(entries: Sequence[IndexEntry]) -> list[dict[str, Any]]:
    return [entry.to_payload() for entry in entries]


def _require_as_written(found: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    """Refuse the first value of ``found`` that is not what SCGSim writes there with this model and these settings."""
    for name, here, there in differences(found, expected):
        raise ValueError(
            f"this model and its settings do not give {name}: {found_text(here, there)}"
        )


__all__ = ["note_config_records"]
