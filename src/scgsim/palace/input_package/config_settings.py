"""Whether ``config.json`` holds settings ``write_config()`` would write.

Some values stand in the config only, so no other record can tell a changed one: the constants of the materials, the
circuits of the lumped elements, the modes, the saved fields and the sweep.  A simulation checks them when they are
set or written, and the same checks are applied to them here, so that a package holds no calculation SCGSim would
not have written.  Only one of them is not the caller's to choose: the constants of the vacuum around a model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from scgsim.contracts.palace_index_map import ENERGY_SECTION
from scgsim.contracts.palace_run_folder import (
    CONFIG,
    DRIVEN,
    EIGENMODE,
    ELECTROSTATIC,
    INDEX_MAP,
)
from scgsim.geometry import LumpedElement
from scgsim.geometry.source.vacuum import VACUUM_MATERIAL, VACUUM_MATERIAL_ID
from scgsim.palace.config.config import (
    material_rows_of_volumes,
    refuse_ports_on_loss_groups,
)
from scgsim.palace.config.config_records import (
    EigenmodeSettings,
    ElectrostaticSettings,
)
from scgsim.palace.results.driven_tables import requested_sweep
from scgsim.palace.results.epr import selected_outputs
from scgsim.palace.source.lumped_elements import PALACE_CIRCUIT_KEYS
from scgsim.palace.source.transforms import validate_positive_number

from .problems import Problems, require_equal

_MOST_FREQUENCIES = 1 << 20
"""More frequencies than a run solves; the check lists them to compare them."""
_IMPEDANCE = "resistance_ohm"
"""The one circuit value of an excited port, its reference impedance."""
_VACUUM = {"material_id": VACUUM_MATERIAL_ID, "kind": VACUUM_MATERIAL["kind"]}
"""The material of the automatic vacuum region, as the index map names it."""


def note_config_settings(
    records: Mapping[str, dict[str, Any]], problem: str, problems: Problems
) -> None:
    """Note each setting of the config of ``problem`` that ``write_config()`` refuses."""
    config, index_map = records[CONFIG], records[INDEX_MAP]
    with problems.noted(CONFIG):
        _require_solver_settings(config, problem)
    with problems.noted(CONFIG):
        _require_domains(config["Domains"], index_map)
    with problems.noted(CONFIG):
        boundaries = config["Boundaries"]
        ports = boundaries.get("LumpedPort", [])
        _require_lumped_elements(ports, problem)
        losses = boundaries.get("Postprocessing", {}).get("Dielectric", [])
        refuse_ports_on_loss_groups(ports, losses)
    with problems.noted(INDEX_MAP):
        selected_outputs(index_map)


def _require_solver_settings(config: Mapping[str, Any], problem: str) -> None:
    """The problem's own solver block is one the problem's simulation takes."""
    settings = config["Solver"][problem]
    if problem == ELECTROSTATIC.name:
        electrostatic = ElectrostaticSettings(save_fields=settings["Save"])
        terminals = len(config["Boundaries"]["Terminal"])
        saved = electrostatic.saved_field_count(terminals)
        require_equal("Solver.Electrostatic.Save", settings["Save"], saved)
    elif problem == EIGENMODE.name:
        target = settings.get("Target")
        if target is not None:
            target = 1e9 * validate_positive_number(target, "Solver.Eigenmode.Target")
        EigenmodeSettings(settings["N"], target, settings["Tol"], settings["Save"])
    else:
        require_countable_sweep(config)
        require_equal(
            "the keys of each range of Solver.Driven.Samples",
            [sorted(sample) for sample in settings["Samples"]],
            [sorted(sample) for sample in requested_sweep(config).samples()],
        )


def require_countable_sweep(config: Mapping[str, Any]) -> None:
    """Refuse a sweep of more frequencies than can be listed: a made-up range can state any number."""
    stated = sum(
        len(sample["Freq"]) if sample["Type"] == "Point" else max(sample["NSample"], 0)
        for sample in config["Solver"].get(DRIVEN.name, {}).get("Samples", ())
    )
    if stated > _MOST_FREQUENCIES:
        raise ValueError(
            f"the sweep of {CONFIG} has {stated} frequencies, more than can be checked"
        )


def _require_domains(domains: Mapping[str, Any], index_map: Mapping[str, Any]) -> None:
    """Each volume has the constants of a dielectric or of vacuum, and volumes of one material have the same.

    ``GeometryPlan.set_vacuum_region`` gives the material ``vacuum`` its constants.  No record of a package tells such
    a region from a stack's own, so that material has them in every package.
    """
    rows = domains["Materials"]
    volumes = {
        entry["entry_name"]: entry
        for entry in index_map["entries"]
        if entry["section"] == ENERGY_SECTION
    }
    require_equal("the number of Domains.Materials", len(rows), len(volumes))
    materials: dict[str, dict[str, Any]] = {}
    for entry, row in zip(volumes.values(), rows, strict=True):
        material = entry["metadata"]["material"]
        constants = {
            "kind": material["kind"],
            "permittivity": row["Permittivity"],
            "loss_tangent": row["LossTan"],
        }
        if material == _VACUUM:
            require_equal(
                f"the material {VACUUM_MATERIAL_ID!r} of Domains.Materials",
                constants,
                dict(VACUUM_MATERIAL),
            )
        materials.setdefault(material["material_id"], constants)
    require_equal(
        "Domains.Materials",
        rows,
        material_rows_of_volumes(
            {
                name: {
                    "attributes": entry["attributes"],
                    "material": entry["metadata"]["material"]["material_id"],
                }
                for name, entry in volumes.items()
            },
            materials,
        ),
    )
    energy = [
        {"Index": entry["index"], "Attributes": entry["attributes"]}
        for entry in volumes.values()
    ]
    require_equal(
        "Domains.Postprocessing",
        domains["Postprocessing"],
        {"Energy": energy, "Probe": []},
    )


def _require_lumped_elements(rows: Sequence[Mapping[str, Any]], problem: str) -> None:
    """Each row is a lumped element; Driven excites the first ones, its ports, each by itself, and Eigenmode none."""
    excitations = [row["Excitation"] for row in rows]
    excited = sum(excitation is not False for excitation in excitations)
    if (excited > 0) != (problem == DRIVEN.name):
        raise ValueError(
            f"{excited} of the {len(rows)} rows of Boundaries.LumpedPort are excited: Driven excites at least one, "
            "and no other problem any"
        )
    require_equal(
        "the Excitation of each LumpedPort",
        excitations,
        [row["Index"] if k < excited else False for k, row in enumerate(rows)],
    )
    for k, row in enumerate(rows):
        circuit = {
            field: row[key] for field, key in PALACE_CIRCUIT_KEYS.items() if key in row
        }
        LumpedElement(f"P{row['Index']}", **circuit)
        if k < excited:
            require_equal(f"the circuit of the port {k + 1}", [*circuit], [_IMPEDANCE])


__all__ = ["note_config_settings", "require_countable_sweep"]
