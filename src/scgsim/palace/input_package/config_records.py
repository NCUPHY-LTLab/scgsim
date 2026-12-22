"""Whether the records ``write_config()`` writes beside ``config.json`` are of that config.

They say in the user's words what the config was made from: the material of each volume, the ports and the
numerical settings.  Palace and the programs that read a result use the config, so a person who reads the record of
another config would be told of a calculation that was not run.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from scgsim.contracts.palace_index_map import ENERGY_SECTION, LUMPED_PORT_SECTION
from scgsim.contracts.palace_run_folder import (
    CONFIG,
    CONVERGENCE_PLAN,
    INDEX_MAP,
    MATERIAL_RESOLUTION,
    NUMERICAL_CONTROLS,
    PORT_INFORMATION,
)
from scgsim.palace.config.numerical import DECLARED_CONVERGENCE_TOL

from .problems import Problems, require_equal

_REFINEMENT = ("Model", "Refinement")
_CONTROLS = {
    "order": ("Solver", "Order"),
    "device": ("Solver", "Device"),
    "tolerance": ("Solver", "Linear", "Tol"),
    "estimator_mg": ("Solver", "Linear", "EstimatorMG"),
    "amr_max_passes": (*_REFINEMENT, "MaxIts"),
    "amr_nonconformal": (*_REFINEMENT, "Nonconformal"),
    "amr_nc_levels": (*_REFINEMENT, "MaxNCLevels"),
    "amr_update_fraction": (*_REFINEMENT, "UpdateFraction"),
    "save_adapt_mesh": (*_REFINEMENT, "SaveAdaptMesh"),
}
"""The numerical settings the config has as they are, and where.  How it states the others depends on more than one."""
_WITHOUT_CONVERGENCE = {
    "amr_tolerance": (*_REFINEMENT, "Tol"),
    "save_adapt_iterations": (*_REFINEMENT, "SaveAdaptIterations"),
}
"""The settings a declared convergence takes the place of."""


def note_config_records(
    records: Mapping[str, dict[str, Any]], problems: Problems
) -> None:
    """Note each record that is not of the config, and a convergence only one of the plan and the config declares."""
    config, index_map = records[CONFIG], records[INDEX_MAP]
    declared = CONVERGENCE_PLAN in records
    with problems.noted(CONVERGENCE_PLAN):
        require_equal(
            "whether Model.Refinement leaves its end to a declared convergence",
            config["Model"]["Refinement"].get("Tol") == DECLARED_CONVERGENCE_TOL,
            declared,
        )
    with problems.noted(MATERIAL_RESOLUTION):
        _require_materials(records[MATERIAL_RESOLUTION], index_map)
    if PORT_INFORMATION in records:
        with problems.noted(PORT_INFORMATION):
            _require_ports(records[PORT_INFORMATION], config, index_map)
    with problems.noted(NUMERICAL_CONTROLS):
        controls = records[NUMERICAL_CONTROLS]
        places = _CONTROLS if declared else _CONTROLS | _WITHOUT_CONVERGENCE
        for name, place in places.items():
            require_equal(name, controls.get(name), _at(config, place))


def _require_materials(
    resolution: Mapping[str, Any], index_map: Mapping[str, Any]
) -> None:
    """The volumes are the ones the index map gives an energy, each of the same material."""
    require_equal(
        "the material of each volume",
        [
            (volume["solution_volume"], volume["attributes"], volume["material"])
            for volume in resolution["solution_volumes"]
        ],
        [
            (entry["entry_name"], entry["attributes"], entry["metadata"]["material"])
            for entry in index_map["entries"]
            if entry["section"] == ENERGY_SECTION
        ],
    )


def _require_ports(
    information: Mapping[str, Any],
    config: Mapping[str, Any],
    index_map: Mapping[str, Any],
) -> None:
    """The ports are the config's rows, with the names the index map gives them."""
    names = {
        entry["index"]: (entry["port_name"], entry["physical_names"])
        for entry in index_map["entries"]
        if entry["section"] == LUMPED_PORT_SECTION
    }
    require_equal(
        "the ports",
        [
            (
                port["portnumber"],
                port["direction"],
                port["attributes"],
                (port["name"], [port["physical_name"]]),
            )
            for port in information["ports"]
        ],
        [
            (row["Index"], row["Direction"], row["Attributes"], names[row["Index"]])
            for row in config["Boundaries"]["LumpedPort"]
        ],
    )


def _at(config: Mapping[str, Any], place: tuple[str, ...]) -> Any:
    """The value at ``place`` of the config, None when the key is not there, as for a setting that was not made."""
    value: Any = config
    for key in place:
        value = value.get(key, {})
    return None if value == {} else value


__all__ = ["note_config_records"]
