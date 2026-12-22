"""Whether the records ``write_config()`` writes beside ``config.json`` are of that config.

They say in the user's words what the config was made from: the material of each volume, the ports and the
numerical settings.  Palace and the programs that read a result use the config, so a person who reads the record of
another config would be told of a calculation that was not run.

The numerical settings are not compared one by one: the functions that write a config from them write it again here
(``config.config.solve_sections``), so a setting cannot be left out.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

from scgsim.contracts.palace_convergence import ConvergencePlan
from scgsim.contracts.palace_index_map import ENERGY_SECTION, LUMPED_PORT_SECTION
from scgsim.contracts.palace_run_folder import (
    CONFIG,
    INDEX_MAP,
    MATERIAL_RESOLUTION,
    NUMERICAL_CONTROLS,
    PORT_INFORMATION,
    REUSED_MESH_RECORD,
    ProblemName,
    canonical_json,
)
from scgsim.palace.config.config import solve_sections
from scgsim.palace.config.controls_fit import check_controls_fit
from scgsim.palace.config.numerical import PROBLEM_DEFAULTS, NumericalControls
from scgsim.refusal import found_text

from .problems import Problems, require_equal

_ABSENT = "no such field"
_CRACKING = "CrackInternalBoundaryElements"


def note_config_records(
    records: Mapping[str, dict[str, Any]],
    problem: ProblemName,
    plan: ConvergencePlan | None,
    problems: Problems,
) -> None:
    """Note each record that is not of the config of ``problem``, whose declared convergence is ``plan``."""
    config, index_map = records[CONFIG], records[INDEX_MAP]
    with problems.noted(MATERIAL_RESOLUTION):
        _require_materials(records[MATERIAL_RESOLUTION], index_map)
    if PORT_INFORMATION in records:
        with problems.noted(PORT_INFORMATION):
            _require_ports(records[PORT_INFORMATION], config, index_map)
    with problems.noted(NUMERICAL_CONTROLS):
        controls = NumericalControls(**records[NUMERICAL_CONTROLS])
        _require_as_written("", records[NUMERICAL_CONTROLS], controls.to_payload())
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
        _require_solve_sections(config, problem, plan, controls)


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
    """The ports are the config's rows, with the names the index map gives them; a model may have none."""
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
            for row in config["Boundaries"].get("LumpedPort", [])
        ],
    )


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
    _require_as_written("", found, expected)


def _require_as_written(
    place: str, found: Mapping[str, Any], expected: Mapping[str, Any]
) -> None:
    """Refuse the first value of ``found`` that is not what SCGSim writes there with these settings."""
    for name, here, there in _differences(place, found, expected):
        raise ValueError(
            f"these settings do not give the {name} of the package: {found_text(here, there)}"
        )


def _differences(
    place: str, found: Mapping[str, Any], expected: Mapping[str, Any]
) -> Iterator[tuple[str, object, object]]:
    """Each place where the two differ as JSON, which tells 1 from 1.0 and from true, and what each has there."""
    for key in sorted({*found, *expected}):
        here, there = found.get(key, _ABSENT), expected.get(key, _ABSENT)
        if isinstance(here, Mapping) and isinstance(there, Mapping):
            yield from _differences(f"{place}{key}.", here, there)
        elif canonical_json(here) != canonical_json(there):
            yield f"{place}{key}", here, there


__all__ = ["note_config_records"]
