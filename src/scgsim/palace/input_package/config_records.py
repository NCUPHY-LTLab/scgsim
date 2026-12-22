"""Whether the records ``write_config()`` writes beside ``config.json`` are of that config.

They say in the user's words what the config was made from: the material of each volume and the numerical
settings; ``geometry_records`` has the ports.  Palace and the programs that read a result use the config, so a person who reads the record of
another config would be told of a calculation that was not run.

The numerical settings are not compared one by one: the functions that write a config from them write it again here
(``config.config.solve_sections``), so a setting cannot be left out.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from scgsim.contracts.palace_convergence import ConvergencePlan
from scgsim.contracts.palace_index_map import ENERGY_SECTION
from scgsim.contracts.palace_run_folder import (
    CONFIG,
    INDEX_MAP,
    MATERIAL_RESOLUTION,
    NUMERICAL_CONTROLS,
    REUSED_MESH_RECORD,
    ProblemName,
)
from scgsim.palace.config.config import solve_sections
from scgsim.palace.config.controls_fit import check_controls_fit
from scgsim.palace.config.numerical import PROBLEM_DEFAULTS, NumericalControls
from scgsim.refusal import found_text

from .problems import Problems, differences, require_equal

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
    with problems.noted(NUMERICAL_CONTROLS):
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


def _require_as_written(found: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    """Refuse the first value of ``found`` that is not what SCGSim writes there with these settings."""
    for name, here, there in differences(found, expected, others=True):
        raise ValueError(
            f"these settings do not give the {name} of the package: {found_text(here, there)}"
        )


__all__ = ["note_config_records"]
