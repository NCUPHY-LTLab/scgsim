"""Whether ``config.json`` holds settings ``write_config()`` would write.

Some values stand in the config only, so no other record can tell a changed one: the circuits of the lumped
elements, the modes, the saved fields and the sweep.  A simulation checks them when they are set or written, and the
same checks are applied to them here, so that a package holds no calculation SCGSim would not have written.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    DRIVEN,
    EIGENMODE,
    ELECTROSTATIC,
    INDEX_MAP,
)
from scgsim.geometry import LumpedElement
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
"""More frequencies than a run has; the check lists them to compare them."""
_IMPEDANCE = "resistance_ohm"
"""The one circuit value of an excited port, its reference impedance."""


def note_config_settings(
    records: Mapping[str, dict[str, Any]], problem: str, problems: Problems
) -> None:
    """Note each setting of the config of ``problem`` that ``write_config()`` refuses."""
    config, index_map = records[CONFIG], records[INDEX_MAP]
    with problems.noted(CONFIG):
        _require_solver_settings(config, problem)
    with problems.noted(CONFIG):
        _require_lumped_elements(config["Boundaries"].get("LumpedPort", []), problem)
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
        # Palace solves no config without a target.  SCGSim 4.3.0 wrote such packages, so they can still be read.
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
            f"the sweep of {CONFIG} has {stated} frequencies, and a package at most {_MOST_FREQUENCIES}"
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
