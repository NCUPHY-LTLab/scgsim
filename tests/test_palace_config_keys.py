"""The table of the keys SCGSim writes into ``config.json`` is exactly what the config builders write.

An input package may hold no other key, so a builder's new key without a place in the table would make the
package of a valid simulation one that nobody can check.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from palace_convergence_support import driven, eigenmode, electrostatic, meshed
from palace_input_package_support import PROBLEMS
from palace_mesh_file_support import without_gmsh
from palace_returned_folders_support import driven_sim
from test_palace_index_map_v6 import Run
from test_palace_open_element import SHEETS, plan_of

from scgsim.contracts.palace_run_folder import CONFIG, read_json
from scgsim.geometry import LumpedElement, LumpedPort
from scgsim.palace import DrivenSim, ErrorIndicator, Linear, Log, Points
from scgsim.palace.config import config as config_module
from scgsim.palace.config.config_keys import (
    Form,
    config_form,
    config_values,
)
from scgsim.palace.source.ports import LayoutPortBinding

EVERY_CONTROL = {
    "solver_type": "SuperLU",
    "column_ordering": "ParMETIS",
    "amr_max_unknowns": 65_000_000,
    "amr_max_passes": 2,
    "amr_nc_levels": 1,
    "amr_tolerance": 1e-3,
    "amr_update_fraction": 0.7,
    "save_adapt_iterations": True,
    "save_adapt_mesh": True,
    "estimator_mg": True,
    "output_paraview": True,
    "output_grid_function": True,
}
CIRCUIT = {"R": 50.0, "L": 1e-9, "C": 1e-15}
PORT = LayoutPortBinding(1, "P1", "metal", "9/0", (1.0, 0.0, 0.0), CIRCUIT)
EXCITED_PORT = LayoutPortBinding(
    1, "P1", "metal", "9/0", (1.0, 0.0, 0.0), {"R": 50.0}, excited=True
)


def simulations(problem: str, directory) -> Iterator:
    """Simulations of ``problem`` that together write every optional part of its config."""
    if problem == "Electrostatic":
        sim = electrostatic(directory / "all")
        sim.set_electrostatic(save_fields="all")
        plain = electrostatic(directory / "plain", surface_epr=False)
    elif problem == "Eigenmode":
        sim, plain = eigenmode(directory / "all"), eigenmode(directory / "plain")
        sim._resolved_ports = [PORT]  # noqa: SLF001 -- stands for mesh()
        plain.set_eigenmode(num_modes=1, target=5e9)
    else:
        sim = meshed(DrivenSim(), directory / "all")
        sim._resolved_ports = [EXCITED_PORT]  # noqa: SLF001 -- stands for mesh()
        sim.set_driven(
            [
                Linear(1e9, 2e9, points=3),
                Log(3e9, 4e9, points=3),
                Points([5e9], full_solve=True),
            ],
            adaptive_tolerance=1e-3,
            adaptive_max_samples=5,
        )
        plain = driven(directory / "plain")
    sim.set_numerical(**EVERY_CONTROL)
    yield sim
    # The defaults, a declared convergence, and the solver with settings of its own.
    plain.set_numerical(
        amr_max_passes=1,
        solver_type="MUMPS",
        **({} if problem == "Electrostatic" else {"amr_update_fraction": 0.7}),
    )
    plain.set_convergence(ErrorIndicator().below(0.05), minimum_converged_passes=1)
    yield plain


def driven_beside_an_element(directory, monkeypatch) -> dict[str, Any]:
    """The Driven config of a port and of an element with L and C, which is not excited."""
    sim = driven_sim(directory, ports=1)
    plan = plan_of(None)
    plan.set_lumped_elements(
        [
            LumpedPort(SHEETS[0], reference_net="pad", impedance_ohm=50.0),
            LumpedElement(SHEETS[1], inductance_h=1e-9, capacitance_f=1e-15),
        ]
    )
    sim.set_plan(plan.prepare())
    without_gmsh(monkeypatch)
    sim.mesh()
    sim.write_config()
    return read_json(sim.output_dir / CONFIG)


def places(form: Form, position: tuple[str, ...] = ()) -> set[tuple[str, ...]]:
    """Every place of the table, with ``*`` for the items of a list."""
    found = {position} if position else set()
    if isinstance(form, dict):
        for key, inner in form.items():
            found |= places(inner, (*position, key))
    elif isinstance(form, list):
        for inner in form:
            found |= places(inner, (*position, "*"))
    return found


@pytest.mark.parametrize("problem", PROBLEMS)
def test_the_table_has_the_keys_the_builders_write_and_no_other(
    problem, tmp_path, monkeypatch
):
    """Every optional part of the config is written once; each key has its place, and each place is used."""
    configs = []
    for sim in simulations(problem, tmp_path):
        sim.write_config()
        configs.append(read_json(sim.output_dir / CONFIG))
    if problem == "Driven":
        configs.append(driven_beside_an_element(tmp_path / "element", monkeypatch))
    else:
        configs.append(Run("A", problem, tmp_path / "sheets").config)
    written = set()
    for config in configs:
        for value in config_values(config, problem):
            assert value.refusal is None, value
            written.add(
                tuple("*" if isinstance(step, int) else step for step in value.position)
            )
    # The one key no Driven config here has: ``Run`` builds sheets for the other two problems, by the same code.
    sheets_only = {("Model", "CrackInternalBoundaryElements")}
    expected = sheets_only if problem == "Driven" else set()
    assert places(config_form(problem)) - written == expected


def test_a_key_without_a_place_is_refused_before_the_config_is_written(
    monkeypatch, tmp_path
):
    """A builder that writes a new key fails in every test that writes a config, not in someone's package."""
    sim = driven(tmp_path / "model")
    sim.set_numerical(amr_max_passes=0)
    block = config_module._driven_block  # noqa: SLF001 -- a builder with one more key
    monkeypatch.setattr(
        config_module, "_driven_block", lambda sweep: {**block(sweep), "Restart": 1}
    )
    with pytest.raises(
        ValueError, match=r"^internal: config\.json Solver\.Driven\.Restart is not"
    ):
        sim.write_config()
    assert not (sim.output_dir / CONFIG).exists()
