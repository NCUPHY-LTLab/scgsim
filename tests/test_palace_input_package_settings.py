"""The settings in an input package: each one is refused when no simulation of SCGSim would write it.

A package is changed the way someone who sends one could change it, one value at a time, and its record lists the
files as they are then.  So only a comparison of the config with the other records, or a rule of ``write_config()``,
can refuse it.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from palace_convergence_support import driven, eigenmode, electrostatic, meshed
from palace_input_package_support import (
    PROBLEMS,
    RECORD,
    Files,
    Packed,
    change_json,
    files_of,
    little_memory,
    packed,
    repacked,
    simulation,
    state_contents,
)

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    INDEX_MAP,
    NUMERICAL_CONTROLS,
)
from scgsim.palace import EigenmodeSim, InputPackageError, Linear, Log, Points
from scgsim.palace.config.config_keys import Form, config_form

EVERY_CONTROL = {
    "solver_type": "SuperLU",
    "column_ordering": "ParMETIS",
    "amr_max_unknowns": 65_000_000,
    "amr_max_passes": 2,
    "amr_nc_levels": 1,
    "amr_tolerance": 0.02,
    "amr_update_fraction": 0.7,
    "save_adapt_iterations": True,
    "save_adapt_mesh": True,
    "estimator_mg": True,
    "output_paraview": True,
    "output_grid_function": True,
}


def every_setting(problem: str, directory) -> Packed:
    """A package whose config has every block the problem can have."""
    if problem == "Electrostatic":
        sim = electrostatic(directory)
        sim.terminals.pop()
        sim.add_ground(net_id="G")
        sim.set_electrostatic(
            save_fields=1,
            unassigned_conductor_policy="error",
            exterior_boundary_policy="ground",
        )
    elif problem == "Eigenmode":
        sim = eigenmode(directory)
        sim.set_epr_request(port_names=["P1"], surface_interfaces=["MA"])
    else:
        sim = driven(directory)
        sim.set_driven(
            [
                Linear(2e9, 4e9, 5),
                Log(5e9, 6e9, 3),
                Points([7e9, 8e9], full_solve=True),
            ],
            adaptive_tolerance=1e-3,
            adaptive_max_samples=9,
        )
    sim.set_numerical(**EVERY_CONTROL)
    sim.write_config()
    return packed(sim, directory / "input.tar.gz")


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    """The package of each problem, shared by the tests that change copies of it."""
    return {
        problem: every_setting(problem, tmp_path_factory.mktemp(problem))
        for problem in PROBLEMS
    }


def altered(
    package: Packed, directory: Path, path: str, change: Callable[[Any], object]
) -> Packed:
    """``package`` with the record at ``path`` changed, and the model summary that is correct for it.

    A summary that cannot be made from the changed records stays as it was.
    """

    def changed(files: Files) -> None:
        change_json(path, change)(files)
        with contextlib.suppress(ValueError, TypeError, LookupError, AttributeError):
            state_contents(files)

    return repacked(package, directory, changed)


# ---- One value of the config ------------------------------------------------------------------------------

ONLY_IN_THE_CONFIG = {
    "Electrostatic": {
        "Domains.Materials.1.LossTan",
        "Domains.Materials.1.Permittivity",
        "Solver.Electrostatic.Save",
    },
    "Eigenmode": {
        "Boundaries.LumpedPort.L",
        "Domains.Materials.1.LossTan",
        "Domains.Materials.1.Permittivity",
        "Solver.Eigenmode.N",
        "Solver.Eigenmode.Save",
        "Solver.Eigenmode.Target",
        "Solver.Eigenmode.Tol",
    },
    "Driven": {
        "Boundaries.LumpedPort.R",
        "Domains.Materials.1.LossTan",
        "Domains.Materials.1.Permittivity",
        "Solver.Driven.AdaptiveMaxSamples",
        "Solver.Driven.AdaptiveTol",
        "Solver.Driven.Samples",
        "Solver.Driven.Samples.AddToPROM",
        "Solver.Driven.Samples.Freq",
        "Solver.Driven.Samples.MaxFreq",
        "Solver.Driven.Samples.MinFreq",
        "Solver.Driven.Samples.NSample",
    },
}
"""The values no other file of a package without a convergence states, so another valid one is another calculation.

Each is one the caller sets.  The volumes are numbered: volume 0 is the vacuum, whose constants SCGSim sets.
"""


def places(value: object, place: tuple = ()) -> Iterator[tuple]:
    """The place of every value in ``value``, that of a block or a list too."""
    if place:
        yield place
    items = value.items() if isinstance(value, dict) else ()
    for key, item in enumerate(value) if isinstance(value, list) else items:
        yield from places(item, (*place, key))


def setting(place: tuple) -> str:
    """The keys that lead to ``place``, with the number of the volume when it is of one."""
    volume = place[:2] == ("Domains", "Materials")
    return ".".join(str(key) for key in place if volume or isinstance(key, str))


def other_values(value: Any) -> list[object]:
    """Other values one could write in the place of ``value``."""
    if isinstance(value, bool):
        return [not value]
    if isinstance(value, int | float):
        return [value + 1, value / 2]
    if isinstance(value, str):
        return ["Other"]
    if isinstance(value, list):
        return [[], [*value, *value[-1:]]]
    return [{**value, "Extra": 1}]


@pytest.mark.parametrize("problem", PROBLEMS)
def test_a_changed_value_of_the_config_is_refused_unless_only_the_config_has_it(
    packages, tmp_path, problem
):
    """Every value, and every value left out."""
    accepted = set()

    def note(place: tuple, change: Callable[[Any], object]) -> None:
        if accepts(altered(packages[problem], tmp_path, CONFIG, change)):
            accepted.add(setting(place))

    config = json.loads(files_of(packages[problem])[CONFIG])
    for place in places(config):
        note(place, lambda record, place=place: at(record, place[:-1]).pop(place[-1]))
        value = at(config, place)
        for other in other_values(value):
            if other == value:
                continue

            def put(record, place=place, other=other):
                at(record, place[:-1])[place[-1]] = other

            note(place, put)
    assert accepted == ONLY_IN_THE_CONFIG[problem]


ONLY_IN_THE_CONFIG_WHEN_ADDED = {
    "Electrostatic": set(),
    "Eigenmode": {"Boundaries.LumpedPort.C", "Boundaries.LumpedPort.R"},
    "Driven": {"Solver.Driven.AdaptiveTol"},
}


def least_settings(problem: str, directory: Path) -> Packed:
    """A package whose config leaves out every key the problem can be without."""
    if problem == "Electrostatic":
        sim = electrostatic(directory, surface_epr=False)
    elif problem == "Eigenmode":
        sim = meshed(EigenmodeSim(), directory, surface_epr=False)
        sim.set_eigenmode(num_modes=1, target=5e9)
        sim.set_numerical(amr_max_passes=0)
    else:
        sim = driven(directory)
    sim.write_config()
    return packed(sim, directory / "input.tar.gz")


def absent_places(value: Any, form: Form, place: tuple = ()) -> Iterator[tuple]:
    """The place of every key the table of keys has and ``value`` does not, with the form it has there."""
    if isinstance(form, list):
        for number, item in enumerate(value if form else ()):
            yield from absent_places(item, form[0], (*place, number))
    elif isinstance(form, Mapping):
        for key, below in form.items():
            if key in value:
                yield from absent_places(value[key], below, (*place, key))
            else:
                yield (*place, key), below


def filled(form: Form, value: object) -> object:
    """A block of this ``form`` with ``value`` in every place."""
    if isinstance(form, list):
        return [filled(item, value) for item in form]
    if isinstance(form, Mapping):
        return {key: filled(below, value) for key, below in form.items()}
    return value


@pytest.mark.parametrize("problem", PROBLEMS)
def test_a_key_the_simulation_left_out_is_refused_unless_only_the_config_has_it(
    tmp_path, problem
):
    """Palace has a default for each, so a key that is added changes the solve and no other file says so."""
    package = least_settings(problem, tmp_path / "package")
    config = json.loads(files_of(package)[CONFIG])
    accepted = set()
    for place, form in absent_places(config, config_form(problem)):
        for value in (True, False, 1, 0.5, "Default"):
            added = filled(form, value)

            def put(record, place=place, added=added):
                at(record, place[:-1])[place[-1]] = added

            if accepts(altered(package, tmp_path, CONFIG, put)):
                accepted.add(".".join(key for key in place if isinstance(key, str)))
    assert accepted == ONLY_IN_THE_CONFIG_WHEN_ADDED[problem]


# ---- The record of the numerical controls -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda record: record.update(note=1), "unexpected keyword argument 'note'"),
        (lambda record: record.pop("tolerance"), "tolerance"),
        (lambda record: record.update(solver_type="Other"), "solver_type"),
        (lambda record: record.update(order="2"), "order"),
        (lambda record: record.update(amr_max_passes=-1), "amr_max_passes"),
        (lambda record: record.update(tolerance=[1e-6]), "tolerance"),
        (lambda record: record.update(tolerance="1e-6"), "tolerance"),
        (lambda record: record.update(max_iterations=400.0), "max_iterations"),
        (lambda record: record.clear(), "tolerance"),
    ],
)
def test_a_record_that_holds_no_numerical_controls_is_a_problem(
    packages, tmp_path, change, message
):
    """The controls are made from it again, and what they refuse is a problem of the package as any other."""
    package = altered(packages["Driven"], tmp_path, NUMERICAL_CONTROLS, change)
    (problem,) = package.refusal().problems
    assert (problem["path"], problem["code"]) == (
        NUMERICAL_CONTROLS,
        "inconsistent_records",
    )
    assert message in problem["message"]


# ---- What write_config() refuses ------------------------------------------------------------------------------


def controls(**changed: Any) -> dict[str, Any]:
    """The change of these numerical controls in both files that state them, as one simulation would write them."""
    refinement = {
        "amr_max_passes": "MaxIts",
        "save_adapt_iterations": "SaveAdaptIterations",
        "amr_update_fraction": "UpdateFraction",
        "amr_tolerance": "Tol",
    }

    def change_config(config: dict) -> None:
        for name, value in changed.items():
            if name == "output_paraview":
                config["Problem"]["OutputFormats"]["Paraview"] = value
            else:
                config["Model"]["Refinement"][refinement[name]] = value

    return {
        CONFIG: change_config,
        NUMERICAL_CONTROLS: lambda record: record.update(changed),
    }


def in_config(*place: str | int, **changed: Any) -> dict[str, Any]:
    """The change of the block of the config at ``place``."""
    return {CONFIG: lambda config: at(config, place).update(changed)}


PORT = ("Boundaries", "LumpedPort", 0)
SWEEP = ("Solver", "Driven", "Samples", 0)
NEVER_WRITTEN = {
    "passes that are not saved": (
        "declared",
        controls(save_adapt_iterations=False),
        "keeps Palace from saving each pass",
    ),
    "too few passes": ("declared", controls(amr_max_passes=1), "allows 2 solve(s)"),
    "a tolerance beside a declared convergence": (
        "declared",
        {NUMERICAL_CONTROLS: lambda record: record.update(amr_tolerance=0.02)},
        "is set together with set_convergence()",
    ),
    "saved fields without a format": (
        "Electrostatic",
        controls(output_paraview=False),
        "output_paraview",
    ),
    "the fields of some terminals": (
        "declared",
        in_config("Solver", "Electrostatic", Save=1),
        "saves the fields of only the first 1",
    ),
    "no terminal": (
        "Electrostatic",
        {CONFIG: lambda config: config["Boundaries"].update(Terminal=[])},
        "Terminal",
    ),
    "a conductor that is nothing": (
        "Electrostatic",
        {
            CONFIG: lambda config: config["Boundaries"]["Ground"].update(
                Attributes=[1, 2, 3]
            ),
            INDEX_MAP: lambda index: index["ground_boundary"].update(
                requested_net_ids=[],
                physical_net_ids=[],
                conductor_component_ids=[],
                physical_names=[],
                physical_attributes=[],
                union_attributes=[1, 2, 3],
            ),
        },
        "are bound to no Terminal and no Ground",
    ),
    "conductors that are no metal, Eigenmode": (
        "Eigenmode",
        {CONFIG: lambda config: config["Boundaries"].pop("PEC")},
        "PEC",
    ),
    "conductors that are no metal, Driven": (
        "Driven",
        {CONFIG: lambda config: config["Boundaries"].pop("PEC")},
        "PEC",
    ),
    "a refinement without a fraction": (
        "Eigenmode",
        {
            CONFIG: lambda c: c["Model"]["Refinement"].pop("UpdateFraction"),
            NUMERICAL_CONTROLS: lambda r: r.update(amr_update_fraction=None),
        },
        "amr_update_fraction",
    ),
    "no mode": ("Eigenmode", in_config("Solver", "Eigenmode", N=0), "num_modes"),
    "a target that is no frequency": (
        "Eigenmode",
        in_config("Solver", "Eigenmode", Target=-5.0),
        "Target",
    ),
    "an excited element": ("Eigenmode", in_config(*PORT, Excitation=1), "are excited"),
    "an element without a value": (
        "Eigenmode",
        {CONFIG: lambda config: at(config, PORT).pop("L")},
        "P1",
    ),
    "a negative inductance": ("Eigenmode", in_config(*PORT, L=-1e-9), "inductance_h"),
    "an EPR of a port that is not there": (
        "Eigenmode",
        {INDEX_MAP: lambda index: index["epr_request"].update(port_names=["P2"])},
        "port_names",
    ),
    "no excited port": ("Driven", in_config(*PORT, Excitation=False), "are excited"),
    "a port excited with another": (
        "Driven",
        in_config(*PORT, Excitation=2),
        "Excitation",
    ),
    "a port with an inductance": (
        "Driven",
        in_config(*PORT, L=1e-9),
        "the circuit of the port 1",
    ),
    "a permittivity below that of vacuum": (
        "Driven",
        in_config("Domains", "Materials", 1, Permittivity=-1.0),
        "permittivity",
    ),
    "a vacuum with a permittivity": (
        "Driven",
        in_config("Domains", "Materials", 0, Permittivity=2.0),
        "the material 'vacuum' of Domains.Materials",
    ),
    "a vacuum with a loss": (
        "Eigenmode",
        in_config("Domains", "Materials", 0, LossTan=1e-6),
        "the material 'vacuum' of Domains.Materials",
    ),
    "a sweep that ends before it starts": (
        "Driven",
        in_config(*SWEEP, MinFreq=9.0),
        "stop",
    ),
    "a range with frequencies of its own": (
        "Driven",
        in_config(*SWEEP, Freq=[1.0]),
        "the keys of each range",
    ),
    "a sweep nobody can list": (
        "Driven",
        in_config(*SWEEP, NSample=10**12, Freq=[1.0]),
        "and a package at most 1048576",
    ),
    "a sweep of nothing": (
        "Driven",
        in_config("Solver", "Driven", Samples=[]),
        "Samples",
    ),
}
"""A package (one of ``packages``), a change of its records, and what the refusal says."""


@pytest.fixture(scope="module")
def declared(tmp_path_factory) -> Packed:
    """A package with a declared convergence: two passes in a row of a change, in at most three refinements."""
    directory = tmp_path_factory.mktemp("declared")
    return packed(simulation("Electrostatic", directory), directory / "input.tar.gz")


@pytest.mark.parametrize("case", NEVER_WRITTEN)
def test_a_package_of_a_config_no_simulation_writes_is_refused(
    packages, declared, tmp_path, case
):
    """Every file that states the setting states the same, so only the rule itself can refuse it."""
    name, changes, message = NEVER_WRITTEN[case]
    package = declared if name == "declared" else packages[name]
    package.check()

    def change(files: Files) -> None:
        for path, changed in changes.items():
            change_json(path, changed)(files)
        with contextlib.suppress(ValueError, KeyError):
            state_contents(files)

    with little_memory():
        problems = repacked(package, tmp_path, change).refusal().problems
    assert {problem["code"] for problem in problems} == {"inconsistent_records"}
    assert message in " ".join(problem["message"] for problem in problems)


def test_a_package_4_3_0_wrote_without_a_target_is_still_read(packages, tmp_path):
    """``write_config()`` of 4.3.0 did not ask for one: Palace refuses that config, and SCGSim still reads it."""

    def as_written_by_4_3_0(files: Files) -> None:
        change_json(CONFIG, lambda c: c["Solver"]["Eigenmode"].pop("Target"))(files)
        change_json(RECORD, lambda r: r.update(scgsim_version="4.3.0"))(files)
        state_contents(files)

    old = repacked(packages["Eigenmode"], tmp_path, as_written_by_4_3_0)
    package = old.check()
    assert package.input_id == old.input_id
    assert package.problem == "Eigenmode"


def at(record: Any, place: tuple) -> Any:
    """The value of ``record`` at ``place``."""
    for key in place:
        record = record[key]
    return record


def accepts(package: Packed) -> bool:
    """Whether the check takes ``package``; anything but a refusal of the package is an error of the test."""
    try:
        package.check()
    except InputPackageError:
        return False
    return True
