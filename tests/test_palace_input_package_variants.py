"""Every calculation SCGSim supports with Palace can be sent as an input package.

``docs/reference/supported-calculations.qmd`` lists the calculations.  Each of their variants is meshed by Gmsh as a
user does, written with ``sim.write_input_package()`` and read with ``check_input_package()``, which must not refuse a
valid simulation: a comparison that expects a block only some models have would.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from palace_input_package_support import PROBLEMS, packed
from palace_sgb_support import FILM, MATERIALS
from test_palace_input_package_pairing import layout
from test_simulation_drc import LAYER_STACK, level, two_pads

from scgsim.contracts.palace_run_folder import CONFIG, read_json
from scgsim.geometry import GeometryPlan, LumpedElement, LumpedPort
from scgsim.meshing import (
    FeatureRecipe,
    GlobalSizeRecipe,
    GmshDefaultRecipe,
    MesherOptions,
)
from scgsim.palace import (
    Capacitance,
    DrivenSim,
    EigenmodeSim,
    ElectrostaticSim,
    ErrorIndicator,
    Linear,
    Log,
    ModeFrequency,
    Points,
    SMatrix,
    SurfaceEpr,
)

SIMULATIONS = {
    "Electrostatic": ElectrostaticSim,
    "Eigenmode": EigenmodeSim,
    "Driven": DrivenSim,
}
BANDED = {**FILM, "inset_margins_um": [0.5, 1.0]}
SURFACES = {"MA": BANDED, "MS": BANDED, "SA": FILM}

JUNCTION = LumpedElement("chip/P1", inductance_h=8e-9, capacitance_f=2e-15)
RESISTOR = LumpedElement("chip/P1", resistance_ohm=1e6)
CIRCUIT = LumpedElement(
    "chip/P2", resistance_ohm=1e6, inductance_h=1e-9, capacitance_f=1e-15
)
PORT_1 = LumpedPort("chip/P1", reference_net="plane", impedance_ohm=50.0)
PORT_2 = LumpedPort("chip/P2", reference_net="plane", impedance_ohm=75.0)


# ---- The models ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Model:
    """Two pads, ``pad`` and ``plane``, with two port sheets between them, on which the plan declares ``elements``.

    The stack has a vacuum region of its own; ``air_permittivity`` fills it with a material ``air``.
    """

    elements: tuple[LumpedElement | LumpedPort, ...] = ()
    surfaces: dict[str, Any] | None = field(default_factory=lambda: SURFACES)
    mesh: dict[str, Any] = field(default_factory=dict)
    sheets: bool = True
    air_permittivity: float | None = None


MODELS: dict[str, dict[str, Model]] = {
    "Electrostatic": {
        "no elements": Model(),
        "no port sheet in the layout": Model(sheets=False),
        "elements, which stay open": Model((JUNCTION, PORT_2)),
        "no Surface EPR": Model(surfaces=None),
        "air in the vacuum region": Model(air_permittivity=1.0006),
    },
    "Eigenmode": {
        "no elements": Model(),
        "no port sheet in the layout": Model(sheets=False),
        "no elements and no Surface EPR": Model(surfaces=None),
        "one element": Model((JUNCTION,)),
        "one resistor": Model((RESISTOR,)),
        "two elements": Model((JUNCTION, CIRCUIT)),
        "a port": Model((PORT_1,)),
        "a port and an element": Model((PORT_1, CIRCUIT)),
    },
    "Driven": {
        "one port": Model((PORT_1,)),
        "one port and no Surface EPR": Model((PORT_1,), surfaces=None),
        "two ports": Model((PORT_1, PORT_2)),
        "a port and a load": Model((PORT_2, JUNCTION)),
    },
}
# What is no matter of the problem: how the films are given and how the model is meshed.
FILMS_AND_MESHES = {
    "Surface EPR without margins": Model((JUNCTION,), {"MS": FILM}),
    "Surface EPR without a loss": Model(
        (JUNCTION,), {"MA": {**BANDED, "loss_tangent": None}, "SA": FILM}
    ),
    "Surface EPR of a material, in metres, with margins of one conductor": Model(
        (JUNCTION,),
        {
            "MA": {
                "film_thickness_m": 3e-9,
                "material_id": "Si",
                "inset_margins_um": [0.5],
                "inset_margins_by_entity_um": {"chip/pad_0000": [0.25, 1.0]},
            },
            "SA": {**FILM, "required": False},
        },
    ),
    "Surface EPR of the top faces": Model(
        (JUNCTION,), {"MA": {**BANDED, "face_kinds": ["top"]}}
    ),
    "a finer mesh": Model(mesh={"recipe": FeatureRecipe(max_size_divisor=15.0)}),
    "a mesh of one size": Model(mesh={"recipe": GlobalSizeRecipe(5.0)}),
    "a mesh of any quality": Model(
        mesh={"recipe": GmshDefaultRecipe(), "quality_threshold": 0.3}
    ),
    "curved elements": Model(mesh={"mesher": MesherOptions(geometry_order=2)}),
}
MODELS["Eigenmode"] |= FILMS_AND_MESHES


def meshed(problem: str, route: str, model: Model, directory: Path):
    """The simulation of ``model`` with the settings the problem cannot be without."""
    with pytest.MonkeyPatch.context() as patch:
        component = layout(10.0) if model.sheets else two_pads(patch, gap_um=10.0)
    layers, materials = LAYER_STACK.layers, {**MATERIALS, "PEC": {"kind": "conductor"}}
    if model.air_permittivity is not None:
        region = level("VACUUM_REGION", "air", (-10, 12), "solution_region")
        layers = {**layers, "VACUUM_REGION": region}
        materials["air"] = {
            "kind": "vacuum",
            "permittivity": model.air_permittivity,
            "loss_tangent": 0.0,
        }
    plan = GeometryPlan(
        component,
        root_id="chip",
        layer_stack=SimpleNamespace(layers=layers),
        material_records=materials,
        coupon_padding_um=0.0,
    )
    plan.set_nets({"pad": ("chip/pad",), "plane": ("chip/electrode",)})
    if model.surfaces is not None:
        plan.set_surface_epr(model.surfaces)
    if model.elements:
        plan.set_lumped_elements(list(model.elements))
    sim = SIMULATIONS[problem]()
    sim.set_plan(plan.prepare())
    sim.set_output_dir(directory / "model")
    sim.set_route(route)
    sim.set_mesh(**model.mesh)
    sim.mesh()
    apply_least_settings(problem, sim)
    return sim


def apply_least_settings(problem: str, sim) -> None:
    """The settings the problem cannot be without, and the default of every other one."""
    new = SIMULATIONS[problem]()
    sim.numerical, sim.convergence = new.numerical, new.convergence
    if problem == "Electrostatic":
        sim.terminals.clear()
        sim.ground_net_ids.clear()
        sim.set_electrostatic()
        sim.add_terminal("pad", net_id="pad")
        sim.add_terminal("plane", net_id="plane")
    elif problem == "Eigenmode":
        sim.epr_request = None
        sim.set_eigenmode(target=5e9)
        sim.set_numerical(amr_max_passes=0)
    else:
        sim.set_driven([Points([5e9])])


def require_accepted(sim, archive: Path) -> None:
    """The package ``sim`` writes passes the check of whoever receives it, which reads the archive alone."""
    config = read_json(sim.write_config())
    checked = packed(sim, archive).check()
    assert checked.problem == config["Problem"]["Type"]
    assert checked.route == sim.route
    assert checked.size.finite_element_order == config["Solver"]["Order"]
    assert checked.size.max_refinement_passes == config["Model"]["Refinement"]["MaxIts"]


@pytest.mark.parametrize(
    ("problem", "name", "route"),
    [
        (problem, name, route)
        for problem in PROBLEMS
        for name in MODELS[problem]
        for route in ("B", "A")
        if route == "B" or name not in FILMS_AND_MESHES
    ],
)
def test_the_package_of_a_supported_model_is_accepted(tmp_path, problem, name, route):
    """The files of a model differ by what it has: elements, ports, films and bands."""
    sim = meshed(problem, route, MODELS[problem][name], tmp_path)
    require_accepted(sim, tmp_path / "input.tar.gz")
    boundaries = read_json(sim.output_dir / CONFIG)["Boundaries"]
    elements = MODELS[problem][name].elements
    rows = 0 if problem == "Electrostatic" else len(elements)
    assert len(boundaries.get("LumpedPort", [])) == rows
    assert ("Postprocessing" in boundaries) == (
        MODELS[problem][name].surfaces is not None
    )


# ---- The settings ----------------------------------------------------------------------------------------


def one_terminal(sim, **policies: Any) -> None:
    """Drive ``pad`` alone, and leave ``plane`` to the ``policies``, or ground it when there are any."""
    sim.terminals.clear()
    sim.add_terminal("pad", net_id="pad")
    if policies:
        sim.add_ground(net_id="plane")
        sim.set_electrostatic(unassigned_conductor_policy="error", **policies)


SETTINGS: dict[str, dict[str, Callable[[Any], object]]] = {
    "Electrostatic": {
        "one terminal": one_terminal,
        "one terminal and a stated ground": lambda sim: one_terminal(
            sim, exterior_boundary_policy="none"
        ),
        "one terminal and the outer faces grounded": lambda sim: one_terminal(
            sim, exterior_boundary_policy="ground"
        ),
        "saved fields": lambda sim: sim.set_electrostatic(save_fields="all"),
        "a convergence": lambda sim: declare(
            sim,
            Capacitance.matrix().within(percent=1),
            SurfaceEpr("MA", 0.5).within(percent=5),
        ),
    },
    "Eigenmode": {
        "modes and saved fields": lambda sim: sim.set_eigenmode(
            num_modes=3, target=6e9, tolerance=1e-8, save=2
        ),
        "an EPR request": lambda sim: sim.set_epr_request(
            port_names=["chip/P1"], surface_interfaces=["MA"]
        ),
        "a convergence": lambda sim: declare(
            sim, ModeFrequency().within(percent=0.1), ErrorIndicator().below(0.05)
        ),
    },
    "Driven": {
        "a linear sweep": lambda sim: sim.set_driven([Linear(4e9, 6e9, 21)]),
        "every kind of range": lambda sim: sim.set_driven(
            [
                Linear(4e9, 5e9, 3),
                Log(5.5e9, 6e9, 3, full_solve=True),
                Points([7e9], full_solve=True),
            ],
            adaptive_tolerance=1e-3,
            adaptive_max_samples=9,
        ),
        "a convergence": lambda sim: declare(sim, SMatrix().within(delta_s=0.02)),
    },
}
NUMERICAL: dict[str, list[dict[str, Any]]] = {
    "solver": [
        *({"solver_type": name} for name in ("SuperLU", "STRUMPACK", "MUMPS")),
        *(
            {"solver_type": solver, "column_ordering": ordering}
            for solver, ordering in (
                ("SuperLU", "ParMETIS"),
                ("STRUMPACK", "RCM"),
                ("MUMPS", "PORD"),
            )
        ),
        # Palace takes a preconditioner of its own only with its default solver.
        *({"preconditioner": name} for name in ("Default", "AMS", "BoomerAMG")),
    ],
    "Krylov method": [
        {"ksp_type": name}
        for name in ("Default", "CG", "MINRES", "GMRES", "FGMRES", "BiCGSTAB")
    ],
    "elements and tolerance": [
        {"order": 1},
        {"order": 3},
        {"tolerance": 1e-9, "max_iterations": 50},
        {"device": "GPU"},
        {"estimator_mg": True},
        {"estimator_mg": False},
    ],
    "output formats": [
        {"output_paraview": paraview, "output_grid_function": grid_function}
        for paraview in (None, True, False)
        for grid_function in (None, True, False)
    ],
    "refinement": [
        {"amr_max_passes": 4, "amr_tolerance": 0.01, "amr_update_fraction": 0.7, **more}
        for more in (
            {},
            {"amr_nonconformal": True, "amr_nc_levels": 0},
            {"amr_nonconformal": False},
            {"amr_max_unknowns": 65_000_000},
            {"amr_max_unknowns": 0},
            {"save_adapt_iterations": True, "save_adapt_mesh": True},
            {"save_adapt_iterations": False, "save_adapt_mesh": False},
        )
    ],
}


def declare(sim, *criteria) -> None:
    """Let ``criteria`` end a refinement of at most four passes."""
    sim.set_numerical(amr_max_passes=4, amr_update_fraction=0.7)
    sim.set_convergence(*criteria, minimum_converged_passes=2)


@pytest.fixture(scope="module")
def simulations(tmp_path_factory):
    """One meshed simulation of each problem; a test sets what it needs on it."""
    return {
        problem: meshed(
            problem,
            "B",
            Model(() if problem == "Electrostatic" else (PORT_1, CIRCUIT)),
            tmp_path_factory.mktemp(problem),
        )
        for problem in PROBLEMS
    }


@pytest.mark.parametrize(
    ("problem", "name"),
    [(problem, name) for problem in PROBLEMS for name in SETTINGS[problem]],
)
def test_the_package_of_a_supported_setting_is_accepted(
    simulations, tmp_path, problem, name
):
    """What a problem calls for: terminals and ground, modes, a sweep, saved fields and a declared convergence."""
    sim = simulations[problem]
    apply_least_settings(problem, sim)
    SETTINGS[problem][name](sim)
    require_accepted(sim, tmp_path / "input.tar.gz")


@pytest.mark.parametrize("problem", PROBLEMS)
@pytest.mark.parametrize("kind", NUMERICAL)
def test_the_package_of_every_numerical_choice_is_accepted(
    simulations, tmp_path, problem, kind
):
    """The controls are lowered by other rules for each problem, and the check lowers them again."""
    sim = simulations[problem]
    for number, controls in enumerate(NUMERICAL[kind]):
        apply_least_settings(problem, sim)
        sim.set_numerical(**{"amr_max_passes": 0, **controls})
        require_accepted(sim, tmp_path / f"{number}.tar.gz")
