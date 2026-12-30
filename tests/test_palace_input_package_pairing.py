"""A package that takes one file from another package: refused, or accepted for a reason stated here.

Both packages are valid, of one problem and one route, and differ in one thing a user can change: the model that
is meshed (``MODELS``) or what is set on it afterwards (``SETTINGS``).  Gmsh meshes every model.  Each file that
differs is put into the first package in turn, with an ``input_package.json`` that is correct for the files as
they are then, so only a comparison of the records with each other and with the mesh can refuse the pair.

``ACCEPTED`` lists every pair that passes, and why it may.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import pytest
from palace_input_package_support import (
    PROBLEMS,
    RECORD,
    Files,
    files_of,
    packed,
    repacked,
    state_contents,
)
from palace_sgb_support import MATERIALS
from test_palace_surface_correction_run import run_record
from test_simulation_drc import level, two_pads

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    CONVERGENCE_PLAN,
    INDEX_MAP,
    MESH_MANIFEST,
    NUMERICAL_CONTROLS,
    SURFACE_EPR_CORRECTION,
)
from scgsim.geometry import GeometryPlan, LumpedElement, LumpedPort
from scgsim.geometry.source.surface_epr_specs import normalize_surface_epr_specs
from scgsim.meshing import FeatureRecipe
from scgsim.palace import (
    Capacitance,
    DrivenSim,
    EigenmodeSim,
    ElectrostaticSim,
    ModeFrequency,
    Points,
    SMatrix,
    SurfaceEpr,
)
from scgsim.palace.config.numerical import NumericalControls
from scgsim.semantics.surface_correction import (
    EdgeFactor,
    SectionConductor,
    SectionFilm,
)


@dataclass(frozen=True)
class Model:
    """What is meshed: two pads, joined by the sheets ``P1`` and ``P2`` when the problem has ports."""

    gap_um: float = 10.0
    conductor_um: float = 0.2
    substrate: str = "Si"
    permittivity: float = 11.45
    margins_um: tuple[float, float] = (0.5, 1.0)
    film_permittivity: float = 4.0
    nets: tuple[str, str] = ("pad", "plane")
    elements: tuple[str, str] = ("P1", "P2")
    element_scale: float = 1.0
    mesh_size_divisor: float | None = None
    own_margins_um: Mapping[str, dict[str, list[float]]] = field(default_factory=dict)
    """The margins of single conductors by interface kind; a kind that is here has no others."""


MODELS = {
    # One step of the grid: every name stays the same.
    "size": Model(gap_um=10.001),
    "conductor thickness": Model(conductor_um=0.25),
    "substrate": Model(substrate="sapphire"),
    "permittivity": Model(permittivity=10.0),
    "EPR margins": Model(margins_um=(0.25, 0.5)),
    "EPR film": Model(film_permittivity=10.0),
    "nets": Model(nets=("plane", "pad")),
    "mesh size": Model(mesh_size_divisor=15.0),
    "element order": Model(elements=("P2", "P1")),
    "element values": Model(element_scale=2.0),
}
ELEMENT_MODELS = {"element order", "element values"}
ROUTE_A_MODELS = {"size", "conductor thickness"}
"""Route A is another geometry with other records; every later step is the same code."""


def set_terminals(*names_and_nets: tuple[str, str]) -> Callable:
    """The setting of these terminals, in this order; another Net is grounded."""

    def change(sim) -> None:
        sim.terminals.clear()
        for name, net in names_and_nets:
            sim.add_terminal(name, net_id=net)
        for net in {"pad", "plane"} - {net for _, net in names_and_nets}:
            sim.add_ground(net_id=net)

    return change


def set_numerical(**changed) -> Callable:
    """The setting of the usual numerical controls with some ``changed``."""
    return lambda sim: sim.set_numerical(
        **{"amr_max_passes": 3, "amr_update_fraction": 0.7, **changed}
    )


def set_convergence(**changed) -> Callable:
    """The setting of a convergence other than the usual one by its limit or its passes."""
    return lambda sim: declare_convergence(sim, **changed)


def drop_convergence(sim) -> None:
    """End the refinement by Palace's own error estimate."""
    sim.convergence = None
    set_numerical(amr_tolerance=0.02)(sim)


def change_conformity(sim) -> None:
    """Refine the other way than the problem's default."""
    default = sim.numerical.amr_nonconformal
    set_numerical(amr_nonconformal=not default)(sim)


def set_sweep(*frequencies_ghz: float) -> Callable:
    """The setting of a sweep over these frequencies."""
    return lambda sim: sim.set_driven([Points([f * 1e9 for f in frequencies_ghz])])


SETTINGS: dict[str, dict[str, Callable]] = {
    "Electrostatic": {
        "terminal order": set_terminals(("plane", "plane"), ("pad", "pad")),
        "terminal name": set_terminals(("island", "pad"), ("plane", "plane")),
        "terminal net": set_terminals(("pad", "plane"), ("plane", "pad")),
        "grounded net": set_terminals(("pad", "pad")),
        "saved fields": lambda sim: sim.set_electrostatic(save_fields="all"),
    },
    "Eigenmode": {
        "number of modes": lambda sim: sim.set_eigenmode(num_modes=3, target=5e9),
        "target": lambda sim: sim.set_eigenmode(num_modes=2, target=6e9),
        "EPR request": lambda sim: sim.set_epr_request(port_names=["chip/P1"]),
    },
    "Driven": {
        "number of frequencies": set_sweep(2.0, 4.0),
        "frequencies": set_sweep(2.0, 4.0, 7.0),
    },
}
NUMERICAL: dict[str, object] = {
    "order": 3,
    "tolerance": 1e-8,
    "max_iterations": 200,
    "solver_type": "SuperLU",
    "preconditioner": "AMS",
    "device": "GPU",
    "ksp_type": "FGMRES",
    "amr_max_passes": 5,
    "amr_nc_levels": 2,
    "amr_max_dofs": 1000,
    "amr_update_fraction": 0.5,
    "save_adapt_iterations": True,
    "save_adapt_mesh": True,
    "estimator_mg": True,
    "output_paraview": True,
    "output_grid_function": True,
}
"""Another value of each numerical control; three are set in another way (``SETTINGS``)."""
for _settings in SETTINGS.values():
    _settings |= {
        **{name: set_numerical(**{name: value}) for name, value in NUMERICAL.items()},
        "amr_nonconformal": change_conformity,
        "column_ordering": set_numerical(
            solver_type="SuperLU", column_ordering="METIS"
        ),
        "another column_ordering": set_numerical(
            solver_type="SuperLU", column_ordering="ParMETIS"
        ),
        "no convergence": drop_convergence,
        "convergence limit": set_convergence(scale=0.5),
        "converged passes": set_convergence(passes=1),
    }

ONLY_SOURCE = "no other file of the package says it"
ACCEPTED: dict[str, dict[str, str]] = {
    CONFIG: {
        # The other files have the name of each material, and only the config its constants.
        "permittivity": ONLY_SOURCE,
        "element values": ONLY_SOURCE,
        "saved fields": ONLY_SOURCE,
        "target": ONLY_SOURCE,
        # As many of them; another number of frequencies is refused by the convergence plan.
        "frequencies": ONLY_SOURCE,
    },
    # Without a declared convergence it is also the only source of the names of terminals.
    INDEX_MAP: {"EPR request": "it selects what is shown and changes no number"},
    CONVERGENCE_PLAN: dict.fromkeys(
        ("convergence limit", "converged passes"),
        "no other file says it, and the model summary shows it",
    ),
    NUMERICAL_CONTROLS: {
        "save_adapt_iterations": "a declared convergence saves every pass, also when the record does not ask for it"
    },
    SURFACE_EPR_CORRECTION: {
        "size": "the only source of the widths and gaps that flag a unit; no number depends on them",
        "conductor thickness": "the result says which conductors have another thickness than the record's section",
    },
    MESH_MANIFEST: dict.fromkeys(
        ("permittivity", "EPR film", "element values"),
        "the meshes are equal; the manifests differ in the hash of what each was built from, which reuse_mesh "
        "compares with the plan of the new run",
    ),
}
CASES = [
    (problem, route, change)
    for problem in PROBLEMS
    for route in ("B", "A")
    for change in (*MODELS, *SETTINGS[problem])
    if (problem != "Electrostatic" or change not in ELEMENT_MODELS)
    and change != "another column_ordering"
    and (route == "B" or change in ROUTE_A_MODELS)
]


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    """The package of a problem and route with one change (None: as usual), written once."""

    @cache
    def usual(problem: str, route: str):
        return meshed(problem, route, Model(), tmp_path_factory.mktemp("usual"))

    @cache
    def package(problem: str, route: str, change: str | None):
        directory = tmp_path_factory.mktemp("package")
        if change in MODELS:
            sim = meshed(problem, route, MODELS[change], directory)
        else:
            sim = usual(problem, route)
        apply_usual_settings(problem, sim)
        if change is not None and change not in MODELS:
            SETTINGS[problem][change](sim)
        sim.write_config()
        return packed(sim, directory / "input.tar.gz")

    return package


@pytest.mark.parametrize(("problem", "route", "change"), CASES)
def test_a_file_of_another_package_is_refused_or_accepted_for_a_reason(
    packages, tmp_path, problem, route, change
):
    """One approved package cannot hold a file that is valid on its own and gives the result another meaning."""
    usual, other = packages(problem, route, None), packages(problem, route, change)
    different, accepted = exchanged(usual, other, tmp_path)
    assert different
    assert accepted == {path for path in different if change in ACCEPTED.get(path, {})}


@pytest.mark.parametrize("problem", PROBLEMS)
def test_the_ordering_alone_tells_two_packages_apart(packages, tmp_path, problem):
    """Both name the same solver, so nothing but the ordering can refuse a file of the other."""
    one = packages(problem, "B", "column_ordering")
    other = packages(problem, "B", "another column_ordering")
    different, accepted = exchanged(one, other, tmp_path)
    assert (different, accepted) == ({CONFIG, NUMERICAL_CONTROLS}, set())


def exchanged(usual, other, directory) -> tuple[set[str], set[str]]:
    """The files in which two packages differ, and those of ``other`` that are accepted in ``usual``, one at a time."""
    here, there = files_of(usual), files_of(other)
    different = {
        path for path in {*here, *there} - {RECORD} if here.get(path) != there.get(path)
    }
    accepted = set()
    for path in sorted(different):

        def take(files: Files, path: str = path) -> None:
            files.pop(path, None)
            if path in there:
                files[path] = there[path]
            state_contents(files)

        pair = repacked(usual, directory, take)
        try:
            pair.check()
        except ValueError as refusal:
            codes = {item["code"] for item in refusal.problems}
            assert codes == {"inconsistent_records"}, path
        else:
            accepted.add(path)
    return different, accepted


def test_every_numerical_control_is_changed_in_a_case():
    """A control that is added needs a case here; without a convergence the tolerance ends the refinement."""
    changed = {*NUMERICAL, "amr_nonconformal", "amr_tolerance", "column_ordering"}
    assert changed == {control.name for control in fields(NumericalControls)}


@pytest.mark.parametrize(
    ("route", "own_margins_um"),
    [
        # Both faces of the pad have margins, one its own and one its film's.
        ("B", {"MA": {"chip/pad_0000": [0.25, 0.75]}}),
        # The one sheet of the pad is cut for its metal-air film, and its metal-substrate film asks for none.
        ("A", {"MA": {"chip/pad_0000": [0.25, 0.75]}, "MS": {}}),
    ],
)
def test_a_conductor_with_margins_of_its_own_is_no_other_model(
    tmp_path, route, own_margins_um
):
    """The margins are compared by conductor and by film, as they were asked for."""
    sim = meshed("Eigenmode", route, Model(own_margins_um=own_margins_um), tmp_path)
    apply_usual_settings("Eigenmode", sim)
    drop_convergence(sim)
    sim.write_config()
    assert packed(sim, tmp_path / "input.tar.gz").check().route == route


# ---- The simulations -------------------------------------------------------------------------------------


def meshed(problem: str, route: str, model: Model, output_dir: Path):
    """The simulation of ``model``, meshed as a user does."""
    plan = GeometryPlan(
        layout(model.gap_um),
        root_id="chip",
        layer_stack=SimpleNamespace(
            layers={
                "VACUUM_REGION": level(
                    "VACUUM_REGION", "vacuum", (-10, 12), "solution_region"
                ),
                "substrate": level(
                    "substrate", model.substrate, (-5, 0), "solution_region"
                ),
                "metal": level("metal", "PEC", (0, model.conductor_um), "conductor"),
            }
        ),
        material_records={
            **MATERIALS,
            "PEC": {"kind": "conductor"},
            model.substrate: {**MATERIALS["Si"], "permittivity": model.permittivity},
        },
        coupon_padding_um=0.0,
    )
    pad, plane = model.nets
    plan.set_nets({pad: ("chip/pad",), plane: ("chip/electrode",)})
    plan.set_surface_epr(surface_epr(model))
    if problem == "Electrostatic":
        plan.set_surface_epr_correction(correction(model))
        sim = ElectrostaticSim()
    elif problem == "Eigenmode":
        plan.set_lumped_elements(
            [
                LumpedElement(f"chip/{name}", inductance_h=model.element_scale * 1e-9)
                for name in model.elements
            ]
        )
        sim = EigenmodeSim()
    else:
        impedance = 50.0 * model.element_scale
        plan.set_lumped_elements(
            [
                LumpedPort(f"chip/{name}", reference_net=plane, impedance_ohm=impedance)
                for name in model.elements
            ]
        )
        sim = DrivenSim()
    sim.set_plan(plan.prepare())
    if model.mesh_size_divisor is not None:
        sim.set_mesh(recipe=FeatureRecipe(max_size_divisor=model.mesh_size_divisor))
    sim.set_output_dir(output_dir / "model")
    sim.set_route(route)
    sim.mesh()
    return sim


@cache
def layout(gap_um: float):
    """The layout, one object for every model with this gap, so that these have the same cell name too."""
    with pytest.MonkeyPatch.context() as patch:
        component = two_pads(patch, gap_um=gap_um, port=True)
        far = 20.0 + gap_um
        component.add_polygon(
            ((15, 14), (far + 5, 14), (far + 5, 18), (15, 18)), layer=(10, 0)
        )
        component.add_port(
            name="P2",
            center=(20 + gap_um / 2, 16),
            width=4,
            orientation=0,
            layer=(10, 0),
        )
    component.info["component_semantics"]["ports"].append(
        {"name": "P2", "layer": [10, 0], "target_layer": "metal"}
    )
    return component


def surface_epr(model: Model) -> dict:
    """The Surface-EPR specs of ``model``: bands on both conductor faces and the whole substrate-air surface."""
    film = {
        "film_thickness_m": 2e-9,
        "permittivity": model.film_permittivity,
        "loss_tangent": 0.0,
    }

    def banded(kind: str) -> dict:
        own = model.own_margins_um.get(kind)
        if own is None:
            return {**film, "inset_margins_um": list(model.margins_um)}
        return {**film, "inset_margins_by_entity_um": own} if own else film

    return normalize_surface_epr_specs(
        {"MA": banded("MA"), "MS": banded("MS"), "SA": film}, materials={}
    )


def correction(model: Model):
    """A synthetic correction record made for the films, margins and conductors of ``model``."""
    film = SectionFilm(2e-9, model.film_permittivity)
    return run_record(
        factors=tuple(
            EdgeFactor(kind, *model.margins_um, factor)
            for kind, factor in (("MA", 2.5), ("MS", 2.0))
        ),
        films={"MA": film, "MS": film},
        conductor=SectionConductor(model.conductor_um * 1e-6),
    )


def apply_usual_settings(problem: str, sim) -> None:
    """The settings both packages have but for one change, whatever was set on ``sim`` before."""
    # A new call of set_numerical keeps a tolerance that was set, which a declared convergence refuses.
    sim.numerical = type(sim)().numerical
    set_numerical()(sim)
    if problem == "Electrostatic":
        sim.ground_net_ids.clear()
        # The terminals keep their names where the Nets of the two pads have each other's.
        set_terminals(("pad", "pad"), ("plane", "plane"))(sim)
        sim.set_electrostatic(save_fields=0)
    elif problem == "Eigenmode":
        sim.set_eigenmode(num_modes=2, target=5e9)
        sim.epr_request = None
    else:
        set_sweep(2.0, 4.0, 6.0)(sim)
    declare_convergence(sim)


def declare_convergence(sim, *, scale: float = 1.0, passes: int = 2) -> None:
    """A convergence that reads every table the problem has numbers of, with its limits times ``scale``."""
    epr = SurfaceEpr(
        "MA", 0.5
    )  # The inner margin of the usual model, and the outer one of another.
    if isinstance(sim, ElectrostaticSim):
        criteria = [Capacitance.matrix(), epr]
    elif isinstance(sim, EigenmodeSim):
        criteria = [ModeFrequency(), epr]
    else:
        criteria = []
    declared = [item.within(percent=scale) for item in criteria]
    if isinstance(sim, DrivenSim):
        declared = [SMatrix().within(delta_s=0.02 * scale)]
    sim.set_convergence(*declared, minimum_converged_passes=passes)
