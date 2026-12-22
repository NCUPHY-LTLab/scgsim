"""The convergence plan of a package reads what its config and index map give for the names it shows.

The plan holds table rows and columns, so the plan of another config can pass as this one's by its names alone:
the same two terminals added in the other order, or as many modes of another count.
"""

from __future__ import annotations

import json

import pytest
from palace_convergence_support import driven, eigenmode, electrostatic
from palace_input_package_support import (
    change_json,
    files_of,
    little_memory,
    packed,
    repacked,
    state_contents,
)

from scgsim.contracts.palace_run_folder import CONFIG, CONVERGENCE_PLAN
from scgsim.palace import (
    Capacitance,
    ErrorIndicator,
    ModeFrequency,
    Points,
    SMatrix,
    SurfaceEpr,
)
from scgsim.palace.config.convergence import ConvergenceDeclaration
from scgsim.palace.config.convergence_plan import (
    PlanContext,
    convergence_plan,
    require_plan_of_config,
)


def quantities(problem: str, names: tuple[str, ...]) -> dict[str, object]:
    """Every way to select numbers of ``problem``; ``names`` are terminals, at least two."""
    first, second = names[:2]
    if problem == "Eigenmode":
        return {
            "every mode": ModeFrequency(),
            "two modes": ModeFrequency((2, 1)),
            "EPR of every mode": SurfaceEpr("MA"),
            "EPR of a mode": SurfaceEpr("MS", 0.5, modes=(2,)),
        }
    return {
        "diagonal": Capacitance.diagonal(),
        "off-diagonal": Capacitance.off_diagonal(),
        "matrix": Capacitance.matrix(),
        "sub-diagonal": Capacitance.sub_diagonal(),
        "last sub-diagonal": Capacitance.sub_diagonal(len(names) - 1),
        "element": Capacitance.element(second, first),
        "element of the diagonal": Capacitance.element(second, second),
        "elements": Capacitance.elements([(second, first), (first, first)]),
        "EPR of every excitation": SurfaceEpr("MA"),
        "EPR at a margin": SurfaceEpr("MA", 1.0),
        "EPR of an excitation": SurfaceEpr("MS", 0.5, terminals=(second,)),
    }


@pytest.mark.parametrize("problem", ["Electrostatic", "Eigenmode"])
@pytest.mark.parametrize("count", [2, 4])
def test_the_plan_of_a_config_is_found_to_be_its_own(problem, count):
    """Whatever was declared, the names and numbers of the plan lead back to it."""
    names = ("pad", "C[a][b]", "MA, x", "4")[:count]
    context = PlanContext(
        problem=problem,
        terminals={name: index for index, name in enumerate(names, 1)},
        surface_columns={
            ("MA", None): ("p_surf[1]", "p_surf[3]"),
            ("MS", None): ("p_surf[2]",),
            ("MA", 1.0): ("p_surf[4]",),
            # Two margins with one name, which has six digits.
            ("MS", 0.5): ("p_surf[5]",),
            ("MS", 0.50000001): ("p_surf[6]",),
        },
        num_modes=count,
        surface_interfaces=None,
        excited_ports=(),
        frequency_count=None,
    )
    declared = [
        quantity.within(percent=1) for quantity in quantities(problem, names).values()
    ]
    plan = convergence_plan(
        ConvergenceDeclaration.declared(
            (*declared, ErrorIndicator().below(0.1)),
            minimum_converged_passes=2,
            problem=problem,
            simulation=f"{problem}Sim",
        ),
        context,
    )
    assert len(plan.criteria) == len(declared) + 1
    require_plan_of_config(plan, context)


@pytest.fixture(scope="module")
def simulations(tmp_path_factory):
    """Two simulations of each problem, the second with the numbers of the first at other places."""
    root = tmp_path_factory.mktemp("simulations")
    exchanged = electrostatic(root / "exchanged")
    exchanged.add_terminal("pad", net_id="P")  # Added again, it is the last one.
    pairs = {
        "Electrostatic": (electrostatic(root / "electrostatic"), exchanged),
        "Eigenmode": (
            eigenmode(root / "eigenmode"),
            eigenmode(root / "more", num_modes=3),
        ),
        "Driven": (driven(root / "driven"), driven(root / "longer")),
    }
    pairs["Driven"][1].set_driven([Points([2e9, 4e9])])
    for pair in pairs.values():
        for sim in pair:
            sim.set_numerical(amr_max_passes=3, amr_update_fraction=0.7)
    return pairs


def with_plan_of_another(simulations, problem: str, criterion, directory):
    """The package of one simulation with the plan of the other, both with ``criterion``, and its true summary."""
    packages = []
    for number, sim in enumerate(simulations[problem]):
        sim.set_convergence(criterion)
        sim.write_config()
        packages.append(packed(sim, directory / f"{number}.tar.gz"))
        packages[-1].check()
    plan = files_of(packages[1])[CONVERGENCE_PLAN]

    def take_plan(files: dict) -> None:
        files[CONVERGENCE_PLAN] = plan
        state_contents(files)

    return repacked(packages[0], directory, take_plan)


REFUSED = [
    *(
        ("Electrostatic", name)
        for name in quantities("Electrostatic", ("pad", "plane"))
    ),
    ("Eigenmode", "every mode"),
    ("Eigenmode", "EPR of every mode"),
]


@pytest.mark.parametrize(("problem", "name"), REFUSED)
def test_a_plan_that_reads_other_numbers_under_a_name_is_refused(
    simulations, tmp_path, problem, name
):
    """The approver would be shown the name, and the run would end by the numbers of another terminal."""
    quantity = quantities(problem, ("pad", "plane"))[name]
    package = with_plan_of_another(
        simulations, problem, quantity.within(percent=1), tmp_path
    )
    (found,) = package.refusal().problems
    assert (found["path"], found["code"]) == (CONVERGENCE_PLAN, "inconsistent_records")
    assert "does not read what config.json and the index map give" in found["message"]


def test_a_plan_of_another_sweep_is_refused(simulations, tmp_path):
    """Maximum Delta S compares every frequency, so it states how many there are."""
    package = with_plan_of_another(
        simulations, "Driven", SMatrix().within(delta_s=0.02), tmp_path
    )
    assert package.problems() == [(CONVERGENCE_PLAN, "inconsistent_records")]


@pytest.mark.parametrize(
    ("problem", "criterion"),
    [
        ("Electrostatic", ErrorIndicator().below(0.1)),
        ("Eigenmode", ModeFrequency((2,)).within(percent=1)),
    ],
)
def test_a_plan_that_reads_the_same_numbers_is_the_same_plan(
    simulations, tmp_path, problem, criterion
):
    """The error indicator has no terminal, and mode 2 is one row whatever comes after it."""
    package = with_plan_of_another(simulations, problem, criterion, tmp_path)
    assert package.check().convergence is not None


def test_a_count_no_run_has_is_refused_without_listing_it(simulations, tmp_path):
    """A few bytes can state more modes or frequencies than fit in memory."""
    many = 10**12
    ranges = [{"Type": "Linear", "MinFreq": 1.0, "MaxFreq": 2.0, "NSample": many}]
    for problem, criterion, change in (
        (
            "Eigenmode",
            ModeFrequency().within(percent=1),
            lambda config: config["Solver"]["Eigenmode"].update(N=many),
        ),
        (
            "Driven",
            SMatrix().within(delta_s=0.02),
            lambda config: config["Solver"]["Driven"].update(Samples=ranges),
        ),
    ):
        sim = simulations[problem][0]
        sim.set_convergence(criterion)
        sim.write_config()
        package = packed(sim, tmp_path / f"{problem}.tar.gz")
        changed = repacked(package, tmp_path, change_json(CONFIG, change))
        with little_memory():
            assert (CONVERGENCE_PLAN, "inconsistent_records") in changed.problems()


def test_a_forged_plan_is_compared_number_by_number(simulations, tmp_path):
    """The table, the row, the columns and how they are added up are each part of what a name stands for."""
    sim = simulations["Electrostatic"][0]
    sim.set_convergence(SurfaceEpr("MA").within(percent=1))
    sim.write_config()
    package = packed(sim, tmp_path / "package.tar.gz")
    value = json.loads(files_of(package)[CONVERGENCE_PLAN])["criteria"][0]["values"][0]
    for forged in (
        {"table": "terminal-C.csv"},
        {"row": {"column": "i", "index": 2}},
        {"row": {"column": "m", "index": 1}},
        {"columns": value["columns"][:-1]},
        {"columns": ["p_surf[99]"]},
        {"label": "Surface EPR, MA, excitation plane"},
    ):

        def change(plan: dict, forged: dict = forged) -> None:
            plan["criteria"][0]["values"][0].update(forged)

        changed = repacked(package, tmp_path, change_json(CONVERGENCE_PLAN, change))
        assert changed.problems() == [(CONVERGENCE_PLAN, "inconsistent_records")], (
            forged
        )
