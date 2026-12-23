"""From a convergence declaration and the config being written to the plan the run folder carries.

``convergence_plan`` checks each criterion against what the config holds (the terminals, the number of modes,
the Surface-EPR rows and margins, the Eigenmode EPR selection) and names, for every number it reads, the
result table, the row and the columns.  This is the one place that decides which columns make up a quantity:
"MA, whole surfaces" is the ``p_surf`` column of every whole-surface ``Dielectric`` entry of kind ``MA``, and
"MA, 1 um or more from the gap edge" that of every margin entry of kind ``MA`` at 1 um, read from the index map written with
the config.  The check (``scgsim.contracts.palace_convergence``) reads only the plan.

``require_plan_of_config`` asks the same functions whether a plan someone sent is the one of the config beside it.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain, combinations, islice
from typing import Any

from scgsim.contracts.palace_convergence import (
    ConvergencePlan,
    PlannedCriterion,
    PlannedValue,
    Quantity,
    TableRow,
)
from scgsim.contracts.palace_index_map import DIELECTRIC_SECTION, TERMINAL_SECTION
from scgsim.contracts.palace_run_folder import (
    DRIVEN,
    EIGENMODE,
    PORT_S_MAGNITUDE_COLUMN,
    PORT_S_PHASE_COLUMN,
    palace_problem,
    table_name,
)
from scgsim.refusal import Declared, found_text

from .convergence import (
    Capacitance,
    ConvergenceDeclaration,
    ConvergenceQuantity,
    Criterion,
    ErrorIndicator,
    ModeFrequency,
    SMatrix,
    SurfaceEpr,
    element_label,
    quantity_name,
    terminal_label,
)
from .driven_sweep import palace_frequencies_ghz

_FREQUENCY_COLUMN = "Re{f} (GHz)"
_ERROR_INDICATOR_COLUMN = "Norm"
_CAPACITANCE_COLUMN = "C[i][{}] (F)"

_UNITS: dict[type, str] = {
    Capacitance: "F",
    ModeFrequency: "GHz",
    SurfaceEpr: "1",
    ErrorIndicator: "1",
    SMatrix: "1",
}
_QUANTITY_NAMES: dict[type, Quantity] = {
    Capacitance: "capacitance",
    ModeFrequency: "mode_frequency",
    SurfaceEpr: "surface_epr",
    ErrorIndicator: "error_indicator",
    SMatrix: "s_matrix",
}


@dataclass(frozen=True)
class PlanContext:
    """What a config holds that a criterion is checked against and reads its numbers from.

    ``terminals`` are the Electrostatic terminals by name, each with its row and column number in ``terminal-C.csv``,
    in the order they were added.  ``surface_columns`` are the ``p_surf`` columns of each interface kind and margin
    (None: the whole surfaces).  ``num_modes`` is the Eigenmode mode count, and ``surface_interfaces`` the
    Eigenmode EPR selection of interface kinds (None: all of them).  ``excited_ports`` are the Driven ports with an
    excitation, and ``frequency_count`` the full solves of the sweep, None for an adaptive one.
    """

    problem: str
    terminals: Mapping[str, int]
    surface_columns: Mapping[tuple[str, float | None], tuple[str, ...]]
    num_modes: int
    surface_interfaces: Sequence[str] | None
    excited_ports: tuple[int, ...]
    frequency_count: int | None

    @classmethod
    def of(cls, config: Mapping[str, Any], index_map: Mapping[str, Any]) -> PlanContext:
        """The context of ``config.json`` and its index map, the same when they are written and when they are read."""
        solver, entries = config["Solver"], index_map["entries"]
        columns: dict[tuple[str, float | None], list[str]] = {}
        for entry in entries:
            if entry["section"] == DIELECTRIC_SECTION:
                kind = entry["metadata"]["rows"][0]["interface_type"]
                margin_um = entry["inset"]["margin_um"] if "inset" in entry else None
                column = f"p_surf[{entry['index']}]"
                columns.setdefault((kind, margin_um), []).append(column)
        driven = solver.get(DRIVEN.name)
        return cls(
            problem=config["Problem"]["Type"],
            terminals={
                entry["entry_name"]: entry["index"]
                for entry in entries
                if entry["section"] == TERMINAL_SECTION
            },
            surface_columns={key: tuple(value) for key, value in columns.items()},
            num_modes=solver.get(EIGENMODE.name, {}).get("N", 0),
            surface_interfaces=index_map.get("epr_request", {}).get(
                "surface_interfaces"
            ),
            excited_ports=tuple(
                row["Index"]
                for row in config["Boundaries"].get("LumpedPort", ())
                if row["Excitation"]
            ),
            frequency_count=None
            if driven is None or "AdaptiveTol" in driven
            else len(palace_frequencies_ghz(driven["Samples"])),
        )


def convergence_plan(
    declaration: ConvergenceDeclaration, context: PlanContext
) -> ConvergencePlan:
    """Check every criterion against the config and plan the numbers it reads from each pass.

    Raises:
        ValueError: a criterion names a terminal, mode, interface kind or margin the config does not have.
    """
    return ConvergencePlan(
        problem=context.problem,
        criteria=tuple(_criterion(item, context) for item in declaration.criteria),
        minimum_converged_passes=declaration.minimum_converged_passes,
    )


def require_plan_of_config(plan: ConvergencePlan, context: PlanContext) -> None:
    """Refuse a ``plan`` that no ``set_convergence`` and ``convergence_plan`` give for the config of ``context``.

    A person approves the name of a criterion and the check of a pass reads its table cells, so each name must
    stand for the cells it stands for here: Index 2 is another terminal in a config that added them in another
    order.  The names are part of ``PLAN_SCHEMA_VERSION``: a plan with an older name would be refused here.

    Raises:
        ValueError: a name does not stand for the numbers of its criterion in this config, or ``set_convergence``
            refuses a criterion.
    """
    quantities = _Quantities(context)
    ConvergenceDeclaration.declared(
        [_declared_as(item, quantities, context) for item in plan.criteria],
        minimum_converged_passes=plan.minimum_converged_passes,
        problem=palace_problem(context.problem).name,
        simulation=f"{context.problem}Sim",
    )


def _declared_as(
    criterion: PlannedCriterion, quantities: _Quantities, context: PlanContext
) -> Criterion:
    """What the ``criterion`` of a plan was declared as: a quantity with its name that reads its numbers."""
    # A made-up name can stand for far more numbers than the plan holds; one more is enough to tell.
    most = len(criterion.values) + 1
    planned = [
        (declared, _criterion(declared, context, most))
        for quantity in quantities.that_may_be(criterion)
        if quantity.label == criterion.label
        for declared in [Criterion(quantity, criterion.test, criterion.threshold)]
    ]
    for declared, again in planned:
        if again == criterion:
            return declared
    here = [again.to_payload() for _, again in planned[:1]]
    raise ValueError(
        f"the criterion {criterion.name!r} does not read what config.json and the index map give for this "
        f"name: {found_text(criterion.to_payload(), *here)}"
    )


class _Quantities:
    """The quantities a criterion of a plan may have been declared with in the config of ``context``.

    They are the selections that have a name of their own, such as the diagonal or every mode, and the selection
    of just the numbers the criterion reads.
    """

    def __init__(self, context: PlanContext) -> None:
        self._problem = context.problem
        self._terminals = context.terminals
        self._of_row = {index: name for name, index in context.terminals.items()}
        self._of_column = {
            _CAPACITANCE_COLUMN.format(index): name
            for index, name in self._of_row.items()
        }
        self._margins: dict[str, list[float | None]] = {}
        for kind, margin_um in context.surface_columns:
            self._margins.setdefault(SurfaceEpr(kind, margin_um).group, []).append(
                margin_um
            )

    def that_may_be(self, criterion: PlannedCriterion) -> Sequence[ConvergenceQuantity]:
        """The quantities of the kind of ``criterion``, one of which has its name if it is of this config."""
        rows = tuple(v.row.index for v in criterion.values if v.row is not None)
        if criterion.quantity == "capacitance":
            return self._capacitances(criterion)
        if criterion.quantity == "mode_frequency":
            return ModeFrequency(), ModeFrequency(rows)
        if criterion.quantity == "surface_epr":
            return self._surface_eprs(criterion, rows)
        return ErrorIndicator(), SMatrix()

    def _capacitances(self, criterion: PlannedCriterion) -> list[Capacitance]:
        found = [
            Capacitance.diagonal(),
            Capacitance.off_diagonal(),
            Capacitance.matrix(),
        ]
        pairs = [
            (self._of_row[value.row.index], self._of_column[value.columns[0]])
            for value in criterion.values
            if value.row is not None
            and value.row.index in self._of_row
            and value.columns[0] in self._of_column
        ]
        if pairs:
            first, second = pairs[0]
            found += [Capacitance.element(first, second), Capacitance.elements(pairs)]
            offset = self._terminals[second] - self._terminals[first]
            if offset > 0:
                found.append(Capacitance.sub_diagonal(offset))
        return found

    def _surface_eprs(
        self, criterion: PlannedCriterion, rows: tuple[int, ...]
    ) -> list[SurfaceEpr]:
        kind = criterion.label.partition(",")[0]
        terminals = tuple(self._of_row[row] for row in rows if row in self._of_row)
        found = []
        for margin_um in dict.fromkeys(self._margins.get(criterion.group, ())):
            found.append(SurfaceEpr(kind, margin_um))
            if self._problem == EIGENMODE.name:
                found.append(SurfaceEpr(kind, margin_um, modes=rows))
            elif terminals:
                found.append(SurfaceEpr(kind, margin_um, terminals=terminals))
        return found


def _criterion(
    criterion: Criterion, context: PlanContext, most: int | None = None
) -> PlannedCriterion:
    """The numbers ``criterion`` reads, at ``most`` so many of them (None: all)."""
    quantity = criterion.quantity
    return PlannedCriterion(
        label=criterion.label,
        quantity=_QUANTITY_NAMES[type(quantity)],
        test=criterion.test,
        threshold=criterion.threshold,
        unit=_UNITS[type(quantity)],
        values=tuple(islice(_values(quantity, context), most)),
        group=quantity.group if isinstance(quantity, SurfaceEpr) else "",
    )


def _values(
    quantity: ConvergenceQuantity, context: PlanContext
) -> Iterator[PlannedValue]:
    if isinstance(quantity, Capacitance):
        return _capacitance_values(quantity, context)
    if isinstance(quantity, ModeFrequency):
        return _frequency_values(quantity, context)
    if isinstance(quantity, SurfaceEpr):
        return _surface_values(quantity, context)
    if isinstance(quantity, SMatrix):
        return _s_matrix_values(context)
    indicator = PlannedValue(
        quantity.label, table_name("error-indicators"), None, (_ERROR_INDICATOR_COLUMN,)
    )
    return iter([indicator])


def _s_matrix_values(context: PlanContext) -> Iterator[PlannedValue]:
    """Plan one native column pair per matrix entry at every full-solve frequency."""
    if context.frequency_count is None:
        raise ValueError(
            Declared(
                "Maximum Delta S", "the calls to set_driven and set_convergence"
            ).refusal(
                "requires full solves at the same frequencies on every AMR pass: "
                "give the refining sweep without adaptive_tolerance"
            )
        )
    return (
        PlannedValue(
            f"S[{output}][{excitation}]",
            table_name("port-S"),
            None,
            (
                PORT_S_MAGNITUDE_COLUMN.format(o=output, e=excitation),
                PORT_S_PHASE_COLUMN.format(o=output, e=excitation),
            ),
            combine="polar_db_deg",
            expected_rows=context.frequency_count,
        )
        for output in context.excited_ports
        for excitation in context.excited_ports
    )


def _capacitance_values(
    quantity: Capacitance, context: PlanContext
) -> Iterator[PlannedValue]:
    """Element ``C[a][b]`` is row ``i = index(a)``, column ``C[i][index(b)] (F)`` of ``terminal-C.csv``."""
    terminals = context.terminals
    where = Declared(
        f"{quantity_name(quantity)} criterion",
        "the calls to set_convergence and add_terminal",
    )
    unknown = sorted(
        {name for pair in quantity.pairs for name in pair} - terminals.keys()
    )
    if unknown:
        raise ValueError(
            where.refusal(
                f"names terminals {unknown} the simulation does not have; it has {list(terminals)}"
            )
        )
    pairs = _capacitance_pairs(quantity, terminals)
    first = next(pairs, None)
    if first is None:
        raise ValueError(
            where.refusal(
                f"selects no element of the {len(terminals)}-terminal matrix {list(terminals)}: "
                "choose another selection"
            )
        )
    return (
        PlannedValue(
            element_label(a, b),
            table_name("terminal-C"),
            TableRow("i", terminals[a]),
            (_CAPACITANCE_COLUMN.format(terminals[b]),),
        )
        for a, b in chain([first], pairs)
    )


def _capacitance_pairs(
    quantity: Capacitance, names: Iterable[str]
) -> Iterator[tuple[str, str]]:
    """The ordered terminal pairs a capacitance selection names, terminals in the order they were added."""
    if quantity.selection in ("element", "elements"):
        return iter(quantity.pairs)
    if quantity.selection == "sub_diagonal":
        return zip(names, islice(names, quantity.offset, None), strict=False)
    if quantity.selection == "off_diagonal":
        return combinations(names, 2)
    diagonal = ((name, name) for name in names)
    if quantity.selection == "diagonal":
        return diagonal
    return chain(diagonal, combinations(names, 2))


def _frequency_values(
    quantity: ModeFrequency, context: PlanContext
) -> Iterator[PlannedValue]:
    """The frequency of mode ``m`` is row ``m``, column ``Re{f} (GHz)`` of ``eig.csv``."""
    modes = _checked_modes(quantity.modes, quantity_name(quantity), context)
    return (
        PlannedValue(
            f"frequency, mode {mode}",
            table_name("eig"),
            TableRow("m", mode),
            (_FREQUENCY_COLUMN,),
        )
        for mode in modes
    )


def _surface_values(
    quantity: SurfaceEpr, context: PlanContext
) -> Iterator[PlannedValue]:
    """One sum of ``p_surf`` columns per mode or excitation row of ``surface-Q.csv``."""
    columns = _surface_columns(quantity, context)
    rows = _surface_rows(quantity, context)
    index_column = palace_problem(context.problem).series_index
    return (
        PlannedValue(
            f"{quantity.surface_label}, {row_label}",
            table_name("surface-Q"),
            TableRow(index_column, row),
            columns,
        )
        for row_label, row in rows
    )


def _surface_columns(quantity: SurfaceEpr, context: PlanContext) -> tuple[str, ...]:
    """The ``p_surf`` columns of the kind's whole-surface entries, or of its margin entries at the margin."""
    where = "the calls to set_convergence and GeometryPlan.set_surface_epr"
    kind = quantity.interface_kind
    if (
        context.surface_interfaces is not None
        and kind not in context.surface_interfaces
    ):
        raise ValueError(
            Declared(
                f"{quantity_name(quantity)} criterion",
                "the calls to set_convergence and set_epr_request",
            ).refusal(
                f"reads {kind}, which set_epr_request(surface_interfaces=...) leaves out of the "
                f"run's EPR ({list(context.surface_interfaces)}): add {kind} there or drop the criterion"
            )
        )
    columns = context.surface_columns.get((kind, quantity.margin_um))
    if columns is not None:
        return columns
    margins = [margin for of_kind, margin in context.surface_columns if of_kind == kind]
    if not margins:
        raise ValueError(
            Declared(f"{quantity_name(quantity)} criterion", where).refusal(
                f"reads {kind} participation, and Surface EPR is not requested for {kind}: call "
                f"plan.set_surface_epr() with a {kind} spec"
            )
        )
    declared = sorted(margin for margin in margins if margin is not None)
    raise ValueError(
        Declared(f"{quantity_name(quantity)} criterion", where).refusal(
            f"reads the {kind} rows at margin {quantity.margin_um:g} um, which the {kind} spec does "
            + (
                f"not declare; its margins are {declared} um"
                if declared
                else "not declare; it declares no margin"
            )
        )
    )


def _surface_rows(
    quantity: SurfaceEpr, context: PlanContext
) -> Iterator[tuple[str, int]]:
    """The mode or excitation rows a Surface-EPR quantity selects."""
    if context.problem == EIGENMODE.name:
        modes = _checked_modes(quantity.modes, quantity_name(quantity), context)
        return ((f"mode {mode}", mode) for mode in modes)
    terminals = context.terminals
    selected = terminals if quantity.terminals is None else quantity.terminals
    unknown = sorted(set(selected) - terminals.keys())
    if unknown:
        raise ValueError(
            Declared(
                f"{quantity_name(quantity)} criterion",
                "the calls to set_convergence and add_terminal",
            ).refusal(
                f"selects terminals {unknown} the simulation does not have; it has {list(terminals)}"
            )
        )
    return (
        (f"excitation {terminal_label(name)}", terminals[name]) for name in selected
    )


def _checked_modes(
    modes: tuple[int, ...] | None, label: str, context: PlanContext
) -> Sequence[int]:
    """The selected modes, every computed mode for None; a mode beyond ``num_modes`` is refused."""
    count = context.num_modes
    if modes is None:
        return range(1, count + 1)
    beyond = [mode for mode in modes if mode > count]
    if beyond:
        raise ValueError(
            Declared(
                f"{label} criterion", "the calls to set_convergence and set_eigenmode"
            ).refusal(
                f"selects modes {beyond}, and the run computes {count}: select modes 1 to {count}, or raise "
                "num_modes in set_eigenmode(num_modes=..., target=...)"
            )
        )
    return modes


__all__ = ["PlanContext", "convergence_plan", "require_plan_of_config"]
