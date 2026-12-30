"""The numerical controls of a Palace solve, and their lowering into ``config.json`` fields.

``NumericalControls`` is what ``set_numerical`` stores: the linear solver, the FEM order, adaptive mesh
refinement (AMR) and the field outputs.  It checks its values when it is built.  ``linear_solver``,
``build_refinement`` and ``build_output_formats`` lower it into ``Solver.Linear``, ``Model.Refinement`` and
``Problem.OutputFormats``.  Mesh controls are not numerical controls: ``set_mesh`` holds those.

Four controls have a default that depends on the problem (``PROBLEM_DEFAULTS``), the FEM order and three AMR
controls: a record leaves them at ``PROBLEM_DEFAULT`` until the simulation fills them with ``with_defaults``,
which both the constructor and ``set_numerical`` go through.  A record with a control left at ``PROBLEM_DEFAULT`` is not written anywhere.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, replace
from enum import Enum
from numbers import Real
from typing import Any

from scgsim.contracts.palace_run_folder import (
    DRIVEN,
    EIGENMODE,
    ELECTROSTATIC,
    ProblemName,
)
from scgsim.refusal import Declared, found_text

_WHERE_NUMERICAL = "the call to set_numerical"
_WHERE_SAVED_FIELDS = "the calls to set_electrostatic and set_numerical"

_KSP_TYPES = {"Default", "CG", "MINRES", "GMRES", "FGMRES", "BiCGSTAB"}
_SOLVER_TYPES = {"Default", "SuperLU", "STRUMPACK", "MUMPS"}
_PRECONDITIONERS = {"Default", "AMS", "BoomerAMG"}
# The orderings each direct solver uses as named, in Palace 0.18.1 (``linalg/superlu.cpp``, ``strumpack.cpp``,
# ``mumps.cpp``).  Palace replaces any other one without a word: SuperLU with its own default, for example.  Scotch and
# PTScotch are left out: Palace's build makes no solver with them, and STRUMPACK then aborts.  ``Default`` is the first
# of the three the build has, so it takes what all three take.
_COLUMN_ORDERINGS = {
    "Default": ("AMD", "METIS", "ParMETIS"),
    "SuperLU": ("AMD", "METIS", "ParMETIS"),
    "STRUMPACK": ("AMD", "METIS", "ParMETIS", "RCM"),
    "MUMPS": ("AMD", "METIS", "PORD", "ParMETIS"),
}
# Palace holds ``MaxSize`` in a 32-bit integer, where a larger number would turn negative and mean no limit.
_LARGEST_MAX_SIZE = 2**31 - 1
# The problems whose AMR tolerance and update fraction have no SCGSim default: enabling AMR needs both stated.
_STATED_AMR_PROBLEMS = (EIGENMODE.name, DRIVEN.name)
# The controls whose default is the problem's (``ProblemDefaults``), each a field of both records.
_PROBLEM_CONTROLS = ("order", "amr_max_passes", "amr_nonconformal", "amr_tolerance")
# The controls an omitted set_numerical keyword leaves as they are (``NumericalControls.with_given``); every
# other omitted keyword is written as given.
_KEPT_WHEN_OMITTED = (
    "ksp_type",
    "amr_max_passes",
    "amr_nonconformal",
    "amr_nc_levels",
    "amr_max_dofs",
    "amr_tolerance",
    "amr_update_fraction",
)

DECLARED_CONVERGENCE_TOL = sys.float_info.min
"""``Model.Refinement.Tol`` of a run with a convergence declaration: small enough never to end the run.

With ``set_convergence`` the declared criteria decide when the run has converged, so Palace's own tolerance
must not stop refinement first.  Palace accepts any ``Tol > 0.0``; this is the smallest normal double.  A
smaller, subnormal value could be flushed to zero by a solver built with flush-to-zero arithmetic, and Palace
would refuse it.
"""


class ProblemDefault(Enum):
    """The marker of a control whose default the problem class supplies (``PROBLEM_DEFAULT``)."""

    PROBLEM_DEFAULT = "problem default"


PROBLEM_DEFAULT = ProblemDefault.PROBLEM_DEFAULT


@dataclass(frozen=True)
class ProblemDefaults:
    """The defaults of the controls that differ by problem: the FEM order and the AMR pass limit, conformity and tolerance.

    ``PROBLEM_DEFAULTS`` holds each problem's.  None leaves the control to choose.
    """

    order: int
    amr_max_passes: int | None
    amr_nonconformal: bool
    amr_tolerance: float | None


PROBLEM_DEFAULTS: dict[str, ProblemDefaults] = {
    # AMR off by default, conformal when enabled, with a tolerance of 0.01.
    ELECTROSTATIC.name: ProblemDefaults(
        order=1, amr_max_passes=0, amr_nonconformal=False, amr_tolerance=1e-2
    ),
    # Nonconformal AMR, with the pass limit and its tolerance left for the user to choose.
    EIGENMODE.name: ProblemDefaults(
        order=1, amr_max_passes=None, amr_nonconformal=True, amr_tolerance=None
    ),
    # Second-order elements and no AMR by default (both accepted on issue 187): the run solves on the mesh mesh()
    # writes, where first-order elements make the phase of a through line's S21 about 7 % too large and
    # second-order ones about 1 %.  Enabled AMR refines nonconformally, as Eigenmode does, with the tolerance
    # left for the user to choose.
    DRIVEN.name: ProblemDefaults(
        order=2, amr_max_passes=0, amr_nonconformal=True, amr_tolerance=None
    ),
}
"""The defaults of each problem, for every control a ``NumericalControls`` leaves to the problem."""


@dataclass(frozen=True)
class NumericalControls:
    """The solver, FEM, AMR and output controls ``write_config()`` lowers; checked when built.

    ``amr_max_passes`` is Palace ``Model.Refinement.MaxIts`` (0 disables AMR; None: not chosen yet, which
    ``write_config()`` refuses).  ``amr_nonconformal`` is ``Model.Refinement.Nonconformal``, always written so
    a config does not inherit Palace's ``true`` default.  ``amr_nc_levels`` sets ``MaxNCLevels``; 0 means no
    limit.  ``amr_max_dofs`` is ``Model.Refinement.MaxSize``: Palace refines no further once a pass it solved
    had more degrees of freedom (DOFs); 0 means no limit.  ``column_ordering`` is
    ``Solver.Linear.ColumnOrdering``, how the direct solver orders the matrix; None leaves it to the solver.
    ``ksp_type`` None keeps SCGSim's problem-specific Krylov default; ``"Default"`` selects Palace's.
    Every other None leaves its Palace key out.  With the MUMPS direct solver ``max_iterations`` is held as 1.
    ``order``, ``amr_max_passes``, ``amr_nonconformal`` and ``amr_tolerance`` default to ``PROBLEM_DEFAULT``:
    the simulation fills them with its ``ProblemDefaults``.
    """

    order: int | ProblemDefault = PROBLEM_DEFAULT
    tolerance: float = 1e-6
    max_iterations: int = 400
    solver_type: str = "Default"
    preconditioner: str = "Default"
    device: str = "CPU"
    ksp_type: str | None = None
    amr_max_passes: int | None | ProblemDefault = PROBLEM_DEFAULT
    amr_nonconformal: bool | ProblemDefault = PROBLEM_DEFAULT
    amr_nc_levels: int | None = None
    amr_tolerance: float | None | ProblemDefault = PROBLEM_DEFAULT
    amr_update_fraction: float | None = None
    save_adapt_iterations: bool | None = None
    save_adapt_mesh: bool | None = None
    estimator_mg: bool | None = None
    output_paraview: bool | None = None
    output_grid_function: bool | None = None
    # A new control goes last: a call may give the ones above by position.
    amr_max_dofs: int | None = None
    column_ordering: str | None = None

    def __post_init__(self) -> None:
        """Refuse an invalid control, then hold the numbers in the types Palace reads."""
        _check_solver_controls(self)
        _check_amr_controls(self)
        # A frozen dataclass normalizes its own fields through object.__setattr__.
        object.__setattr__(self, "tolerance", float(self.tolerance))
        if self.solver_type == "MUMPS":
            object.__setattr__(self, "max_iterations", 1)
        if isinstance(self.amr_tolerance, Real):
            object.__setattr__(self, "amr_tolerance", float(self.amr_tolerance))
        if self.amr_update_fraction is not None:
            object.__setattr__(
                self, "amr_update_fraction", float(self.amr_update_fraction)
            )

    def with_defaults(self, defaults: ProblemDefaults) -> NumericalControls:
        """These controls with every ``PROBLEM_DEFAULT`` replaced by the problem's default."""
        return replace(
            self,
            **{
                name: getattr(defaults, name)
                for name in _PROBLEM_CONTROLS
                if getattr(self, name) is PROBLEM_DEFAULT
            },
        )

    def with_given(self, **given: Any) -> NumericalControls:
        """The controls one ``set_numerical`` call gives, an omitted Krylov or AMR control keeping its value here.

        ``given`` holds every keyword of the call.  A None for a control of ``_KEPT_WHEN_OMITTED`` means it was
        omitted, so its value in these controls is kept; every other control is taken as given, and None leaves
        its Palace key out.  ``EigenmodeSim`` and ``DrivenSim`` set their controls with it; ``ElectrostaticSim``
        gives an omitted control its default instead.

        Raises:
            ValueError: a given control is out of its range or choices.
            TypeError: a given control has the wrong type.
        """
        kept = {
            name: getattr(self, name)
            for name in _KEPT_WHEN_OMITTED
            if given.get(name) is None
        }
        return NumericalControls(**{**given, **kept})

    def check_ready_for(
        self,
        problem: ProblemName,
        *,
        convergence_declared: bool = False,
    ) -> None:
        """Refuse controls ``problem``'s config cannot be written from: AMR left open, or an ordering of no use.

        With ``convergence_declared`` the declared criteria, not ``amr_tolerance``, end the run, so Eigenmode
        AMR then needs only its update fraction.

        Raises:
            ValueError: ``amr_max_passes`` was never chosen, or Eigenmode or Driven AMR is enabled without its
                tolerance (unless convergence is declared) and update fraction, or ``column_ordering`` is set for
                Electrostatic's default solver, which is not a direct one.
        """
        _refuse_problem_defaults(self)
        if self.column_ordering is not None and _uses_boomeramg(self, problem):
            raise ValueError(
                Declared("column_ordering", _WHERE_NUMERICAL).refusal(
                    f"is {self.column_ordering!r}, and the default solver of {problem} is BoomerAMG, which has no "
                    "column ordering: call set_numerical() without column_ordering, or name a direct solver, such "
                    "as solver_type='SuperLU'"
                )
            )
        if self.amr_max_passes is None:
            raise ValueError(
                Declared(f"{problem}", _WHERE_NUMERICAL).refusal(
                    "requires explicit amr_max_passes before config generation: call set_numerical(amr_max_passes=...) before write_config(); 0 disables AMR"
                )
            )
        if (
            problem in _STATED_AMR_PROBLEMS
            and isinstance(self.amr_max_passes, int)
            and self.amr_max_passes > 0
            and convergence_declared
            and self.amr_update_fraction is None
        ):
            raise ValueError(
                Declared(
                    f"Enabled {problem} AMR requires explicit amr_update_fraction: call "
                    "set_numerical(amr_update_fraction=...) before write_config()",
                    _WHERE_NUMERICAL,
                ).refusal(found_text({"amr_update_fraction": self.amr_update_fraction}))
            )
        if (
            problem in _STATED_AMR_PROBLEMS
            and isinstance(self.amr_max_passes, int)
            and self.amr_max_passes > 0
            and not convergence_declared
            and (self.amr_tolerance is None or self.amr_update_fraction is None)
        ):
            raise ValueError(
                Declared(
                    f"Enabled {problem} AMR requires explicit amr_tolerance and amr_update_fraction: call "
                    "set_numerical(amr_tolerance=..., amr_update_fraction=...) before write_config()",
                    _WHERE_NUMERICAL,
                ).refusal(
                    found_text(
                        {
                            "amr_tolerance": self.amr_tolerance,
                            "amr_update_fraction": self.amr_update_fraction,
                        }
                    )
                )
            )

    def to_payload(self) -> dict[str, Any]:
        """The controls as ``metadata/palace_numerical_controls.json`` records them; unset optional keys left out."""
        _refuse_problem_defaults(self)
        payload: dict[str, Any] = {
            "order": self.order,
            "tolerance": self.tolerance,
            "max_iterations": self.max_iterations,
            "solver_type": self.solver_type,
            "preconditioner": self.preconditioner,
            "device": self.device,
            "amr_max_passes": self.amr_max_passes,
            "amr_nonconformal": self.amr_nonconformal,
            "amr_tolerance": self.amr_tolerance,
            "amr_update_fraction": self.amr_update_fraction,
            "save_adapt_iterations": self.save_adapt_iterations,
            "estimator_mg": self.estimator_mg,
            "output_paraview": self.output_paraview,
            "output_grid_function": self.output_grid_function,
        }
        if self.ksp_type is not None:
            payload["ksp_type"] = self.ksp_type
        if self.amr_nc_levels is not None:
            payload["amr_nc_levels"] = self.amr_nc_levels
        if self.amr_max_dofs is not None:
            payload["amr_max_dofs"] = self.amr_max_dofs
        if self.column_ordering is not None:
            payload["column_ordering"] = self.column_ordering
        if self.save_adapt_mesh is not None:
            payload["save_adapt_mesh"] = self.save_adapt_mesh
        return payload


def _refuse_problem_defaults(controls: NumericalControls) -> None:
    """Refuse a record whose problem-dependent controls were never filled by a simulation."""
    open_names = [
        name for name in _PROBLEM_CONTROLS if getattr(controls, name) is PROBLEM_DEFAULT
    ]
    if open_names:
        raise ValueError(
            Declared(f"NumericalControls {open_names}", _WHERE_NUMERICAL).refusal(
                "still wait for the problem's defaults: hand the record to EigenmodeSim(numerical=...), ElectrostaticSim(numerical=...) or DrivenSim(numerical=...), which fill them, or set them"
            )
        )


def _positive_finite(value: Any) -> bool:
    """Whether a non-boolean real number is finite and positive."""
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


def _check_solver_controls(controls: NumericalControls) -> None:
    """Refuse an invalid FEM order, linear tolerance, iteration limit, solver, preconditioner, device or ordering."""
    order = controls.order
    if order is not PROBLEM_DEFAULT and (
        not isinstance(order, int) or isinstance(order, bool) or not 1 <= order <= 4
    ):
        raise ValueError(
            Declared(
                "order must be an integer from 1 through 4: call set_numerical(order=1..4)",
                _WHERE_NUMERICAL,
            ).refusal(found_text(order))
        )
    if not _positive_finite(controls.tolerance):
        raise ValueError(
            Declared(
                "tolerance must be finite and positive: call set_numerical(tolerance=...)",
                _WHERE_NUMERICAL,
            ).refusal(found_text(controls.tolerance))
        )
    if (
        not isinstance(controls.max_iterations, int)
        or isinstance(controls.max_iterations, bool)
        or controls.max_iterations <= 0
    ):
        raise ValueError(
            Declared(
                "max_iterations must be a positive integer: call set_numerical(max_iterations=...)",
                _WHERE_NUMERICAL,
            ).refusal(found_text(controls.max_iterations))
        )
    _check_choice("ksp_type", controls.ksp_type, _KSP_TYPES, optional=True)
    _check_choice("solver_type", controls.solver_type, _SOLVER_TYPES)
    _check_choice("preconditioner", controls.preconditioner, _PRECONDITIONERS)
    _check_choice("device", controls.device, {"CPU", "GPU"})
    if controls.solver_type != "Default" and controls.preconditioner != "Default":
        raise ValueError(
            Declared(
                "non-default preconditioner requires Default solver: call set_numerical() with "
                "solver_type='Default' or preconditioner='Default'",
                _WHERE_NUMERICAL,
            ).refusal(
                found_text(
                    {
                        "solver_type": controls.solver_type,
                        "preconditioner": controls.preconditioner,
                    }
                )
            )
        )
    _check_column_ordering(controls)


def _check_column_ordering(controls: NumericalControls) -> None:
    """Refuse an ordering the solver would not use: Palace does not say so, and solves with another one."""
    ordering, solver = controls.column_ordering, controls.solver_type
    if ordering is None:
        return
    if controls.preconditioner != "Default":
        raise ValueError(
            Declared("column_ordering", _WHERE_NUMERICAL).refusal(
                f"is for a direct solver, and preconditioner={controls.preconditioner!r} is not one: call "
                "set_numerical() without column_ordering, or without preconditioner"
            )
        )
    # An array of one name is equal to that name, so it would pass as one and fail only when it is written.
    if not isinstance(ordering, str) or ordering not in _COLUMN_ORDERINGS[solver]:
        raise ValueError(
            Declared(
                f"unsupported column_ordering for solver_type={solver!r}",
                _WHERE_NUMERICAL,
            ).refusal(
                f"call set_numerical(column_ordering=...) with one of {list(_COLUMN_ORDERINGS[solver])}, or "
                f"without it for the solver's own; {found_text(ordering)}"
            )
        )


def _check_choice(
    name: str, value: str | None, choices: set[str], *, optional: bool = False
) -> None:
    """Refuse a control outside its fixed choices."""
    if optional and value is None:
        return
    if value not in choices:
        raise ValueError(
            Declared(f"unsupported {name}", _WHERE_NUMERICAL).refusal(
                f"call set_numerical({name}=...) with one of {sorted(choices)}"
            )
        )


def _check_amr_controls(controls: NumericalControls) -> None:
    """Refuse an invalid AMR pass or size limit, conformity, tolerance, NC level, update fraction or output switch."""
    max_passes = controls.amr_max_passes
    if max_passes is not None and max_passes is not PROBLEM_DEFAULT:
        if not isinstance(max_passes, int) or isinstance(max_passes, bool):
            raise TypeError(
                Declared(
                    "amr_max_passes must be an integer: call set_numerical(amr_max_passes=...)",
                    _WHERE_NUMERICAL,
                ).refusal(found_text(max_passes))
            )
        if max_passes < 0:
            raise ValueError(
                Declared(
                    "amr_max_passes must be >= 0: call set_numerical(amr_max_passes=...)",
                    _WHERE_NUMERICAL,
                ).refusal(found_text(max_passes))
            )
    if controls.amr_nonconformal is not PROBLEM_DEFAULT and not isinstance(
        controls.amr_nonconformal, bool
    ):
        raise TypeError(
            Declared(
                "amr_nonconformal must be a bool: call set_numerical(amr_nonconformal=True or False)",
                _WHERE_NUMERICAL,
            ).refusal(found_text(controls.amr_nonconformal))
        )
    if controls.amr_tolerance not in (None, PROBLEM_DEFAULT) and not _positive_finite(
        controls.amr_tolerance
    ):
        raise ValueError(
            Declared(
                "amr_tolerance must be finite and positive: call set_numerical(amr_tolerance=...)",
                _WHERE_NUMERICAL,
            ).refusal(found_text(controls.amr_tolerance))
        )
    _check_amr_limit("amr_nc_levels", controls.amr_nc_levels)
    _check_amr_limit("amr_max_dofs", controls.amr_max_dofs)
    if (controls.amr_max_dofs or 0) > _LARGEST_MAX_SIZE:
        raise ValueError(
            Declared(
                f"amr_max_dofs must be at most {_LARGEST_MAX_SIZE}, the largest number Palace reads: call "
                "set_numerical(amr_max_dofs=...)",
                _WHERE_NUMERICAL,
            ).refusal(found_text(controls.amr_max_dofs))
        )
    _check_update_fraction(controls.amr_update_fraction)
    for name in (
        "save_adapt_iterations",
        "save_adapt_mesh",
        "estimator_mg",
        "output_paraview",
        "output_grid_function",
    ):
        value = getattr(controls, name)
        if value is not None and not isinstance(value, bool):
            raise TypeError(
                Declared(f"{name}", _WHERE_NUMERICAL).refusal(
                    f"must be bool or None: call set_numerical({name}=True, False or None)"
                )
            )


def _check_amr_limit(name: str, value: int | None) -> None:
    """Refuse a limit that is no whole number of at least 0."""
    if value is None:
        return
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(
            Declared(
                f"{name} must be an integer or None: call set_numerical({name}=...)",
                _WHERE_NUMERICAL,
            ).refusal(found_text(value))
        )
    if value < 0:
        raise ValueError(
            Declared(
                f"{name} must be >= 0; zero selects no native limit: call set_numerical({name}=...)",
                _WHERE_NUMERICAL,
            ).refusal(found_text(value))
        )


def _check_update_fraction(value: float | None) -> None:
    if value is None:
        return
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(
            Declared(
                "amr_update_fraction must be a real number: call set_numerical(amr_update_fraction=...)",
                _WHERE_NUMERICAL,
            ).refusal(found_text(value))
        )
    fraction = float(value)
    if not math.isfinite(fraction) or not 0.0 < fraction < 1.0:
        raise ValueError(
            Declared(
                "amr_update_fraction must be finite and strictly between 0 and 1: call "
                "set_numerical(amr_update_fraction=...)",
                _WHERE_NUMERICAL,
            ).refusal(found_text(value))
        )


def _uses_boomeramg(numerical: NumericalControls, problem: str | None) -> bool:
    """Whether ``problem`` is Electrostatic with no solver named, which SCGSim solves with BoomerAMG."""
    return (
        problem == ELECTROSTATIC.name
        and numerical.solver_type == "Default"
        and numerical.preconditioner == "Default"
    )


def linear_solver(
    numerical: NumericalControls, *, problem: str | None = None
) -> dict[str, Any]:
    """Lower problem-specific defaults while retaining explicit solver choices.

    Electrostatic uses conjugate gradients (CG) with BoomerAMG by default.
    Explicit solver/preconditioner paths and other problems retain GMRES.
    Explicit ``ksp_type="Default"`` delegates Krylov selection to Palace.
    """
    use_electrostatic_defaults = _uses_boomeramg(numerical, problem)
    default_ksp = "CG" if use_electrostatic_defaults else "GMRES"
    linear: dict[str, Any] = {
        "Type": numerical.solver_type,
        "KSPType": default_ksp if numerical.ksp_type is None else numerical.ksp_type,
        "Tol": numerical.tolerance,
        "MaxIts": numerical.max_iterations,
    }
    if numerical.solver_type == "MUMPS":
        linear.update(
            {
                "MaxIts": 1,
                "MGMaxLevels": 1,
                "PCMatReal": False,
                "ComplexCoarseSolve": True,
            }
        )
    if numerical.solver_type == "Default" and numerical.preconditioner != "Default":
        linear["Type"] = numerical.preconditioner
    if use_electrostatic_defaults:
        linear["Type"] = "BoomerAMG"
    if numerical.estimator_mg is not None:
        linear["EstimatorMG"] = numerical.estimator_mg
    if numerical.column_ordering is not None:
        linear["ColumnOrdering"] = numerical.column_ordering
    return linear


def build_refinement(
    numerical: NumericalControls, *, convergence_declared: bool = False
) -> dict[str, Any]:
    """Translate AMR controls into Palace's ``Model.Refinement`` block.

    With ``convergence_declared`` the block carries ``DECLARED_CONVERGENCE_TOL``, so only the pass limit
    and ``amr_max_dofs`` end the run, and ``SaveAdaptIterations: true``, so every pass the declaration is
    checked on is kept.

    Raises:
        ValueError: ``amr_max_passes`` was never chosen (``NumericalControls.check_ready_for`` says so first).
    """
    _refuse_problem_defaults(numerical)
    if numerical.amr_max_passes is None:
        raise ValueError(
            Declared(
                "amr_max_passes must be explicitly set before config generation: call "
                "set_numerical(amr_max_passes=...) before write_config()",
                _WHERE_NUMERICAL,
            ).refusal(found_text(numerical.amr_max_passes))
        )
    refinement: dict[str, Any] = {
        "UniformLevels": 0,
        "MaxIts": numerical.amr_max_passes,
        "Nonconformal": numerical.amr_nonconformal,
    }
    if numerical.amr_nc_levels is not None:
        refinement["MaxNCLevels"] = numerical.amr_nc_levels
    if numerical.amr_max_dofs is not None:
        refinement["MaxSize"] = numerical.amr_max_dofs
    if convergence_declared:
        refinement["Tol"] = DECLARED_CONVERGENCE_TOL
        refinement["SaveAdaptIterations"] = True
    else:
        if numerical.amr_tolerance is not None:
            refinement["Tol"] = numerical.amr_tolerance
        if numerical.save_adapt_iterations is not None:
            refinement["SaveAdaptIterations"] = numerical.save_adapt_iterations
    if numerical.save_adapt_mesh is not None:
        refinement["SaveAdaptMesh"] = numerical.save_adapt_mesh
    if numerical.amr_update_fraction is not None:
        refinement["UpdateFraction"] = numerical.amr_update_fraction
    return refinement


def build_output_formats(
    numerical: NumericalControls, *, fields_saved: bool = False
) -> dict[str, Any]:
    """Translate optional field-output switches into Palace's output block.

    With ``fields_saved``, an Electrostatic run that saves its fields, ``Paraview`` is written true: the field basis
    reads Palace's ParaView files.

    Raises:
        ValueError: fields are saved and ``output_paraview`` is False.
    """
    output_formats = {
        "Paraview": numerical.output_paraview,
        "GridFunction": numerical.output_grid_function,
    }
    outputs = {key: value for key, value in output_formats.items() if value is not None}
    if fields_saved:
        if numerical.output_paraview is False:
            raise ValueError(
                Declared(
                    "saved fields need ParaView output: call set_numerical(output_paraview=True), or leave "
                    "output_paraview out, or set_electrostatic(save_fields=0)",
                    _WHERE_SAVED_FIELDS,
                ).refusal(
                    "output_paraview=False writes no ParaView file, and the field basis reads Palace's ParaView files"
                )
            )
        outputs["Paraview"] = True
    if not outputs:
        return {}
    return {"OutputFormats": outputs}


__all__ = [
    "DECLARED_CONVERGENCE_TOL",
    "PROBLEM_DEFAULT",
    "PROBLEM_DEFAULTS",
    "NumericalControls",
    "ProblemDefault",
    "ProblemDefaults",
    "build_output_formats",
    "build_refinement",
    "linear_solver",
]
