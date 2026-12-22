"""Whether the numerical controls fit the rest of a run: its problem, its declared convergence and its mesh.

``check_controls_fit`` holds every rule between them.  ``write_config()`` applies it to the simulation, and the check
of an input package to the records the package holds, so a package cannot hold controls ``write_config()`` refuses.
"""

from __future__ import annotations

from scgsim.contracts.palace_convergence import ConvergencePlan
from scgsim.contracts.palace_run_folder import (
    DRIVEN,
    EIGENMODE,
    ELECTROSTATIC,
    ProblemName,
)
from scgsim.refusal import Declared

from .convergence import ConvergenceDeclaration
from .numerical import NumericalControls

_WHERE_NUMERICAL_OR_CONVERGENCE = "the calls to set_numerical and set_convergence"

# Electrostatic resets an omitted tolerance. Eigenmode and Driven keep it.
_PRESERVED_TOLERANCE = (
    "build the simulation with numerical controls that leave amr_tolerance out, since "
    "{}.set_numerical keeps an omitted amr_tolerance"
)
_WITHOUT_TOLERANCE = {
    ELECTROSTATIC.name: "call set_numerical() without amr_tolerance",
    EIGENMODE.name: _PRESERVED_TOLERANCE.format("EigenmodeSim"),
    DRIVEN.name: _PRESERVED_TOLERANCE.format("DrivenSim"),
}


def check_controls_fit(
    numerical: NumericalControls,
    problem: ProblemName,
    *,
    convergence: ConvergenceDeclaration | ConvergencePlan | None,
    amr_tolerance_stated: bool,
    reuses_mesh: bool,
) -> None:
    """Refuse controls no config of this run can be written with.

    ``convergence`` is the declaration, or the plan made from it, and None without one.  ``amr_tolerance_stated`` says
    that ``amr_tolerance`` was given and is not the problem's default.

    Raises:
        ValueError: a reused mesh would be refined, the declared convergence could not be decided, or an AMR control
            the problem needs was not given.
    """
    if reuses_mesh:
        _require_no_refinement(numerical)
    if convergence is not None:
        _require_decidable(
            numerical, problem, convergence, amr_tolerance_stated=amr_tolerance_stated
        )
    numerical.check_ready_for(problem, convergence_declared=convergence is not None)


def _require_no_refinement(numerical: NumericalControls) -> None:
    """Refuse a refinement on a reused mesh: it is solved as it was saved, so ``amr_max_passes`` must be 0.

    A refined reused mesh would be a mesh no returned run solved, and its passes would not be the ones the
    reused-mesh record names.
    """
    if numerical.amr_max_passes != 0:
        raise ValueError(
            Declared(
                "amr_max_passes",
                "the call to set_numerical on a simulation that reuses a mesh",
            ).refusal(
                f"is {numerical.amr_max_passes!r}: a reused mesh is solved as it is, so call "
                "set_numerical(..., amr_max_passes=0)"
            )
        )


def _require_decidable(
    numerical: NumericalControls,
    problem: ProblemName,
    convergence: ConvergenceDeclaration | ConvergencePlan,
    *,
    amr_tolerance_stated: bool,
) -> None:
    """Refuse controls under which the declared convergence cannot decide when the run converged.

    With a declaration, the criteria decide and Palace's ``Tol`` must never end the run, so a stated
    ``amr_tolerance`` is refused with the ``ErrorIndicator`` criterion that replaces it.  The check reads every pass,
    so ``save_adapt_iterations=False`` is refused.  A run of ``amr_max_passes`` refinements solves
    ``amr_max_passes + 1`` times, which must reach the fewest solves in which the declaration can hold: one more
    than the passes in a row when a criterion compares a pass with the one before.
    """
    if amr_tolerance_stated:
        raise ValueError(
            Declared("amr_tolerance", _WHERE_NUMERICAL_OR_CONVERGENCE).refusal(
                "is set together with set_convergence(), which decides when the run has converged: "
                f"{_WITHOUT_TOLERANCE[problem]}, and add the criterion "
                f"ErrorIndicator().below({numerical.amr_tolerance!r}) to set_convergence()"
            )
        )
    if numerical.save_adapt_iterations is False:
        raise ValueError(
            Declared(
                "save_adapt_iterations=False", _WHERE_NUMERICAL_OR_CONVERGENCE
            ).refusal(
                "keeps Palace from saving each pass, which set_convergence() reads: call "
                "set_numerical() without save_adapt_iterations, or with True"
            )
        )
    in_a_row = convergence.minimum_converged_passes
    measures_change = any(item.test != "at_most" for item in convergence.criteria)
    needed = in_a_row + (1 if measures_change else 0)
    passes = numerical.amr_max_passes
    if isinstance(passes, int) and passes + 1 < needed:
        raise ValueError(
            Declared(
                f"amr_max_passes={passes}", _WHERE_NUMERICAL_OR_CONVERGENCE
            ).refusal(
                f"allows {passes + 1} solve(s), and the declaration needs at least {needed} "
                f"to hold ({in_a_row} passes in a row"
                + (", each compared with the pass before it" if measures_change else "")
                + f"): call set_numerical(amr_max_passes={needed - 1}) or more, or lower "
                "minimum_converged_passes"
            )
        )


__all__ = ["check_controls_fit"]
