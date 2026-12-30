"""The stages of a Palace simulation, which call needs which stage, and how far each call falls back.

A simulation moves forward one stage per call: ``set_plan`` binds a plan, ``mesh()`` writes ``palace.msh``
(or, for Eigenmode and Electrostatic, ``reuse_mesh()`` copies a returned run's mesh in its place), ``write_config()`` writes
``config.json`` and ``prepare_handoff()`` writes the run script and archive; ``write_input_package()`` writes
the same inputs, without a script, for another computer to hand off.
Each stage holds the outputs of the stages before it.  A setter that changes what a stage was built from
falls back to the last stage it leaves valid, so the outputs it changes are never read stale:

=======================  =====================  ===========================================
Call                     Needs                  Falls back to before it runs or once it is set
=======================  =====================  ===========================================
``set_plan``             nothing                ``BOUND`` (a new plan; nothing built is kept)
geometry setters         nothing                ``BOUND``
problem setters          nothing                ``MESHED``
``input_summary``        ``BOUND``              nothing is discarded
``mesh``                 ``BOUND``              ``BOUND``
``reuse_mesh``           ``BOUND``              ``BOUND``
``mesh_summary``         ``MESHED``             nothing is discarded
``write_config``         ``MESHED``             ``MESHED``
``write_input_package``  ``CONFIG_WRITTEN``     nothing is discarded
``prepare_handoff``      ``CONFIG_WRITTEN``     nothing is discarded
=======================  =====================  ===========================================

The geometry setters are the others whose value ``mesh()`` reads (output folder, route, mesh controls,
Eigenmode ports); the vacuum and Surface EPR are the plan's, so a new value comes with ``set_plan``.  The
problem setters are those only ``write_config()`` reads.  ``CALLS`` is that table as code; the simulation
core reads it and nothing else decides these rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

from scgsim.refusal import Declared


class Stage(IntEnum):
    """How far a simulation has come; a later stage holds every output of the earlier ones."""

    UNBOUND = 0
    BOUND = 1  # set_plan(): the plan and its materials
    MESHED = 2  # mesh() or reuse_mesh(): the mesh input, its physical groups and the resolved ports
    CONFIG_WRITTEN = 3  # write_config(): config.json and its metadata
    HANDED_OFF = 4  # prepare_handoff(): the run script, receipt recorder and archive


Call = Literal[
    "set_plan",
    "set_output_dir",
    "set_route",
    "set_mesh",
    "set_epr_request",
    "set_eigenmode",
    "add_terminal",
    "add_ground",
    "set_electrostatic",
    "set_driven",
    "set_numerical",
    "set_convergence",
    "input_summary",
    "mesh",
    "reuse_mesh",
    "mesh_summary",
    "write_config",
    "write_input_package",
    "prepare_handoff",
]


@dataclass(frozen=True)
class CallRule:
    """The stage one call needs, its refusal below that stage, and the stage it falls back to.

    ``falls_back_to`` is None for a call that reads only, so it discards nothing.
    """

    needs: Stage = Stage.UNBOUND
    falls_back_to: Stage | None = None
    refusal: str = ""
    error: type[Exception] = ValueError


_GEOMETRY_CHANGE = CallRule(falls_back_to=Stage.BOUND)
_PROBLEM_CHANGE = CallRule(falls_back_to=Stage.MESHED)


def _out_of_order(problem: str, fix: str) -> str:
    """The refusal of a call made before the call it needs."""
    return Declared("the simulation", f"the call order: call {fix}").refusal(problem)


CALLS: dict[Call, CallRule] = {
    "set_plan": _GEOMETRY_CHANGE,
    "set_output_dir": _GEOMETRY_CHANGE,
    "set_route": _GEOMETRY_CHANGE,
    "set_mesh": _GEOMETRY_CHANGE,
    "set_epr_request": _PROBLEM_CHANGE,
    "set_eigenmode": _PROBLEM_CHANGE,
    "add_terminal": _PROBLEM_CHANGE,
    "add_ground": _PROBLEM_CHANGE,
    "set_electrostatic": _PROBLEM_CHANGE,
    "set_driven": _PROBLEM_CHANGE,
    "set_numerical": _PROBLEM_CHANGE,
    "set_convergence": _PROBLEM_CHANGE,
    "input_summary": CallRule(
        needs=Stage.BOUND,
        refusal=_out_of_order(
            "has no plan to summarise", "set_plan() before input_summary()"
        ),
    ),
    "mesh": CallRule(
        needs=Stage.BOUND,
        falls_back_to=Stage.BOUND,
        refusal=_out_of_order("has no plan to mesh", "set_plan() before mesh()"),
    ),
    "reuse_mesh": CallRule(
        needs=Stage.BOUND,
        falls_back_to=Stage.BOUND,
        refusal=_out_of_order(
            "has no plan to reuse a mesh for", "set_plan() before reuse_mesh()"
        ),
    ),
    "mesh_summary": CallRule(
        needs=Stage.MESHED,
        refusal=_out_of_order(
            "has no mesh to summarise", "mesh() before mesh_summary()"
        ),
        error=RuntimeError,
    ),
    "write_config": CallRule(
        needs=Stage.MESHED,
        falls_back_to=Stage.MESHED,
        refusal=_out_of_order(
            "has no mesh to write a config for",
            "set_plan() and mesh() before write_config()",
        ),
    ),
    "write_input_package": CallRule(
        needs=Stage.CONFIG_WRITTEN,
        refusal=_out_of_order(
            "has no config to write a package of",
            "mesh() and write_config() before write_input_package()",
        ),
    ),
    "prepare_handoff": CallRule(
        needs=Stage.CONFIG_WRITTEN,
        refusal=_out_of_order(
            "has no config to hand off",
            "mesh() and write_config() before prepare_handoff()",
        ),
    ),
}

__all__ = ["CALLS", "Call", "CallRule", "Stage"]
