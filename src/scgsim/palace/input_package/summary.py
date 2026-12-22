"""The model summary of an input package: what the person who approves it is shown.

``write_input_package`` computes it from the mesh and the records it packs and writes it into
``input_package.json``; the check computes it again from the package's files, so it cannot say anything else than
they do.  Its field names are part of the file's format, which ``execution-profiles.qmd#package-record`` lists.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from scgsim.contracts.palace_convergence import ConvergencePlan, PlannedCriterion
from scgsim.contracts.palace_run_folder import CONVERGENCE_PLAN
from scgsim.refusal import found_text

from .mesh_file import MeshContents


@dataclass(frozen=True)
class InputPackageSize:
    """How large the calculation of a package is, for a person or a computer to compare with its own limits.

    ``mesh_nodes`` and ``mesh_tetrahedra`` are counted in the mesh file.  The nodes are None for a mesh Palace
    saved, which the package holds after ``reuse_mesh``.  ``max_refinement_passes`` is the config's limit; the
    model is solved at most once more than that.
    """

    mesh_bytes: int
    mesh_nodes: int | None
    mesh_tetrahedra: int
    finite_element_order: int
    max_refinement_passes: int


class ConvergenceCriterionSummary(TypedDict):
    """One declared criterion: the quantity, and the limit of its value or of its change from the pass before.

    What is measured must be ``relation`` the ``limit``: ``<`` or ``<=``.  ``unit`` is ``%`` for a relative change,
    and ``1`` for a number without a unit.
    """

    quantity: str
    measure: Literal["change_from_previous_pass", "value"]
    relation: Literal["<", "<="]
    limit: float
    unit: str


class ConvergenceSummary(TypedDict):
    """The declared convergence: every criterion must hold at this many passes in a row."""

    minimum_converged_passes: int
    criteria: list[ConvergenceCriterionSummary]


def package_size(
    config: Mapping[str, Any], mesh_bytes: int, mesh: MeshContents
) -> InputPackageSize:
    """The size of the calculation of ``config`` on the file of ``mesh_bytes`` that holds ``mesh``."""
    return InputPackageSize(
        mesh_bytes=mesh_bytes,
        mesh_nodes=mesh.nodes,
        mesh_tetrahedra=mesh.tetrahedra,
        finite_element_order=config["Solver"]["Order"],
        max_refinement_passes=config["Model"]["Refinement"]["MaxIts"],
    )


def declared_convergence(
    records: Mapping[str, Mapping[str, Any]],
) -> ConvergencePlan | None:
    """The convergence plan of the package, None when none is declared."""
    payload = records.get(CONVERGENCE_PLAN)
    return None if payload is None else ConvergencePlan.from_payload(payload)


def convergence_summary(plan: ConvergencePlan | None) -> ConvergenceSummary | None:
    """What the summary says of ``plan``.

    Raises:
        ValueError: a name or a unit in it cannot be shown to a person as it is.
    """
    if plan is None:
        return None
    return ConvergenceSummary(
        minimum_converged_passes=plan.minimum_converged_passes,
        criteria=[_criterion_summary(criterion) for criterion in plan.criteria],
    )


def _criterion_summary(criterion: PlannedCriterion) -> ConvergenceCriterionSummary:
    for text in (criterion.name, criterion.unit):
        if not text.isprintable():
            raise ValueError(
                f"the name and the unit of a criterion must be printable; {found_text(text)}"
            )
    return ConvergenceCriterionSummary(
        quantity=criterion.name,
        measure="change_from_previous_pass" if criterion.measures_change else "value",
        relation=criterion.relation,
        limit=criterion.threshold,
        unit="%" if criterion.test == "percent_change" else criterion.unit,
    )


__all__ = [
    "ConvergenceSummary",
    "InputPackageSize",
    "convergence_summary",
    "declared_convergence",
    "package_size",
]
