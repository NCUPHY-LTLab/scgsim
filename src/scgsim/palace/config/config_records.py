"""The values a Palace config is built from and the records it returns, with the scalar readers they share.

``ConfigInput`` is what every problem's config is built from; ``EigenmodeSettings`` and ``ElectrostaticSettings``
are what Eigenmode and Electrostatic add, and ``DrivenSweep`` (``driven_sweep``) what Driven adds.  Each checks its
values when it is built, so the config builders start from values already refused or accepted.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

from scgsim.contracts.palace_run_folder import ProblemName
from scgsim.refusal import Declared, found_text

from ..mesh.physical_groups import Groups
from ..source.surface_epr import SurfaceEprSpecs
from ..source.transforms import validate_non_negative_int, validate_positive_number
from .index import IndexEntry
from .numerical import NumericalControls

_WHERE_EIGENMODE_SETTINGS = "the call to set_eigenmode"
_WHERE_ELECTROSTATIC_SETTINGS = "the call to set_electrostatic"

MODEL_L0_M = 1e-6


class GroundResolution(TypedDict):
    """How the Ground boundary was resolved, as the index map records it: requested Nets, physical and exterior."""

    requested_net_ids: list[str]
    physical_net_ids: list[str]
    conductor_component_ids: list[str]
    physical_names: list[str]
    physical_attributes: list[int]
    exterior_physical_names: list[str]
    exterior_attributes: list[int]
    union_attributes: list[int]


@dataclass(frozen=True)
class TerminalBinding:
    """Exact net mapping record for a conductor terminal."""

    name: str
    net_id: str


@dataclass(frozen=True)
class ConfigInput:
    """What every Palace config is built from: the current mesh, the materials and the problem's shared settings.

    ``groups`` are the mesh's physical groups and ``mesh_path`` its ``palace.msh``; ``materials`` the material
    records of the prepared stack; ``surface_epr_specs`` is None when Surface EPR was not requested.
    ``convergence_declared`` says that ``set_convergence`` declared criteria, which then end the run in place
    of Palace's tolerance.  Building it refuses numerical controls the ``problem`` cannot be written from.
    """

    problem: ProblemName
    groups: Groups
    mesh_path: Path
    materials: Mapping[str, Mapping[str, Any]]
    surface_epr_specs: SurfaceEprSpecs | None
    numerical: NumericalControls
    convergence_declared: bool = False

    def __post_init__(self) -> None:
        """Refuse AMR settings left open (``NumericalControls.check_ready_for``)."""
        self.numerical.check_ready_for(
            self.problem, convergence_declared=self.convergence_declared
        )


@dataclass(frozen=True)
class EigenmodeSettings:
    """The mode controls of one Eigenmode solve: modes, target (Hz), solver tolerance and saved fields.

    Raises on build:
        ValueError: ``num_modes`` is not a positive integer, ``target_hz`` or ``tolerance`` is not finite and
            positive, or ``save_fields`` is negative.
        TypeError: ``save_fields`` is not an integer.
    """

    num_modes: int = 10
    target_hz: float | None = None
    tolerance: float = 1e-6
    save_fields: int = 0

    def __post_init__(self) -> None:
        """Refuse an invalid control, then hold the numbers as floats where Palace reads floats."""
        if (
            not isinstance(self.num_modes, int)
            or isinstance(self.num_modes, bool)
            or self.num_modes < 1
        ):
            raise ValueError(
                Declared(
                    "num_modes must be a positive integer: call set_eigenmode(num_modes=..., target=...)",
                    _WHERE_EIGENMODE_SETTINGS,
                ).refusal(found_text(self.num_modes))
            )
        # A frozen dataclass normalizes its own fields through object.__setattr__.
        if self.target_hz is not None:
            object.__setattr__(
                self,
                "target_hz",
                validate_positive_number(self.target_hz, "set_eigenmode(target=...)"),
            )
        object.__setattr__(
            self,
            "tolerance",
            validate_positive_number(self.tolerance, "set_eigenmode(tolerance=...)"),
        )
        validate_non_negative_int(self.save_fields, "set_eigenmode(save=...)")


SAVE_ALL_FIELDS: Literal["all"] = "all"
"""``save_fields`` that saves the field of every terminal: the config writes ``Save`` as the number of terminals."""


@dataclass(frozen=True)
class ElectrostaticSettings:
    """The saved fields and the boundary policies of one Electrostatic solve.

    ``save_fields`` is 0 (no field), ``"all"`` (every terminal's) or a count of terminals, whose fields Palace
    saves in ascending ``Index``; ``saved_field_count`` resolves it against the terminals.
    ``unassigned_conductor_policy`` decides what a conductor no terminal or ground names becomes (``"ground"``
    or an ``"error"``); ``exterior_boundary_policy="ground"`` also grounds the outer faces of the domain, and
    then every conductor must be assigned.
    """

    save_fields: int | Literal["all"] = 0
    unassigned_conductor_policy: Literal["ground", "error"] = "ground"
    exterior_boundary_policy: Literal["none", "ground"] = "none"

    def __post_init__(self) -> None:
        """Refuse an unknown policy or a pair of policies that contradict each other."""
        if self.unassigned_conductor_policy not in {"ground", "error"}:
            raise ValueError(
                Declared(
                    "unassigned_conductor_policy must be 'ground' or 'error': call "
                    "set_electrostatic(unassigned_conductor_policy=...)",
                    _WHERE_ELECTROSTATIC_SETTINGS,
                ).refusal(found_text(self.unassigned_conductor_policy))
            )
        if self.exterior_boundary_policy not in {"none", "ground"}:
            raise ValueError(
                Declared(
                    "exterior_boundary_policy must be 'none' or 'ground': call "
                    "set_electrostatic(exterior_boundary_policy=...)",
                    _WHERE_ELECTROSTATIC_SETTINGS,
                ).refusal(found_text(self.exterior_boundary_policy))
            )
        if (
            self.exterior_boundary_policy == "ground"
            and self.unassigned_conductor_policy != "error"
        ):
            raise ValueError(
                Declared(
                    "exterior ground requires unassigned_conductor_policy='error': call "
                    "set_electrostatic(unassigned_conductor_policy='error', exterior_boundary_policy='ground')",
                    _WHERE_ELECTROSTATIC_SETTINGS,
                ).refusal(found_text(self.unassigned_conductor_policy, "error"))
            )
        if isinstance(self.save_fields, str) and self.save_fields != SAVE_ALL_FIELDS:
            raise ValueError(
                Declared(
                    "save_fields must be 0, 'all' or a number of terminals: call "
                    "set_electrostatic(save_fields='all')",
                    _WHERE_ELECTROSTATIC_SETTINGS,
                ).refusal(found_text(self.save_fields, SAVE_ALL_FIELDS))
            )
        if self.save_fields != SAVE_ALL_FIELDS:
            validate_non_negative_int(self.save_fields, "save_fields")

    def saved_field_count(self, terminals: int) -> int:
        """``Solver.Electrostatic.Save`` for a run with ``terminals`` terminals: 0, or every terminal's field.

        Palace saves the fields of the first ``Save`` terminals in ascending ``Index``.  A count between 0 and the
        number of terminals is refused: those fields are no basis of the run's fields, and nothing reads them.

        Raises:
            ValueError: ``save_fields`` saves the fields of some terminals and not of the others.
        """
        if self.save_fields == SAVE_ALL_FIELDS:
            return terminals
        if 0 < self.save_fields < terminals:
            raise ValueError(
                Declared(
                    f"save_fields={self.save_fields} saves the fields of only the first {self.save_fields} "
                    f"of the {terminals} terminals: call set_electrostatic(save_fields='all') or "
                    "set_electrostatic(save_fields=0)",
                    _WHERE_ELECTROSTATIC_SETTINGS,
                ).refusal(
                    "a field basis needs the field of every terminal, so a partial save is refused"
                )
            )
        return self.save_fields


@dataclass(frozen=True)
class ElectrostaticConfigBuildResult:
    """Electrostatic config, its index entries and the records derived from it."""

    config: dict[str, Any]
    index_entries: list[IndexEntry]
    material_resolution: list[dict[str, Any]]
    ground_boundary_resolution: GroundResolution


@dataclass(frozen=True)
class PortConfigBuildResult:
    """A config with lumped ports (Eigenmode, Driven), its index entries and the records derived from it."""

    config: dict[str, Any]
    port_information: list[dict[str, Any]]
    index_entries: list[IndexEntry]
    material_resolution: list[dict[str, Any]]


def optional_string(value: Any) -> str | None:
    """Normalize an optional textual identifier to non-empty text or None."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


__all__ = [
    "MODEL_L0_M",
    "ConfigInput",
    "EigenmodeSettings",
    "ElectrostaticConfigBuildResult",
    "ElectrostaticSettings",
    "PortConfigBuildResult",
    "TerminalBinding",
    "optional_string",
]
