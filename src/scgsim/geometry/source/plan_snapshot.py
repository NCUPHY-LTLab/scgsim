"""The detached snapshot ``GeometryPlan.prepare()`` returns, which every backend reads its geometry and facts from.

The snapshot holds the GDS the plan wrote, the stack and normalized input built from it, the source identity, and
the plan's facts that do not depend on the solver: its Surface-EPR specs, its lumped elements resolved on the
layout, and its Surface-EPR correction record sealed with the facts of its conductors.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from scgsim.geometry.models.input import GeometryBuildInput
from scgsim.geometry.source.lumped_elements import LumpedElementRecord
from scgsim.refusal import internal
from scgsim.semantics.surface_correction_seal import SealedSurfaceCorrection


@dataclass(frozen=True)
class GeometryPlanSnapshot:
    """One detached GDS, stack, normalized input, and source-identity pair, with the plan's solver-independent facts.

    ``GeometryPlan.prepare()`` builds it: the stack and the normalized input name
    ``gds_sha256``, the digest of ``gds_bytes``, because prepare() wrote all three
    from the one GDS it hashed.  ``surface_epr_specs`` are the specs
    ``GeometryPlan.set_surface_epr`` was given, normalized against the stack's materials, or
    None when the plan has none; ``lumped_elements`` are the elements of
    ``GeometryPlan.set_lumped_elements``, resolved on the layout's port sheets;
    ``surface_epr_correction`` is the record of ``GeometryPlan.set_surface_epr_correction`` sealed with the
    facts of the plan's conductors, or None when the plan has none.
    """

    _geometry_input: GeometryBuildInput
    _stack_json: str
    gds_bytes: bytes
    gds_sha256: str
    _source_occurrences: tuple[Mapping[str, Any], ...]
    _surface_epr_specs: Mapping[str, Mapping[str, Any]] | None = None
    lumped_elements: tuple[LumpedElementRecord, ...] = ()
    surface_epr_correction: SealedSurfaceCorrection | None = None

    def __post_init__(self) -> None:
        if not isinstance(self._geometry_input, GeometryBuildInput):
            raise TypeError(
                internal(
                    "a GeometryPlanSnapshot was built without a GeometryBuildInput"
                )
            )
        object.__setattr__(self, "_geometry_input", copy.deepcopy(self._geometry_input))
        object.__setattr__(
            self, "_source_occurrences", copy.deepcopy(self._source_occurrences)
        )
        object.__setattr__(
            self, "_surface_epr_specs", copy.deepcopy(self._surface_epr_specs)
        )

    @property
    def geometry_input(self) -> GeometryBuildInput:
        """Return a detached normalized input record."""
        return copy.deepcopy(self._geometry_input)

    @property
    def stack(self) -> dict[str, Any]:
        """Return a detached copy of the stack JSON."""
        return json.loads(self._stack_json)

    @property
    def source_occurrences(self) -> tuple[Mapping[str, Any], ...]:
        """Return detached occurrence identity and transform records."""
        return copy.deepcopy(self._source_occurrences)

    @property
    def surface_epr_specs(self) -> dict[str, dict[str, Any]] | None:
        """Return a detached copy of the normalized Surface-EPR specs by interface type, or None."""
        return copy.deepcopy(
            cast("dict[str, dict[str, Any]] | None", self._surface_epr_specs)
        )
