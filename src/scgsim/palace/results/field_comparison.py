"""Two fields aligned at one sampling: each scaled to 1 J, its phase made real, then sampled on its own grid.

``compare_fields(reference, candidate, sampling)`` puts two ``FieldMap``s, such as the Electrostatic field of a
mode's terminal voltages and that mode's Eigenmode field, on one footing, and returns their values at the same
points with a manifest of how.  It computes no metric and applies no threshold: what the aligned values say is
the reader's to judge.  Each field is aligned the same way, on its own grid, with no field moved between grids:

1. **Normalization** (``"electric_energy"``): the field is scaled to 1 J of model electric energy, ½ ∫ ε |E|²
   over the solution volumes, integrated exactly over its own cells (``FieldMap.energy_j``).  The energy of a
   lumped element is in neither.
2. **Phase** (``"max_real"``): the field is rotated by e^(−iφ), φ = ½ arg ∫ ε E · E dV (no conjugate), which
   makes ∫ ε E · E real and positive, so the rotated field is as nearly real as one phase makes it.  φ depends
   on the field alone, not on the mesh's numbering nor on Palace's own phase (its ``NormalizePhase``), which is
   never used; a real field has φ = 0.  What no rotation removes is recorded as the residual imaginary energy
   share, ∫ ε |Im E|² / ∫ ε |E|² after the rotation.
3. **Sign**: φ is fixed only up to π, so the candidate's sign is chosen to make its ε-weighted overlap with the
   reference positive: Σ ε Re(E_ref · conj(E_cand)) over the sampling's points that lie inside one cell of both
   grids, with ε the reference's permittivity at the point.

The aligned samples are each field's samples times its scale, e^(−iφ) and, for the candidate, its sign.  The
manifest (``COMPARISON_SCHEMA``) records both runs and field manifests, the voltages or mode, the sampling and
its digest, every number of the alignment and the versions that computed it.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from scgsim.palace.mesh.source import scgsim_version
from scgsim.palace.results.field_map import FieldMap
from scgsim.palace.results.field_sampling import FieldSamples, FieldSampling
from scgsim.refusal import Declared, found_text

COMPARISON_SCHEMA = "scgsim.palace.field-comparison.v1"
"""The schema of a comparison's manifest."""

NORMALIZATIONS = ("electric_energy",)
"""How a field is scaled: ``electric_energy``, to 1 J of model electric energy."""

PHASES = ("max_real",)
"""How a field's phase is set: ``max_real``, rotated by e^(−iφ), φ = ½ arg ∫ ε E · E dV."""

POINT_EVALUATION = (
    "each field's own Lagrange interpolant on Palace's cells, evaluated by SCGSim (scgsim.palace.results."
    "tetra_cells); points on a face shared by cells take no value"
)
"""How the samples were evaluated, as the manifest states it."""

_CALL = "the call to compare_fields"


@dataclass(frozen=True, eq=False)
class FieldComparison:
    """Two fields' aligned values at one sampling, and the manifest of how they were aligned.

    ``reference`` and ``candidate`` are ``FieldSamples`` of the same sampling, each field scaled to 1 J, rotated
    and, for the candidate, signed as ``alignment`` records; NaN where a point is not inside one cell of that
    field's grid.  ``manifest`` is JSON: both runs and field manifests, the voltages or mode, the sampling and its
    digest, the alignment and the versions.
    """

    reference: FieldSamples
    candidate: FieldSamples
    manifest: Mapping[str, Any]

    @property
    def sampling(self) -> FieldSampling:
        """The sampling both fields were sampled at."""
        return self.reference.sampling

    @property
    def alignment(self) -> Mapping[str, Any]:
        """Each field's energy, scale, phase and residual imaginary energy share, the candidate's sign, the overlap."""
        return self.manifest["alignment"]


@dataclass(frozen=True)
class _Alignment:
    """How one field is aligned: its energy, its scale to 1 J, its phase and what imaginary energy remains."""

    electric_energy_j: float
    scale: float
    phase_rad: float
    residual_imaginary_energy_share: float

    @property
    def factor(self) -> complex | float:
        """What the field is multiplied by: its scale times e^(−iφ), real when φ is 0."""
        if self.phase_rad == 0.0:
            return self.scale
        return self.scale * cmath.exp(-1j * self.phase_rad)

    def record(self, sign: int) -> dict[str, Any]:
        """The alignment as the manifest records it, with the field's sign."""
        return {
            "electric_energy_j": self.electric_energy_j,
            "scale": self.scale,
            "phase_rad": self.phase_rad,
            "residual_imaginary_energy_share": self.residual_imaginary_energy_share,
            "sign": sign,
        }


def compare_fields(
    reference: FieldMap,
    candidate: FieldMap,
    sampling: FieldSampling,
    *,
    normalization: str = "electric_energy",
    phase: str = "max_real",
) -> FieldComparison:
    """``reference`` and ``candidate`` at the points of ``sampling``, each scaled to 1 J and phase-aligned.

    See the module for the alignment.  Each field is sampled on its own grid (``FieldMap.sample``); a point on a
    face shared by cells, or outside a grid, has no value in that field.

    Raises:
        TypeError: a field is not a ``FieldMap`` or ``sampling`` is not a ``FieldSampling``.
        ValueError: ``normalization`` or ``phase`` is not one SCGSim offers; a field has no electric energy to
            scale; or no point of ``sampling`` lies inside one cell of both grids, so no sign can be chosen.
    """
    _check_request(reference, candidate, sampling, normalization, phase)
    reference_alignment = _aligned(reference, "reference")
    candidate_alignment = _aligned(candidate, "candidate")
    reference_samples = _scaled(reference.sample(sampling), reference_alignment.factor)
    candidate_samples = _scaled(candidate.sample(sampling), candidate_alignment.factor)
    overlap, common = _overlap(
        reference_samples, candidate_samples, reference.permittivity_f_per_m
    )
    sign = -1 if overlap < 0.0 else 1
    candidate_samples = _scaled(candidate_samples, sign)
    manifest = {
        "schema": COMPARISON_SCHEMA,
        "reference": reference.source(),
        "candidate": candidate.source(),
        "sampling": sampling.record(),
        "alignment": {
            "normalization": normalization,
            "phase": phase,
            "reference": reference_alignment.record(1),
            "candidate": candidate_alignment.record(sign),
            "sign_overlap": overlap,
            "samples_inside_both": common,
        },
        "samples": {
            "reference": _status_counts(reference_samples),
            "candidate": _status_counts(candidate_samples),
        },
        "point_evaluation": POINT_EVALUATION,
        "versions": {"scgsim": scgsim_version(), "numpy": np.__version__},
    }
    return FieldComparison(
        reference=reference_samples, candidate=candidate_samples, manifest=manifest
    )


def _check_request(
    reference: object,
    candidate: object,
    sampling: object,
    normalization: str,
    phase: str,
) -> None:
    """Refuse fields, a sampling or options this comparison does not take."""
    for name, value, kind in (
        ("reference", reference, FieldMap),
        ("candidate", candidate, FieldMap),
        ("sampling", sampling, FieldSampling),
    ):
        if not isinstance(value, kind):
            raise TypeError(
                Declared(name, _CALL).refusal(
                    f"must be a {kind.__name__}; {found_text(type(value).__name__)}"
                )
            )
    if normalization not in NORMALIZATIONS or phase not in PHASES:
        raise ValueError(
            Declared("normalization and phase", _CALL).refusal(
                found_text((normalization, phase), (NORMALIZATIONS[0], PHASES[0]))
            )
        )


def _aligned(field: FieldMap, role: str) -> _Alignment:
    """The scale to 1 J and the phase of ``field``, from integrals over its own cells.

    Raises:
        ValueError: the field has no electric energy, so no scale makes it 1 J.
    """
    energy = field.energy_j()
    if not energy > 0.0 or not math.isfinite(energy):
        raise ValueError(
            Declared(f"the {role} field", _CALL).refusal(
                f"must have a positive electric energy to be scaled to 1 J; {found_text(energy)}"
            )
        )
    values = field.electric_field_v_per_m
    phase, residual = 0.0, 0.0
    if np.iscomplexobj(values):
        # ∫ ε E · E without the conjugate turns by 2θ when E turns by θ: half its angle is the field's phase.
        phase = 0.5 * cmath.phase(field.integral(values, np.conj(values)))
        imaginary = np.imag(values * cmath.exp(-1j * phase))
        residual = float(np.real(field.integral(imaginary, imaginary))) / (2.0 * energy)
    return _Alignment(
        electric_energy_j=energy,
        scale=math.sqrt(1.0 / energy),
        phase_rad=phase,
        residual_imaginary_energy_share=residual,
    )


def _scaled(samples: FieldSamples, factor: complex | float) -> FieldSamples:
    """``samples`` with every value times ``factor``."""
    return replace(
        samples, electric_field_v_per_m=samples.electric_field_v_per_m * factor
    )


def _overlap(
    reference: FieldSamples,
    candidate: FieldSamples,
    permittivity_f_per_m: Mapping[int, float],
) -> tuple[float, int]:
    """Σ ε Re(E_ref · conj(E_cand)) over the points inside one cell of both grids, and how many there are.

    Raises:
        ValueError: no point lies inside one cell of both grids.
    """
    common = reference.inside & candidate.inside
    if not np.any(common):
        raise ValueError(
            Declared("the sampling", _CALL).refusal(
                f"must have a point inside one cell of both fields' grids, so the candidate's sign can be "
                f"chosen; of its {len(common)} points the reference has {int(reference.inside.sum())} and the "
                f"candidate {int(candidate.inside.sum())} inside, none in both"
            )
        )
    epsilon = np.array(
        [permittivity_f_per_m[int(item)] for item in reference.attribute[common]]
    )
    products = np.sum(
        reference.electric_field_v_per_m[common]
        * np.conj(candidate.electric_field_v_per_m[common]),
        axis=1,
    )
    return float(np.sum(epsilon * np.real(products))), int(common.sum())


def _status_counts(samples: FieldSamples) -> dict[str, int]:
    """How many points of ``samples`` are inside one cell, on a shared face, or outside."""
    return {
        status: int(np.sum(samples.status == status))
        for status in ("inside", "shared", "outside")
    }
