"""Solver-independent, revision-bound semantic facts.

This internal package is standard-library only.  It holds plain, already-valid facts and never imports SGB,
Palace, AEDT, native backends, or callbacks: the revision-bound snapshot (``snapshot``), the Route A
projection (``route_a``), the EPR records (``epr``), the S-parameter record every driven solver returns,
with its Touchstone writer (``s_parameters``), and the record of a Surface-EPR edge correction
(``surface_correction``).
"""

from .snapshot import (
    SemanticFactsSnapshot,
    SemanticSnapshotReference,
    canonical_sha256,
    create_snapshot,
)
from .surface_correction import (
    EdgeFactor,
    SectionConductor,
    SectionFilm,
    SurfaceEprCorrection,
    read_surface_epr_correction,
)

__all__ = [
    "EdgeFactor",
    "SectionConductor",
    "SectionFilm",
    "SemanticFactsSnapshot",
    "SemanticSnapshotReference",
    "SurfaceEprCorrection",
    "canonical_sha256",
    "create_snapshot",
    "read_surface_epr_correction",
]
