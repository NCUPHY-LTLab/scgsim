"""Which metal-air side walls of a conductor lie on a gap edge, for its two side-wall groups (#336).

A gap edge is a part of a conductor footprint's boundary that Surface-EPR bands are measured from: a distance origin
of a band family's support region (``bands.supports``).  The edge correction of a banded face stands for the side
walls along those edges and for no other, so routing writes a conductor's metal-air side walls as two groups: the
faces on a gap edge keep ``MA::<entity>__sidewall``, and the others -- the conductor's edge on the die edge with
vacuum beyond it, an edge that faces only vacuum -- go to ``MA::<entity>__sidewall__no_gap``
(``naming.surface_group``).

A side wall stands on its conductor's outline: its horizontal edges lie on the outline's source curves.  It lies on
a gap edge when one of them lies on a source curve that a distance origin lies on.  SGB knows a conductor's gap edges
only where it measured them, that is when a face of the conductor is banded; the side walls of every other conductor
stay one group, which says nothing of gap edges.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from scgsim.geometry.sgb.arrangement.derivation.labelled import LabelledArrangements
from scgsim.geometry.sgb.arrangement.derivation.lineage import CarrierLineage
from scgsim.geometry.sgb.bands.requests import ConductorSurface
from scgsim.geometry.sgb.bands.supports import ResolvedSupport
from scgsim.geometry.sgb.records.interfaces import interface_type_of
from scgsim.geometry.sgb.records.support import SupportRegion
from scgsim.geometry.sgb.topology.assembly.records import TopoFace, Topology

GAP = "gap"
"""A metal-air side wall on a gap edge."""

NO_GAP = "no_gap"
"""A metal-air side wall, of a conductor whose gap edges SGB measured, on no gap edge."""


def sidewall_edges(
    topology: Topology,
    labelled: LabelledArrangements,
    supports: Sequence[ResolvedSupport],
) -> dict[str, str]:
    """``GAP`` or ``NO_GAP`` for each metal-air side wall of a conductor with a banded face, by face id.

    ``supports`` are the band families of the model (``InsetPlan.supports``), each with the face it bands and that
    face's support region.
    """
    measured = {
        support.request.support.entity_id
        for support in supports
        if isinstance(support.request.support, ConductorSurface)
    }
    if not measured:
        return {}
    lineage = CarrierLineage.of(labelled)
    gap_curves = {
        curve
        for support in supports
        for ring, index in _origins(support.region)
        for curve in source_curves_along(support.region, lineage, ring, index)
    }
    return {
        face_id: GAP if _wall_curves(topology, lineage, face) & gap_curves else NO_GAP
        for face_id, face in sorted(topology.faces.items())
        if _metal_air_wall_of(face) in measured
    }


def is_origin(region: SupportRegion, ring: int, index: int) -> bool:
    """Whether primitive ``index`` of ring ``ring`` of a support region is a distance origin (a gap edge)."""
    # An empty mask means every primitive is an origin.
    return region.origin_mask[ring][index] if region.origin_mask else True


def source_curves_along(
    region: SupportRegion, lineage: CarrierLineage, ring: int, index: int
) -> list[str]:
    """The source curves primitive ``index`` of ring ``ring`` of a support region lies on, each once, in order.

    A primitive lies on source carriers; a witness chord of a source arc is that arc's curve.
    """
    carriers = region.sources[ring][index] if region.sources else ()
    return list(dict.fromkeys(lineage.source_curve(carrier) for carrier in carriers))


def _origins(region: SupportRegion) -> Iterator[tuple[int, int]]:
    """The ring and index of every primitive of a support region that is a distance origin."""
    for ring, primitives in enumerate(region.rings):
        for index in range(len(primitives)):
            if is_origin(region, ring, index):
                yield ring, index


def _metal_air_wall_of(face: TopoFace) -> str | None:
    """The conductor Entity a metal-air side wall belongs to, or None for any other face."""
    if face.kind != "wall" or face.owner is not None:
        return None
    if interface_type_of(face.neg_domain, face.pos_domain, None) != "MA":
        return None
    return next(
        domain.name
        for domain in (face.neg_domain, face.pos_domain)
        if domain is not None and domain.kind == "conductor"
    )


def _wall_curves(
    topology: Topology, lineage: CarrierLineage, face: TopoFace
) -> set[str]:
    """The source curves a side wall's horizontal edges lie on, through their source carriers."""
    curves: set[str] = set()
    for loop in face.loops:
        for edge_id, _ in loop:
            edge = topology.edges[edge_id]
            if edge.kind == "vertical":
                continue
            for carrier in topology.lineage.get(edge_id) or edge.sources:
                found = lineage.lineage(carrier)
                if found is not None and found.kind == "polygon_edge":
                    curves.add(lineage.source_curve(carrier))
    return curves
