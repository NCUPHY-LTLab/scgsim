"""Typed requests that add cut families to a model (design brief section 5).

Owns the public vocabulary for asking SGB to partition a surface: *which* surface (a support selection by
entity and face, or by the two solution regions an interface lies between) and *how* (margins in
micrometres).  A request is plain data; ``generate`` turns it into a
``CurveFamilyRecord`` before the arrangements are built.  Nothing here refers to a solver: the bands are
geometry, and each is its own primary physical group (``MA::<entity>__<face kind>::band=k`` and so on), so a backend
integrates a plain surface integral over the union of the band groups it needs.

Inset margins
-------------
``InsetRequest(request_id, support, margins_um)`` asks for the bands ``B_0 .. B_K`` of one support face, or of every
face of a Surface-EPR type.  There are two forms of support, and they serve different uses.

*Concrete* supports name one face.  Use them to band chosen faces only (one pad's top, one gap):

* ``ConductorSurface(entity_id, side)`` -- a face of one conductor Entity.  ``side="sheet"`` is the face
  of a sheet conductor (a Route A sheet: one face whose metal-air and metal-substrate rows follow its
  neighbours, group ``<entity>[::band=k]``, interface type ``SHEET``); ``"top"`` and ``"bottom"`` are the faces at the
  upper and lower Z of a finite conductor (groups ``MA::<entity>__<face kind>[::band=k]`` against vacuum
  and ``MS::<entity>__<face kind>[::band=k]`` against a dielectric).  Sidewall bands are not part of version 1.
* ``SolutionInterface(first_entity_id, second_entity_id)`` -- the interface between two solution regions
  where no conductor lies (the gap between a pad and its ground, ``SA::<a>|<b>__interface[::band=k]``).  ``z_um``
  picks the level when the pair meets at several.

A concrete request is exact: it fails closed on a face that is not there, has no gap edge or whose
representation does not fit.

*Type-level* support names no face.  ``InterfaceSurfaces(interface_type)`` asks for "every face of this
Surface-EPR type" (``"MA"``, ``"MS"`` or ``"SA"``) and SGB finds the faces itself, from the same labels and
interface-type rules that give the sidecar its ``surface_epr_row`` table:

* ``"MA"`` / ``"MS"`` -- the sheet of a Route A conductor that has a row of that type (a sheet with vacuum on
  one side and a dielectric on the other carries both), and the top and bottom faces of a finite conductor that
  have a cell of that type.  Sidewalls are never banded.
* ``"SA"`` -- each solution interface between a dielectric and a vacuum, on each level where it lies.

``face_kinds`` narrows the faces to some of ``"sheet"``, ``"top"``, ``"bottom"`` and ``"interface"``;
``exclude_entity_ids`` leaves out the faces of the named entities (a conductor face by its entity, a solution
interface when either side is that entity), so concrete requests for those entities never meet the type-level one.
A face with no gap edge is skipped and recorded in the sidecar, never an error.  Each face becomes one family with the
id ``<request id>::<entity>::<side>`` (``<request id>::<first>|<second>::z=<z>`` for an interface); a face that several
requests land on is one family, so they must ask the same margins on the model grid (``bands.inset_plan``).

``margins_um`` are strictly increasing positive lengths on the model grid (``lattice_margins`` checks them and
gives them in grid units).  ``interface`` optionally
states the interface type the face is expected to have (``"MA"``, ``"MS"``, ``"SA"``, ``"SHEET"`` ...);
the build fails if the selected face has no cell of that type.

Distance origins.  A band is the set of points of the support face whose distance to the *distance origins* lies
between two margins; farther than the last margin is the last band.  The origins are the *gap edges*: a gap edge
is a part of a conductor footprint's boundary with an exposed dielectric surface (an SA or SS interface) on its
other side, in the plane the conductor is attached to (its sheet plane, or the face of a finite body that lies on
a dielectric: the bottom on an upright die, the top on a flipped one), with lumped ports ignored.  The
Surface-EPR correction factor of a band comes from the metal-gap-metal cross-section, so an edge with no gap
before it is no origin: a conductor edge on the die or substrate outer edge or the model boundary, an edge
shared with another conductor, an edge facing only vacuum.  The die outer edge, other bands and seams therefore
never move a band, and no port does but a lumped sheet.  The die outer edge is a dicing line: a gap edge that runs
straight onto it is measured as if its conductor continued past it, so its bands run straight to the die edge.

A lumped sheet (a port sheet that carries a lumped element of the plan: a port, an R, L and C or an open circuit)
is the one other origin, of an exposed-dielectric face only (SA or SS, #359, #361).  A lumped element that the
solver realizes holds the field on the sheet uniform, so the field beside the sheet's edges concentrates, and grows
as the mesh is refined, as beside a metal edge.  An element left open does not, and its sheet is measured from all
the same, so that the bands of one plan are the same with and without its value (#459).  The edges of the sheet's rectangle whose other side is exposed dielectric (its two long
edges) are origins of the face beside them, whose bands the edge correction then treats like those of the metal
edges, with the same factor (the Human's choice on #359).  The sheet itself lies in no interface and in no band:
the face has it as a hole.  A conductor face is not measured from it, so the metal bands do not move.  A port
sheet that carries no element of the plan is no origin.

Ports cut no band: a band seam stops at the boundary of a lumped port on the support's level, so the port is one
face (a rectangular port stays one rectangle) and a band's geometry outside a port that is not a lumped sheet is
what it would be without it.  Only the cuts that must exist split a port: a material or entity boundary, a host
overlap or a junction partition.  A conductor face is measured from the gap edges of its footprint (the top and
bottom faces of a finite body have the same footprint); a solution interface from the gap edges and lumped-sheet
edges on its own boundary.  A support with no gap edge is an ``InputError``.
"""

from __future__ import annotations

from dataclasses import dataclass

from scgsim.geometry.exact.errors import InputError
from scgsim.geometry.exact.grid import Grid
from scgsim.geometry.models.band_faces import ConductorSide


@dataclass(frozen=True)
class ConductorSurface:
    """A face of one conductor Entity: its sheet, or the top or bottom face of its finite body."""

    entity_id: str
    side: ConductorSide


@dataclass(frozen=True)
class SolutionInterface:
    """The interface between two solution regions, where no conductor lies (an SA, AA or SS surface)."""

    first_entity_id: str
    second_entity_id: str
    z_um: float | None = None


@dataclass(frozen=True)
class InterfaceSurfaces:
    """Every face of one Surface-EPR type (``MA``, ``MS`` or ``SA``), found by SGB.

    ``face_kinds`` keeps only those kinds of face (``None``: every bandable kind) and ``exclude_entity_ids`` drops the
    faces of the named entities.
    """

    interface_type: str
    face_kinds: tuple[str, ...] | None = None
    exclude_entity_ids: tuple[str, ...] = ()


ConcreteSupport = ConductorSurface | SolutionInterface
"""A support that names one face."""


@dataclass(frozen=True)
class InsetRequest:
    """Bands of one support face (or of every face of a type) at the given margins."""

    request_id: str  # the family id of a face; also the lineage prefix ``<request id>/ring<r>/edge<k>``
    support: ConductorSurface | SolutionInterface | InterfaceSurfaces
    margins_um: tuple[float, ...]
    interface: str | None = (
        None  # expected interface type of the face, checked against its labels (a concrete support only)
    )


def lattice_margins(request: InsetRequest, grid: Grid) -> tuple[int, ...]:
    """The margins of a request as positive, strictly increasing multiples of the model grid (grid units)."""
    if not request.margins_um:
        raise InputError(
            f"inset request {request.request_id!r} needs at least one margin; give it margins_um"
        )
    margins: list[int] = []
    for value in request.margins_um:
        units = grid.lattice_units(value)
        if units is None or units <= 0:
            raise InputError(
                f"inset request {request.request_id!r}: margin {value} um is not a positive multiple of "
                f"the {grid.size_um} um model grid"
            )
        margins.append(units)
    if any(b <= a for a, b in zip(margins, margins[1:], strict=False)):
        raise InputError(
            f"inset request {request.request_id!r}: margins must be strictly increasing, "
            f"not {list(request.margins_um)} um; list them from the innermost out"
        )
    return tuple(margins)
