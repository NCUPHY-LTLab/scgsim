"""Semantic names of surfaces and volumes: decision D5, per-Entity attribution (design brief section 14).

Owns the primary physical-group names.  Surfaces are attributed **per Entity**, so every
Entity's Surface-EPR contribution is separable; reports aggregate by interface type and
Net is used only where a backend needs electrical identity.

**A bare entity id names the object itself; a name with an interface prefix names a face between two
things.**  Gmsh's Type column already says whether a group is a volume or a surface, so no prefix
restates the dimension:

* ``<entity>`` -- a volume (also the interior of a Route C conductor Entity), or, for a Route A
  conductor sheet, the sheet itself: ``<entity>[::band=k]``, whose two sides are the metal-air and the
  metal-substrate surface of that Entity wherever a vacuum or a dielectric lies against them (it carries no
  face kind, because it is always a ``sheet``);
* ``MA::<entity>__<face kind>`` / ``MS::<entity>__<face kind>`` -- a conductor surface against vacuum
  (metal-air) or against a dielectric (metal-substrate); ``MM::<a>|<b>__<face kind>`` between two
  conductor Entities;
* ``SA::<dielectric>|<vacuum>__<face kind>``, ``AA::<a>|<b>__...``, ``SS::<a>|<b>__...`` -- interfaces
  between solution regions (substrate-air, air-air, substrate-substrate);
* ``EXT::<domain>__<face kind>`` -- the model boundary;
* ``PORT::<port sheet id>`` -- a lumped-port sheet (always one sheet, so it carries no face kind).

The interface prefixes stay because they carry the physics: they say which Surface-EPR loss parameters
apply to the face.  An entity id equal to a prefix (:data:`RESERVED_PREFIXES`), or containing ``::`` or
``__``, would make a name ambiguous, so :func:`check_entity_names` rejects it.

The interface type of a face (``MA``, ``MS`` ..., or ``SHEET`` for a Route A conductor sheet) is never
read back from a name: :func:`interface_type_of` derives it from the domains and the sheet owner.

**Face kind** (:data:`FACE_KINDS`) is part of the identity of a prefixed name, attached to the entity part
with a double underscore (``MA::D1_pad__bottom``) -- every other separator is ``::``, and ``__`` sets the
face kind apart from the single underscores common in entity ids (``D1_pad``, ``ground_0000``).  So one
primary group never mixes physically different interfaces and a consumer can filter by the ``face_kind`` field
of the sidecar without reading geometry:

* ``top`` / ``bottom`` -- a horizontal face with a conductor below / above it (the conductor's top or
  bottom); at the model boundary, the top or bottom of the domain;
* ``sidewall`` -- a vertical face (a wall);
* ``sheet`` -- a zero-thickness conductor face (Route A);
* ``interface`` -- a horizontal face between two solution regions, or two conductors.

A face inside an inset band carries ``::band=k`` (the innermost band index of its label);
band seams stop at the boundary of a port, so a port is one face and carries no band.  Names never carry
native tags and never carry a height.

**Qualifier, only on a band collision.**  A band index is local to one band family.  A conductor face is
named by its entity and side, which already identify the support; an ``interface`` support is a pair of
solution regions, and the same pair meets at several levels, so two families can end up with the same
``<base>__interface::band=k``.  Only then does every band group of each family involved (all its bands, so
one family never carries two name forms) gain the side of the dielectric its faces lie on, again with ``__``: ``SA::substrate|vacuum__interface__top::band=1`` (the dielectric is below
the face) and ``...__interface__bottom::band=1`` (it is above).  The pass is
:func:`~scgsim.geometry.sgb.topology.routes.face_names.name_faces`'s, after the first naming; the ``face_kind`` of
the group stays ``interface``.  A group that still holds two families after qualifying is an error.

**Qualifier of a metal-air side wall on no gap edge.**  The metal-air side walls of a conductor with a banded face
are two groups: those on a gap edge keep ``MA::<entity>__sidewall``, and the others gain ``__no_gap``
(``MA::ground__sidewall__no_gap``), so the edge correction of the banded face can stand for the first group alone
(:mod:`.sidewall_edges` decides which face is which).  The side walls of a conductor with no banded face stay one
group, ``MA::<entity>__sidewall``.  Whether a group lies on a gap edge is its ``sidewall_edge`` field in the
sidecar, never read from the name.

Surface-EPR rows keep the prefixed form for a sheet: its group ``pad::band=1`` carries the row
``MA::pad__sheet::band=1`` when a face of the group has vacuum on some side, and ``MS::pad__sheet::band=1``
when a face has a dielectric on some side (see :func:`sheet_row_id` and :func:`sheet_face_sides`).  A sheet
with vacuum on both sides has no ``MS`` row.
"""

from __future__ import annotations

from collections.abc import Iterable

from scgsim.geometry.exact.errors import InputError
from scgsim.geometry.sgb.records.interfaces import (
    SHEET,
    interface_type_of,
    ordered_pair,
)
from scgsim.geometry.sgb.records.labels import Domain, SheetOwner
from scgsim.refusal import internal

RESERVED_PREFIXES = ("MA", "MS", "MM", "SA", "AA", "SS", "EXT", "PORT")
"""The interface prefixes of a prefixed group name; no entity id may equal one of them."""
FACE_KINDS = ("top", "bottom", "sidewall", "sheet", "interface")
"""The face kinds a primary surface group name can carry (a port face is ``port`` and is not in a name)."""
FACE_KIND_SEPARATOR = "__"
"""Attaches the face kind (and a qualifier) to the entity part of a name; an entity id may not contain it."""
NO_GAP_QUALIFIER = "no_gap"
"""The qualifier of the group of a conductor's metal-air side walls on no gap edge."""


def surface_group(  # noqa: PLR0913 - the two sides, the owner, the bands, the orientation and the two qualifiers
    neg: Domain | None,
    pos: Domain | None,
    owner: SheetOwner | None,
    bands: tuple[tuple[str, int], ...] = (),
    *,
    vertical: bool = False,
    qualified: bool = False,
    no_gap: bool = False,
) -> str | None:
    """The single primary physical-group name of a face from the domains on its two sides.

    ``vertical`` says the face is a wall (``sidewall``); otherwise it is horizontal.  ``qualified`` adds
    :func:`interface_side` to the name of an ``interface`` face: the second naming of a band group that two
    band families would share.  ``no_gap`` adds ``__no_gap`` to the name of a ``sidewall`` face: a metal-air
    side wall on no gap edge of a conductor with a banded face (see the module docstring).
    """
    named = _prefix_and_entity(neg, pos, owner)
    if named is None:
        return None
    prefix, entity = named
    if prefix == "PORT":
        return port_group(entity)
    if prefix == SHEET:
        return _banded(entity, bands)  # the entity id; its face kind is always sheet
    kind = face_kind(neg, pos, owner, vertical=vertical)
    name = f"{prefix}::{entity}{FACE_KIND_SEPARATOR}{kind}"
    if qualified and kind == "interface":
        name = f"{name}{FACE_KIND_SEPARATOR}{interface_side(neg, pos)}"
    if no_gap and kind == "sidewall":
        name = f"{name}{FACE_KIND_SEPARATOR}{NO_GAP_QUALIFIER}"
    return _banded(name, bands)


def port_group(port_sheet_id: str) -> str:
    """The primary group of a lumped-port sheet: ``PORT::<port sheet id>`` (one sheet: no face kind, no band)."""
    return f"PORT::{port_sheet_id}"


def interface_side(neg: Domain | None, pos: Domain | None) -> str:
    """Which side of the first-named region of an interface face the face lies on: ``top`` or ``bottom``.

    ``top`` when that region (the dielectric of an ``SA`` face) is below the face, so the face is its top;
    ``bottom`` when it is above.  Both domains must exist.
    """
    if neg is None or pos is None:
        raise ValueError(internal("an interface face has a domain on each side"))
    first, _ = ordered_pair(neg, pos)
    return "top" if first == neg else "bottom"


def _banded(name: str, bands: tuple[tuple[str, int], ...]) -> str:
    return f"{name}::band={bands[0][1]}" if bands else name


def face_kind(
    neg: Domain | None,
    pos: Domain | None,
    owner: SheetOwner | None,
    *,
    vertical: bool = False,
) -> str:
    """The face kind of a face (see the module docstring): ``top``, ``bottom``, ``sidewall``, ``sheet``, ``interface`` or ``port``."""
    if owner is not None:
        return "port" if owner.kind == "port" else "sheet"
    if vertical:
        return "sidewall"
    if neg is None:
        return "bottom"  # the lowest face of the domain above it
    if pos is None:
        return "top"
    conductors = [d for d in (neg, pos) if d.kind == "conductor"]
    if len(conductors) == 1:
        return "top" if neg.kind == "conductor" else "bottom"
    return "interface"


def _prefix_and_entity(
    neg: Domain | None, pos: Domain | None, owner: SheetOwner | None
) -> tuple[str, str] | None:
    """The interface type of a face and the entity part of its name (``("MA", "D1_pad")``), or ``None`` for no name.

    A Route A conductor sheet is ``("SHEET", <entity>)`` and a port ``("PORT", <port sheet id>)``; an interface
    between two regions names both, in :func:`~scgsim.geometry.sgb.records.interfaces.ordered_pair` order.
    """
    interface = interface_type_of(neg, pos, owner)
    if interface is None:
        return None
    if owner is not None:
        return interface, owner.name
    sides = [domain for domain in (neg, pos) if domain is not None]
    if len(sides) == 1:
        return interface, sides[0].name
    a, b = sides
    if interface in ("MA", "MS"):
        return interface, (a if a.kind == "conductor" else b).name
    first, second = ordered_pair(a, b)
    return interface, f"{first.name}|{second.name}"


def volume_group(domain: Domain) -> str:
    """The primary group of a volume: the entity id itself."""
    return domain.name


def sheet_row_id(row_type: str, entity: str, band: int | None) -> str:
    """The Surface-EPR row of a Route A sheet: ``MA::<entity>__sheet[::band=k]`` or the ``MS`` one."""
    row = f"{row_type}::{entity}{FACE_KIND_SEPARATOR}sheet"
    return row if band is None else f"{row}::band={band}"


def check_entity_names(entity_ids: Iterable[str]) -> None:
    """Fail closed on an entity id that would make a group name ambiguous.

    A bare entity id names the object itself and a prefixed name a face, so an id equal to an
    interface prefix, or one containing the ``::`` separator or the ``__`` that attaches a face kind,
    is rejected.
    """
    for entity_id in sorted(set(entity_ids)):
        if entity_id in RESERVED_PREFIXES:
            raise InputError(
                f"entity id {entity_id!r} is an interface prefix ({', '.join(RESERVED_PREFIXES)}), "
                "so its physical-group name would be ambiguous; rename the entity"
            )
        if "::" in entity_id:
            raise InputError(
                f"entity id {entity_id!r} contains '::', the separator of physical-group names; "
                "rename the entity"
            )
        if FACE_KIND_SEPARATOR in entity_id:
            raise InputError(
                f"entity id {entity_id!r} contains '{FACE_KIND_SEPARATOR}', which attaches the face kind "
                "to the entity in a physical-group name (MA::D1_pad__bottom); use single underscores "
                "(D1_pad) and rename the entity"
            )


def net_of_surface(
    neg: Domain | None, pos: Domain | None, owner: SheetOwner | None
) -> str | None:
    """The Net whose *exposed conductor surface* a face is (sheets, and conductor-to-non-conductor faces)."""
    if owner is not None:
        return owner.net if owner.kind == "conductor" else None
    if neg is None or pos is None:
        return None
    conductors = [d for d in (neg, pos) if d.kind == "conductor"]
    return conductors[0].net if len(conductors) == 1 else None


def banded_rows(  # noqa: PLR0913 - the group's two names, its type and Entity, the band and the sheet sides
    group: str,
    unbanded_group: str,
    interface: str,
    entity: str,
    band: int | None,
    sheet_sides: dict[str, str] | None = None,
) -> dict[str, str]:
    """The Surface-EPR rows a banded group carries, each with the surface it is a band of, from facts the caller
    already has (never from the name).

    ``unbanded_group`` is the group's name as its faces would be named without their band.  A Route A sheet
    group carries the ``MA`` and ``MS`` rows of its Entity that ``sheet_sides`` (the :func:`sheet_face_sides`
    of one of its faces) names, bands of ``MA::<entity>__sheet`` and ``MS::<entity>__sheet``; every other banded
    group carries its own name as its row, a band of ``unbanded_group``; a port carries none.
    """
    if band is None or interface == "PORT":
        return {}
    if interface == SHEET:
        return {
            sheet_row_id(row_type, entity, band): sheet_row_id(row_type, entity, None)
            for row_type in sheet_sides or ()
        }
    return {group: unbanded_group}
