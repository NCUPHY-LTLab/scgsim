"""The primary group of every face, with the band qualifier (design brief section 14, naming rule in :mod:`.naming`).

Owns the two-pass naming of faces.  The first pass names each face from its two sides
(:func:`~scgsim.geometry.sgb.topology.routes.naming.surface_group`).  A band index is local to its band family, so
when that name would put the banded faces of two families into one group, the second pass names *every band
group of those families* again with the side of the dielectric they lie on (``...__interface__top::band=1`` and
``...__interface__bottom::band=1``).  A group that still holds two families after that is an error: two concrete
requests on one face cannot both be banded.  Both passes name a metal-air side wall on no gap edge with
``__no_gap`` (:mod:`.sidewall_edges` gives those faces).

Both passes read the sorted faces of the topology and the set of side walls on no gap edge, and nothing else, so
the final names do not depend on
hash seeds, and every consumer (the routed model, the sidecar, the inset records)
reads the final names from the one :func:`name_faces` result.  The result also names each face as it would be
named without its band, with the same qualifier: the surface a band group is a band of.
"""

from __future__ import annotations

from dataclasses import dataclass

from scgsim.geometry.exact.errors import InputError
from scgsim.geometry.sgb.topology.assembly.records import TopoFace, Topology
from scgsim.geometry.sgb.topology.routes.naming import surface_group


@dataclass(frozen=True)
class FaceNames:
    """Face id -> its final primary group, and face id -> that name without the band (``None`` for a face without
    a name; the two are equal for a face in no band)."""

    group: dict[str, str | None]
    unbanded: dict[str, str | None]


def name_faces(
    topology: Topology, emitted: frozenset[str], no_gap: frozenset[str]
) -> FaceNames:
    """The final names of every face: its primary group, and the same name without its band.

    Only faces that bound an emitted volume can share a group, so only they decide a collision.  The unit of
    qualification is the band family: when any band group of a family is shared with another family, *every*
    band group of each family involved gains the side of its dielectric, so one family never carries two
    name forms.  ``no_gap`` are the metal-air side walls on no gap edge (``sidewall_edges``), whose names gain
    ``__no_gap``; a side wall is in no band, so this qualifier never meets the band one.
    """
    faces = sorted(topology.faces.items())
    first = {fid: _name(face, no_gap, qualified=False) for fid, face in faces}
    colliding = {
        family
        for families in _band_families(faces, first, emitted).values()
        if len(families) > 1
        for family in families
    }
    qualified = {fid: _has_family(face, colliding) for fid, face in faces}
    final = {fid: _name(face, no_gap, qualified=qualified[fid]) for fid, face in faces}
    _check_one_band_family(_band_families(faces, final, emitted))
    unbanded = {
        fid: _name(face, no_gap, qualified=qualified[fid], banded=False)
        for fid, face in faces
    }
    return FaceNames(final, unbanded)


def _has_family(face: TopoFace, families: set[str]) -> bool:
    return not _is_port(face) and any(family in families for family, _ in face.bands)


def _name(
    face: TopoFace, no_gap: frozenset[str], *, qualified: bool, banded: bool = True
) -> str | None:
    return surface_group(
        face.neg_domain,
        face.pos_domain,
        face.owner,
        face.bands if banded else (),
        vertical=face.kind == "wall",
        qualified=qualified,
        no_gap=face.id in no_gap,
    )


def _band_families(
    faces: list[tuple[str, TopoFace]],
    names: dict[str, str | None],
    emitted: frozenset[str],
) -> dict[str, set[str]]:
    """Banded surface group -> the band families its emitted faces carry (a port face carries none)."""
    out: dict[str, set[str]] = {}
    for fid, face in faces:
        group = names[fid]
        if group is None or not face.bands or _is_port(face):
            continue
        if not any(
            v is not None and v in emitted for v in (face.neg_volume, face.pos_volume)
        ):
            continue
        out.setdefault(group, set()).update(family for family, _ in face.bands)
    return out


def _is_port(face: TopoFace) -> bool:
    return face.owner is not None and face.owner.kind == "port"


def _check_one_band_family(families_of: dict[str, set[str]]) -> None:
    """Fail closed when a group still holds the faces of two band families after qualifying.

    A consumer who selects one family's band by the group would select the other's faces too.  What is left
    after the qualifier is two requests on one face, whose cells carry a label of each family.
    """
    for group, families in sorted(families_of.items()):
        if len(families) > 1:
            first, second = sorted(families)[:2]
            raise InputError(
                f"physical group {group!r} would hold the faces of two band families, {first!r} and {second!r}; "
                "a band index belongs to one family, so ask for each face once in the inset requests "
                "(two requests on the same face cannot both be banded)"
            )
