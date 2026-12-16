"""Build Palace's group dict from the SGB sidecar alone, with every group lowered to solver attributes.

The rules are those of ``zh-TW/docs/contribute/sgb-design/consumer-contract.qmd#palace-groups``.  The dict has
four keys, each a mapping from a name to a JSON-serialisable record:

``volumes``
    the ``dim == 3`` groups (vacuum and dielectric), by group name;
``boundary_surfaces``
    the ``dim == 2`` groups except ports: conductor surfaces and ``SA`` / ``MM`` / ``SS`` / ``AA``
    interfaces (``source == "volume_interface"``) and the ``EXT`` outer boundary
    (``source == "domain_boundary"``).  ``surface_epr`` is true when the group carries a Surface-EPR row, and
    ``rows`` holds those rows.  A row on a band names its band family and carries the family's ``margins_um``,
    ``margins_grid`` (the same margins in model-grid units, the identity a margin is looked up by), ``grid_um``
    and ``family_bands`` (band index to groups), read from the sidecar's ``band_family`` table;
``pec_surfaces``
    the groups of interface type ``MA``, ``MS`` or ``SHEET`` that have a Net: the conductor surfaces;
``port_surfaces``
    ``P<port_index>`` for each lumped port, joined to its ``PORT::`` group.

Every record carries ``attributes`` (the solver attributes of the group, see :mod:`.attributes`) and ``tags``
(the native entity tags the group covers: the tags of the faces or volumes that name the group, in id order,
from the contract's views).  A record keeps nothing of the old compiler records (role,
representation, provenance, equipotential id): the route policy is recorded once in the mesh manifest, and
electrical identity is the Net.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from scgsim.contracts.sgb_sidecar import SIDECAR_SCHEMA, Sidecar, views
from scgsim.refusal import internal

from .attributes import SurfacePart, lower_surface_group

CONDUCTOR_INTERFACE_TYPES = ("MA", "MS", "SHEET")
SOLUTION_KINDS = ("vacuum", "dielectric")

Groups = Mapping[str, Mapping[str, Mapping[str, Any]]]


def groups_from_sidecar(sidecar: Sidecar) -> Groups:
    """The group dict of one ``scgsim.sgb.sidecar.v10`` sidecar the shared reader accepted, with attributes assigned.

    Attributes are numbered per dimension from 1 in sorted group-name order (the parts of a split group in
    signature order), the numbering SGB itself uses for physical tags.
    """
    if sidecar.get("schema") != SIDECAR_SCHEMA:
        raise ValueError(
            internal(
                f"Palace reads sidecar schema {SIDECAR_SCHEMA!r}, got {sidecar.get('schema')!r}"
            )
        )
    members = _Members(views.group_members(sidecar), views.TagIndex.of(sidecar))
    volumes = _volume_groups(sidecar["group"], members)
    surfaces, ports = _surface_groups(sidecar, members)
    boundary_surfaces = {
        name: record for name, record in surfaces.items() if name not in ports
    }
    pec_surfaces = {
        name: _pec_record(record)
        for name, record in boundary_surfaces.items()
        if record["interface_type"] in CONDUCTOR_INTERFACE_TYPES
        and record["net"] is not None
    }
    port_surfaces = _port_records(sidecar, surfaces)
    return {
        "volumes": volumes,
        "boundary_surfaces": boundary_surfaces,
        "pec_surfaces": pec_surfaces,
        "port_surfaces": port_surfaces,
    }


class _Members:
    """The members of each group by planned id, and their native tags."""

    def __init__(self, ids: dict[str, list[str]], index: views.TagIndex) -> None:
        self.ids = ids
        self.index = index

    def tags(self, name: str, dimension: int) -> list[int]:
        """The native tags of the members of group ``name``, in member order."""
        return self.index.tags_of(dimension, self.ids[name])


def _volume_groups(
    physical: Mapping[str, Any], members: _Members
) -> dict[str, dict[str, Any]]:
    volumes: dict[str, dict[str, Any]] = {}
    for attribute, name in enumerate(
        sorted(n for n, g in physical.items() if g["dim"] == 3), start=1
    ):
        record = physical[name]
        if record["kind"] not in SOLUTION_KINDS:
            raise ValueError(
                internal(
                    f"volume group {name!r} has kind {record['kind']!r}; Palace meshes vacuum and dielectric volumes (retained conductor volumes are Route C)"
                )
            )
        volumes[name] = {
            "dim": 3,
            "group": name,
            "attributes": [attribute],
            "tags": members.tags(name, 3),
            "kind": record["kind"],
            "material": record["material"],
            "entities": list(record["entities"]),
            "net": record["net"],
        }
    return volumes


def _surface_groups(
    sidecar: Sidecar, members: _Members
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Every dim-2 group lowered to attributes, and the names of the port groups among them."""
    physical = sidecar["group"]
    rows_by_group = _rows_by_group(sidecar)
    port_groups = {port["group"] for port in sidecar["port"].values()}
    records: dict[str, dict[str, Any]] = {}
    next_attribute = 1
    for name in sorted(n for n, g in physical.items() if g["dim"] == 2):
        record = physical[name]
        tags = members.tags(name, 2)
        parts = lower_surface_group(
            name, members.ids[name], tags, rows_by_group[name], next_attribute
        )
        next_attribute += len(parts)
        records[name] = _surface_record(
            name,
            record,
            tags,
            _part_records(parts, sidecar["face"]),
            rows_by_group[name],
        )
    return records, port_groups


def _rows_by_group(sidecar: Mapping[str, Any]) -> defaultdict[str, dict[str, Any]]:
    """The Surface-EPR rows of each group, each with the facts a consumer needs to select its attributes.

    A row carries its group's Entities, Net, face kind and side-wall edge (``gap`` or ``no_gap`` for a metal-air
    side wall of a conductor with a banded face, else None).  A banded row names its band family and carries the
    family's margins (in micrometres and in model-grid units, with the grid) and bands (band index to the groups
    that carry it), all read from the sidecar.
    """
    families = sidecar["band_family"]
    physical = sidecar["group"]
    by_group: defaultdict[str, dict[str, Any]] = defaultdict(dict)
    for row_id, row in sidecar["surface_epr_row"].items():
        group = physical[row["group"]]
        family = group["band"]["family"] if group["band"] else None
        record = {
            **row,
            "entities": list(group["entities"]),
            "net": group["net"],
            "face_kind": group["face_kind"],
            "sidewall_edge": group["sidewall_edge"],
        }
        if family is None:
            record.update(
                family=None, margins_um=None, margins_grid=None, family_bands=None
            )
        else:
            if family not in families:
                raise ValueError(
                    internal(
                        f"group {row['group']!r} is a band of {family!r}, which the sidecar lists no band family of"
                    )
                )
            record.update(
                family=family,
                margins_um=list(families[family]["margins_um"]),
                margins_grid=list(families[family]["margins_grid"]),
                grid_um=sidecar["model"]["grid_um"],
                family_bands={
                    index: list(names)
                    for index, names in families[family]["bands"].items()
                },
            )
        by_group[row["group"]][row_id] = record
    return by_group


def _part_records(
    parts: list[SurfacePart], faces: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Each part of a surface group as the group dict carries it, with the lineage of the faces it covers."""
    return [
        {
            **part.to_payload(),
            # Lineage membership is attribution only: it weights nothing.
            "membership": {
                face: dict(faces[face]["entity_coverage"]) for face in part.faces
            },
        }
        for part in parts
    ]


def _surface_record(
    name: str,
    record: Mapping[str, Any],
    tags: list[int],
    parts: list[dict[str, Any]],
    rows: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """One primary surface group with its tags, its parts (``_part_records``) and its Surface-EPR rows."""
    return {
        "dim": 2,
        "group": name,
        "source": "domain_boundary"
        if record["interface_type"] == "EXT"
        else "volume_interface",
        "interface_type": record["interface_type"],
        "surface_epr": bool(rows),
        "rows": dict(rows),
        "face_kind": record["face_kind"],
        "entities": list(record["entities"]),
        "net": record["net"],
        "band": record["band"],
        "adjacent_domains": list(record["adjacent_domains"]),
        "adjacent_volumes": list(record["adjacent_volumes"]),
        "area_um2": record["area_um2"],
        "attributes": [part["attribute"] for part in parts],
        "tags": tags,
        "parts": parts,
    }


def _pec_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """A conductor surface: the Entity it belongs to (Palace's conductor component), its Net and attributes."""
    (entity,) = record["entities"]
    return {
        "dim": 2,
        "group": record["group"],
        "interface_type": record["interface_type"],
        "entity": entity,
        "entities": list(record["entities"]),
        "net": record["net"],
        "attributes": list(record["attributes"]),
        "tags": list(record["tags"]),
    }


def _port_records(
    sidecar: Sidecar, surfaces: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    ports: dict[str, dict[str, Any]] = {}
    for port_sheet_id, port in views.ports(sidecar):
        key = f"P{port['port_index']}"
        if key in ports:
            raise ValueError(
                internal(f"duplicate lumped-port index {port['port_index']}")
            )
        surface = surfaces[port["group"]]
        ports[key] = {
            "dim": 2,
            "group": port["group"],
            "port_sheet_id": port_sheet_id,
            "port_index": port["port_index"],
            "source_name": port["source_name"],
            "source_layer": port["source_layer"],
            "target_layer": port["target_layer"],
            "direction": list(port["direction"]),
            "host_entity_ids": list(port["host_entity_ids"]),
            "adjacent_volumes": list(port["adjacent_volumes"]),
            "host_volumes": list(port["host_volumes"]),
            "z_um": port["z_um"],
            "faces": list(port["faces"]),
            "attributes": list(surface["attributes"]),
            "tags": list(surface["tags"]),
            "parts": list(surface["parts"]),
        }
    return ports


def rows_of(groups: Groups) -> dict[str, dict[str, Any]]:
    """Every Surface-EPR row by row id, with the side it integrates on each attribute that carries it."""
    rows: dict[str, dict[str, Any]] = {}
    for name, record in groups.get("boundary_surfaces", {}).items():
        for row_id, row in record["rows"].items():
            sides = {
                part["attribute"]: part_row["side"]
                for part in record["parts"]
                for part_row in part["rows"]
                if part_row["row"] == row_id
            }
            membership: dict[str, Any] = {}
            for part in record["parts"]:
                if any(part_row["row"] == row_id for part_row in part["rows"]):
                    membership.update(part["membership"])
            rows[row_id] = {
                **row,
                "group": name,
                "attribute_sides": sides,
                "membership": membership,
            }
    return rows
