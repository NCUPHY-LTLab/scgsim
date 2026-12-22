"""Whether the geometry records of an input package describe one model.

The mesh manifest lists the physical groups of the mesh, and the config and the index map bind terminals, ports and
materials to them by number: what the two say of a group must be what the manifest says.  The manifest names the
geometry sidecar it was made from, and its groups are the sidecar's.  Reading a result looks the surface rows of the
index map up in the sidecar: the conductors a Surface-EPR correction applies to are found there.
``results.index_contract`` compares the names of the groups in the index map with the manifest; here the rest is
compared, so a pair of records that are each valid but come from two models is refused before a solve and not when
its result is read.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from scgsim.contracts.palace_index_map import (
    DIELECTRIC_SECTION,
    ENERGY_SECTION,
    TERMINAL_SECTION,
)
from scgsim.contracts.palace_run_folder import (
    CONFIG,
    ELECTROSTATIC,
    INDEX_MAP,
    MESH_MANIFEST,
)
from scgsim.contracts.sgb_sidecar import Sidecar, check_sidecar, views
from scgsim.geometry.source.surface_epr_specs import margins_of
from scgsim.palace.config.mesh_attributes import require_attributes_in_mesh
from scgsim.palace.mesh.physical_groups import CONDUCTOR_INTERFACE_TYPES
from scgsim.palace.results.surface_contract import entry_rows, surface_epr_entries
from scgsim.refusal import found_text

from .problems import Problems, require_equal

_ROW_FIELDS = (
    "group",
    "interface_type",
    "band",
    "side",
    "face_sides",
    "shared_face_group",
)
_GROUP_FIELDS = ("face_kind", "entities", "net")


def note_model_groups(
    records: Mapping[str, dict[str, Any]], problem: str, problems: Problems
) -> None:
    """Note where the config and the index map say something else of a physical group than the mesh manifest."""
    config, index_map = records[CONFIG], records[INDEX_MAP]
    with problems.noted(MESH_MANIFEST):
        groups = _ManifestGroups(records[MESH_MANIFEST])
        with problems.noted(CONFIG):
            require_attributes_in_mesh(config, records[MESH_MANIFEST])
            if problem != ELECTROSTATIC.name:
                groups.require_conductors(config["Boundaries"]["PEC"])
        with problems.noted(INDEX_MAP):
            for entry in index_map["entries"]:
                groups.require_entry(entry)
            if problem == ELECTROSTATIC.name:
                groups.require_ground(index_map)


def _attributes(groups: list[dict[str, Any]]) -> list[int]:
    return sorted(attribute for group in groups for attribute in group["attributes"])


def _names(groups: list[dict[str, Any]]) -> list[str]:
    return sorted({group["group"] for group in groups})


class _ManifestGroups:
    """The physical groups of a mesh ``manifest``: ``conductors``, the conductor surfaces of each Net, and all by name.

    The margins its surfaces were cut at are kept by what they were asked for: one conductor or an interface type.
    """

    def __init__(self, manifest: Mapping[str, Any]) -> None:
        self._by_name = {group["group"]: group for group in manifest["groups"]}
        self._outer = [
            group
            for group in manifest["groups"]
            if group.get("interface_type") == "EXT"
        ]
        self.conductors: dict[str, list[dict[str, Any]]] = {}
        for group in manifest["groups"]:
            if (
                group.get("interface_type") in CONDUCTOR_INTERFACE_TYPES
                and group["net"] is not None
            ):
                self.conductors.setdefault(group["net"], []).append(group)
        self._margins: dict[object, list[list[float]]] = {}
        for inset in manifest["insets"]:
            support = inset["support"]
            cut_for = support.get("entity", support.get("interface_type"))
            self._margins.setdefault(cut_for, []).append(_lengths(inset["margins_um"]))

    def require_conductors(self, pec: Mapping[str, Any]) -> None:
        """Every conductor surface is a perfect conductor, and there is at least one."""
        surfaces = [group for net in self.conductors.values() for group in net]
        if not surfaces:
            raise ValueError("the mesh has no conductor surface")
        require_equal(
            "the attributes of Boundaries.PEC", pec["Attributes"], _attributes(surfaces)
        )

    def require_entry(self, entry: Mapping[str, Any]) -> None:
        """Refuse an ``entry`` of the index map that says something else of its groups."""
        if entry["section"] == TERMINAL_SECTION:
            self._require_terminal(entry)
        elif entry["section"] == DIELECTRIC_SECTION:
            for row in entry_rows(entry):
                self._require_surface(row, entry["epr_spec"])
        else:
            self._require_domain_or_port(entry)

    def require_ground(self, index_map: Mapping[str, Any]) -> None:
        """The ground is every conductor that is no terminal, and all outer faces of the model or none of them."""
        ground = index_map["ground_boundary"]
        terminals = [
            entry["net_id"]
            for entry in index_map["entries"]
            if entry["section"] == TERMINAL_SECTION
        ]
        require_equal(
            "the Nets of the terminals", sorted(terminals), sorted(set(terminals))
        )
        nets = sorted(self.conductors.keys() - set(terminals))
        surfaces = [group for net in nets for group in self.conductors[net]]
        outer = self._outer if ground["exterior_attributes"] else []
        expected = {
            "requested_net_ids": [
                net for net in ground["requested_net_ids"] if net in nets
            ],
            "physical_net_ids": nets,
            "conductor_component_ids": sorted(
                {entity for group in surfaces for entity in group["entities"]}
            ),
            "physical_names": _names(surfaces),
            "physical_attributes": _attributes(surfaces),
            "exterior_physical_names": _names(outer),
            "exterior_attributes": _attributes(outer),
        }
        for field, value in expected.items():
            require_equal(f"ground_boundary.{field}", ground[field], value)

    def _require_terminal(self, entry: Mapping[str, Any]) -> None:
        """A terminal is every surface of its Net, and names the conductors these belong to."""
        surfaces = self.conductors.get(entry["net_id"], [])
        conductors = {entity for group in surfaces for entity in group["entities"]}
        require_equal(
            f"the surfaces and conductors of the terminal {entry['entry_name']!r}",
            (entry["attributes"], sorted(entry["conductor_component_ids"])),
            (_attributes(surfaces), sorted(conductors)),
        )

    def _require_domain_or_port(self, entry: Mapping[str, Any]) -> None:
        """A domain has the material of its group, and a port the number and the place of its sheet."""
        stated = entry["metadata"]
        (name,) = entry["physical_names"]
        group = self._by_name[name]
        if entry["section"] == ENERGY_SECTION:
            found = stated["material"], stated["entities"]
            expected = (
                {"material_id": group["material"], "kind": group["kind"]},
                group["entities"],
            )
        else:
            found = (
                entry["index"],
                stated["host_entity_ids"],
                stated["adjacent_volumes"],
            )
            expected = (
                group["port_index"],
                group["host_entity_ids"],
                group["adjacent_volumes"],
            )
        require_equal(f"the entry {entry['entry_name']!r}", found, expected)

    def _require_surface(self, row: Mapping[str, Any], spec: Mapping[str, Any]) -> None:
        """A surface row lies on the faces of its group, which were cut at the margins its film ``spec`` gives.

        On Route A both faces of a conductor sheet are one, so it can be cut for the film of the other side only.
        """
        group, name = self._by_name[row["group"]], row["row"]
        require_equal(
            f"the surface row {name!r}",
            {field: row[field] for field in _GROUP_FIELDS},
            {field: group[field] for field in _GROUP_FIELDS},
        )
        margins = _lengths(margins_of(spec, row["entities"]))
        if row["band"] is None or not margins:
            return
        cut = [
            margins
            for cut_for in (*row["entities"], row["interface_type"])
            for margins in self._margins.get(cut_for, ())
        ]
        if margins not in cut:
            raise ValueError(
                f"the margins of the surface row {name!r}: {found_text(margins, cut)}"
            )


def _lengths(margins_um: list[float]) -> list[float]:
    """The margins without the rounding of the arithmetic they came from; the model grid is far coarser."""
    return [round(margin, 9) for margin in margins_um]


def note_geometry_records(
    records: Mapping[str, dict[str, Any]],
    sidecar_path: str,
    sidecar_sha256: str,
    problems: Problems,
) -> None:
    """Note where the sidecar at ``sidecar_path``, the mesh manifest and the index map are not of one model."""
    manifest = records[MESH_MANIFEST]
    with problems.noted(sidecar_path):
        sidecar = check_sidecar(records[sidecar_path])
        with problems.noted(MESH_MANIFEST):
            _require_source(manifest["source"], sidecar, sidecar_path, sidecar_sha256)
            _require_groups(manifest["groups"], sidecar)
        with problems.noted(INDEX_MAP):
            faces = views.group_members(sidecar)
            for entry in surface_epr_entries(records[INDEX_MAP]):
                for row in entry_rows(entry):
                    _require_surface_row(row, sidecar, faces)


def _require_source(
    source: Mapping[str, Any], sidecar: Sidecar, path: str, sha256: str
) -> None:
    """The manifest names this sidecar: its file, its schema and the model it describes."""
    require_equal("source.sidecar", source["sidecar"], {"path": path, "sha256": sha256})
    require_equal("source.sidecar_schema", source["sidecar_schema"], sidecar["schema"])
    require_equal(
        "source.model_identity_digest",
        source["model_identity_digest"],
        sidecar["model"]["identity_digest"],
    )


def _require_groups(groups: list[dict[str, Any]], sidecar: Sidecar) -> None:
    """The manifest's groups are the sidecar's, so the groups the index map names are in the sidecar too."""
    in_manifest = {(group["group"], group["dimension"]) for group in groups}
    in_sidecar = {(name, group["dim"]) for name, group in sidecar["group"].items()}
    if in_manifest != in_sidecar:
        only = sorted(map(str, in_manifest ^ in_sidecar))
        raise ValueError(
            f"its groups are not those of the geometry sidecar: {len(only)} are in one of them only, "
            f"such as {only[0]}"
        )


def _require_surface_row(
    row: Mapping[str, Any],
    sidecar: Mapping[str, Any],
    members: Mapping[str, Collection[str]],
) -> None:
    """A surface row of the index map is the sidecar's row of that name, on the same faces.

    A face's id is made from its geometry, so the rows of two models with the same names differ here.
    """
    name = row["row"]
    recorded = sidecar["surface_epr_row"].get(name)
    if recorded is None:
        raise ValueError(f"the surface row {name!r} is not in the geometry sidecar")
    group = sidecar["group"][recorded["group"]]
    expected = {
        **{field: recorded[field] for field in _ROW_FIELDS},
        "sidewall_edge": group["sidewall_edge"],
    }
    require_equal(
        f"the surface row {name!r}", {field: row[field] for field in expected}, expected
    )
    faces = recorded["face_sides"] or members[recorded["group"]]
    covered = row["lineage"]["membership"]
    if len(covered) != len(faces) or any(
        covered.get(face) != sidecar["face"][face]["entity_coverage"] for face in faces
    ):
        raise ValueError(
            f"the faces of the surface row {name!r} are not those the geometry sidecar gives it"
        )


__all__ = ["note_geometry_records", "note_model_groups"]
