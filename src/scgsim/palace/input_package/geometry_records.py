"""Whether the geometry records of an input package describe one model.

The mesh manifest lists the physical groups of the mesh, and the config and the index map bind terminals, ports and
materials to them by number: what the two say of a group must be what the manifest says.  The manifest itself, but
for how the mesh was made, follows from the geometry sidecar, and so do the records of the ports: the functions that
wrote them write them again here, so no field of theirs can be left out.  Reading a result looks the surface rows of
the index map up in the sidecar: the conductors a Surface-EPR correction applies to are found there.
``results.index_contract`` compares the names of the groups in the index map with the manifest; here the rest is
compared, so a pair of records that are each valid but come from two models is refused before a solve and not when
its result is read.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_index_map import (
    DIELECTRIC_SECTION,
    ENERGY_SECTION,
    LUMPED_PORT_SECTION,
    TERMINAL_SECTION,
)
from scgsim.contracts.palace_run_folder import (
    CONFIG,
    ELECTROSTATIC,
    INDEX_MAP,
    MESH,
    MESH_DIR,
    MESH_MANIFEST,
    PORT_INFORMATION,
    SOURCE_STACK,
    canonical_json,
    geometry_sidecar,
    route_provenance,
)
from scgsim.contracts.sgb_sidecar import Sidecar, check_sidecar, views
from scgsim.geometry.source.surface_epr_specs import margins_of
from scgsim.palace.config.config import port_directions, port_entry, port_information
from scgsim.palace.config.mesh_attributes import require_attributes_in_mesh
from scgsim.palace.mesh.manifest import SGB_RUNTIME_AUTHORITY, build_mesh_manifest
from scgsim.palace.mesh.physical_groups import (
    CONDUCTOR_INTERFACE_TYPES,
    Groups,
    groups_from_sidecar,
)
from scgsim.palace.results.surface_contract import entry_rows, surface_epr_entries
from scgsim.refusal import found_text

from .problems import Problems, differences, require_equal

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
        """Refuse an ``entry`` of the index map that says something else of its groups; ``_note_ports`` has the
        ports."""
        if entry["section"] == TERMINAL_SECTION:
            self._require_terminal(entry)
        elif entry["section"] == DIELECTRIC_SECTION:
            for row in entry_rows(entry):
                self._require_surface(row, entry["epr_spec"])
        elif entry["section"] == ENERGY_SECTION:
            self._require_domain(entry)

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

    def _require_domain(self, entry: Mapping[str, Any]) -> None:
        """A domain has the material and the entities of its group."""
        (name,) = entry["physical_names"]
        group, stated = self._by_name[name], entry["metadata"]
        require_equal(
            f"the entry {entry['entry_name']!r}",
            (stated["material"], stated["entities"]),
            (
                {"material_id": group["material"], "kind": group["kind"]},
                group["entities"],
            ),
        )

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
    problem: str,
    route: str,
    sidecar_sha256: str,
    problems: Problems,
) -> None:
    """Note where the geometry sidecar and the records that were made from it are not of one model."""
    path, manifest = geometry_sidecar(route), records[MESH_MANIFEST]
    with problems.noted(route_provenance(route)):
        _require_source_files(records[route_provenance(route)], route)
    with problems.noted(path):
        sidecar = check_sidecar(records[path])
        groups = groups_from_sidecar(sidecar)
        with problems.noted(MESH_MANIFEST):
            sidecar_file = {"path": path, "sha256": sidecar_sha256}
            _require_manifest(manifest, sidecar, sidecar_file, groups)
        with problems.noted(INDEX_MAP):
            faces = views.group_members(sidecar)
            for entry in surface_epr_entries(records[INDEX_MAP]):
                for row in entry_rows(entry):
                    _require_surface_row(row, sidecar, faces)
        if problem != ELECTROSTATIC.name:
            _note_ports(records, groups["port_surfaces"], problems)


def _require_source_files(provenance: Mapping[str, Any], route: str) -> None:
    """The provenance names the files of the geometry as ``mesh()`` does; ``reuse_mesh`` makes paths of the names."""
    sidecar = geometry_sidecar(route)
    for field, name in (
        ("geometry_authority", SGB_RUNTIME_AUTHORITY),
        ("run_dir", "."),
        ("stack_path", SOURCE_STACK),
        ("xao_path", sidecar.replace(".sidecar.json", ".xao")),
        ("sidecar_path", sidecar),
    ):
        require_equal(field, provenance[field], name)


def _require_manifest(
    manifest: Mapping[str, Any],
    sidecar: Sidecar,
    sidecar_file: Mapping[str, str],
    groups: Groups,
) -> None:
    """The manifest is the one ``mesh()`` writes with this sidecar.

    The sidecar does not tell three things.  The thin film is in the provenance too, which ``mesh_route`` compares.
    How the mesh was made is compared with the mesh as far as that tells it (``mesh_records``).  The input of the
    build, which manifests from before 4.1.0 do not have, only ``reuse_mesh`` reads: it compares it with a new plan.
    """
    report = Path(sidecar_file["path"]).name.replace(".sidecar.json", ".quality.json")
    require_equal(
        "meshing.quality_report.path",
        manifest["meshing"]["quality_report"]["path"],
        f"{MESH_DIR}/{report}",
    )
    expected = build_mesh_manifest(
        groups=groups,
        sidecar=sidecar,
        sidecar_file=sidecar_file,
        mesh_name=MESH,
        route=manifest["route"],
        route_a_thin_film=manifest.get("route_a_thin_film"),
        build_input={},
        meshing={},
    )
    del expected["build_input"], expected["meshing"]
    for name, here, there in differences(manifest, expected):
        raise ValueError(
            f"the geometry sidecar does not give its {name}: {found_text(here, there)}"
        )


def _note_ports(
    records: Mapping[str, dict[str, Any]],
    sheets: Mapping[str, Mapping[str, Any]],
    problems: Problems,
) -> None:
    """Note where the config, the index map or the port record says something else of a port than its sheet.

    ``sheets`` are the port groups of the sidecar by name, ``P<index>``.  A model may have none.
    """
    config, index_map = records[CONFIG], records[INDEX_MAP]
    rows = config["Boundaries"].get("LumpedPort", [])
    with problems.noted(CONFIG):
        require_equal(
            "the ports", sorted(f"P{row['Index']}" for row in rows), sorted(sheets)
        )
        for row in rows:
            _require_port_direction(row, sheets[f"P{row['Index']}"])
    with problems.noted(INDEX_MAP):
        require_equal(
            "the ports",
            [
                entry
                for entry in index_map["entries"]
                if entry["section"] == LUMPED_PORT_SECTION
            ],
            [port_entry(sheets[f"P{row['Index']}"]).to_payload() for row in rows],
        )
    with problems.noted(PORT_INFORMATION):
        require_equal(
            "the ports",
            records[PORT_INFORMATION]["ports"],
            [
                port_information(sheets[f"P{row['Index']}"], row["Direction"])
                for row in rows
            ],
        )


def _require_port_direction(row: Mapping[str, Any], sheet: Mapping[str, Any]) -> None:
    """The row of a port points along its sheet, from either of the two conductors to the other."""
    allowed = port_directions(sheet)
    if canonical_json(row["Direction"]) not in map(canonical_json, allowed):
        raise ValueError(
            f"the Direction of the port {sheet['source_name']!r}: {found_text(row['Direction'], allowed)}"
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
