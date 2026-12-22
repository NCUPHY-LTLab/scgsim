"""Build the mesh manifest (``MANIFEST_SCHEMA_VERSION``): what produced ``palace.msh`` and how its groups map to attributes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from scgsim.contracts.palace_run_folder import MANIFEST_SCHEMA_VERSION
from scgsim.contracts.sgb_sidecar import Sidecar, views
from scgsim.contracts.sgb_sidecar.records import InsetRequest

from .physical_groups import Groups

# The geometry producer that the manifest, the route provenance and the handoff record.
SGB_RUNTIME_AUTHORITY = "scgsim.geometry.sgb"

_ATTRIBUTE_FIELDS = (
    "interface_type",
    "face_kind",
    "entities",
    "net",
    "adjacent_volumes",
    "port_index",
    "host_entity_ids",
)


def fallback_text(algorithm_3d: int) -> str:
    """What the manifest says of a mesh that Gmsh's other 3D algorithm made, because ``algorithm_3d`` made none.

    Gmsh's own message can name a folder of the computer, so only the quality report has it, which stays there.
    """
    return f"algorithm {algorithm_3d} made no mesh"


def build_mesh_manifest(  # noqa: PLR0913 -- the manifest records each independent identity of the run
    *,
    groups: Groups,
    sidecar: Sidecar,
    sidecar_file: Mapping[str, Any],
    mesh_name: str,
    route: str,
    route_a_thin_film: Mapping[str, Any] | None,
    build_input: Mapping[str, Any],
    meshing: Mapping[str, Any],
) -> dict[str, Any]:
    """The manifest of one mesh.

    ``sidecar_file`` is the path (relative to the run) and SHA-256 of the sidecar, ``meshing`` the
    settings and quality report of the meshing module plus the observations of the written mesh.
    ``build_input`` is the identity of what the geometry build read (``GeometryBuildRequest.identity``), which
    ``EigenmodeSim.reuse_mesh`` compares a new plan with.  ``groups`` lists one entry per solver attribute with
    the primary SGB group it came from.
    """
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "route": route,
        "route_policy": dict(sidecar["model"]["route_policy"]),
        **(
            {"route_a_thin_film": dict(route_a_thin_film)}
            if route_a_thin_film is not None
            else {}
        ),
        "mesh_file": mesh_name,
        "build_input": dict(build_input),
        "source": {
            "scgsim_sgb": SGB_RUNTIME_AUTHORITY,
            "sidecar_schema": sidecar["schema"],
            "model_identity_digest": sidecar["model"]["identity_digest"],
            "sidecar": dict(sidecar_file),
        },
        "arrangement": dict(views.arrangement(sidecar)),
        "curved_wall_faces": len(views.curved_wall_faces(sidecar)),
        "insets": [
            _inset_record(request_id, request)
            for request_id, request in sorted(sidecar["inset_request"].items())
        ],
        "meshing": dict(meshing),
        "groups": attribute_entries(groups),
    }


def _inset_record(request_id: str, request: InsetRequest) -> dict[str, Any]:
    """One inset request as given; a type-level request also lists the families it banded and the faces it skipped."""
    record: dict[str, Any] = {
        "request_id": request_id,
        "support": dict(request["support"]),
        "margins_um": request["margins_um"],
    }
    if request["scope"] == "type":
        record["banded"] = list(request["families"])
        record["skipped"] = request["skipped"]
    return record


def attribute_entries(groups: Groups) -> list[dict[str, Any]]:
    """One entry per solver attribute: its dimension, number, name, entity tags and primary SGB group."""
    entries: list[dict[str, Any]] = []
    for name, record in groups["volumes"].items():
        entry = _entry("volumes", record, name, record["attributes"][0], record["tags"])
        entries.append(
            {**entry, "kind": record["kind"], "material": record["material"]}
        )
    for section in ("boundary_surfaces", "port_surfaces"):
        for record in groups[section].values():
            entries.extend(
                {
                    **_entry(
                        section, record, part["name"], part["attribute"], part["tags"]
                    ),
                    "rows": part["rows"],
                }
                for part in record["parts"]
            )
    return sorted(entries, key=lambda e: (e["dimension"], e["attributes"][0]))


def _entry(
    section: str,
    record: Mapping[str, Any],
    name: str,
    attribute: int,
    tags: list[int],
) -> dict[str, Any]:
    """The identity of one solver attribute; the caller adds its section's own fields after it."""
    entry: dict[str, Any] = {
        "name": name,
        "group": record["group"],
        "section": section,
        "dimension": int(record["dim"]),
        "attributes": [int(attribute)],
        "tags": list(tags),
    }
    entry.update({key: record[key] for key in _ATTRIBUTE_FIELDS if key in record})
    return entry
