"""Whether the geometry records of an input package describe one model.

The mesh manifest names the geometry sidecar it was made from, and its groups are the sidecar's.  The index map
binds the config to those groups, and reading a result looks its surface rows up in the sidecar: the conductors a
Surface-EPR correction applies to are found there.  ``results.index_contract`` compares the index map with the
manifest; here the sidecar is compared with both, so a pair of records that are each valid but come from two
models is refused before a solve and not when its result is read.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from scgsim.contracts.palace_run_folder import INDEX_MAP, MESH_MANIFEST
from scgsim.contracts.sgb_sidecar import Sidecar, check_sidecar, views
from scgsim.palace.results.surface_contract import entry_rows, surface_epr_entries

from .problems import Problems, require_equal

_ROW_FIELDS = (
    "group",
    "interface_type",
    "band",
    "side",
    "face_sides",
    "shared_face_group",
)
_GROUP_FIELDS = ("face_kind", "sidewall_edge", "entities", "net")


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
        **{field: group[field] for field in _GROUP_FIELDS},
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


__all__ = ["note_geometry_records"]
