"""The inputs every handoff seals, for a run folder a test writes by hand: stand-ins for those it does not have."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    INDEX_MAP,
    INDEX_MAP_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION,
    MESH,
    MESH_MANIFEST,
    read_json,
    sealed_inputs,
    sha256,
)

_ONE_MODE = {
    "Model": {"L0": 1e-6},
    "Boundaries": {},
    "Solver": {"Eigenmode": {"N": 1}},
}
_ONE_VOLUME = {
    "section": "Domains.Postprocessing.Energy",
    "role": "domain_energy",
    "index": 1,
    "entry_name": "substrate",
    "physical_names": ["substrate"],
    "attributes": [1],
    "metadata": {"material": {"material_id": "silicon", "kind": "dielectric"}},
}
_VOLUME = {
    "section": "domain_volumes",
    "dimension": 3,
    "group": "substrate",
    "attributes": [1],
}


def sealed_input_records(root: Path) -> list[dict[str, Any]]:
    """The ``hashes`` a handoff of the run folder ``root`` records.

    An input that is not there is written first: an empty mesh, a config that asks for one mode, an index map
    of one volume, and a mesh manifest of the port sheets that the index map's ports are on.
    """
    for relative in sealed_inputs(MESH):
        path = root / relative
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(_stand_in(root, relative), encoding="utf-8")
    return [
        {
            "path": relative,
            "bytes": (root / relative).stat().st_size,
            "sha256": sha256(root / relative),
        }
        for relative in sealed_inputs(MESH)
    ]


def _stand_in(root: Path, relative: str) -> str:
    """The text of the input ``relative``; the manifest comes before the index map, which may be there already."""
    if relative == INDEX_MAP:
        return json.dumps(
            {"schema_version": INDEX_MAP_SCHEMA_VERSION, "entries": [_ONE_VOLUME]}
        )
    if relative == MESH_MANIFEST:
        given = root / INDEX_MAP
        entries = read_json(given)["entries"] if given.is_file() else []
        sheets = [
            {
                "section": "port_surfaces",
                "dimension": 2,
                "port_index": entry["index"],
                "group": entry["physical_names"][0],
                "attributes": entry["attributes"],
                "host_entity_ids": entry["metadata"]["host_entity_ids"],
                "adjacent_volumes": entry["metadata"]["adjacent_volumes"],
            }
            for entry in entries
            if entry["section"] == "Boundaries.LumpedPort"
        ]
        return json.dumps(
            {"schema_version": MANIFEST_SCHEMA_VERSION, "groups": [_VOLUME, *sheets]}
        )
    return json.dumps(_ONE_MODE) if relative == CONFIG else ""
