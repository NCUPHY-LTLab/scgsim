"""Require every attribute a config names to be a physical group of the mesh, in the dimension its section needs.

Palace reads ``Attributes`` as the physical tags of ``palace.msh``: a domain row names 3D groups and a
boundary row names 2D groups.  The mesh manifest records the physical groups Gmsh read back from the
written ``palace.msh``, so the check needs no second reading of the mesh.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from scgsim.refusal import Declared

_SECTION_DIMENSION = {"Domains": 3, "Boundaries": 2}
_WHERE_MESH_AGAIN = "the run folder: call mesh() again"


def require_attributes_in_mesh(
    config: Mapping[str, Any], mesh_manifest: Mapping[str, Any]
) -> None:
    """Refuse a ``config`` that names an attribute the mesh lacks, or has in another dimension.

    Raises:
        ValueError: an ``Attributes`` entry is not a physical group of the mesh in its section's dimension.
    """
    regions = (
        mesh_manifest.get("meshing", {}).get("statistics", {}).get("physical_regions")
    )
    if regions is None:
        raise ValueError(
            Declared("the mesh manifest", _WHERE_MESH_AGAIN).refusal(
                "records no physical groups of palace.msh to check the config against"
            )
        )
    present = {
        (int(region["dimension"]), int(region["attribute"])) for region in regions
    }
    for section, dimension in _SECTION_DIMENSION.items():
        for path, attributes in _named_attributes(config[section], section):
            for attribute in attributes:
                if (dimension, attribute) in present:
                    continue
                other = sorted(d for d, a in present if a == attribute)
                raise ValueError(
                    Declared(
                        f"config attribute {attribute} at {path}", _WHERE_MESH_AGAIN
                    ).refusal(
                        f"is not a {dimension}D physical group of palace.msh"
                        + (f" (the mesh has it in dimension {other})" if other else "")
                    )
                )


def _named_attributes(node: Any, path: str) -> list[tuple[str, list[int]]]:
    """Each ``Attributes`` list under ``node`` with the path of the row that holds it."""
    found: list[tuple[str, list[int]]] = []
    if isinstance(node, Mapping):
        for key, value in node.items():
            if key == "Attributes":
                found.append((path, [int(attribute) for attribute in value]))
            else:
                found.extend(_named_attributes(value, f"{path}.{key}"))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found.extend(_named_attributes(value, f"{path}[{index}]"))
    return found


__all__ = ["require_attributes_in_mesh"]
