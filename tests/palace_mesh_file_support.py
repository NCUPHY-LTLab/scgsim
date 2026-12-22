"""``palace.msh`` files that stand for the ones ``mesh()`` writes, small and true to their records.

A test that replaces Gmsh writes ``built_mesh(groups)`` as ``palace.msh`` and ``mesh_statistics(groups)`` in the
mesh manifest: one element on every geometry entity, so the two describe each other as after ``mesh()``.  Every
element has the same corners, so nothing could solve on it; no test here starts Palace.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from palace_sgb_support import physical_groups_of, regions_of

MESHER = {"geometry_order": 1}
"""What the mesh manifest states of the mesher: ``built_mesh`` has straight elements."""
NODES = "1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 1\n"


def built_mesh(
    groups: Mapping[str, Mapping[str, Mapping[str, Any]]], per_volume: int = 1
) -> str:
    """``palace.msh`` of ``groups`` as ``mesh()`` writes it, with one element on each geometry entity.

    ``per_volume`` elements are in each volume when the mesh is to be refined: every triangle of a surface is then
    a face of its own.
    """
    names, elements = [], []
    for dimension, attribute, name, tags in physical_groups_of(groups):
        names.append(f'{dimension} {attribute} "{name}"')
        code, corners = (2, "1 2 3") if dimension == 2 else (4, "1 2 3 4")
        elements += [
            f"{code} 2 {attribute} {tag} {corners}"
            for tag in tags
            for _ in range(per_volume if dimension == 3 else 1)
        ]
    numbered = [f"{number} {element}" for number, element in enumerate(elements, 1)]
    return (
        "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n"
        + _section("PhysicalNames", names)
        + f"$Nodes\n4\n{NODES}$EndNodes\n"
        + _section("Elements", numbered)
    )


def _section(name: str, rows: list[str]) -> str:
    return "\n".join([f"${name}", str(len(rows)), *rows, f"$End{name}\n"])


def mesh_statistics(
    groups: Mapping[str, Mapping[str, Mapping[str, Any]]], per_volume: int = 1
) -> dict[str, Any]:
    """What the mesh manifest states of ``built_mesh(groups, per_volume)``.

    The corner topology is of a larger mesh: a report estimates the unknowns of an ND problem from it.
    """
    regions = regions_of(groups)
    for region in regions:
        region["element_count"] *= per_volume if region["dimension"] == 3 else 1
    return {
        "node_count": 4,
        "physical_regions": regions,
        "tetrahedral_topology": {
            "vertices": 100,
            "edges": 600,
            "faces": 900,
            "tetrahedra": 400,
        },
    }


__all__ = ["MESHER", "built_mesh", "mesh_statistics"]
