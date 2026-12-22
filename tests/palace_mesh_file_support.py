"""Mesh files that stand for ``palace.msh`` and for the meshes Palace saves, small and true to their records.

A test that replaces Gmsh writes ``built_mesh(groups)`` as ``palace.msh`` and ``mesh_statistics(groups)`` in the
mesh manifest: one element on every geometry entity, so the two describe each other as after ``mesh()``.
``refined_mesh`` is that mesh as Palace saves it after refinement, in the layout of the ``palace.meshgz`` files
Palace 0.18.1 wrote.  Every element has the same corners, so nothing could solve on these; no test here starts
Palace.
"""

from __future__ import annotations

import gzip
from collections.abc import Mapping
from typing import Any

from palace_sgb_support import physical_groups_of, regions_of

NODES = "1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 1\n"
_SAVED_HEAD = """MFEM NC mesh v1.0

# NCMesh supported geometry types:
# TETRAHEDRON = 4

dimension
3

rank
0

# rank attr geom ref_type nodes/children
elements
"""
_SAVED_NODES = """
# mesh curvature GridFunction
nodes
FiniteElementSpace
FiniteElementCollection: H1_3D_P1
VDim: 3
Ordering: 1

0 0 0
1 0 0
0 1 0
0 0 1
"""
SAVED_END = "\nmfem_mesh_end\n"


def built_mesh(groups: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> str:
    """``palace.msh`` of ``groups`` as ``mesh()`` writes it, with one element on each geometry entity."""
    names, elements = [], []
    for dimension, attribute, name, tags in physical_groups_of(groups):
        names.append(f'{dimension} {attribute} "{name}"')
        code, corners = (2, "1 2 3") if dimension == 2 else (4, "1 2 3 4")
        elements += [f"{code} 2 {attribute} {tag} {corners}" for tag in tags]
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
    groups: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    """What the mesh manifest states of ``built_mesh(groups)``.

    The corner topology is of a larger mesh: a report estimates the unknowns of an ND problem from it.
    """
    return {
        "node_count": 4,
        "physical_regions": regions_of(groups),
        "tetrahedral_topology": {
            "vertices": 100,
            "edges": 600,
            "faces": 900,
            "tetrahedra": 400,
        },
    }


def refined_mesh(tetrahedra: int, regions: list[dict[str, Any]] | None = None) -> bytes:
    """The mesh of ``regions`` as Palace saves it once refinement has made ``tetrahedra`` elements of it.

    ``regions`` are the physical groups of the mesh manifest; without them it is one volume with one surface.  The
    first elements are refined, each into eight that follow, so ``tetrahedra`` is seven more for each of them.
    """
    regions = regions or [
        {"dimension": 3, "attribute": 1, "element_count": 1},
        {"dimension": 2, "attribute": 2, "element_count": 1},
    ]
    volumes = [
        region["attribute"]
        for region in regions
        if region["dimension"] == 3
        for _ in range(region["element_count"])
    ]
    refined, left = divmod(tetrahedra - len(volumes), 7)
    if left or refined < 0:
        raise ValueError(f"{len(volumes)} elements do not refine into {tetrahedra}")
    rows, attributes = [], volumes
    for element in range(refined):
        children = range(len(attributes), len(attributes) + 8)
        rows.append(f"-1 {attributes[element]} 4 7 " + " ".join(map(str, children)))
        attributes += [attributes[element]] * 8
    rows += [f"0 {attribute} 4 0 0 1 2 3" for attribute in attributes[refined:]]
    surfaces = [
        f"{region['attribute']} 2 0 1 2"
        for region in regions
        if region["dimension"] == 2
    ]
    return (
        _SAVED_HEAD
        + "\n".join([str(len(rows)), *rows])
        + "\n\n# attr geom nodes\nboundary\n"
        + "\n".join([str(len(surfaces)), *surfaces])
        + "\n\n# vert_id p1 p2\nvertex_parents\n1\n3 0 1\n"
        + _SAVED_NODES
        + SAVED_END
    ).encode()


def compressed(mesh: bytes) -> bytes:
    """``mesh`` as MFEM writes ``palace.meshgz``: a gzip member for each time it flushes the file, the last empty."""
    end = SAVED_END.encode()
    return b"".join(map(gzip.compress, (mesh.removesuffix(end), end, b"")))


__all__ = [
    "SAVED_END",
    "built_mesh",
    "compressed",
    "mesh_statistics",
    "refined_mesh",
]
