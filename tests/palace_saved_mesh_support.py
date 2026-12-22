"""MFEM text meshes of tetrahedra as Palace saves them, small and with a known number of elements to solve.

The layout is that of ``palace.meshgz`` files Palace 0.18.1 wrote: the head, the elements, and then sections that
add none.  The nodes are left out, so Palace could not solve on them; no test here starts Palace.
"""

from __future__ import annotations

_NONCONFORMING_HEAD = """MFEM NC mesh v1.0

# NCMesh supported geometry types:
# TETRAHEDRON = 4

dimension
3

rank
0

# rank attr geom ref_type nodes/children
"""
_CONFORMING_HEAD = """MFEM mesh {version}

#
# MFEM Geometry Types (see fem/geom.hpp):
#
# TETRAHEDRON = 4
#

dimension
3

"""


def nonconforming_mesh(tetrahedra: int) -> bytes:
    """A refined mesh with ``tetrahedra`` elements to solve, as nonconforming refinement leaves it.

    The first elements are refined, each into eight that follow, so one more is solved on for every seven.
    """
    roots = (tetrahedra - 1) % 7 + 1
    refined = (tetrahedra - roots) // 7
    rows = []
    for element in range(roots + 8 * refined):
        if element < refined:
            first = roots + 8 * element
            rows.append(
                "-1 1 4 7 " + " ".join(str(first + child) for child in range(8))
            )
        else:
            rows.append("0 1 4 0 0 1 2 3")
    return _mesh(
        _NONCONFORMING_HEAD, rows, "\n# attr geom nodes\nboundary\n1\n2 2 0 1 2\n"
    )


def conforming_mesh(tetrahedra: int, version: str = "v1.3") -> bytes:
    """A mesh of ``tetrahedra`` elements in the conforming format of ``version``."""
    rows = ["1 4 0 1 2 3"] * tetrahedra
    return _mesh(
        _CONFORMING_HEAD.format(version=version), rows, "\nboundary\n1\n2 2 0 1 2\n"
    )


def _mesh(head: str, rows: list[str], rest: str) -> bytes:
    lines = "\n".join([f"{head}elements", str(len(rows)), *rows])
    return f"{lines}\n{rest}\nmfem_mesh_end\n".encode()
