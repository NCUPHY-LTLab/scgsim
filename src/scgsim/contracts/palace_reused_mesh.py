"""Which returned runs a Palace run can take its mesh from (``REUSED_MESH_RECORD`` of ``palace_run_folder``).

``reuse_mesh()`` reads this table before it copies a mesh, and the check of an input package compares the record of
a reused mesh with it.
"""

from collections.abc import Mapping
from types import MappingProxyType

from .palace_run_folder import EIGENMODE, ELECTROSTATIC, ProblemName

REUSED_MESH_SOURCES: Mapping[str, tuple[ProblemName, ...]] = MappingProxyType(
    {
        EIGENMODE.name: (EIGENMODE.name,),
        ELECTROSTATIC.name: (EIGENMODE.name, ELECTROSTATIC.name),
    }
)
"""The problems whose runs give a mesh, by the problem solved on it; a problem that is not here reuses none.

A mesh fits another problem because both build the same model of a plan whose every port sheet carries a lumped
element, and because Palace cuts it open along the same faces: those inside the model with a boundary condition, which
in both are the faces of the conductors.  The sheet of an element is not cut open.
"""

__all__ = ["REUSED_MESH_SOURCES"]
