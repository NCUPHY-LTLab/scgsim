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
element.  Palace cuts a mesh open at the conductor sheets inside it, and not at the sheet of an element.  Which sheets
are open in a saved mesh depends on the run that saved it: a terminal of an Electrostatic run that is a ground of the
new one is cut open only then, for which Palace can add cells (``palace.results.pass_mesh``).
"""

__all__ = ["REUSED_MESH_SOURCES"]
