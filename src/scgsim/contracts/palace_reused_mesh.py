"""Which returned runs a Palace run can take its mesh from (``REUSED_MESH_RECORD`` of ``palace_run_folder``).

``reuse_mesh()`` reads this table before it copies a mesh, and the check of an input package compares the record of
a reused mesh with it.

``source`` of the record states the returned run.  Of an Electrostatic run it has ``ground_attributes`` too, the sorted
attributes of the conductors that were its grounds; in Eigenmode every conductor is one, and the key is absent.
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
element.  Palace cuts a mesh open at the conductor sheets that are grounds of the run, which in Eigenmode are all of
them, and not at a terminal or the sheet of an element.  So two problems can solve on a few cells more or fewer of one
``palace.msh`` (``palace.results.pass_mesh`` says when).
"""

__all__ = ["REUSED_MESH_SOURCES"]
