"""Which conductors a run on a reused mesh can have as grounds, so that Palace solves on the cells of that mesh.

``require_same_cells`` holds the rule.  ``write_config()`` applies it to the simulation, and the check of an input
package to the records and the mesh the package holds, so a package cannot hold a config ``write_config()`` refuses.
"""

from __future__ import annotations

import gzip
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_run_folder import ELECTROSTATIC, MESH
from scgsim.refusal import Declared

from ..mesh.physical_groups import Groups

_WHERE_NEW_GROUND = (
    "the calls to add_terminal and add_ground, and set_electrostatic(unassigned_conductor_policy=...): keep it a "
    "terminal; or run the source with set_numerical(amr_nonconformal=True) and reuse that mesh; or mesh() the new plan"
)
_NONCONFORMING = b"MFEM NC mesh"
"""The start of a mesh Palace saved after nonconforming refinement."""


def refined_conformingly(path: Path) -> bool:
    """Whether the mesh file ``path`` is one Palace saved after conforming refinement, as its first line says."""
    if path.name == MESH:
        return False
    opened = gzip.open if path.suffix == ".meshgz" else open
    with opened(path, "rb") as file:
        return file.read(len(_NONCONFORMING)) != _NONCONFORMING


def conductor_attributes(groups: Groups) -> set[int]:
    """The attributes of the conductors of the mesh with ``groups``."""
    return {
        attribute
        for group in groups["pec_surfaces"].values()
        for attribute in group["attributes"]
    }


def require_same_cells(
    config: Mapping[str, Any],
    source: Mapping[str, Any],
    *,
    route: str,
    conforming: bool,
    groups: Groups,
) -> None:
    """Refuse a ground of ``config`` that Palace would add cells to the reused mesh for.

    ``source`` is that of the reused-mesh record, ``conforming`` whether the mesh file is one of conforming refinement,
    and ``groups`` are the physical groups of the mesh.

    Palace prepares a mesh of conforming refinement again as it reads it: it cuts the mesh open at the conductor
    sheets that are grounds and not open yet, and first halves cells where such a sheet is about one cell wide.  The
    file is open at the grounds of the run that solved on it, ``ground_attributes`` of ``source``.  An Eigenmode run
    has every conductor as one, and without sheets (Route B) nothing is cut, nor is an outer face of the model.
    ``palace.msh`` is no such mesh: every run prepares it for itself.

    The file tells which mesh it is, not the settings of the source, which can have reused it as its pass 1.  Then the
    run it came from may have had more grounds, and one of those is refused here though it would add no cell.
    """
    if not conforming or route != "A" or source["problem"] != ELECTROSTATIC.name:
        return
    grounds = config["Boundaries"].get("Ground", {}).get("Attributes", ())
    new = set(grounds) - set(source["ground_attributes"])
    conductors = sorted(
        {
            f"{group['entity']!r} (Net {group['net']!r})"
            for group in groups["pec_surfaces"].values()
            if new.intersection(group["attributes"])
        }
    )
    if conductors:
        raise ValueError(
            Declared(
                "the conductors " + ", ".join(conductors), _WHERE_NEW_GROUND
            ).refusal(
                "are grounds here and were not in the run whose mesh is reused. Its refinement was conforming, and "
                "Palace cuts such a mesh again at a new ground and can add cells there, so the run would not solve "
                "on the cells of that pass"
            )
        )


__all__ = ["conductor_attributes", "refined_conformingly", "require_same_cells"]
