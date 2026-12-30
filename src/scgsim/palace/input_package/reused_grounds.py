"""Which conductors a run on a reused mesh can have as grounds, so that Palace solves on the cells of that mesh.

Palace prepares a mesh of conforming refinement again as it reads it: it cuts the mesh open at the conductor sheets
that are grounds and not open yet, and first halves cells where such a sheet is about one cell wide.  So a conductor
that is no terminal, in Eigenmode every one, must be open in the mesh.  The mesh itself shows it: a triangle of an open
sheet has an element on one side only, and of any other on both.  A conductor that is a volume (Route B) is left out of
the mesh, which shows it as open.

``palace.msh`` every run prepares for itself, and a mesh of nonconforming refinement Palace does not prepare again.
``write_config()`` and the check of an input package both apply the rule.
"""

from __future__ import annotations

import gzip
import hashlib
import zlib
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, BinaryIO

from scgsim.contracts.palace_run_folder import MESH
from scgsim.palace.mesh.physical_groups import Groups
from scgsim.refusal import Declared, found_text

from .mesh_file import MeshContents, mesh_contents

_WHERE_NEW_GROUND = (
    "the calls to add_terminal and add_ground, and set_electrostatic(unassigned_conductor_policy=...): keep it a "
    "terminal; or run the source with set_numerical(amr_nonconformal=True) and reuse that mesh; or mesh() the new plan"
)
_WHERE_MESH = "the file reuse_mesh() copied into the run folder: reuse the mesh again in a new one"
_NONCONFORMING = b"MFEM NC mesh"
"""The start of a mesh Palace saved after nonconforming refinement."""
_NOT_COMPRESSED = (EOFError, gzip.BadGzipFile, zlib.error)
"""What ``gzip`` raises for a file that ends too early or is not compressed."""


def require_grounds_cut_in_file(
    config: Mapping[str, Any], mesh: Path, groups: Groups, *, recorded_sha256: str
) -> None:
    """``require_grounds_cut`` for the mesh file ``mesh``, when it is one of conforming refinement.

    Only such a file is read whole here, and must be the one with ``recorded_sha256``, which ``reuse_mesh()`` copied.  That any other is whole and the right one is checked by the handoff, which
    compares its SHA-256 with the record, and by the check of an input package, which reads it whole.

    Raises:
        ValueError: a ground is not open in the mesh, or a mesh of conforming refinement is not whole or not the one
            that was copied.
    """
    digest = hashlib.sha256()
    try:
        if not _refined_conformingly(mesh):
            return
        with mesh.open("rb") as file:
            contents = mesh_contents(mesh.name, _hashed_blocks(file, digest))
        if (found := digest.hexdigest()) != recorded_sha256:
            raise ValueError(
                f"is not the one that was copied: {found_text(found, recorded_sha256)}"
            )
    except (ValueError, *_NOT_COMPRESSED) as error:
        raise ValueError(
            Declared(f"the reused mesh {mesh}", _WHERE_MESH).refusal(str(error))
        ) from error
    require_grounds_cut(config, contents, groups)


def _hashed_blocks(file: BinaryIO, digest: hashlib._Hash) -> Iterator[bytes]:
    """The bytes of ``file`` in blocks, each added to ``digest``: the hash is of the very bytes that are read."""
    while block := file.read(1 << 20):
        digest.update(block)
        yield block


def _refined_conformingly(mesh: Path) -> bool:
    """Whether the file ``mesh`` is one Palace saved after conforming refinement, as its first line says."""
    if mesh.name == MESH:
        return False
    opened = gzip.open if mesh.suffix == ".meshgz" else open
    with opened(mesh, "rb") as file:
        return file.read(len(_NONCONFORMING)) != _NONCONFORMING


def require_grounds_cut(
    config: Mapping[str, Any], contents: MeshContents, groups: Groups
) -> None:
    """Refuse a conductor that is no terminal of ``config`` and not open in the mesh with ``contents`` and ``groups``.

    Raises:
        ValueError: there is one, so Palace would cut the mesh again at it and could add cells.
    """
    terminals = {
        attribute
        for terminal in config["Boundaries"].get("Terminal", ())
        for attribute in terminal["Attributes"]
    }
    not_open = contents.uncut - terminals
    conductors = sorted(
        {
            f"{group['entity']!r} (Net {group['net']!r})"
            for group in groups["pec_surfaces"].values()
            if not_open.intersection(group["attributes"])
        }
    )
    if conductors:
        raise ValueError(
            Declared(
                "the conductors " + ", ".join(conductors), _WHERE_NEW_GROUND
            ).refusal(
                "are grounds here, and the reused mesh is not cut open at them. It is one of conforming refinement, "
                "and Palace cuts such a mesh again at a new ground and can add cells there, so the run would not "
                "solve on the cells of that pass"
            )
        )


__all__ = ["require_grounds_cut", "require_grounds_cut_in_file"]
