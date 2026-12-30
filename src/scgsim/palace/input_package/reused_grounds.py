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

import hashlib
import zlib
from collections.abc import Iterator, Mapping
from itertools import chain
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
_WHERE_SOURCE = (
    "the run it comes from: reuse an earlier pass of it, with fewer elements; or run it with "
    "set_numerical(amr_nonconformal=True) and reuse that mesh"
)


def require_grounds_cut_in_file(
    config: Mapping[str, Any], mesh: Path, groups: Groups, *, recorded_sha256: str
) -> None:
    """``require_grounds_cut`` for the mesh file ``mesh`` that Palace refined; ``palace.msh`` is not read.

    The file must be the one with ``recorded_sha256``, which ``reuse_mesh()`` copied.  It is read once and to its end,
    so another file is refused as that also when it is no mesh.  A mesh of nonconforming refinement takes any grounds,
    so of it only the hash is taken: it can be larger than ``mesh_contents`` reads.

    Raises:
        ValueError: the file is not the one that was copied, or is one of conforming refinement that cannot be read
            or in which a ground is not open.
    """
    if mesh.name == MESH:
        return
    digest, contents, reason = hashlib.sha256(), None, ""
    with mesh.open("rb") as file:
        blocks = _hashed_blocks(file, digest)
        first = next(blocks, b"")
        if not _refined_nonconformingly(mesh.name, first):
            try:
                contents = mesh_contents(mesh.name, chain((first,), blocks))
            except ValueError as error:
                reason = str(error)
        for _ in blocks:  # what was not read for the contents, for the hash
            pass
    if (found := digest.hexdigest()) != recorded_sha256:
        raise ValueError(
            Declared(f"the reused mesh {mesh}", _WHERE_MESH).refusal(
                f"is not the one that was copied: {found_text(found, recorded_sha256)}"
            )
        )
    if reason:
        raise ValueError(
            Declared(f"the reused mesh {mesh}", _WHERE_SOURCE).refusal(reason)
        )
    if contents is not None:
        require_grounds_cut(config, contents, groups)


def _hashed_blocks(file: BinaryIO, digest: hashlib._Hash) -> Iterator[bytes]:
    """The bytes of ``file`` in blocks, each added to ``digest``: the hash is of the very bytes that are read."""
    while block := file.read(1 << 20):
        digest.update(block)
        yield block


def _refined_nonconformingly(name: str, start: bytes) -> bool:
    """Whether the mesh file ``name`` that begins with ``start`` is of nonconforming refinement, by its first line."""
    if name.endswith(".meshgz"):
        try:
            start = zlib.decompressobj(zlib.MAX_WBITS | 16).decompress(start, 80)
        except zlib.error:
            return False
    return start.startswith(b"MFEM NC mesh ")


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
