"""Whether the run folder still holds what the simulation wrote into it, asked before a call goes on from there."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_run_folder import CONFIG, REUSED_MESH_RECORD, read_json
from scgsim.refusal import Declared, found_text

from ..input_package.problems import differences
from ..mesh.build import MeshBuildResult

_WHERE_MESH_AGAIN = "the run folder: call mesh() or reuse_mesh() again"
_WHERE_REUSE_AGAIN = "the run folder: call reuse_mesh() again, into an empty folder"
_WHERE_CONFIG_AGAIN = "the run folder: call write_config() again"
_FREE_SECTION = "Solver"
"""The one section of the config that cannot change the cells Palace solves on.  People set there what SCGSim has no
argument for."""


def require_mesh_files(mesh: MeshBuildResult) -> None:
    """Refuse a mesh whose mesh input, mesh manifest or reused-mesh record is gone from the run folder or no longer reads.

    The config is written beside the mesh and the handoff seals both with the manifest, so a run folder
    changed after ``mesh()`` or ``reuse_mesh()`` is refused before anything is written into it.  The record must be
    the one ``reuse_mesh()`` wrote: what reads the folder later cannot tell a missing or another valid one.  It names
    the SHA-256 of the mesh, which the handoff and the input package compare with the file.
    """
    reused = mesh.reused_mesh_record
    record_path = mesh.output_dir / REUSED_MESH_RECORD
    paths = [mesh.mesh_path, mesh.mesh_manifest_path]
    for path in paths if reused is None else [*paths, record_path]:
        if not path.is_file():
            raise FileNotFoundError(
                Declared(f"The current {path.name}", _WHERE_MESH_AGAIN).refusal(
                    f"is missing from {mesh.output_dir}: call mesh() or reuse_mesh() again"
                )
            )
    # Only a check: parsing refuses a manifest that no longer reads as JSON; its content is not needed here.
    json.loads(mesh.mesh_manifest_path.read_text(encoding="utf-8"))
    if reused is not None:
        _require_record_of_reuse(record_path, reused)


def _require_record_of_reuse(path: Path, written: Mapping[str, Any]) -> None:
    """Refuse a reused-mesh record at ``path`` with another content than ``reuse_mesh()`` has ``written``."""
    changed = {
        place: (found, expected)
        for place, found, expected in differences(read_json(path), written)
    }
    if changed:
        # The pass says most to the user, where it is another one.
        place = "source.pass" if "source.pass" in changed else next(iter(changed))
        raise ValueError(
            Declared(f"The current {path.name}", _WHERE_REUSE_AGAIN).refusal(
                f"is not the one reuse_mesh() wrote: {place}: {found_text(*changed[place])}"
            )
        )


def require_config_of_reuse(mesh: MeshBuildResult, written: Mapping[str, Any]) -> None:
    """Refuse a ``config.json`` on a reused mesh that is not the one ``written``, but for its ``Solver``.

    The record of the mesh says on which cells the run solves, and every other section could change them, by a
    refinement or a new ground.  A run on a mesh of its own promises no cells.
    """
    path = mesh.output_dir / CONFIG
    if mesh.reused_mesh_record is None or not path.is_file():
        return  # The handoff refuses a config that is gone.
    found = read_json(path)
    changed = sorted(
        section
        for section in {*found, *written} - {_FREE_SECTION}
        if found.get(section) != written.get(section)
    )
    if changed:
        raise ValueError(
            Declared(f"{CONFIG} on a reused mesh", _WHERE_CONFIG_AGAIN).refusal(
                f"is not the one write_config() wrote in {', '.join(changed)}, which can change the cells Palace "
                f"solves on; only {_FREE_SECTION} may differ"
            )
        )


__all__ = ["require_config_of_reuse", "require_mesh_files"]
