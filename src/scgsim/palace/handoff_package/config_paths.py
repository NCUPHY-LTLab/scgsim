"""The keys of Palace's ``config.json`` that name a file or a folder, and what a handoff package may give there.

Palace opens what these keys name, so a package may name only files of its own run folder.  The list is every
key of the config schema ``1-7-0`` (``CONFIG_SCHEMA``) whose value is free text naming a file or a folder; the
other texts of that schema are a choice from a fixed list, except ``Solver.Backend``, which names a libCEED
backend.  A newer ``CONFIG_SCHEMA`` needs the list read again.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from scgsim.contracts.palace_run_folder import CONFIG, CONFIG_SCHEMA, OUTPUT_DIR
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared, found_text, internal

LISTED_CONFIG_SCHEMA = "1-7-0"
"""The config schema the keys below were listed from."""


def require_own_paths(config: Mapping[str, Any], *, mesh: str) -> None:
    """Refuse a config that names any file or folder but the run's mesh input ``mesh`` and ``results/palace``.

    ``Model.Partitioning`` names a file with a mesh partitioning; SCGSim writes none, so a package with the key
    is refused.
    """
    if CONFIG_SCHEMA != LISTED_CONFIG_SCHEMA:
        raise RuntimeError(
            internal(
                f"the file keys of config schema {CONFIG_SCHEMA} have not been listed; the list is of "
                f"{LISTED_CONFIG_SCHEMA}"
            )
        )
    allowed: dict[tuple[str, str], tuple[str | None, ...]] = {
        ("Model", "Mesh"): (mesh,),
        ("Model", "Partitioning"): (None,),
        ("Problem", "Output"): (OUTPUT_DIR, f"{OUTPUT_DIR}/"),
    }
    for (section, key), values in allowed.items():
        found = config[section].get(key)
        if found not in values:
            raise ValueError(
                Declared(f"{CONFIG} {section}.{key}", RETURNED_RUN_FOLDER).refusal(
                    "names a file or folder that is not the run folder's own: "
                    + found_text(found, values[0])
                )
            )


__all__ = ["LISTED_CONFIG_SCHEMA", "require_own_paths"]
