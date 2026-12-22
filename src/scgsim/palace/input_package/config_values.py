"""What ``config.json`` of an input package may say: names and numbers, and no file but the run folder's own.

Palace opens the files its config names.  SCGSim writes two of them, the mesh and the output folder, and each has
one allowed value.  Every other text SCGSim writes there is the name of a choice (``GMRES``, ``Linear``, ``MA``),
so any other key and text must be a plain word: whatever key a config schema adds, its value cannot be a path or
a command.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

from scgsim.contracts.palace_run_folder import CONFIG, OUTPUT_DIR
from scgsim.refusal import found_text

from .problems import Problems

_Position = tuple[str | int, ...]
_PLAIN_WORD = re.compile(r"[A-Za-z0-9 _+-]{0,64}")
_NEVER_WRITTEN = (("Model", "Partitioning"), ("Solver", "Backend"))
"""The keys that name a file with a mesh partitioning and a libCEED backend; SCGSim writes neither."""

_REFINEMENT = ("Model", "Refinement")
_REFINEMENT_KEYS = {
    "UniformLevels",
    "MaxIts",
    "Nonconformal",
    "MaxNCLevels",
    "Tol",
    "SaveAdaptIterations",
    "SaveAdaptMesh",
    "UpdateFraction",
}
"""The keys SCGSim writes there.  Palace has others that refine the mesh before the first solve, which the model
summary would not show."""
_LEAST = {("Solver", "Order"): 1, (*_REFINEMENT, "MaxIts"): 0}
"""The numbers the model summary shows, each with its least value."""


def note_config_values(
    config: dict[str, Any], *, mesh: str, problems: Problems
) -> None:
    """Note each value of ``config`` a package may not have; ``mesh`` is the package's mesh."""
    own: dict[_Position, str | int] = {
        ("Model", "Mesh"): mesh,
        ("Problem", "Output"): OUTPUT_DIR,
        (*_REFINEMENT, "UniformLevels"): 0,
    }
    missing: dict[_Position, object] = {**own, **_LEAST}
    for position, value in _values(config):
        problem = None
        if position in _NEVER_WRITTEN:
            problem = "SCGSim never writes this key, and a package may not have it, null included"
        elif position in own:
            del missing[position]
            if repr(value) != repr(own[position]):  # repr tells 0 from False.
                problem = f"must be {own[position]!r}; {found_text(value)}"
        elif position in _LEAST:
            del missing[position]
            if type(value) is not int or value < _LEAST[position]:
                problem = f"must be a whole number of at least {_LEAST[position]}; {found_text(value)}"
        elif position[:-1] == _REFINEMENT and position[-1] not in _REFINEMENT_KEYS:
            problem = "SCGSim never writes this key, and a package may not have it"
        elif not _is_plain(position[-1]):
            problem = f"the key must be a plain word; {found_text(position[-1])}"
        elif not _is_plain(value):
            problem = (
                "a text must be a plain word of at most 64 letters, digits, spaces, '_', '+' and '-'; "
                + found_text(value)
            )
        if problem is not None:
            problems.add(_path(position), "not_allowed_value", problem)
    for position, expected in missing.items():
        problems.add(
            _path(position), "not_allowed_value", f"must be there, such as {expected!r}"
        )


def _values(config: dict[str, Any]) -> Iterator[tuple[_Position, Any]]:
    """Every value inside ``config``, objects and lists included, with its position.

    It walks without recursion and keeps no list of the values, so a hostile config costs no more memory here.
    """
    position: list[str | int] = []
    walks: list[Iterator[tuple[str | int, Any]]] = [iter(config.items())]
    while walks:
        item = next(walks[-1], None)
        if item is None:
            walks.pop()
            position = position[:-1]
            continue
        position.append(item[0])
        yield tuple(position), item[1]
        if isinstance(item[1], dict):
            walks.append(iter(item[1].items()))
        elif isinstance(item[1], list):
            walks.append(iter(enumerate(item[1])))
        else:
            position.pop()


def _is_plain(value: object) -> bool:
    """Whether ``value`` is a plain word, or no text at all."""
    return not isinstance(value, str) or _PLAIN_WORD.fullmatch(value) is not None


def _path(position: _Position) -> str:
    """The path of a problem at ``position`` of the config, a JSON pointer after the file's name."""
    steps = (str(step).replace("~", "~0").replace("/", "~1") for step in position)
    return f"{CONFIG}#/{'/'.join(steps)}"


__all__ = ["note_config_values"]
