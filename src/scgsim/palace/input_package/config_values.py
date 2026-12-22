"""What ``config.json`` of an input package may say: what SCGSim writes, and no file but the run folder's own.

Only the keys SCGSim writes are taken, each in its place (``config.config_keys``), so no other key can add work or
change the solve unseen.  Palace opens the files its config names.  SCGSim writes two of them, the mesh and the
output folder, and each has one allowed value.  Every other text it writes is the name of a choice (``GMRES``,
``Linear``, ``MA``), so any other text must be a plain word, which is no path and no command.
"""

from __future__ import annotations

import re
from typing import Any

from scgsim.contracts.palace_run_folder import CONFIG, OUTPUT_DIR
from scgsim.palace.config.config_keys import config_values
from scgsim.refusal import found_text

from .problems import Problems

_Position = tuple[str | int, ...]
_PLAIN_WORD = re.compile(r"[A-Za-z0-9 _+-]{0,64}")

_REFINEMENT = ("Model", "Refinement")
_LEAST = {("Solver", "Order"): 1, (*_REFINEMENT, "MaxIts"): 0}
"""The numbers the model summary shows, each with its least value."""


def note_config_values(
    config: dict[str, Any], problem: str, *, mesh: str, problems: Problems
) -> None:
    """Note each value of the ``config`` of ``problem`` a package may not have; ``mesh`` is the package's mesh."""
    own: dict[_Position, str | int] = {
        ("Model", "Mesh"): mesh,
        ("Problem", "Output"): OUTPUT_DIR,
        (*_REFINEMENT, "UniformLevels"): 0,
    }
    missing: dict[_Position, object] = {**own, **_LEAST}
    for position, value, refusal in config_values(config, problem):
        missing.pop(position, None)
        if refusal is not None:
            note = refusal
        elif position in own and repr(value) != repr(own[position]):
            note = f"must be {own[position]!r}; {found_text(value)}"  # repr tells 0 from False.
        elif position in _LEAST and (
            type(value) is not int or value < _LEAST[position]
        ):
            note = f"must be a whole number of at least {_LEAST[position]}; {found_text(value)}"
        elif position not in own and not _is_plain(value):
            note = (
                "a text must be a plain word of at most 64 letters, digits, spaces, '_', '+' and '-'; "
                + found_text(value)
            )
        else:
            continue
        problems.add(_path(position), "not_allowed_value", note)
    for position, expected in missing.items():
        problems.add(
            _path(position), "not_allowed_value", f"must be there, such as {expected!r}"
        )


def _is_plain(value: object) -> bool:
    """Whether ``value`` is a plain word, or no text at all."""
    return not isinstance(value, str) or _PLAIN_WORD.fullmatch(value) is not None


def _path(position: _Position) -> str:
    """The path of a problem at ``position`` of the config, a JSON pointer after the file's name."""
    steps = (str(step).replace("~", "~0").replace("/", "~1") for step in position)
    return f"{CONFIG}#/{'/'.join(steps)}"


__all__ = ["note_config_values"]
