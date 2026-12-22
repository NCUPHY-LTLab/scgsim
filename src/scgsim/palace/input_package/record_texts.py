"""Whether a text in the records of an input package is a path of a computer.

A package goes to other people and computers, so it names no folder of the one it was written on.  SCGSim writes the
files of a run folder by their place in it.  A name the user chose, such as that of a terminal, is looked at too.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any

from scgsim.refusal import found_text

from .problems import Problems

_START_OF_A_PATH = re.compile(r"\s*(?:/|~[^/\s]*/|\\\\|[A-Za-z]:[/\\]|file:)")


def note_local_paths(records: Mapping[str, Any], problems: Problems) -> None:
    """Note each text of the ``records`` that starts as a path of a computer does."""
    for path, record in records.items():
        for place, text in _texts(record, ""):
            if _START_OF_A_PATH.match(text):
                problems.add(
                    f"{path}#{place}",
                    "not_allowed_value",
                    f"a text must not start as a path of a computer does; {found_text(text)}",
                )


def _texts(value: object, place: str) -> Iterator[tuple[str, str]]:
    """Every text in ``value``, the names of its fields too, and the JSON pointer to each."""
    if isinstance(value, str):
        yield place, value
    elif isinstance(value, Mapping):
        for name, inside in value.items():
            step = f"{place}/{name.replace('~', '~0').replace('/', '~1')}"
            yield step, name
            yield from _texts(inside, step)
    elif isinstance(value, list):
        for number, inside in enumerate(value):
            yield from _texts(inside, f"{place}/{number}")


__all__ = ["note_local_paths"]
