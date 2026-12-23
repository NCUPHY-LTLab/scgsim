"""Whether a text in the records of an input package has a path of a computer in it.

A package goes to other people and computers, so it names no folder of the one it was written on.  SCGSim writes the
files of a run folder by their place in it.  What the user chose, such as the name of a terminal or a parameter of
a recipe or the note of a correction, is looked at too.  Such a text can have a slash for other reasons, so this
finds the usual forms of a path and not every one: a slash inside a word, as in ``chip/pad``, is accepted, and one
that starts a word is not.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any

from scgsim.refusal import found_text

from .problems import Problems

_STARTS = (
    r"(?!(?<=\+)/-|(?<=-)/\+)/[^\s/\"'`]",  # /data/x, and not the slash of +/- or "/"
    r"(?<=\S)/\s+\w",  # "/ data/x", and not the slash of a / b
    r"\\+[^\s\\]",  # \data\x and \\server\x
    r"(?<!http:)(?<!https:)//+[^\s/]",  # //server/x, which is no web address
    r"~[^/\\\s]*[/\\]",  # ~/x and ~me/x
    r"[$%][^/\\\s]+[/\\]",  # $HOME/x and %TEMP%\x
    r"\.[/\\]",  # ./x
    r"(?i:file:)",
)
"""How a path starts."""
_NOT_IN_A_NAME = r"""(?<![\w.%$°/\\])(?<![\w)\]}][)\]}>|'"+*-])"""
"""Not right after a name or a unit, where a slash is part of it: ``chip/pad``, ``|a|/|b|``, ``%/K``."""
_PATH = re.compile(
    r"^\s*/"
    rf"|{_NOT_IN_A_NAME}(?:{'|'.join(_STARTS)})"
    r"""|(?<!\w)[rbfuRBFU]{1,2}["'`][/\\](?!["'`])"""  # r"/data/x"
    r"|:[/\\](?!/)"  # C:\x, and not https://
    r"|[/\\]\.\.(?:[/\\]|$)|(?<![\w.])\.\.[/\\]"  # Up a folder.
    r"|[/\\](?i:home|users)[/\\]"  # The next word is the name of a user.
)


def note_local_paths(records: Mapping[str, Any], problems: Problems) -> None:
    """Note each text of the ``records`` with a path of a computer in it."""
    for path, record in records.items():
        for place, text in _texts(record, ""):
            if _PATH.search(text):
                problems.add(
                    f"{path}#{place}",
                    "not_allowed_value",
                    f"a text must not have a path of a computer in it; {found_text(text)}",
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
