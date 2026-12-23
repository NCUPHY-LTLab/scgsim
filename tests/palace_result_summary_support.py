"""Read a result summary as a program outside SCGSim would, and check the rules every summary keeps.

``read_summary`` reads the file with nothing of SCGSim but its schema file, and holds it to the four rules of the
format: it conforms to the JSON Schema, every null has a reason, it is JSON other languages read (no NaN or
Infinity), and it says nothing of the computer, the user or the folders it was written on.
"""

from __future__ import annotations

import getpass
import json
import re
import socket
from collections.abc import Iterator
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import Any

import jsonschema

from scgsim.palace import write_result_summary

SCHEMA_FILE = files("scgsim.palace.result_summary") / "result-summary.schema.json"


@cache
def validator() -> jsonschema.Draft202012Validator:
    """The validator of the schema file the package ships."""
    return jsonschema.Draft202012Validator(json.loads(SCHEMA_FILE.read_text("utf-8")))


def read_summary(path: Path, *folders: Path) -> dict[str, Any]:
    """The summary in ``path``, checked; ``folders`` are the ones of the test, which the file may not name."""

    def refuse(constant: str) -> None:
        raise AssertionError(f"{constant} is not JSON")

    text = path.read_text(encoding="utf-8")
    summary = json.loads(text, parse_constant=refuse)
    validator().validate(summary)
    check_nulls(summary)
    check_private(summary, path.parent, *folders)
    return summary


def summary_of(run, tmp_path: Path, *hidden: Path) -> dict[str, Any]:
    """The checked summary of the run's folder."""
    path = write_result_summary(
        run.root, tmp_path / "summary.json", expected_handoff_id=run.handoff_id
    )
    return read_summary(path, tmp_path, *hidden)


def check_nulls(summary: Any) -> None:
    """Every null field of every record has its own reason, and no other field has one."""
    for where, record in records(summary):
        nulls = {field for field, value in record.items() if value is None}
        reasons = record.get("null_reasons", {})
        assert set(reasons) == nulls, where
        assert all(reason.strip() for reason in reasons.values()), where


def check_private(summary: Any, *folders: Path) -> None:
    """No text names the computer, the user or an absolute path, of these folders or of any other.

    A name is looked for as a word, since a short user name may be part of one ("compatibility").  The user of
    GitHub's computers, ``runner``, is also what the explanations call SCGSim's own program, so there only the home
    folder tells.
    """
    forbidden = {
        str(Path.home()),
        *({socket.gethostname(), getpass.getuser()} - {"runner"}),
        *(str(folder) for folder in folders),
        *(str(folder.resolve()) for folder in folders),
    }
    for where, text in texts(summary):
        for word in forbidden:
            found = re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text)
            assert found is None, f"{where}: {text}"
        assert not text.startswith("/") and " /" not in text, f"{where}: {text}"


def records(value: Any, where: str = "$") -> Iterator[tuple[str, dict[str, Any]]]:
    """Every record of the file with its place; the reasons of a record are not one."""
    if isinstance(value, dict):
        yield where, value
        for key, item in value.items():
            if key != "null_reasons":
                yield from records(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from records(item, f"{where}[{index}]")


def texts(value: Any, where: str = "$") -> Iterator[tuple[str, str]]:
    """Every text of the file, keys too, with its place."""
    if isinstance(value, str):
        yield where, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield where, key
            yield from texts(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from texts(item, f"{where}[{index}]")
