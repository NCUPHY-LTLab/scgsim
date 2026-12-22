"""The definition of ``scgsim.palace.result-summary.v1``: one set of records gives the shipped schema and its digest.

That each written summary conforms is checked where it is written, by ``palace_result_summary_support``.
"""

from __future__ import annotations

import copy
import runpy
from collections.abc import Iterator
from pathlib import Path

import jsonschema
import pytest
from palace_driven_runs_support import UNIFORM_RUN
from palace_result_summary_support import SCHEMA_FILE, validator
from test_palace_result_summary_driven import summary_of

from scgsim.contracts.record_schema import schema_digest, schema_text
from scgsim.palace.result_summary.null_reasons import NullReasons
from scgsim.palace.result_summary.records import RESULT_SUMMARY_SCHEMA
from scgsim.palace.result_summary.schema import SCHEMA_DIGEST, result_summary_schema

GENERATOR = Path(__file__).parents[1] / "scripts/generate_result_summary_schema.py"

FREE_TEXTS = {
    # SCGSim's own words: versions, ids it made, its explanations and reasons.
    "scgsim_version",
    "handoff_id",
    "handoff_scgsim_version",
    "input_scgsim_version",
    "explanation",
    "null_reasons",
    # What Palace prints as its version, and the release SCGSim knows it by.
    "version",
    "upstream_release",
    # Names the user gave in the layout and the plan, or SCGSim made of them.
    "name",
    "criterion",
    "net",
    "nets",
    "conductors",
    "id",
}
"""Every field that can hold any text, with where the text comes from; none is a path, a computer or a person."""


@pytest.fixture(scope="module")
def summary(tmp_path_factory) -> dict:
    """One valid summary, for each test to break a copy of."""
    return summary_of(UNIFORM_RUN, tmp_path_factory.mktemp("summary"))


def test_the_schema_file_is_the_schema_derived_from_the_records(capsys):
    """After a change to the records run scripts/generate_result_summary_schema.py; its ``--check`` says so."""
    assert SCHEMA_FILE.read_text(encoding="utf-8") == schema_text(
        result_summary_schema()
    )
    assert runpy.run_path(str(GENERATOR))["main"](["--check"]) == 0
    assert "is current" in capsys.readouterr().out


def test_the_definition_does_not_change_without_a_new_version():
    """When this fails the definition changed: raise ``RESULT_SUMMARY_SCHEMA`` and pin the digest this prints.

    A change of wording alone keeps the version; a page that reads the file is not affected by it.
    """
    derived = schema_digest(result_summary_schema())
    assert derived == SCHEMA_DIGEST, (
        f"the summary's definition changed; raise the version and pin {derived}"
    )


def test_the_schema_is_a_draft_2020_12_schema_of_the_one_version():
    """The title and the ``schema`` field name the version, so a reader can refuse any other."""
    schema = result_summary_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["title"] == RESULT_SUMMARY_SCHEMA
    assert schema["properties"]["schema"] == {"const": RESULT_SUMMARY_SCHEMA}


def _without(*path: str):
    def change(summary: dict) -> None:
        for key in path[:-1]:
            summary = summary[key]
        del summary[path[-1]]

    return change


def _with(value: object, *path: str):
    def change(summary: dict) -> None:
        for key in path[:-1]:
            summary = summary[key]
        summary[path[-1]] = value

    return change


@pytest.mark.parametrize(
    "change",
    [
        _with("scgsim.palace.result-summary.v2", "schema"),
        _without("convergence", "verdict"),
        _with("pass limit reached", "convergence", "verdict"),
        _with("not_converged", "convergence", "stop_reason"),
        _with("node17", "run", "host"),
        _without("physics", "conventions", "time_dependence"),
        _with("exp(-i*omega*t)", "physics", "conventions", "time_dependence"),
        _with([50.0], "physics", "frequencies_ghz"),
        _with("6.0", "resources", "solve_time_second"),
        _with("/runs/job-17", "source", "input_id"),
    ],
)
def test_the_schema_refuses_what_the_format_does_not_allow(summary, change):
    """A missing or unknown field, another version, a value outside its list, a number as text."""
    broken = copy.deepcopy(summary)
    change(broken)
    validator().validate(summary)
    with pytest.raises(jsonschema.ValidationError):
        validator().validate(broken)


def test_every_field_of_free_text_is_one_whose_source_was_looked_at():
    """A new field that can hold any text fails here until its source is checked for names of a computer or a person."""
    assert set(_free_texts(result_summary_schema())) == FREE_TEXTS


def _free_texts(schema: object, field: str = "") -> Iterator[str]:
    """The names of the fields whose text the schema does not hold to a list or a pattern."""
    if isinstance(schema, list):
        for item in schema:
            yield from _free_texts(item, field)
        return
    if not isinstance(schema, dict):
        return
    kinds = schema.get("type")
    if "string" in ([kinds] if isinstance(kinds, str) else kinds or []) and not (
        {"enum", "const", "pattern"} & set(schema)
    ):
        yield field
    for name, item in schema.get("properties", {}).items():
        yield from _free_texts(item, name)
    for keyword in ("items", "additionalProperties", "oneOf", "anyOf"):
        yield from _free_texts(schema.get(keyword), field)
    for item in schema.get("$defs", {}).values():
        yield from _free_texts(item)


def test_a_null_without_a_reason_cannot_be_written():
    """The writer's own guard: a null nobody explained, or a reason for a value that is there, stops the file."""
    with pytest.raises(ValueError, match="do not match the reasons"):
        NullReasons().attached({"value": None})
    why = NullReasons()
    why.null("value", "not measured")
    with pytest.raises(ValueError, match="do not match the reasons"):
        why.attached({"value": 1.0})
    assert why.attached({"value": None}) == {
        "value": None,
        "null_reasons": {"value": "not measured"},
    }
