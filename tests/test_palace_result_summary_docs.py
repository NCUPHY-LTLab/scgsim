"""The pages about the result summary describe the format the package writes.

The reference page lists every field and every word a field can hold, in both languages, and the examples of the
pages are the recorded file of a real run, shortened.  The recorded files of ``fixtures/palace_result_summary`` also
hold the format to what it was when they were written.  The Driven one holds the output of a real Palace run
(``fixtures/palace_driven_runs/r1_order1_uniform5``), which a stand-in for Palace returned, so its two hashes of
Palace are the stand-in's.  In the other two every number is a stand-in's and none is physics.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from palace_result_summary_support import read_summary

from scgsim.palace.result_summary.schema import result_summary_schema
from scgsim.palace.results.artifacts import require_receipt_file

REPOSITORY = Path(__file__).parents[1]
RECORDED = Path(__file__).parent / "fixtures/palace_result_summary"
LANGUAGES = [REPOSITORY / "docs", REPOSITORY / "zh-TW/docs"]
REFERENCE = "reference/specs/result-summary.qmd"
GUIDE = "guides/convergence-and-reports.qmd"
RUN_ELSEWHERE = "guides/run-elsewhere.qmd"

in_both_languages = pytest.mark.parametrize(
    "docs", LANGUAGES, ids=["English", "Chinese"]
)


@pytest.mark.parametrize("problem", ["electrostatic", "eigenmode", "driven"])
def test_a_recorded_file_still_conforms(problem):
    """A file the first release of this version wrote is read by the schema of every later one."""
    summary = read_summary(RECORDED / f"{problem}.json")
    assert summary["source"]["problem"].lower() == problem
    assert summary["physics"] is not None


@in_both_languages
def test_the_reference_lists_every_field_and_every_word(docs):
    """A field or a word added to the format fails here until both pages explain it."""
    page = (docs / REFERENCE).read_text(encoding="utf-8")
    explained = set(re.findall(r"`([^`\n]+)`", _without_code_blocks(page)))
    missing = set(_vocabulary(result_summary_schema())) - explained
    assert not missing


def _vocabulary(schema: Any) -> Iterator[str]:
    """The name of every field, and every value of a field that holds one of a list of words."""
    if isinstance(schema, list):
        for item in schema:
            yield from _vocabulary(item)
    elif isinstance(schema, dict):
        yield from schema.get("properties", {})
        yield from (word for word in schema.get("enum", []) if isinstance(word, str))
        for value in schema.values():
            yield from _vocabulary(value)


def _without_code_blocks(page: str) -> str:
    return re.sub(r"^```.*?^```$", "", page, flags=re.DOTALL | re.MULTILINE)


@in_both_languages
def test_the_reference_example_is_the_recorded_file(docs):
    """Whole, but for the last three frequencies, the end of the id and the two hashes."""
    example = _example(docs / REFERENCE)
    recorded = _recorded_driven()
    for series in ("frequencies_hertz", "s_real", "s_imag"):
        del recorded["physics"][series][2:]
    _shorten(recorded["source"], example["source"], "handoff_id")
    for field in ("executable_sha256", "binary_sha256"):
        _shorten(recorded["palace"], example["palace"], field)
    assert example == recorded


def _shorten(recorded: dict[str, Any], example: dict[str, Any], field: str) -> None:
    """Cut the recorded id as the page does, after checking that the page shows its beginning."""
    shown = example[field].removesuffix("…")
    assert recorded[field].startswith(shown) and shown != example[field]
    recorded[field] = example[field]


@in_both_languages
def test_the_guide_example_is_a_part_of_the_recorded_file(docs):
    """The guide leaves fields out and changes none."""
    _assert_part(_example(docs / GUIDE), _recorded_driven())


def _assert_part(part: Any, whole: Any) -> None:
    """``part`` has some of the fields of ``whole`` and the beginning of its lists of numbers, with equal values."""
    if isinstance(part, dict):
        for field, value in part.items():
            _assert_part(value, whole[field])
    elif isinstance(part, list):
        assert part == whole[: len(part)]
    else:
        assert part == whole


def _example(page: Path) -> dict[str, Any]:
    """The one JSON block of a page that is a summary."""
    blocks = re.findall(
        r"^```json\n(.*?)^```$",
        page.read_text(encoding="utf-8"),
        re.DOTALL | re.MULTILINE,
    )
    (summary,) = [block for block in blocks if "result-summary.v1" in block]
    return json.loads(summary)


def _recorded_driven() -> dict[str, Any]:
    return json.loads((RECORDED / "driven.json").read_text(encoding="utf-8"))


@in_both_languages
def test_the_guide_quotes_the_message_of_a_missing_file(docs, tmp_path):
    """The message a reader compares with the one on their screen."""
    page = " ".join((docs / RUN_ELSEWHERE).read_text(encoding="utf-8").split())
    with pytest.raises(FileNotFoundError) as refusal:
        require_receipt_file(tmp_path, "logs/palace-manual.log")
    assert f"FileNotFoundError: {refusal.value}" in page
