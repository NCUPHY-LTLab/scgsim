"""The JSON Schema of the result summary, derived from :mod:`.records`, and the digest that pins the version.

The file ``result-summary.schema.json`` beside this module is ``schema_text`` of this schema, written by
``scripts/generate_result_summary_schema.py``.  A test derives the schema again and compares it with
``SCHEMA_DIGEST``, so any change to a record, a field, an enum, a bound or a description fails until the version
is raised in :mod:`.records`, or the change is one of wording alone, and the new digest is pinned here.
"""

from typing import Any, Final

from scgsim.contracts.record_schema import record_schema

from .records import RESULT_SUMMARY_SCHEMA, ResultSummary

SCHEMA_FILE: Final = "result-summary.schema.json"
SCHEMA_DIGEST: Final = (
    "sha256:2bbed65a166efdc553ca14ef4904778fa99deebc9c6ea5dbfedd2af45baa1d4e"
)
"""The digest of the schema of ``RESULT_SUMMARY_SCHEMA`` (``record_schema.schema_digest``)."""


def result_summary_schema() -> dict[str, Any]:
    """The JSON Schema of a result summary, derived afresh from :class:`.records.ResultSummary`."""
    return record_schema(ResultSummary, RESULT_SUMMARY_SCHEMA)
