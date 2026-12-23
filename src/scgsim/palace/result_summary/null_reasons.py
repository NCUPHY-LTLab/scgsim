"""The one way a field of the summary is null: the record it is in says why, under ``null_reasons``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from scgsim.refusal import internal


class NullReasons:
    """Why the null fields of one record are null, gathered while the record is built.

    ``null`` stands where the value would: it notes the reason and gives the None the field holds.  ``attached``
    then adds the reasons to the finished record, and refuses a record with a null no reason was given for, so
    no number can go missing without a word.
    """

    def __init__(self) -> None:
        self._reasons: dict[str, str] = {}

    def null(self, field: str, reason: str) -> None:
        """Null for ``field``, because of ``reason``."""
        self._reasons[field] = reason

    def attached[Record: Mapping[str, Any]](self, record: Record) -> Record:
        """``record`` with ``null_reasons`` when any of its fields is null."""
        nulls = {field for field, value in record.items() if value is None}
        if nulls != set(self._reasons):
            raise ValueError(
                internal(
                    f"the null fields {sorted(nulls)} of a summary record do not match the reasons given for "
                    f"{sorted(self._reasons)}"
                )
            )
        if not nulls:
            return record
        return cast(Record, {**record, "null_reasons": dict(self._reasons)})
