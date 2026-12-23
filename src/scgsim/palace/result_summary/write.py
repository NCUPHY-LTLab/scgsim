"""The result summary as a file: compact JSON, a size limit the caller may set, and a new file or none at all."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from scgsim.palace.results.folder_at_rest import folder_at_rest
from scgsim.palace.results.resolved_records import ResolvedRunData
from scgsim.palace.results.unfinished_run import (
    UnfinishedRunData,
    read_returned_run,
)
from scgsim.publish import final_path, is_taken, publish
from scgsim.refusal import Declared

from .records import ResultSummary
from .summary import result_summary

_WHERE_RUN_CALL = "the call to write_result_summary"
_WHERE_RESULT = "the call to write_summary"
_WHERE_PATH = "the path of the summary"
_WHERE_LIMIT = "the max_bytes of the summary"


def write_result_summary(
    run_dir: str | Path,
    path: str | Path,
    *,
    expected_handoff_id: str,
    max_bytes: int | None = None,
) -> Path:
    """Write the summary of the run in ``run_dir``, completed or not, to the new JSON file ``path``; return the path.

    A completed run is read as ``resolve_palace_result`` reads it, and its summary is the one
    ``result.write_summary(path)`` writes.  A run that failed gives a summary that says how it ended, without
    physics.  So does a folder without a record of an end, whose ``run.status`` is ``not_recorded``: a job that was
    cancelled before its script could record it leaves such a folder, and so does one that has not run.  When the
    records beside a missing receipt say that a run has ended, the receipt may have been left behind, and the folder
    is refused.

    ``max_bytes``, a whole number above 0, is the most the file may have; there is no limit by default.  The file is
    complete when the call returns; on a file system without hard links, a program that watches the folder can see it
    before that.

    Raises:
        FileExistsError: ``path`` is there already.
        FileNotFoundError: a file of the run folder is missing, or the folder ``path`` goes in is not there.
        ValueError: the folder is of another handoff, a file in it changed since the run ended or while it was
            read, or the summary is larger than ``max_bytes``; nothing is written.
    """
    target = _checked_target(path, max_bytes)
    root = Path(run_dir).expanduser().resolve()
    # One look over the reading and all that is taken from the folder for the summary.
    with folder_at_rest(root):
        run = read_returned_run(
            root, expected_handoff_id=expected_handoff_id, where=_WHERE_RUN_CALL
        )
        content = summary_bytes(result_summary(run))
    return _write_new(content, target, max_bytes)


def write_resolved_summary(
    resolved: ResolvedRunData, path: str | Path, *, max_bytes: int | None = None
) -> Path:
    """Write the summary of a run that was read before, as ``write_result_summary`` does; return the path.

    The run folder is read again, since anything may have happened to it, and must still hold the same run: a
    handoff that was run once more in the same folder has another receipt.
    """
    target = _checked_target(path, max_bytes)
    root, records = resolved.run_dir, resolved.provenance
    with folder_at_rest(root):
        run = read_returned_run(
            root,
            expected_handoff_id=records.handoff_metadata["handoff_id"],
            where=_WHERE_RESULT,
        )
        if (
            isinstance(run, UnfinishedRunData)
            or run.provenance.returned_receipt != records.returned_receipt
        ):
            raise ValueError(
                Declared(f"run folder {root}", _WHERE_RESULT).refusal(
                    "holds another run than the one this result was read from: read it with "
                    "resolve_palace_result again"
                )
            )
        content = summary_bytes(result_summary(run))
    return _write_new(content, target, max_bytes)


def _write_new(content: bytes, target: Path, max_bytes: int | None) -> Path:
    """Write ``content`` to the new file ``target`` when it is within ``max_bytes``."""
    if max_bytes is not None and len(content) > max_bytes:
        raise ValueError(
            Declared("result summary", _WHERE_LIMIT).refusal(
                f"is {len(content)} bytes, more than the {max_bytes} bytes allowed; nothing was written"
            )
        )
    # Not named after the target, whose name may be as long as the file system allows.
    with tempfile.TemporaryDirectory(
        prefix=".scgsim-", dir=target.parent, ignore_cleanup_errors=True
    ) as temporary:
        staged = Path(temporary) / "summary.json"
        staged.write_bytes(content)
        try:
            publish(staged, target)
        except FileExistsError as error:
            raise FileExistsError(_in_the_way(target)) from error
    return target


def summary_bytes(summary: ResultSummary) -> bytes:
    """The file's bytes: compact JSON in UTF-8, fields in the order of the records, a newline at the end.

    A number is written with the digits that read back as the same float, and one JSON has no text for is refused.
    """
    text = json.dumps(
        summary, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return (text + "\n").encode("utf-8")


def _checked_target(path: str | Path, max_bytes: int | None) -> Path:
    """The path to write, checked with the limit before any of the work: nothing may be there."""
    if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 1):
        raise ValueError(
            Declared("max_bytes", _WHERE_LIMIT).refusal(
                f"must be a whole number of bytes above 0, or None for no limit; got {max_bytes!r}"
            )
        )
    target = final_path(path)
    if is_taken(target):
        raise FileExistsError(_in_the_way(target))
    return target


def _in_the_way(target: Path) -> str:
    return Declared(f"result summary {target}", _WHERE_PATH).refusal(
        "a file is there already and is not replaced"
    )


__all__ = ["summary_bytes", "write_resolved_summary", "write_result_summary"]
