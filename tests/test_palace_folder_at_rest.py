"""A run folder that changes while it is read gives no result: what was compared would not be what was read."""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

import pytest
from palace_stop_support import prepared_run, run_script

from scgsim.contracts.palace_run_folder import (
    OUTPUT_DIR,
    RETURNED_RECEIPT,
    output_table,
    read_json,
)
from scgsim.palace import resolve_palace_result, write_result_summary
from scgsim.palace.results import recorded_passes, resolve, unfinished_run
from scgsim.palace.results.artifacts import recorded_bytes
from scgsim.palace.results.folder_at_rest import folder_at_rest

TABLE = output_table("terminal-C")
CHANGED = "changed while it was read"

runs_the_script = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the runner's stop is checked through /proc",
)


# ---- What counts as a change ---------------------------------------------------------------------------------


@pytest.fixture
def folder(tmp_path) -> Path:
    """A run folder in outline: a table, a link to it, a log and a receipt."""
    root = tmp_path / "run"
    for relative in (TABLE, "logs/palace.log", RETURNED_RECEIPT):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text("1, 2\n", encoding="utf-8")
    (root / OUTPUT_DIR / "link.csv").symlink_to(Path(TABLE).name)
    # A file system's clock goes in steps of some milliseconds; the files of a returned run are older than one.
    time.sleep(0.05)
    return root


def replace_and_put_back(root: Path) -> None:
    """Another table of the same size and time stands in for a moment."""
    table, kept = root / TABLE, root.parent / "kept"
    status = table.stat()
    table.rename(kept)
    table.write_text("3, 4\n", encoding="utf-8")
    os.utime(table, ns=(status.st_atime_ns, status.st_mtime_ns))
    kept.replace(table)


def write_the_same_time(root: Path) -> None:
    """Another content of the same size, with the old modification time."""
    status = (root / TABLE).stat()
    (root / TABLE).write_text("3, 4\n", encoding="utf-8")
    os.utime(root / TABLE, ns=(status.st_atime_ns, status.st_mtime_ns))


def turn_into_a_link(root: Path) -> None:
    """The table becomes a link to a copy of itself."""
    (root / TABLE).rename(root / OUTPUT_DIR / "copy.csv")
    (root / TABLE).symlink_to("copy.csv")


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (replace_and_put_back, TABLE),
        (write_the_same_time, TABLE),
        (turn_into_a_link, TABLE),
        (lambda root: (root / "logs/palace.log").unlink(), "logs/palace.log"),
        (lambda root: (root / RETURNED_RECEIPT).unlink(), RETURNED_RECEIPT),
    ],
)
def test_a_change_of_a_file_is_refused_and_named(folder, change, named):
    """Its size, its time and even its content may be the old ones when the reading ends."""
    with pytest.raises(ValueError, match=CHANGED) as refusal, folder_at_rest(folder):
        change(folder)
    assert f"({named})" in str(refusal.value)


def test_a_new_file_is_no_change_unless_it_is_the_receipt(folder):
    """A file the user puts there is not read; the receipt says that the run has ended."""
    receipt = folder / RETURNED_RECEIPT
    with folder_at_rest(folder):
        (folder / "my-notes.txt").write_text("x", encoding="utf-8")
        (folder / ".hidden").write_text("x", encoding="utf-8")
    receipt.unlink()
    with pytest.raises(ValueError, match=CHANGED), folder_at_rest(folder):
        receipt.write_text("{}", encoding="utf-8")


def test_the_output_of_a_solver_that_may_be_running_is_left_out(folder):
    """Without a receipt nothing is read from the results or the logs, and a summary says so at any time."""
    (folder / RETURNED_RECEIPT).unlink()
    with folder_at_rest(folder):
        (folder / TABLE).write_text("more\n", encoding="utf-8")
        (folder / "logs/palace.log").write_text("more\n", encoding="utf-8")


# ---- The public readers --------------------------------------------------------------------------------------


def swapped_during(call, path: Path, content: str):
    """``call``, for whose time ``path`` holds ``content``; the file itself is back when it returns."""

    def swapping(*args, **options):
        kept = path.with_name(f"{path.name}.kept")
        path.rename(kept)
        path.write_text(content, encoding="utf-8")
        try:
            return call(*args, **options)
        finally:
            kept.replace(path)

    return swapping


@runs_the_script
@pytest.mark.parametrize("reader", ["resolve_palace_result", "write_result_summary"])
def test_another_run_s_table_cannot_give_the_numbers(tmp_path, monkeypatch, reader):
    """A valid table of another attempt is there while the tables are read, and the recorded one before and after."""
    run = prepared_run(tmp_path, declare=False)
    assert run_script(run) == 0, run.log
    table = run.root / TABLE
    other = (run.root / OUTPUT_DIR / "iteration1" / table.name).read_text()
    assert other != table.read_text()
    monkeypatch.setattr(
        resolve,
        "read_result_table",
        swapped_during(resolve.read_result_table, table, other),
    )
    with pytest.raises(ValueError, match=CHANGED):
        if reader == "resolve_palace_result":
            resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
        else:
            write_result_summary(
                run.root, tmp_path / "s.json", expected_handoff_id=run.handoff_id
            )
    assert not (tmp_path / "s.json").exists()


@runs_the_script
def test_another_run_s_log_cannot_give_the_cause(tmp_path, monkeypatch):
    """A log with Slurm's out-of-memory line is there only while the cause of the failure is looked for."""
    run = prepared_run(tmp_path, fail_after=2)
    assert run_script(run) == 2
    log = run.root / read_json(run.root / RETURNED_RECEIPT)["log"]["path"]
    monkeypatch.setattr(
        unfinished_run,
        "failure_diagnosis",
        swapped_during(
            unfinished_run.failure_diagnosis,
            log,
            "slurmstepd: error: Detected 1 oom_kill event\n",
        ),
    )
    with pytest.raises(ValueError, match=CHANGED):
        write_result_summary(
            run.root, tmp_path / "s.json", expected_handoff_id=run.handoff_id
        )
    assert not (tmp_path / "s.json").exists()


@runs_the_script
@pytest.mark.parametrize("becomes", ["other content", "a link"])
def test_a_pass_that_changes_while_the_summary_is_made_is_refused(
    tmp_path, monkeypatch, becomes
):
    """The last table is replaced right after it was compared, as a copy that starts again would do it."""
    run = prepared_run(tmp_path)
    assert run_script(run) == 0, run.log
    result = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)

    def read_then_replace(root, relative, recorded):
        content = recorded_bytes(root, relative, recorded)
        if relative == TABLE:
            table = root / relative
            table.unlink()
            if becomes == "a link":
                table.symlink_to(Path("iteration1") / table.name)
            else:
                shutil.copyfile(table.parent / "iteration1" / table.name, table)
        return content

    monkeypatch.setattr(recorded_passes, "recorded_bytes", read_then_replace)
    with pytest.raises(ValueError, match=CHANGED):
        result.write_summary(tmp_path / "s.json")
    assert not (tmp_path / "s.json").exists()
