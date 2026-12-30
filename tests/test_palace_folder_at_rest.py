"""A run folder that changes while it is read gives no result: what was compared would not be what was read."""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

import pytest
from palace_stop_support import (
    SETTLES_AT_4,
    STOPPED_AFTER_4,
    prepared_run,
    run_script,
    write_failing_tee,
)

from scgsim.contracts.palace_run_folder import (
    OUTPUT_DIR,
    RETURNED_RECEIPT,
    output_table,
    read_json,
)
from scgsim.palace import (
    inspect_run_trustworthiness,
    read_unfinished_run,
    resolve_palace_result,
    write_result_summary,
)
from scgsim.palace.reports import reports
from scgsim.palace.result_summary import write
from scgsim.palace.results import (
    artifacts,
    recorded_passes,
    resolve,
    result_folder,
    unfinished_run,
)
from scgsim.palace.results.artifacts import read_run_record, recorded_bytes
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


def exchange_the_folder(root: Path) -> None:
    """The results of another run stand in for a moment; no file in the folder itself is touched."""
    results, kept = root / OUTPUT_DIR, root.parent / "kept"
    results.rename(kept)
    results.mkdir()
    results.rmdir()
    kept.rename(results)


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
        (exchange_the_folder, OUTPUT_DIR),
        (lambda root: (root / "metadata/new.json").touch(), "metadata/new.json"),
        (lambda root: (root / "logs/palace.log").unlink(), "logs/palace.log"),
        (lambda root: (root / RETURNED_RECEIPT).unlink(), RETURNED_RECEIPT),
    ],
)
def test_a_change_is_refused_and_named(folder, change, named):
    """Its size, its time and even its content may be the old ones when the reading ends."""
    with pytest.raises(ValueError, match=CHANGED) as refusal, folder_at_rest(folder):
        change(folder)
    assert f"({named})" in str(refusal.value)


def test_a_change_is_named_in_place_of_the_error_it_caused(folder):
    """A file that goes while the folder is read would else be reported as one that was never brought back."""
    with pytest.raises(ValueError, match=CHANGED), folder_at_rest(folder):
        (folder / TABLE).unlink()
        (folder / TABLE).read_text()
    with pytest.raises(FileNotFoundError), folder_at_rest(folder):
        (folder / TABLE).read_text()


def test_the_output_of_a_solver_that_may_be_running_is_left_out(folder):
    """Without a receipt nothing is read from the results or the logs, and a summary says so at any time."""
    (folder / RETURNED_RECEIPT).unlink()
    with folder_at_rest(folder):
        (folder / TABLE).write_text("more\n", encoding="utf-8")
        (folder / "logs/palace.log").write_text("more\n", encoding="utf-8")


def test_a_receipt_that_comes_as_the_folder_is_looked_at_is_a_change(
    folder, monkeypatch
):
    """A run being copied back: without its receipt the results are left out, and with it they are read."""
    receipt, coming = folder / RETURNED_RECEIPT, folder.parent / "coming"
    receipt.rename(coming)
    walk = os.walk

    def walk_as_it_comes(top):
        coming.replace(receipt)
        return walk(top)

    monkeypatch.setattr(os, "walk", walk_as_it_comes)
    with pytest.raises(ValueError, match=CHANGED), folder_at_rest(folder):
        pytest.fail("nothing is read")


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
@pytest.mark.parametrize("completes", [True, False])
def test_another_pass_s_table_cannot_give_the_numbers_of_a_pass(
    tmp_path, monkeypatch, completes
):
    """A pass is asked for once the folder is run again: its receipt is gone, and a valid table comes in between."""
    run = prepared_run(tmp_path, declare=False, fail_after=None if completes else 4)
    assert (run_script(run) == 0) is completes, run.log
    reader = resolve_palace_result if completes else read_unfinished_run
    result = reader(run.root, expected_handoff_id=run.handoff_id)
    passes = [run.root / OUTPUT_DIR / f"iteration{k}" for k in (1, 2)]
    tables = [folder / Path(TABLE).name for folder in passes]
    monkeypatch.setattr(
        result_folder,
        "read_result_table",
        swapped_during(
            result_folder.read_result_table, tables[1], tables[0].read_text()
        ),
    )
    (run.root / RETURNED_RECEIPT).unlink()
    es = result.electrostatic_result(palace_iteration=2)
    assert es.capacitance["pad", "pad"] == pytest.approx(SETTLES_AT_4[1][0] * 1e-15)
    # A link in the place of the table leads to the same content, in the folder of another pass.
    link_target = tables[0].with_name("elsewhere.csv")
    tables[1].rename(link_target)
    tables[1].symlink_to(link_target)
    linked = result.electrostatic_result(palace_iteration=2)
    assert linked.provenance == es.provenance
    assert linked.provenance["result_folder"] == f"{OUTPUT_DIR}/iteration2"
    tables[1].unlink()
    tables[1].write_text(tables[0].read_text(), encoding="utf-8")
    with pytest.raises(ValueError, match="changed (since the receipt|after .*receipt)"):
        result.electrostatic_result(palace_iteration=2)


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
            "slurmstepd: error: Detected 1 oom_kill event in StepId=1.0.\n",
        ),
    )
    with pytest.raises(ValueError, match=CHANGED):
        write_result_summary(
            run.root, tmp_path / "s.json", expected_handoff_id=run.handoff_id
        )
    assert not (tmp_path / "s.json").exists()


@runs_the_script
def test_a_late_write_does_not_stop_the_trust_report_without_saying_so(
    tmp_path, monkeypatch
):
    """Palace writes its last ``palace.json`` again after the passes were read, and before the cost is."""
    run = prepared_run(tmp_path, declare=False, fail_after=4)
    assert run_script(run) == 2
    metadata = run.root / OUTPUT_DIR / "palace.json"
    with monkeypatch.context() as patched:
        patched.setattr(
            reports,
            "latest_palace_json",
            swapped_during(reports.latest_palace_json, metadata, '{"Problem": '),
        )
        with pytest.raises(ValueError, match=f"{CHANGED}.*wait until nothing writes"):
            inspect_run_trustworthiness(run.root)
    report = inspect_run_trustworthiness(run.root)
    assert [item.pass_number for item in report.passes] == [1, 2, 3, 4]
    assert report.selection.integrity == "receipt_bound"


@runs_the_script
def test_the_trust_report_of_a_run_without_a_receipt_may_change(tmp_path, monkeypatch):
    """Its Palace can be running: the report shows what the folder held when it looked."""
    run = prepared_run(tmp_path, declare=False, fail_after=4)
    assert run_script(run) == 2
    (run.root / RETURNED_RECEIPT).unlink()
    metadata = run.root / OUTPUT_DIR / "palace.json"
    monkeypatch.setattr(
        reports,
        "latest_palace_json",
        swapped_during(reports.latest_palace_json, metadata, metadata.read_text()),
    )
    report = inspect_run_trustworthiness(run.root)
    assert report.selection.integrity == "observed_unsealed"


@runs_the_script
@pytest.mark.parametrize("reading", [1, 2, 3])
def test_a_run_started_again_does_not_stop_the_trust_report_of_a_killed_one(
    tmp_path, monkeypatch, reading
):
    """The script removes what the killed run wrote, right after the report has seen that ``palace.json`` is there.

    The report reads it for the pass, for its cost and for the solve that the run began last.  The run was killed after
    its last solve, before its receipt was written.
    """
    run = prepared_run(tmp_path, declare=False)
    assert run_script(run) == 0, run.log
    (run.root / RETURNED_RECEIPT).unlink()
    results = run.root / OUTPUT_DIR
    readings = []

    def read_after_it_was_removed(path):
        readings.extend([path] if path == results / "palace.json" else [])
        if len(readings) == reading and results.exists():
            shutil.rmtree(results)
        return read_run_record(path)

    monkeypatch.setattr(artifacts, "read_run_record", read_after_it_was_removed)
    report = inspect_run_trustworthiness(run.root)
    assert not results.exists()
    assert report.selection.integrity != "receipt_bound"


@runs_the_script
def test_no_view_mixes_a_result_with_another_run_in_its_folder(tmp_path):
    """The handoff was run once more: the convergence of the first run and the passes of the second are two things."""
    run = prepared_run(tmp_path)
    assert run_script(run) == 0, run.log
    first = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    assert run_script(run) == 0, run.log
    for view in (
        first.show_run_trustworthiness,
        first.show_physics_quantities,
        first.show_simulation_benchmark,
        first.show_all_results,
    ):
        with pytest.raises(ValueError, match="another run than the one"):
            view()
    second = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    second.show_run_trustworthiness()


@runs_the_script
def test_a_receipt_that_comes_while_the_trust_report_is_made_is_not_half_used(
    tmp_path, monkeypatch
):
    """The run ends after the report has begun, and Palace still writes: nothing in the report counts as checked."""
    run = prepared_run(tmp_path, declare=False, fail_after=4)
    assert run_script(run) == 2
    receipt, kept = run.root / RETURNED_RECEIPT, tmp_path / "receipt.json"
    receipt.rename(kept)

    def read_after_the_run_ended(path):
        if kept.exists():
            kept.rename(receipt)
        return read_json(path)

    results = run.root / OUTPUT_DIR
    later = (results / "iteration3/palace.json").read_text()
    monkeypatch.setattr(reports, "read_json", read_after_the_run_ended)
    monkeypatch.setattr(
        reports,
        "latest_palace_json",
        swapped_during(reports.latest_palace_json, results / "palace.json", later),
    )
    report = inspect_run_trustworthiness(run.root)
    assert receipt.is_file()
    assert report.selection.integrity == "observed_unsealed"


@runs_the_script
@pytest.mark.parametrize("completes", [True, False])
def test_a_pass_that_an_earlier_run_left_there_does_not_change_the_trust_report(
    tmp_path, completes
):
    """The files were copied over those of a run that went on: its ``iteration<k>/`` is for the pass of the top level."""
    run = prepared_run(tmp_path, declare=False)
    if not completes:
        write_failing_tee(tmp_path / "bin", call=2, code=1)
    assert (run_script(run) == 0) is completes, run.log
    before = inspect_run_trustworthiness(run.root)
    last = before.passes[-1].pass_number
    results = run.root / OUTPUT_DIR
    left = results / f"iteration{last}"
    assert not left.exists()
    shutil.copytree(results / "iteration1", left)
    shutil.copy(results / "palace.json", left)
    report = inspect_run_trustworthiness(run.root)
    assert report.selection == before.selection
    assert report.selection.selected_pass_index == last - 1
    assert [item.pass_number for item in report.passes] == list(range(1, last + 1))
    if not completes:
        unfinished = read_unfinished_run(run.root, expected_handoff_id=run.handoff_id)
        assert unfinished.finished_passes[-1] == last


@runs_the_script
def test_a_table_the_receipt_does_not_record_does_not_make_the_run_partial(tmp_path):
    """The run asked for no loss of surfaces, and such a table of an earlier run is beside its last pass."""
    run = prepared_run(tmp_path, problem="Driven", refine_s=STOPPED_AFTER_4)
    assert run_script(run) == 0, run.log
    assert inspect_run_trustworthiness(run.root).completeness == "complete"
    stray = run.root / output_table("surface-Q", f"{OUTPUT_DIR}/iteration4")
    assert not stray.exists()
    stray.write_text("of an earlier run\n")
    assert inspect_run_trustworthiness(run.root).completeness == "complete"


@runs_the_script
@pytest.mark.parametrize("becomes", ["other content", "a link"])
def test_a_pass_that_changes_while_the_summary_is_made_is_refused(
    tmp_path, monkeypatch, becomes
):
    """The last table is replaced right after it was compared, as a copy that starts again would do it."""
    run = prepared_run(tmp_path, declare=False)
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


@runs_the_script
@pytest.mark.parametrize("writer", ["write_summary", "write_result_summary"])
def test_a_log_that_changes_once_the_run_is_read_is_refused(
    tmp_path, monkeypatch, writer
):
    """An Electrostatic summary does not open the log again, but it says of a whole run that its files are intact."""
    run = prepared_run(tmp_path, declare=False)
    assert run_script(run) == 0, run.log
    result = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    log = run.root / read_json(run.root / RETURNED_RECEIPT)["log"]["path"]

    def read_then_change(*args, **options):
        read = unfinished_run.read_returned_run(*args, **options)
        log.write_text("another run\n", encoding="utf-8")
        return read

    monkeypatch.setattr(write, "read_returned_run", read_then_change)
    with pytest.raises(ValueError, match=CHANGED) as refusal:
        if writer == "write_summary":
            result.write_summary(tmp_path / "s.json")
        else:
            write_result_summary(
                run.root, tmp_path / "s.json", expected_handoff_id=run.handoff_id
            )
    assert log.name in str(refusal.value)
    assert not (tmp_path / "s.json").exists()
