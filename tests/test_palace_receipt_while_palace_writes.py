"""Palace goes on while the recorder reads the files of a job that was told to end, and the receipt still tells the passes apart."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from palace_result_summary_support import summary_of
from palace_stop_support import SETTLES_AT_4, log_name, read_json
from test_palace_unfinished_run import ended_in_solve_3, read, slurm_run

from scgsim.contracts.palace_run_folder import OUTPUT_DIR, RETURNED_RECEIPT
from scgsim.palace import inspect_run_trustworthiness
from scgsim.palace.run import returned_receipt

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the stand-in run is ended through /proc",
)


def _write_the_receipt(run: SimpleNamespace) -> None:
    """Call the recorder in this process, as the script of a job that was told to end does."""
    call = f"{run.root} 143 --log-path {log_name(run)} --tee-exit-code 0 --job-id 4242 --execution-stage solver "
    call += "--preflight-exit-code 0 --solver-exit-code 143 --job-told-to-end yes"
    request = returned_receipt._return_request(call.split())  # noqa: SLF001 -- the recorder's own call, in this process
    assert returned_receipt._record_return(request) != 0  # noqa: SLF001 -- as above


def _assert_that_pass_2_is_the_last(run: SimpleNamespace, tmp_path: Path) -> None:
    """The reader, the summary and the trust report have both passes, with the values of pass 2."""
    assert read(run).finished_passes == (1, 2)
    assert summary_of(run, tmp_path)["last_finished_pass"]["number"] == 2
    selection = inspect_run_trustworthiness(run.root).selection
    assert (selection.selected_pass_index, selection.integrity) == (1, "receipt_bound")


def test_the_next_solve_that_starts_while_the_receipt_is_written_is_not_taken_for_the_pass(
    tmp_path, monkeypatch
):
    """The recorder finds pass 2 at the top level.  Before it reads a table there, Palace has moved the pass into its
    folder and written the tables of pass 3; then it ends, so every file stays as the receipt has it.
    """
    run = slurm_run(tmp_path, refine_s=None)
    ended_in_solve_3(
        run, tmp_path, alone=False, next_tables=str(tmp_path / "solve" / "pass3")
    )
    results, moved_on = run.root / OUTPUT_DIR, tmp_path / "moved_on"
    shutil.copytree(results, moved_on, symlinks=True)
    for file in (results / "iteration2").iterdir():
        file.replace(results / file.name)
    (results / "iteration2").rmdir()
    record = returned_receipt.record_for_path

    def palace_goes_on_first(root: Path, path: str):
        if moved_on.exists():
            shutil.rmtree(results)
            moved_on.rename(results)
        return record(root, path)

    monkeypatch.setattr(returned_receipt, "record_for_path", palace_goes_on_first)
    _write_the_receipt(run)
    assert not moved_on.exists()
    _assert_that_pass_2_is_the_last(run, tmp_path)
    pass_2 = read(run).electrostatic_result(palace_iteration=2)
    assert pass_2.capacitance["pad", "pad"] == pytest.approx(SETTLES_AT_4[1][0] * 1e-15)


def test_metadata_that_palace_finishes_copying_while_the_receipt_is_written_is_recorded_whole(
    tmp_path, monkeypatch
):
    """The recorder finds the ``palace.json`` of pass 1 half copied, and by its last file pass 2 has its folder too."""
    run = slurm_run(tmp_path, refine_s=None)
    ended_in_solve_3(run, tmp_path, alone=False)
    copied = run.root / OUTPUT_DIR / "iteration1/palace.json"
    whole, record = copied.read_bytes(), returned_receipt.record_for_path
    copied.write_bytes(whole[:100])

    def palace_goes_on_then(root: Path, path: str):
        recorded = record(root, path)
        if path.endswith("iteration1/palace.json") and copied.read_bytes() != whole:
            copied.write_bytes(whole)
        return recorded

    monkeypatch.setattr(returned_receipt, "record_for_path", palace_goes_on_then)
    _write_the_receipt(run)
    _assert_that_pass_2_is_the_last(run, tmp_path)


@pytest.mark.parametrize("at_once", [False, True])
def test_a_pass_that_palace_finishes_and_moves_while_the_receipt_is_written_is_not_lost(
    tmp_path, monkeypatch, at_once
):
    """The recorder finds the ``palace.json`` of pass 2 half written at the top level, then its copy in ``iteration2/``
    half made.  Palace moves the rest of the pass when the recorder has read that copy, or when it has read every output
    and has the log left.
    """
    run = slurm_run(tmp_path, refine_s=None)
    ended_in_solve_3(run, tmp_path, alone=False)
    results, moved = run.root / OUTPUT_DIR, tmp_path / "moved"
    shutil.copytree(results, moved, symlinks=True)
    for file in (results / "iteration2").iterdir():
        file.replace(results / file.name)
    (results / "iteration2").rmdir()
    whole, record = (
        (results / "palace.json").read_bytes(),
        returned_receipt.record_for_path,
    )
    (results / "palace.json").write_bytes(whole[:100])
    logs_read = []

    def palace_goes_on(root: Path, path: str):
        recorded = record(root, path)
        if (
            path == f"{OUTPUT_DIR}/palace.json"
            and not (results / "iteration2").exists()
        ):
            (results / "palace.json").write_bytes(whole)
            (results / "iteration2").mkdir()
            (results / "iteration2/palace.json").write_bytes(whole[:100])
        logs_read.extend([path] if path == log_name(run) else [])
        # The log is an output too, and is recorded once more after them.
        last = (
            path.endswith("iteration2/palace.json") if at_once else len(logs_read) == 2
        )
        if last and moved.exists():
            shutil.rmtree(results)
            moved.rename(results)
        return recorded

    monkeypatch.setattr(returned_receipt, "record_for_path", palace_goes_on)
    _write_the_receipt(run)
    assert not moved.exists()
    _assert_that_pass_2_is_the_last(run, tmp_path)


@pytest.mark.parametrize("gone_at_the_look_too", [False, True])
def test_a_table_that_was_on_its_way_when_the_recorder_read_it_is_recorded(
    tmp_path, monkeypatch, gone_at_the_look_too
):
    """Palace has moved the matrix of pass 2 and not yet left its link; with the link, the file is what it was before."""
    run = slurm_run(tmp_path, refine_s=None)
    ended_in_solve_3(run, tmp_path, alone=False)
    results = run.root / OUTPUT_DIR
    link, record = results / "terminal-C.csv", returned_receipt.record_for_path
    target = link.readlink()
    readings = []

    def palace_moves_it(root: Path, path: str):
        if path != f"{OUTPUT_DIR}/terminal-C.csv":
            return record(root, path)
        readings.append(path)
        first = len(readings) == 1
        if first and not gone_at_the_look_too:
            link.unlink()
        recorded = record(root, path)
        if first and gone_at_the_look_too:
            link.unlink()  # until the recorder has looked at the files and has read this one again
        elif not link.is_symlink():
            link.symlink_to(target)
        return recorded

    monkeypatch.setattr(returned_receipt, "record_for_path", palace_moves_it)
    _write_the_receipt(run)
    receipt = read_json(run.root / RETURNED_RECEIPT)
    assert [
        entry["present"]
        for entry in receipt["output_files"]
        if entry["path"] == f"{OUTPUT_DIR}/terminal-C.csv"
    ] == [True]
    _assert_that_pass_2_is_the_last(run, tmp_path)


def test_a_palace_that_keeps_writing_does_not_keep_the_receipt_back(
    tmp_path, monkeypatch
):
    """Palace writes a table each time the recorder has read it, and the recorder stops reading it after 20 times."""
    run = slurm_run(tmp_path, refine_s=None)
    ended_in_solve_3(run, tmp_path, alone=False)
    record, read_again = returned_receipt.record_for_path, []

    def palace_writes_again(root: Path, path: str):
        recorded = record(root, path)
        if path == f"{OUTPUT_DIR}/terminal-C.csv":
            read_again.append(path)
            table = root / path
            table.write_bytes(table.read_bytes())
        return recorded

    monkeypatch.setattr(returned_receipt, "record_for_path", palace_writes_again)
    _write_the_receipt(run)
    assert len(read_again) == 20
    _assert_that_pass_2_is_the_last(run, tmp_path)
