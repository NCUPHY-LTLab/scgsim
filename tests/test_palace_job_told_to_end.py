"""A Slurm job that was told to end: what Palace writes after the receipt, and a log that does not tell why it ended.

The reading of such a run is in ``test_palace_unfinished_run``, whose jobs these are.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from palace_result_summary_support import summary_of
from palace_stand_in_solver import alive, end_left_over, read_pids, wait_until_gone
from palace_stop_support import (
    LONG_S,
    SETTLES_AT_4,
    log_name,
    rewrite_json,
    start_script,
    wait_for,
)
from test_palace_unfinished_run import (
    CANCELLED,
    OUT_OF_MEMORY,
    TIME_LIMIT,
    ended_by_slurm,
    ended_in_solve_3,
    read,
    sampling_log,
    schedule_change,
    slurm_ends,
    slurm_run,
)

from scgsim.contracts.palace_run_folder import (
    CONVERGENCE_DECISION,
    CONVERGENCE_PLAN,
    OUTPUT_DIR,
    RETURNED_RECEIPT,
    read_json,
)
from scgsim.palace import inspect_run_trustworthiness
from scgsim.palace.run import returned_receipt

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="the stand-in solver reads /proc"
)

_CHILD = '"$@"\nexit $?'
"""A launcher that is a shell script: SIGTERM ends it at once, and its Palace later."""
_ELSEWHERE = 'setsid "$@" &\nwait $!'
"""One whose Palace neither the run script nor the convergence runner sees, as when it runs on another node."""


def _wait_for_pass_3(log: Path) -> None:
    """Wait until the third pass is solved, which its line in the ``log`` says."""
    deadline = time.monotonic() + 20.0
    while log.read_text().count("Indicator norm") < 3:
        assert time.monotonic() < deadline, "pass 3 was not solved"
        time.sleep(0.05)


def _palace_ends_after_its_receipt(
    tmp_path: Path,
    launcher: str,
    *,
    declare: bool = False,
    in_pass_3: bool = False,
    script_told: bool = True,
) -> SimpleNamespace:
    """A job whose Palace goes on for three seconds after its launcher has ended, and then still writes.

    What it writes is the tables of pass 3, or with ``in_pass_3`` the ``palace.json`` for the mesh after pass 3, which
    was whole at the top level when the receipt was written.  Without ``script_told`` the launcher and Palace get their
    SIGTERM so early that the launcher has ended before the script, or the convergence runner, gets one.
    """
    run = slurm_run(tmp_path, declare=declare, shutdown_s=3.0)
    (tmp_path / "bin" / "srun").write_text(f"#!/bin/sh\n{launcher}\n")
    late = {"next_tables": str(tmp_path / "solve" / "pass3")}
    if in_pass_3:
        late = {"cut_short": ["palace.json"]}

        def stay_in_pass_3(schedule: dict) -> None:
            schedule["passes"][1]["refine_s"] = 0.05
            schedule["passes"][2]["archive_s"] = LONG_S

        rewrite_json(tmp_path / "bin" / "palace.json", stay_in_pass_3)
    schedule_change(tmp_path, last_words="Palace has ended\n", **late)

    process = start_script(run)
    pids = read_pids(run.pids_path)
    log = run.root / log_name(run)
    try:
        wait_for(run.root / OUTPUT_DIR / "iteration2/palace.json")
        if in_pass_3:
            _wait_for_pass_3(log)
        with log.open("a", encoding="utf-8") as lines:
            lines.write(f"{TIME_LIMIT}\n")
        if script_told:
            for group in {process.pid, *map(os.getpgid, pids.values())}:
                os.killpg(group, signal.SIGTERM)
        else:
            os.kill(pids["runner"], signal.SIGTERM)  # the launcher, Palace's parent
            os.kill(pids["solver"], signal.SIGTERM)
        assert process.wait(timeout=30) != 0
        run.receipt = (run.root / RETURNED_RECEIPT).read_bytes()
        assert alive(pids["solver"])
        assert not wait_until_gone({"solver": pids["solver"]})
    finally:
        end_left_over({**pids, "script": process.pid})
    assert log.read_text().endswith("Palace has ended\n")
    assert (run.root / RETURNED_RECEIPT).read_bytes() == run.receipt
    return run


@pytest.mark.parametrize(
    ("launcher", "options"),
    [
        (_CHILD, {}),
        (_CHILD, {"in_pass_3": True}),
        (_CHILD, {"script_told": False}),
        (_ELSEWHERE, {}),
        (_ELSEWHERE, {"in_pass_3": True}),
        (_ELSEWHERE, {"declare": True}),
        (_ELSEWHERE, {"declare": True, "in_pass_3": True}),
        (_ELSEWHERE, {"declare": True, "script_told": False}),
    ],
)
def test_what_palace_writes_after_the_receipt_does_not_cost_the_passes_before(
    tmp_path, launcher, options
):
    """The receipt is there while Palace still ends, once, and the passes in folders of their own are read by it."""
    run = _palace_ends_after_its_receipt(tmp_path, launcher, **options)
    assert json.loads(run.receipt)["ending"] in ("job_terminated", "runner_terminated")
    unfinished = read(run)
    assert (unfinished.finished_passes, unfinished.stopped_by) == ((1, 2), "time_limit")
    es = unfinished.electrostatic_result(palace_iteration=2)
    assert es.capacitance["pad", "pad"] == pytest.approx(SETTLES_AT_4[1][0] * 1e-15)
    summary = summary_of(run, tmp_path)
    assert summary["convergence"]["stop_reason"] == "time_limit"
    assert summary["last_finished_pass"]["number"] == 2
    report = inspect_run_trustworthiness(run.root)
    assert report.failure.category == "time_limit"
    assert [item.source for item in report.passes] == ["iteration1", "iteration2"]
    assert report.selection.selected_source == "iteration2"
    assert report.selection.integrity == "receipt_bound"


_PASS_3_IS_WHOLE = "cp {pass_3}/palace.json results/palace/"
"""Palace writes the number of pass 3 after its tables."""
_PASS_3_IS_MOVED = """cd results/palace && mkdir -p iteration3 && cp palace.json iteration3/
for table in *.csv; do [ -L "$table" ] || { mv "$table" iteration3/ && ln -s "iteration3/$table" .; }; done"""
"""Palace moves pass 3 into a folder of its own and refines again."""
_PASS_3_IS_BEING_MOVED = """cd results/palace && mkdir iteration3 && cp palace.json iteration3/
mv {table} iteration3/ && ln -s iteration3/{table} ."""
"""Palace has moved the first ``table`` of pass 3, in the order in which the folder gives them."""


_RECORDER = "--execution-stage solver"
_RUNNER = "run_palace_until_converged.py"


def _just_before(run: SimpleNamespace, program: str, commands: str) -> None:
    """Let the run script's ``python3`` run ``commands`` in the run folder before it starts ``program``."""
    python = Path(run.python) / "python3"
    first, rest = python.read_text().split("\n", 1)
    python.write_text(
        f'{first}\ncase "$*" in *"{program}"*) ({commands}) ;; esac\n{rest}'
    )


@pytest.mark.parametrize("before_the_receipt", [False, True])
def test_what_the_runner_saw_in_the_middle_of_a_write_is_not_compared(
    tmp_path, before_the_receipt
):
    """The runner saw the tables of pass 3 beside the ``palace.json`` of pass 2; that of pass 3 came afterwards."""
    run = slurm_run(tmp_path, declare=True)
    schedule_change(tmp_path, next_tables=str(tmp_path / "solve" / "pass3"))
    if before_the_receipt:
        pass_3 = tmp_path / "solve" / "pass3"
        _just_before(run, _RECORDER, _PASS_3_IS_WHOLE.format(pass_3=pass_3))
    ended_by_slurm(run, TIME_LIMIT)
    seen = read_json(run.root / CONVERGENCE_DECISION)["passes"]
    assert [bool(item["identity_problem"]) for item in seen] == [False, True]
    if not before_the_receipt:
        shutil.copy(tmp_path / "solve/pass3/palace.json", run.root / OUTPUT_DIR)
    _assert_finished(run, tmp_path, 3 if before_the_receipt else 2)


@pytest.mark.parametrize("being_moved", [False, True])
def test_a_pass_that_palace_moved_after_the_runner_had_seen_it_is_read(
    tmp_path, being_moved
):
    """The runner saw pass 3 at the top level, or on its way to the folder of its own that the receipt has it in."""
    run = _run_that_archives_pass_3(tmp_path)
    _just_before(run, _RECORDER, _PASS_3_IS_MOVED)
    process = _started_until_pass_3_is_whole(run)
    if being_moved:
        _begin_to_move_pass_3(run, "error-indicators.csv")
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    seen = read_json(run.root / CONVERGENCE_DECISION)["passes"]
    assert Path(seen[-1]["folder"]).name == ("iteration3" if being_moved else "palace")
    _assert_finished(run, tmp_path, 3)


@pytest.mark.parametrize("declare", [False, True])
@pytest.mark.parametrize(
    ("first", "last"),
    [("error-indicators.csv", "terminal-C.csv"), ("terminal-C.csv", "surface-Q.csv")],
)
def test_the_report_does_not_choose_a_pass_that_was_being_moved(
    tmp_path, first, last, declare
):
    """The receipt was written while Palace moved pass 3; its ``last`` table followed, and then that of pass 4."""
    run = _run_that_archives_pass_3(tmp_path, declare=declare)
    process = _started_until_pass_3_is_whole(run)
    _begin_to_move_pass_3(run, first)
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    schedule = read_json(tmp_path / "bin" / "palace.json")
    pass_4 = Path(schedule["passes"][3]["tables"])
    results = run.root / OUTPUT_DIR
    shutil.move(results / last, results / "iteration3")
    shutil.copy(pass_4 / last, results)
    assert read(run).finished_passes == (1, 2)
    selection = inspect_run_trustworthiness(run.root).selection
    assert selection.selected_source == "iteration2"
    assert selection.integrity == "receipt_bound"
    summary = summary_of(run, tmp_path)
    assert summary["last_finished_pass"]["number"] == 2
    # The convergence record has the pass that was solved after it, with what its folder holds.
    assert [item["number"] for item in summary["convergence"]["passes"]] == [1, 2, 3]
    assert summary["convergence"]["passes"][2]["mesh_elements"] is not None


def test_the_report_checks_no_pass_that_it_could_not_collect(tmp_path):
    """The matrix of pass 2 can be read, but its error indicators have no row."""
    run = slurm_run(tmp_path, declare=True, refine_s=None)
    indicators = tmp_path / "solve/pass2/error-indicators.csv"
    indicators.write_text(indicators.read_text().splitlines()[0] + "\n")
    ended_in_solve_3(run, tmp_path, alone=False)
    report = inspect_run_trustworthiness(run.root)
    assert report.selection.selected_pass_index == 0
    assert [item.number for item in report.convergence.passes] == [1]

    # Without a receipt the report shows what the folder has, also where the two differ.
    (run.root / RETURNED_RECEIPT).unlink()
    unchecked = inspect_run_trustworthiness(run.root)
    assert unchecked.selection.selected_pass_index == 0
    assert unchecked.selection.integrity == "observed_unsealed"
    assert [item.number for item in unchecked.convergence.passes] == [1, 2]


def _record(run: SimpleNamespace, name: str, content: bytes | None) -> None:
    """Let the receipt have ``content`` for the output file ``name``, or no record of it."""

    def change(receipt: dict) -> None:
        path = f"{OUTPUT_DIR}/{name}"
        entry = next(item for item in receipt["output_files"] if item["path"] == path)
        if content is None:
            receipt["output_files"].remove(entry)
        else:
            digest = hashlib.sha256(content).hexdigest()
            entry.update(bytes=len(content), sha256=digest)

    rewrite_json(run.root / RETURNED_RECEIPT, change)


def _palace_moves_pass_3(run: SimpleNamespace, tmp_path: Path) -> None:
    """Palace moves pass 3 into its own folder, and the next solve has written its first table."""
    subprocess.run(["bash", "-c", _PASS_3_IS_MOVED], cwd=run.root, check=True)
    schedule = read_json(tmp_path / "bin" / "palace.json")
    results = run.root / OUTPUT_DIR
    (results / "terminal-C.csv").unlink()
    shutil.copy(Path(schedule["passes"][3]["tables"]) / "terminal-C.csv", results)
    rewrite_json(
        results / "palace.json",
        lambda metadata: metadata["Problem"].update(DegreesOfFreedom=1),
    )


def test_a_pass_that_palace_was_still_moving_is_read_at_the_top_level(tmp_path):
    """The receipt has pass 3 there, and Palace ended when it had moved one table and left a link to it."""
    run = _run_that_archives_pass_3(tmp_path)
    process = _started_until_pass_3_is_whole(run)
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    _begin_to_move_pass_3(run, "terminal-C.csv")
    _assert_finished(run, tmp_path, 3)


@pytest.mark.parametrize(
    "moved",
    [
        _PASS_3_IS_BEING_MOVED.format(table="terminal-C.csv"),
        "cd results/palace && mkdir iteration3 && head -c 100 palace.json >iteration3/palace.json",
        f"{_PASS_3_IS_MOVED}; rm iteration3/palace.json",
    ],
    ids=["one table", "half of palace.json", "all but palace.json"],
)
@pytest.mark.parametrize("declare", [False, True])
def test_a_pass_that_the_receipt_has_in_two_folders_is_read(tmp_path, moved, declare):
    """Palace ended while it moved pass 3: the top level still has all of it, in part through links."""
    run = _run_that_archives_pass_3(tmp_path, declare=declare)
    process = _started_until_pass_3_is_whole(run)
    subprocess.run(["bash", "-c", moved], cwd=run.root, check=True)
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    _assert_finished(run, tmp_path, 3)
    es = read(run).electrostatic_result(palace_iteration=3)
    assert es.capacitance["pad", "pad"] == pytest.approx(SETTLES_AT_4[2][0] * 1e-15)


def test_a_pass_with_a_table_in_neither_place_is_left_out(tmp_path):
    """Palace ended between moving a table and leaving its link: no folder has all of pass 3, and none is taken for it."""
    run = _run_that_archives_pass_3(tmp_path)
    process = _started_until_pass_3_is_whole(run)
    _begin_to_move_pass_3(run, "terminal-C.csv")
    (run.root / OUTPUT_DIR / "terminal-C.csv").unlink()
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    assert read(run).finished_passes == (1, 2)
    assert summary_of(run, tmp_path)["last_finished_pass"]["number"] == 2
    selection = inspect_run_trustworthiness(run.root).selection
    assert selection.selected_source == "iteration2"


@pytest.mark.parametrize("copied", [None, 0, 100])
@pytest.mark.parametrize("declare", [False, True])
def test_a_pass_that_palace_moved_after_the_receipt_is_read_where_it_is_now(
    tmp_path, declare, copied
):
    """The receipt has pass 3 at the top level, and ``copied`` bytes of the ``palace.json`` of its own folder."""
    run = _run_that_archives_pass_3(tmp_path, declare=declare)
    process = _started_until_pass_3_is_whole(run)
    results = run.root / OUTPUT_DIR
    if copied is not None:
        (results / "iteration3").mkdir()
        begun = (results / "palace.json").read_bytes()[:copied]
        (results / "iteration3/palace.json").write_bytes(begun)
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    _palace_moves_pass_3(run, tmp_path)
    for name in ("iteration3-backup", "iteration3.old", "iteration-3", "iteration3b"):
        shutil.copytree(results / "iteration3", results / name)
    _assert_finished(run, tmp_path, 3)
    pass_3 = read(run).electrostatic_result(palace_iteration=3)
    assert pass_3.capacitance["pad", "pad"] == pytest.approx(SETTLES_AT_4[2][0] * 1e-15)

    # Only what the receipt records is read: not a table that is another one by now.
    table = results / "iteration3/terminal-C.csv"
    table.write_bytes(table.read_bytes().replace(b"1", b"2", 1))
    assert read(run).finished_passes == (1, 2)
    assert inspect_run_trustworthiness(run.root).selection.selected_pass_index == 1


def test_only_metadata_that_was_half_copied_may_be_longer_than_the_receipt_says(
    tmp_path,
):
    """Palace copies it into the folder of the pass; a copy that was whole, or has another beginning, is refused."""
    run = slurm_run(tmp_path, refine_s=None)
    ended_in_solve_3(run, tmp_path, alone=False)
    for number in (1, 2):
        metadata = run.root / OUTPUT_DIR / f"iteration{number}/palace.json"
        whole = metadata.read_bytes()
        for changed in (whole + b"\n", whole.replace(b"1", b"2", 1) + b"\n"):
            metadata.write_bytes(changed)
            with pytest.raises(ValueError, match="output hash: mismatch"):
                read(run)
        metadata.write_bytes(whole)
    assert read(run).finished_passes == (1, 2)


def test_a_half_copied_metadata_file_before_the_last_pass_costs_that_pass_only(
    tmp_path,
):
    """The recorder read the copy of pass 1 too early, and listed the files again when pass 2 had its folder."""
    run = slurm_run(tmp_path, refine_s=None)
    ended_in_solve_3(run, tmp_path, alone=False)
    begun = (run.root / OUTPUT_DIR / "iteration1/palace.json").read_bytes()[:100]
    _record(run, "iteration1/palace.json", begun)
    assert read(run).finished_passes == (2,)
    assert summary_of(run, tmp_path)["last_finished_pass"]["number"] == 2
    assert inspect_run_trustworthiness(run.root).selection.selected_pass_index == 1


def test_a_table_of_the_next_solve_is_not_taken_for_one_that_was_moved(tmp_path):
    """The run did not return the matrix of pass 2; that of pass 3, recorded at the top level, lay in its folder."""
    run = slurm_run(tmp_path, refine_s=None)
    tables = tmp_path / "solve" / "pass3"
    ended_in_solve_3(run, tmp_path, alone=False, next_tables=str(tables))
    lost = "iteration2/terminal-C.csv"
    _record(run, lost, None)
    shutil.copy(tables / "terminal-C.csv", run.root / OUTPUT_DIR / lost)
    assert read(run).finished_passes == (1,)
    assert summary_of(run, tmp_path)["last_finished_pass"]["number"] == 1
    assert inspect_run_trustworthiness(run.root).selection.selected_pass_index == 0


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
    call = f"{run.root} 143 --log-path {log_name(run)} --tee-exit-code 0 --job-id 4242 --execution-stage solver "
    call += "--preflight-exit-code 0 --solver-exit-code 143 --job-told-to-end yes"
    request = returned_receipt._return_request(call.split())  # noqa: SLF001 -- the recorder's own call, in this process
    assert returned_receipt._record_return(request) != 0  # noqa: SLF001 -- as above
    assert not moved_on.exists()
    _assert_finished(run, tmp_path, 2)
    pass_2 = read(run).electrostatic_result(palace_iteration=2)
    assert pass_2.capacitance["pad", "pad"] == pytest.approx(SETTLES_AT_4[1][0] * 1e-15)


def test_a_killed_job_shows_the_pass_that_was_being_moved_as_before(tmp_path):
    """Without a receipt the report shows the folder as it is, unchecked, with the pass Palace was moving."""
    run = _run_that_archives_pass_3(tmp_path)
    process = _started_until_pass_3_is_whole(run)
    _begin_to_move_pass_3(run, "error-indicators.csv")
    os.killpg(process.pid, signal.SIGKILL)
    process.wait()
    end_left_over(read_pids(run.pids_path))
    assert not (run.root / RETURNED_RECEIPT).exists()
    selection = inspect_run_trustworthiness(run.root).selection
    assert selection.selected_source == "iteration3"
    assert selection.integrity == "observed_unsealed"


@pytest.mark.parametrize("alone", [False, True])
@pytest.mark.parametrize("lost", ["iteration2/terminal-V.csv", "terminal-V.csv"])
@pytest.mark.parametrize("declare", [False, True])
def test_the_report_does_not_choose_a_pass_with_a_table_that_was_not_recorded(
    tmp_path, declare, lost, alone
):
    """The run did not return that table of pass 2, or of any pass; one lay in the folder its files were brought to."""
    run = slurm_run(tmp_path, declare=declare, refine_s=None)
    ended_in_solve_3(run, tmp_path, alone=alone)
    receipt = read_json(run.root / RETURNED_RECEIPT)
    files = [
        item for item in receipt["output_files"] if not item["path"].endswith(lost)
    ]
    assert len(files) < len(receipt["output_files"])
    rewrite_json(
        run.root / RETURNED_RECEIPT, lambda receipt: receipt.update(output_files=files)
    )
    report = inspect_run_trustworthiness(run.root)
    chosen = report.show_simulation_benchmark().data["selected_snapshot"]
    if lost == "terminal-V.csv":
        # No pass is whole.  Those that can be read are shown, and none is selected.
        assert [item.pass_number for item in report.passes] == [1, 2]
        assert report.convergence.verdict.passes_read == (2 if declare else 0)
        assert chosen == {"source": None, "cost": {}, "durations": {}}
        assert read(run).finished_passes == ()
        return
    # The values, the mesh and the times the report shows are those of the pass it selects.
    assert report.selection.integrity == "receipt_bound"
    assert [item.pass_number for item in report.passes] == [1]
    # So are those that its criteria are checked on.
    assert [item.number for item in report.convergence.passes] == [1] * declare
    assert report.convergence.verdict.passes_read == int(declare)
    solved = [
        read_json(tmp_path / f"solve/pass{number}/palace.json") for number in (1, 2)
    ]
    assert chosen["source"] == "iteration1"
    for number, metadata in enumerate(solved, 1):
        same = number == 1
        elements = metadata["Problem"]["MeshElements"]
        total = metadata["ElapsedTime"]["Durations"]["Total"]
        assert (chosen["cost"]["mesh_elements"] == elements) is same
        assert (chosen["durations"]["Total"] == total) is same
    assert read(run).finished_passes == (1,)
    assert summary_of(run, tmp_path)["last_finished_pass"]["number"] == 1


def test_the_benchmark_has_no_cost_from_metadata_written_after_the_receipt(tmp_path):
    """The ``palace.json`` at the top level is a whole one, of a solve that the receipt does not have."""
    run = slurm_run(tmp_path, refine_s=None)
    ended_in_solve_3(run, tmp_path, alone=False)
    recorded = inspect_run_trustworthiness(run.root).show_simulation_benchmark().data
    assert recorded["attempted_run"]["cost"]["mesh_elements"] is not None
    shutil.copy(tmp_path / "solve/pass3/palace.json", run.root / OUTPUT_DIR)
    data = inspect_run_trustworthiness(run.root).show_simulation_benchmark().data
    assert data["attempted_run"] == {"cost": {}, "durations": {}}
    assert data["selected_snapshot"] == recorded["selected_snapshot"]
    assert data["selected_snapshot"]["source"] == "iteration2"


def test_a_report_shows_what_it_found_also_when_the_folder_is_another_run_s(
    tmp_path, monkeypatch
):
    """The run folder is taken away after the report is made, and before it is shown."""
    run = slurm_run(tmp_path, refine_s=None)
    ended_in_solve_3(run, tmp_path, alone=False)
    shown: list = []
    monkeypatch.setattr("IPython.display.display", shown.append)
    report = inspect_run_trustworthiness(run.root)
    report.show_all_results()
    before = [item.data for item in shown if hasattr(item, "data")]
    assert any("pad" in str(text) for text in before)
    shown.clear()
    run.root.rename(tmp_path / "taken_away")
    report.show_all_results()
    after = [item.data for item in shown if hasattr(item, "data")]
    assert after == before


@pytest.mark.parametrize("recorded", [True, False])
def test_the_benchmark_is_shown_when_palace_ended_while_it_wrote_its_metadata(
    tmp_path, recorded
):
    """The solve that the run began has no cost then; that of the selected pass is there."""
    run = slurm_run(tmp_path, refine_s=None)
    ended_in_solve_3(run, tmp_path, alone=False, cut_short=["palace.json"])
    if not recorded:
        (run.root / RETURNED_RECEIPT).unlink()
    data = inspect_run_trustworthiness(run.root).show_simulation_benchmark().data
    pass_2 = read_json(tmp_path / "solve/pass2/palace.json")
    assert data["attempted_run"] == {"cost": {}, "durations": {}}
    assert data["selected_snapshot"]["source"] == "iteration2"
    cost = data["selected_snapshot"]["cost"]
    assert cost["mesh_elements"] == pass_2["Problem"]["MeshElements"]


def _begin_to_move_pass_3(run: SimpleNamespace, table: str) -> None:
    """Move the first ``table`` of pass 3 into its own folder, as Palace does."""
    commands = _PASS_3_IS_BEING_MOVED.format(table=table)
    subprocess.run(["bash", "-c", commands], cwd=run.root, check=True)


def _run_that_archives_pass_3(
    tmp_path: Path, *, declare: bool = True
) -> SimpleNamespace:
    """A run whose Palace waits between the solve of pass 3 and moving it into a folder of its own."""
    run = slurm_run(tmp_path, declare=declare, refine_s=None)
    rewrite_json(
        tmp_path / "bin" / "palace.json",
        lambda schedule: schedule["passes"][2].update(archive_s=LONG_S),
    )
    return run


def _started_until_pass_3_is_whole(run: SimpleNamespace) -> subprocess.Popen[bytes]:
    """The process of the started run script, whose Palace has written pass 3."""
    process = start_script(run)
    read_pids(run.pids_path)
    wait_for(run.root / OUTPUT_DIR / "iteration2/palace.json")
    _wait_for_pass_3(run.root / log_name(run))
    return process


def _assert_finished(run: SimpleNamespace, tmp_path: Path, last: int) -> None:
    """The passes up to ``last`` are read, and the summary and the trust report have ``last`` as the last one."""
    assert read(run).finished_passes == tuple(range(1, last + 1))
    summary = summary_of(run, tmp_path)
    assert summary["last_finished_pass"]["number"] == last
    assert len(summary["convergence"]["passes"]) == last
    report = inspect_run_trustworthiness(run.root)
    assert report.selection.selected_pass_index == last - 1
    assert report.selection.integrity == "receipt_bound"


@pytest.mark.parametrize("alone", [False, True])
@pytest.mark.parametrize("problem", ["Electrostatic", "Driven"])
@pytest.mark.parametrize(("keeps_passes", "found"), [(True, 2), (False, 0)])
def test_the_report_takes_no_pass_from_a_mix_of_two_solves(  # noqa: PLR0913 -- one case each
    tmp_path, problem, keeps_passes, found, alone
):
    """The tables of pass 3 stand beside the ``palace.json`` of pass 2; the folders of the passes before are read."""
    run = slurm_run(
        tmp_path, problem=problem, refine_s=None, save_adapt_iterations=keeps_passes
    )
    tables = str(tmp_path / "solve" / "pass3")
    ended_in_solve_3(run, tmp_path, alone=alone, next_tables=tables)
    assert len(read(run).finished_passes) == found
    report = inspect_run_trustworthiness(run.root)
    assert report.completeness == "partial"
    if problem == "Driven":
        assert report.passes_recorded == found
        return
    selection = report.selection
    assert selection.selected_source == (f"iteration{found}" if found else None)
    assert selection.integrity == ("receipt_bound" if found else "unavailable")
    assert selection.final_snapshot_status == "unreadable"
    # Without a receipt nothing says that the run was cut off, and the folder is shown as it is.
    (run.root / RETURNED_RECEIPT).unlink()
    as_it_is = inspect_run_trustworthiness(run.root).selection
    assert as_it_is.selected_source == ("iteration1" if found else "final")
    assert as_it_is.integrity == "observed_unsealed"


@pytest.mark.parametrize("recorded", [True, False])
def test_the_summary_of_a_run_whose_plan_changed_says_so(tmp_path, recorded):
    """The runner checked another plan than the prepared one, which is in the folder again when it is read.

    The receipt says so, or is ``recorded`` as by SCGSim 4.5 or earlier, which did not look.
    """
    run = slurm_run(tmp_path, declare=True)
    plan = run.root / CONVERGENCE_PLAN
    prepared, changed = plan.read_bytes(), tmp_path / "changed.json"
    payload = json.loads(prepared)
    payload["criteria"][0]["label"] = "another name"
    changed.write_text(json.dumps(payload))
    _just_before(run, _RUNNER, f"cp {changed} {plan}")
    ended_by_slurm(run, TIME_LIMIT)
    assert "another name" in (run.root / CONVERGENCE_DECISION).read_text()
    plan.write_bytes(prepared)
    if not recorded:
        rewrite_json(
            run.root / RETURNED_RECEIPT, lambda receipt: receipt.pop("changed_inputs")
        )
    summary = summary_of(run, tmp_path)
    said = CONVERGENCE_PLAN if recorded else "SCGSim 4.5 or earlier"
    assert (said in summary["run"]["failure"]["explanation"]) is recorded
    assert summary["last_finished_pass"] is None
    convergence = summary["convergence"]
    assert convergence["verdict"] is None and convergence["converged_at_pass"] is None
    assert said in convergence["null_reasons"]["verdict"]
    assert [(item["number"], item["tracked"]) for item in convergence["passes"]] == [
        (1, None),
        (2, None),
    ]


def test_the_report_of_a_sweep_leaves_out_what_palace_wrote_after_the_receipt(tmp_path):
    """The tables of pass 3 came to the top level later, where ``palace.json`` is still that of pass 2."""
    run = ended_by_slurm(
        slurm_run(tmp_path, problem="Driven", declare=True), TIME_LIMIT
    )
    for table in (tmp_path / "solve" / "pass3").glob("*.csv"):
        late = run.root / OUTPUT_DIR / table.name
        late.unlink()
        late.write_bytes(table.read_bytes())
    report = inspect_run_trustworthiness(run.root)
    assert report.passes_recorded == 2
    folders = [run.root / OUTPUT_DIR / f"iteration{number}" for number in (1, 2)]
    assert [item.folder for item in report.convergence.passes] == folders
    assert not any(item.identity_problem for item in report.convergence.passes)


def test_a_file_that_palace_no_longer_writes_has_to_be_as_recorded(tmp_path):
    """A file of a pass before, and what the log held already, may not change after the receipt."""
    run = _palace_ends_after_its_receipt(tmp_path, _CHILD)
    table = run.root / OUTPUT_DIR / "iteration1/terminal-C.csv"
    for changed in (table, run.root / log_name(run)):
        whole = changed.read_bytes()
        changed.write_bytes(whole.replace(b"1", b"2", 1))
        with pytest.raises(ValueError, match="hash|changed after"):
            read(run)
        changed.write_bytes(whole)
    assert read(run).finished_passes == (1, 2)


def test_the_s_parameters_are_read_with_a_log_that_grew(tmp_path):
    """The adaptive sampling is read from what the log held when the receipt was written."""
    logs = [sampling_log("converged with")] * 2 + [""] * 4
    run = ended_by_slurm(
        slurm_run(tmp_path, problem="Driven", adaptive=True, logs=logs), TIME_LIMIT
    )
    with (run.root / log_name(run)).open("a", encoding="utf-8") as log:
        log.write(sampling_log("reached maximum"))
    driven = read(run).driven_result(palace_iteration=2)
    assert driven.adaptive_sampling[0].sampled_frequencies_hz == (2e9, 6e9, 4e9)


def test_what_a_log_got_after_the_receipt_is_not_read(tmp_path):
    """A program that goes on writing can make it long: what the receipt does not record costs no time."""
    run = ended_by_slurm(slurm_run(tmp_path), TIME_LIMIT)
    log, longer = run.root / log_name(run), 2**28
    os.truncate(log, log.stat().st_size + longer)
    before = _bytes_read()
    assert read(run).stopped_by == "time_limit"
    assert _bytes_read() - before < longer


def _bytes_read() -> int:
    """How many bytes this process has read so far, as Linux counts them."""
    return int(Path("/proc/self/io").read_text().split()[1])


_CUT_OFF = TIME_LIMIT.removesuffix("MIT ***")
_ANOTHER_JOB = CANCELLED.replace("JOB 4242", "JOB 99")


@pytest.mark.parametrize("between", ["\n", " ", ""])
def test_the_line_of_another_job_does_not_say_why_this_one_ended(tmp_path, between):
    """A launcher of the user's own can bring what Slurm says of another job into this one's log, or line."""
    out_of_memory = OUT_OF_MEMORY.replace("StepId=4242", "StepId=99")
    said = between.join([_ANOTHER_JOB, TIME_LIMIT, _ANOTHER_JOB])
    run = ended_by_slurm(slurm_run(tmp_path), out_of_memory, said)
    assert read(run).stopped_by == "time_limit"


@pytest.mark.parametrize(
    "after",
    [
        " SIGTERM received",
        " JOB is ending",
        " STEP 3 of 4",
        " STEP 4242.0 ON node1 exited",
        " STEP 4242.0 ON node1 CANCELLED AT launcher shutdown",
        "\tJOB 7",
        "done",
    ],
)
def test_a_program_that_goes_on_after_slurms_line_does_not_hide_it(tmp_path, after):
    """The output of a launcher can follow the closing stars on the same line."""
    run = ended_by_slurm(slurm_run(tmp_path), f"{TIME_LIMIT}{after}")
    assert read(run).stopped_by == "time_limit"
    assert summary_of(run, tmp_path)["convergence"]["stop_reason"] == "time_limit"


@pytest.mark.parametrize("events", ["1 oom_kill event", "2 oom_kill events"])
def test_a_rank_of_another_job_out_of_memory_does_not_hide_the_time_limit(
    tmp_path, events
):
    """Slurm says something else of this job on the same line."""
    of_another = OUT_OF_MEMORY.replace("StepId=4242", "StepId=99")
    of_another = of_another.replace("1 oom_kill event", events)
    of_this = "slurmstepd: error: StepId=4242.0 is slow to end"
    run = slurm_run(tmp_path)
    ended_by_slurm(run, f"{of_this} {of_another} {of_this}", TIME_LIMIT)
    assert read(run).stopped_by == "time_limit"
    assert summary_of(run, tmp_path)["convergence"]["stop_reason"] == "time_limit"


def test_a_rank_out_of_memory_is_found_beside_that_of_another_job(tmp_path):
    """Slurm says it of both jobs, on one line."""
    of_another = OUT_OF_MEMORY.replace("StepId=4242", "StepId=99")
    run = ended_by_slurm(slurm_run(tmp_path), f"{of_another}. {OUT_OF_MEMORY}")
    assert read(run).stopped_by == "out_of_memory"


@pytest.mark.parametrize(
    "lines",
    [
        (),
        (_CUT_OFF,),
        (_ANOTHER_JOB,),
        (f"{_CUT_OFF}{_ANOTHER_JOB}",),
        (f"{TIME_LIMIT.partition('DUE')[0]}{_ANOTHER_JOB}",),
        (f"{TIME_LIMIT.partition(' DUE')[0]}{_ANOTHER_JOB}",),
        (f"{TIME_LIMIT.partition(' DUE')[0]}{_ANOTHER_JOB.partition('error: ')[2]}",),
    ],
)
@pytest.mark.parametrize("exit_code", [0, 1])
def test_a_job_whose_log_does_not_say_why_it_ended(tmp_path, exit_code, lines):
    """Slurm's line was lost, or its end, or is of another job: the passes are read, and neither of the two reasons is given, nor an error of Palace."""
    run = slurm_run(tmp_path)
    schedule_change(tmp_path, told_to_end_exit=exit_code)
    ended_by_slurm(run, *lines)
    assert read_json(run.root / RETURNED_RECEIPT)["ending"] == "job_terminated"
    unfinished = read(run)
    assert (unfinished.finished_passes, unfinished.stopped_by) == ((1, 2), "unknown")
    summary = summary_of(run, tmp_path)
    assert summary["convergence"]["stop_reason"] == "reason_not_recorded"
    assert summary["last_finished_pass"]["number"] == 2
    failure = summary["run"]["failure"]
    assert (failure["cause"], failure["exit_code"]) == ("unknown", exit_code or None)
    assert "does not say whether" in failure["explanation"]
