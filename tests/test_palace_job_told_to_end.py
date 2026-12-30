"""A Slurm job that was told to end: what Palace writes after the receipt, and a log that does not tell why it ended.

The reading of such a run is in ``test_palace_unfinished_run``, whose jobs these are.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from palace_moved_pass_support import (
    PASS_3_IS_BEING_MOVED,
    PASS_3_IS_MOVED,
    begin_to_move_pass_3,
    record_in_receipt,
    run_that_archives_pass_3,
    say_that_pass_3_is_written,
    started_until_pass_3_is_whole,
    wait_for_pass_3,
)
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
    why_slurm_ended_job,
)
from scgsim.palace import inspect_run_trustworthiness

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="the stand-in solver reads /proc"
)

_CHILD = '"$@"\nexit $?'
"""A launcher that is a shell script: SIGTERM ends it at once, and its Palace later."""
_ELSEWHERE = 'setsid "$@" &\nwait $!'
"""One whose Palace neither the run script nor the convergence runner sees, as when it runs on another node."""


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
            wait_for_pass_3(log)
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


_PASS_3_IS_WHOLE = (
    'sed \'s/"Iteration": 3/"Iteration": 2/\' {pass_3}/palace.json >results/palace/palace.json && '
    "echo 'Adaptive mesh refinement (AMR) iteration 3:' >>{log} && "
    "mkdir results/palace/iteration3"
)
"""Palace writes what pass 3 took after its tables, says so, and begins to move it."""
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
        commands = _PASS_3_IS_WHOLE.format(pass_3=pass_3, log=log_name(run))
        _just_before(run, _RECORDER, commands)
    ended_by_slurm(run, TIME_LIMIT)
    seen = read_json(run.root / CONVERGENCE_DECISION)["passes"]
    assert [item["number"] for item in seen] == [1, 2]
    assert [item["identity_problem"] for item in seen] == [None, None]
    if not before_the_receipt:
        shutil.copy(tmp_path / "solve/pass3/palace.json", run.root / OUTPUT_DIR)
    _assert_finished(run, tmp_path, 3 if before_the_receipt else 2)


@pytest.mark.parametrize("being_moved", [False, True])
def test_a_pass_that_palace_moved_after_the_runner_had_seen_it_is_read(
    tmp_path, being_moved
):
    """The runner saw pass 2 as the last one, with pass 3 at the top level or on its way to the folder of its own that
    the receipt has it in: Palace had not written its number."""
    run = run_that_archives_pass_3(tmp_path)
    _just_before(run, _RECORDER, PASS_3_IS_MOVED)
    process = started_until_pass_3_is_whole(run)
    if being_moved:
        begin_to_move_pass_3(run, "error-indicators.csv")
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    seen = read_json(run.root / CONVERGENCE_DECISION)["passes"]
    assert [Path(item["folder"]).name for item in seen] == ["iteration1", "iteration2"]
    _assert_finished(run, tmp_path, 3)


@pytest.mark.parametrize(
    ("declare", "numbers_first"), [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize(
    ("first", "last"),
    [("error-indicators.csv", "terminal-C.csv"), ("terminal-C.csv", "surface-Q.csv")],
)
def test_the_report_does_not_choose_a_pass_that_was_being_moved(  # noqa: PLR0913 -- one case each
    tmp_path, first, last, declare, numbers_first
):
    """The receipt was written while Palace moved pass 3; its ``last`` table followed, and then that of pass 4."""
    run = run_that_archives_pass_3(
        tmp_path, declare=declare, numbers_first=numbers_first
    )
    process = started_until_pass_3_is_whole(run)
    begin_to_move_pass_3(run, first)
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
    # Palace 0.18.1 had copied the number of the pass that was solved after it, and the convergence record has that one
    # too, with what its folder holds.
    passes = summary["convergence"]["passes"]
    assert [item["number"] for item in passes] == [1, 2, 3][: 3 if numbers_first else 2]
    assert passes[-1]["mesh_elements"] is not None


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


def _palace_moves_pass_3(run: SimpleNamespace, tmp_path: Path) -> None:
    """Palace moves pass 3 into its own folder, and the next solve has written its first table."""
    subprocess.run(["bash", "-c", PASS_3_IS_MOVED], cwd=run.root, check=True)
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
    run = run_that_archives_pass_3(tmp_path)
    process = started_until_pass_3_is_whole(run)
    say_that_pass_3_is_written(run)
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    begin_to_move_pass_3(run, "terminal-C.csv")
    _assert_finished(run, tmp_path, 3)


@pytest.mark.parametrize(
    "moved",
    [
        PASS_3_IS_BEING_MOVED.format(table="terminal-C.csv"),
        "cd results/palace && mkdir iteration3 && head -c 100 palace.json >iteration3/palace.json",
        f"{PASS_3_IS_MOVED}; rm iteration3/palace.json",
    ],
    ids=["one table", "half of palace.json", "all but palace.json"],
)
@pytest.mark.parametrize("declare", [False, True])
def test_a_pass_that_the_receipt_has_in_two_folders_is_read(tmp_path, moved, declare):
    """Palace ended while it moved pass 3: the top level still has all of it, in part through links."""
    run = run_that_archives_pass_3(tmp_path, declare=declare)
    process = started_until_pass_3_is_whole(run)
    subprocess.run(["bash", "-c", moved], cwd=run.root, check=True)
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    _assert_finished(run, tmp_path, 3)
    es = read(run).electrostatic_result(palace_iteration=3)
    assert es.capacitance["pad", "pad"] == pytest.approx(SETTLES_AT_4[2][0] * 1e-15)


@pytest.mark.parametrize("copied", [None, 0, 100, -1])
@pytest.mark.parametrize("declare", [False, True])
def test_a_pass_that_palace_moved_after_the_receipt_is_read_where_it_is_now(
    tmp_path, declare, copied
):
    """The receipt has pass 3 at the top level, and of the ``palace.json`` of its own folder nothing, its first
    ``copied`` bytes, or all but the line break at its end, with which it is JSON already.
    """
    run = run_that_archives_pass_3(tmp_path, declare=declare)
    process = started_until_pass_3_is_whole(run)
    results = run.root / OUTPUT_DIR
    say_that_pass_3_is_written(run)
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
        for changed in (whole + b" ", whole.replace(b"1", b"2", 1) + b"\n"):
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
    record_in_receipt(run, "iteration1/palace.json", begun)
    assert read(run).finished_passes == (2,)
    assert summary_of(run, tmp_path)["last_finished_pass"]["number"] == 2
    assert inspect_run_trustworthiness(run.root).selection.selected_pass_index == 1


def test_a_table_of_the_next_solve_is_not_taken_for_one_that_was_moved(tmp_path):
    """The run did not return the matrix of pass 2; that of pass 3, recorded at the top level, lay in its folder."""
    run = slurm_run(tmp_path, refine_s=None)
    tables = tmp_path / "solve" / "pass3"
    ended_in_solve_3(run, tmp_path, alone=False, next_tables=str(tables))
    lost = "iteration2/terminal-C.csv"
    record_in_receipt(run, lost, None)
    shutil.copy(tables / "terminal-C.csv", run.root / OUTPUT_DIR / lost)
    assert read(run).finished_passes == (1,)
    assert summary_of(run, tmp_path)["last_finished_pass"]["number"] == 1
    assert inspect_run_trustworthiness(run.root).selection.selected_pass_index == 0


def test_a_killed_job_does_not_show_the_pass_that_was_being_moved(tmp_path):
    """Without a receipt the report shows the folder as it is, unchecked: the number of the pass was not there yet."""
    run = run_that_archives_pass_3(tmp_path)
    process = started_until_pass_3_is_whole(run)
    begin_to_move_pass_3(run, "error-indicators.csv")
    os.killpg(process.pid, signal.SIGKILL)
    process.wait()
    end_left_over(read_pids(run.pids_path))
    assert not (run.root / RETURNED_RECEIPT).exists()
    selection = inspect_run_trustworthiness(run.root).selection
    assert selection.selected_source == "iteration2"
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
        # No pass is whole.  Those that can be read are shown, and none is selected or checked.
        assert [item.pass_number for item in report.passes] == [1, 2]
        assert report.convergence.verdict.passes_read == 0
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
    assert as_it_is.selected_source == (f"iteration{found}" if found else "final")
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


@pytest.mark.parametrize(
    ("between", "reason"), [("\n", "time_limit"), (" ", "unknown"), ("", "unknown")]
)
def test_the_line_of_another_job_does_not_say_why_this_one_ended(
    tmp_path, between, reason
):
    """A launcher of the user's own can bring what Slurm says of another job into this one's log, or line."""
    out_of_memory = OUT_OF_MEMORY.replace("StepId=4242", "StepId=99")
    said = between.join([_ANOTHER_JOB, TIME_LIMIT, _ANOTHER_JOB])
    run = ended_by_slurm(slurm_run(tmp_path), out_of_memory, said)
    assert read(run).stopped_by == reason


@pytest.mark.parametrize(
    ("earlier", "later"), [(TIME_LIMIT, CANCELLED), (CANCELLED, TIME_LIMIT)]
)
def test_lines_that_were_cut_off_or_joined_give_no_wrong_reason(earlier, later):
    """The last line about the job is cut off at any character, or whole, and the next follows on it, cut off or whole.

    Then its own reason is told, or none: not the other's, and not that of an earlier line.
    """
    reasons = {TIME_LIMIT: "time_limit", CANCELLED: "cancelled"}
    names_the_job = later.index("4242") + len("4242")
    looks_whole = f"{later[: later.index('T0') + len('T00:00:00')]} ***"
    of_another = _ANOTHER_JOB.partition("error: ")[2]
    for cut in range(len(later) + 1):
        of_job = later if cut >= names_the_job else earlier
        for following in (
            _ANOTHER_JOB,
            of_another,
            "*** REASON: launcher ***",
            "FAILED to flush ***",
            "0: Completed 5",
        ):
            for end in range(len(following) + 1):
                line = f"{later[:cut]}{following[:end]}"
                if cut < len(later) and line == looks_whole:
                    continue
                log = f"{earlier}\n{line}\n".encode()
                told = why_slurm_ended_job(log, "4242")
                assert told in (reasons[of_job], None), line
                if line == later or not re.search(r"JOB \d", line):
                    assert told == reasons[of_job], line


@pytest.mark.parametrize(
    ("words", "reason"),
    [
        ("CANCELLED AT {time}", "cancelled"),
        ("CANCELLED AT {time} DUE to SIGNAL Terminated", "cancelled"),
        ("CANCELLED AT {time} DUE to SIGNAL Killed", "cancelled"),
        ("CANCELLED AT {time} DUE TO PREEMPTION", "cancelled"),
        ("CANCELLED AT {time} DUE TO JOB REQUEUE", "cancelled"),
        (
            "CANCELLED AT {time} DUE TO NODE FAILURE, SEE SLURMCTLD LOG FOR DETAILS",
            "cancelled",
        ),
        ("CANCELLED AT {time} DUE TO TIME LIMIT", "time_limit"),
        ("CANCELLED AT {time} DUE TO TASK FAILURE", None),
        ("FAILED (non-zero exit code or other failure mode)", None),
        ("UNCORRECTABLE MEMORY ERROR AT {time}", None),
    ],
)
@pytest.mark.parametrize("did_not", ["ENDING WITH SIGNALS", "RUNNING"])
def test_each_message_of_slurm_about_the_job(words, reason, did_not):
    """As Slurm 18.08 to 25.05 word them; that its processes did not end in time can follow each, or another job's."""
    time, begin = "2026-12-24T06:08:32", "slurmstepd: error: *** JOB 4242"
    message = f"{begin} ON node1 {words.format(time=time)} ***"
    did_not_end = (
        f"{begin} STEPD TERMINATED ON node1 AT {time} DUE TO JOB NOT {did_not} ***"
    )
    earlier = CANCELLED if reason == "time_limit" else TIME_LIMIT
    of_another = earlier.replace("4242", "42420")
    for after in ([], [did_not_end], [of_another], [did_not_end, of_another]):
        log = "\n".join([earlier, message, *after, ""]).encode()
        assert why_slurm_ended_job(log, "4242") == reason


@pytest.mark.parametrize(
    "line",
    [
        "launcher: archiving slurm_out_of_memory.log",
        "slurm: the state of job 4242 is not OUT_OF_MEMORY",
        "launcher: slurmstepd reports each oom_kill event",
        *(OUT_OF_MEMORY.replace("4242", "42421")[:-cut] for cut in (1, 2, 3)),
    ],
)
def test_only_slurms_own_message_says_that_a_rank_was_out_of_memory(tmp_path, line):
    """A launcher can write about memory too, and Slurm's message of another job can be cut off."""
    run = ended_by_slurm(slurm_run(tmp_path), line, TIME_LIMIT)
    assert read(run).stopped_by == "time_limit"
    assert summary_of(run, tmp_path)["convergence"]["stop_reason"] == "time_limit"


@pytest.mark.parametrize(
    "message",
    [
        "Detected 1 oom-kill event(s) in step 4242.0 cgroup. Some of your processes may have been killed",
        "Detected 1 oom-kill event(s) in StepId=4242.batch. Some of your processes may have been killed",
        "Detected 3 oom_kill events in StepId=4242.0. Some of the step tasks have been OOM Killed.",
        "Detected 1 oom_kill event in StepId=4242+0.0. Some of the step tasks have been OOM Killed.",
    ],
)
@pytest.mark.parametrize("label", ["", "0: "])
def test_the_message_about_memory_is_known_in_each_slurm(tmp_path, message, label):
    """As Slurm 18.08, 21.08 and 23.02 and later write it, the last also for a job of several components."""
    run = slurm_run(tmp_path)
    ended_by_slurm(run, f"{label}slurmstepd: error: {message}", TIME_LIMIT)
    assert read(run).stopped_by == "out_of_memory"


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
        (CANCELLED, f"{TIME_LIMIT.partition('CANCELLED')[0]}FAILED to flush"),
        (f"{TIME_LIMIT.partition('TIME')[0]}FAILED ***",),
        (f"{TIME_LIMIT.partition('TIME')[0]}PREEMPTION *** (launcher status)",),
        (CANCELLED, f"{TIME_LIMIT.partition(' ON')[0]}0: Completed 5"),
        *((CANCELLED, f"{TIME_LIMIT}{after}") for after in (" ", " JOB is", "done")),
        (CANCELLED, TIME_LIMIT[: TIME_LIMIT.index("T0") + len("T00:")]),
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
