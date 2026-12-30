"""A pass that has no folder with all its tables, since the receipt or the run ended while Palace moved one."""

from __future__ import annotations

import shutil
import sys

import pytest
from palace_moved_pass_support import (
    begin_to_move_pass_3,
    number_pass_3,
    record_in_receipt,
    run_that_archives_pass_3,
    run_that_converges_at_pass_3,
    say_that_pass_3_is_written,
    started_until_pass_3_is_whole,
)
from palace_result_summary_support import summary_of
from test_palace_unfinished_run import TIME_LIMIT, read, slurm_ends

from scgsim.contracts.palace_run_folder import OUTPUT_DIR
from scgsim.palace import SolverEnd, inspect_run_trustworthiness
from scgsim.palace.reports.convergence import ending_sentence

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="the stand-in solver reads /proc"
)


@pytest.mark.parametrize("declare", [False, True])
@pytest.mark.parametrize(
    ("linked", "numbers_first"), [(False, False), (False, True), (True, False)]
)
def test_a_pass_is_left_out_only_while_a_table_is_in_neither_place(
    tmp_path, linked, numbers_first, declare
):
    """The receipt is of the moment between moving a table and leaving its link, which Palace can do after the receipt.
    While the link is not there, no folder has all of pass 3.  Its own already has the tables that the criteria read, and
    they hold there for enough passes for the first time.  Palace 0.18.1 had copied the number of the pass there too.
    """
    run = run_that_converges_at_pass_3(
        tmp_path, declare=declare, numbers_first=numbers_first
    )
    process = started_until_pass_3_is_whole(run)
    begin_to_move_pass_3(run, "error-indicators.csv")
    results = run.root / OUTPUT_DIR
    for table in ("domain-E.csv", "surface-Q.csv", "terminal-C.csv"):
        shutil.move(results / table, results / "iteration3")
        (results / table).symlink_to(f"iteration3/{table}")
    shutil.move(results / "terminal-V.csv", results / "iteration3")
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    if linked:
        (results / "terminal-V.csv").symlink_to("iteration3/terminal-V.csv")
    last = 3 if linked else 2
    assert read(run).finished_passes == (1, 2, 3)[:last]
    summary = summary_of(run, tmp_path)
    assert summary["last_finished_pass"]["number"] == last
    report = inspect_run_trustworthiness(run.root)
    assert report.selection.selected_pass_index == last - 1
    if not declare:
        return
    # A pass that is not given does not decide the convergence, for the summary as for the report.
    assert summary["convergence"]["verdict"] == report.convergence.verdict.state
    assert summary["convergence"]["converged_at_pass"] == (3 if linked else None)
    assert len(summary["convergence"]["passes"]) == (3 if numbers_first else last)


def test_a_run_without_a_whole_pass_did_not_converge(tmp_path):
    """Every pass lost a table that no criterion reads."""
    run = run_that_converges_at_pass_3(tmp_path)
    process = started_until_pass_3_is_whole(run)
    say_that_pass_3_is_written(run)
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    whole = inspect_run_trustworthiness(run.root).convergence.verdict
    assert (whole.state, whole.pass_number) == ("converged", 3)
    for folder in ("iteration1/", "iteration2/", ""):
        record_in_receipt(run, f"{folder}terminal-V.csv", None)
    assert read(run).finished_passes == ()
    summary = summary_of(run, tmp_path)
    assert summary["last_finished_pass"] is None
    assert summary["convergence"]["verdict"] == "not_converged"
    assert summary["convergence"]["converged_at_pass"] is None
    # What each pass read is still listed.
    assert [item["tracked"] != [] for item in summary["convergence"]["passes"]] == [
        True
    ] * 3
    report = inspect_run_trustworthiness(run.root)
    assert report.convergence.verdict.state == "not_converged"
    assert len(report.passes) == 3
    ended = SolverEnd("solver_ended", stopped_after=None, passes_allowed=6)
    assert ending_sentence(report.convergence, ended) == " Palace ended by itself."


def test_a_table_of_the_next_solve_like_that_of_an_earlier_pass_is_no_link(tmp_path):
    """The receipt has the matrix of pass 3 in its own folder only.  Then Palace moved the rest, and in the place of the
    link there is the matrix of pass 4, which is that of pass 2 byte for byte.
    """
    run = run_that_archives_pass_3(tmp_path)
    process = started_until_pass_3_is_whole(run)
    begin_to_move_pass_3(run, "terminal-C.csv")
    results = run.root / OUTPUT_DIR
    (results / "terminal-C.csv").unlink()
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    shutil.copy(results / "iteration2/terminal-C.csv", results)
    for table in sorted(results.glob("*.csv")):
        if table.name != "terminal-C.csv":
            shutil.move(table, results / "iteration3")
            table.symlink_to(f"iteration3/{table.name}")
    number_pass_3(run)
    assert read(run).finished_passes == (1, 2, 3)
    assert summary_of(run, tmp_path)["last_finished_pass"]["number"] == 3
    selection = inspect_run_trustworthiness(run.root).selection
    assert (selection.selected_pass_index, selection.integrity) == (2, "receipt_bound")
