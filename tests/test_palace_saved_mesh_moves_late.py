"""The adapted mesh that Palace saves with each pass, and moves with its tables, after the receipt of a job told to end."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from palace_moved_pass_support import (
    run_that_archives_pass_3,
    started_until_pass_3_is_whole,
)
from palace_result_summary_support import summary_of
from palace_stop_support import rewrite_json
from test_palace_unfinished_run import TIME_LIMIT, read, slurm_ends

from scgsim.contracts.palace_run_folder import (
    OUTPUT_DIR,
    RETURNED_RECEIPT,
    read_json,
)
from scgsim.palace import inspect_run_trustworthiness

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="the stand-in solver reads /proc"
)

MESH = "palace.meshgz"


def _tables(results: Path) -> list[str]:
    return sorted(path.name for path in results.glob("*.csv"))


def _move(results: Path, *names: str, linked: bool = True) -> None:
    """Move files of pass 3 into its folder as Palace does, the last of them without its link unless ``linked``."""
    for name in names:
        (results / name).rename(results / "iteration3" / name)
        if linked or name != names[-1]:
            (results / name).symlink_to(f"iteration3/{name}")


def _ended_while_the_mesh_waits(tmp_path: Path, *, declare: bool) -> SimpleNamespace:
    """A run whose receipt has the ``palace.json`` of pass 3 in its folder, and the mesh still at the top level."""
    run = run_that_archives_pass_3(tmp_path, declare=declare, save_adapt_mesh=True)
    process = started_until_pass_3_is_whole(run)
    results = run.root / OUTPUT_DIR
    (results / MESH).write_bytes(b"the mesh of pass 3")
    rewrite_json(
        results / "palace.json",
        lambda metadata: metadata.update(SavedAdaptedMesh={"Dimension": 3}),
    )
    (results / "iteration3").mkdir()
    (results / "iteration3/palace.json").write_bytes(
        (results / "palace.json").read_bytes()
    )
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    recorded = {
        entry["path"]: entry["present"]
        for entry in read_json(run.root / RETURNED_RECEIPT)["output_files"]
    }
    assert recorded[f"{OUTPUT_DIR}/{MESH}"] is True
    assert recorded[f"{OUTPUT_DIR}/iteration3/{MESH}"] is False
    return run


def _begins_the_next_mesh(results: Path) -> None:
    (results / MESH).unlink()
    (results / MESH).write_bytes(b"the first part of the mesh of pa")


AFTER_THE_RECEIPT = {
    "nothing": lambda results: None,
    "the mesh": lambda results: _move(results, MESH),
    "the mesh, without its link": lambda results: _move(results, MESH, linked=False),
    "every table, the last without its link": lambda results: _move(
        results, *_tables(results), linked=False
    ),
    "everything": lambda results: _move(results, MESH, *_tables(results)),
    "everything, and the next mesh begins": lambda results: (
        _move(results, *_tables(results), MESH),
        _begins_the_next_mesh(results),
    ),
}
"""What Palace still moves after the receipt."""


@pytest.mark.parametrize("declare", [False, True])
@pytest.mark.parametrize("moved", AFTER_THE_RECEIPT)
def test_a_mesh_that_palace_moves_after_the_receipt_costs_no_pass(
    tmp_path, moved, declare
):
    """The receipt says that the folder of pass 3 has no mesh yet, and every table of the pass is in one place."""
    run = _ended_while_the_mesh_waits(tmp_path, declare=declare)
    AFTER_THE_RECEIPT[moved](run.root / OUTPUT_DIR)
    assert read(run).finished_passes == (1, 2, 3)
    assert summary_of(run, tmp_path)["last_finished_pass"]["number"] == 3
    selection = inspect_run_trustworthiness(run.root).selection
    assert (selection.selected_pass_index, selection.integrity) == (2, "receipt_bound")


def test_a_mesh_that_is_not_the_recorded_one_is_refused(tmp_path):
    """The mesh that came into the folder of pass 3 is not the one that the receipt has at the top level."""
    run = _ended_while_the_mesh_waits(tmp_path, declare=False)
    results = run.root / OUTPUT_DIR
    (results / "iteration3" / MESH).write_bytes(b"the mesh of another run")
    refusal = f"missing output now exists: {OUTPUT_DIR}/iteration3/{MESH}"
    for reader in (
        read,
        lambda run: summary_of(run, tmp_path),
        lambda run: inspect_run_trustworthiness(run.root),
    ):
        with pytest.raises(ValueError, match=refusal):
            reader(run)
