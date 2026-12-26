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
    for folder, number in ((results / "iteration2", 2), (results, 3)):
        (folder / MESH).write_bytes(f"the mesh of pass {number}".encode())
        rewrite_json(
            folder / "palace.json",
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
        if entry["path"].endswith(MESH)
    }
    # That the other folder has no mesh yet is not recorded: Palace can still move it there.
    assert recorded == {
        f"{OUTPUT_DIR}/iteration2/{MESH}": True,
        f"{OUTPUT_DIR}/{MESH}": True,
    }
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
    """The mesh was not in the folder of pass 3 yet, and every table of the pass is in one place."""
    run = _ended_while_the_mesh_waits(tmp_path, declare=declare)
    AFTER_THE_RECEIPT[moved](run.root / OUTPUT_DIR)
    assert read(run).finished_passes == (1, 2, 3)
    assert summary_of(run, tmp_path)["last_finished_pass"]["number"] == 3
    selection = inspect_run_trustworthiness(run.root).selection
    assert (selection.selected_pass_index, selection.integrity) == (2, "receipt_bound")


def test_a_recorded_mesh_that_changed_is_refused(tmp_path):
    """The mesh of pass 2 was in its folder when the receipt was written, and is another one now."""
    run = _ended_while_the_mesh_waits(tmp_path, declare=False)
    changed = f"{OUTPUT_DIR}/iteration2/{MESH}"
    (run.root / changed).write_bytes(b"the mesh of another run")
    for reader in (
        read,
        lambda run: summary_of(run, tmp_path),
        lambda run: inspect_run_trustworthiness(run.root),
    ):
        with pytest.raises(ValueError, match=changed):
            reader(run)
