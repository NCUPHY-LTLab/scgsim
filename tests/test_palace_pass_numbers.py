"""Which passes are read after a run that ended at any moment between the last table of pass 3 and the solve after it.

Palace 0.18.1 writes the number of a pass into ``palace.json`` before it says in its log that it refines again, and
from 0.20.0 on last, when it has moved the pass (``SolveEstimateMarkRefine`` in ``palace/drivers/basesolver.cpp``).
``_steps`` is what each does, one system call after the other, as real runs that were killed there show it.  The run
ends after any of them.  Palace can go on after the receipt was written, so that has the files of an earlier moment.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from palace_convergence_support import write_electrostatic_pass

from scgsim.contracts.palace_convergence import returned_passes
from scgsim.contracts.palace_run_folder import OUTPUT_DIR
from scgsim.palace.results.inspection import palace_progress
from scgsim.palace.results.late_writes import receipt_of_what_stayed
from scgsim.palace.results.recorded_passes import read_recorded_passes

RELEASES = ("0.18.1", "0.20.0")
LOG = "palace.log"
CONFIG = {"Model": {"Refinement": {"SaveAdaptIterations": True}}}
_LINE = "\nAdaptive mesh refinement (AMR) iteration 3:\n"
Step = tuple[str, Callable[[], object]]


def _number(metadata: Path, number: int) -> None:
    """Write the number of a pass as Palace does, which writes each key on a line; the first solve has none."""
    record = json.loads(metadata.read_text())
    record["Problem"].pop("Iteration", None)
    if number:
        record["Problem"]["Iteration"] = number
    metadata.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def _pass(folder: Path, number: int, recorded: int) -> None:
    """The tables of pass ``number`` in ``folder``, whose ``palace.json`` has the number ``recorded``."""
    counts = {"domain": 1, "surface": 1}
    write_electrostatic_pass(folder, number, counts, (80.0 + number,), 0.1 / number)
    _number(folder / "palace.json", recorded)


def _write(folder: Path, name: str, content: bytes) -> None:
    """Write a file of Palace's: a link in its place is replaced, not followed."""
    (folder / name).unlink(missing_ok=True)
    (folder / name).write_bytes(content)


def _solved(tmp_path: Path, release: str) -> list[Step]:
    """Start a run that is solving pass 3, and return what Palace does from then on, by what is there after each step."""
    results = tmp_path / "run" / OUTPUT_DIR
    for number in (1, 2):
        _pass(results / f"iteration{number}", number, number)
    (tmp_path / "run" / LOG).write_text(_LINE.replace("3", "2"))
    for table in (results / "iteration2").glob("*.csv"):
        (results / table.name).symlink_to(f"iteration2/{table.name}")
    shutil.copy(results / "iteration2/palace.json", results)
    for number in (3, 4):
        _pass(tmp_path / f"solve{number}", number, 2)
    return _steps(tmp_path, results, last_number=release != "0.18.1")


def _steps(tmp_path: Path, results: Path, *, last_number: bool) -> list[Step]:
    """What Palace does from the last table of pass 3 to the first of pass 4, with the number of the pass last or first."""
    top, folder = results / "palace.json", results / "iteration3"
    solve_3 = tmp_path / "solve3"
    names = sorted(path.name for path in solve_3.glob("*.csv"))

    def tables() -> None:
        for name in names:
            _write(results, name, (solve_3 / name).read_bytes())

    def say() -> None:
        with (tmp_path / "run" / LOG).open("a") as log:
            log.write(_LINE)

    def half() -> None:
        (folder / "palace.json").write_bytes(top.read_bytes()[:100])

    # Palace takes the files in the order in which the folder lists them, so palace.json can be anywhere among them.
    middle = len(names) // 2
    moves: list[Step] = []
    for name in names:
        moves.append((f"moved {name}", lambda name=name: _rename(results, name)))
        moves.append((f"linked {name}", lambda name=name: _link(results, name)))
    moves[2 * middle : 2 * middle] = [
        ("half of palace.json", half),
        ("palace.json", lambda: shutil.copy(top, folder)),
    ]
    number: list[Step] = [("number", lambda: _number(top, 3))]
    if last_number:
        number.insert(0, ("number there", lambda: _number(folder / "palace.json", 3)))
    return [
        ("tables", tables),
        ("costs", lambda: _write(results, "palace.json", _costs(solve_3))),
        *([] if last_number else number),
        ("said", say),
        ("folder", folder.mkdir),
        *moves,
        *(number if last_number else []),
        ("next mesh", lambda: _next_mesh(top)),
        ("next table", lambda: _write(results, names[0], _table(tmp_path, names[0]))),
    ]


def _costs(solve: Path) -> bytes:
    return (solve / "palace.json").read_bytes()


def _table(tmp_path: Path, name: str) -> bytes:
    return (tmp_path / "solve4" / name).read_bytes()


def _rename(results: Path, name: str) -> None:
    os.replace(results / name, results / "iteration3" / name)


def _link(results: Path, name: str) -> None:
    (results / name).symlink_to(f"iteration3/{name}")


def _next_mesh(metadata: Path) -> None:
    record = json.loads(metadata.read_text())
    record["Problem"]["MeshElements"] = 9999
    metadata.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def _receipt(root: Path) -> dict:
    """The receipt of a run that was told to end, with the files there are now."""

    def entry(path: Path) -> dict:
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        relative = path.relative_to(root).as_posix()
        return {
            "path": relative,
            "present": True,
            "bytes": len(content),
            "sha256": digest,
        }

    files = [path for path in (root / OUTPUT_DIR).rglob("*") if path.is_file()]
    log = entry(root / LOG)
    return {
        "status": "failed",
        "ending": "job_terminated",
        "changed_inputs": [],
        "solver_exit_code": 143,
        "log": log,
        "output_files": [*map(entry, files), log],
    }


def _passes(root: Path, receipt: dict) -> list[int]:
    """The passes that are read of the folder as it is now, with the ``receipt`` of an earlier moment."""
    stayed = receipt_of_what_stayed(root, receipt, CONFIG)
    assert stayed is not None
    recorded = frozenset(entry["path"] for entry in stayed["output_files"])
    progress = palace_progress(root, stayed, recorded, CONFIG)
    returned = read_recorded_passes(root, stayed, None, progress=progress)
    for found in returned.folders:
        # Each is in the folder that has its own matrix, which no other solve has.
        assert found.identity_problem is None
        matrix = (found.path / "terminal-C.csv").read_text()
        assert f"{(80.0 + found.number) * 1e-15:.12e}" in matrix
    assert set(returned.sizes) == {found.number for found in returned.folders}
    # Whoever gives a pass as a result asks for every table of it (``read_whole_solve``).
    names = {path.name for path in (root / OUTPUT_DIR / "iteration1").glob("*")}
    return [
        found.number
        for found in returned.folders
        if names <= {path.name for path in found.path.glob("*") if path.is_file()}
    ]


@pytest.mark.parametrize("release", RELEASES)
def test_a_finished_pass_is_read_wherever_the_run_ended(tmp_path, release):
    """Pass 3 is finished once Palace has said so in its log, and is then read from the top level or from its folder.

    Between two system calls, the move of a table and the link in its place, no folder has every table, and the pass is
    left out.  One of six real runs that were killed while Palace moved a pass ended there.  With the last table the
    folder of 0.18.1 has all of the pass and its number.
    """
    steps = _solved(tmp_path, release)
    root = tmp_path / "run"
    said = False
    last_move = [name for name, _ in steps if name.startswith("moved")][-1]
    assert _passes(root, _receipt(root)) == [1, 2]
    for name, step in steps:
        step()
        said = said or name == "said"
        in_none = name.startswith("moved") and (release, name) != ("0.18.1", last_move)
        finished = said and not in_none
        assert _passes(root, _receipt(root)) == ([1, 2, 3] if finished else [1, 2]), (
            name
        )


@pytest.mark.parametrize("release", RELEASES)
def test_what_palace_does_after_the_receipt_costs_no_pass(tmp_path, release):
    """For each moment of the receipt and each later one of the folder.  The receipt decides whether pass 3 was finished."""
    names = [name for name, _ in _solved(tmp_path / "names", release)]
    for start in range(names.index("said"), len(names)):
        if names[start].startswith("moved"):
            continue
        base = tmp_path / str(start)
        steps = _solved(base, release)
        for _, step in steps[: start + 1]:
            step()
        receipt = _receipt(base / "run")
        for name, step in steps[start + 1 :]:
            step()
            if name.startswith("moved"):
                continue
            assert _passes(base / "run", receipt) == [1, 2, 3], (names[start], name)


@pytest.mark.parametrize("release", RELEASES)
def test_without_the_log_a_pass_is_one_that_records_its_number(tmp_path, release):
    """The runner's check has only the folder: it never takes a solve for the pass before, nor that pass for no pass."""
    steps = _solved(tmp_path, release)
    results = tmp_path / "run" / OUTPUT_DIR
    for name, step in [("solving", lambda: None), *steps]:
        step()
        found = returned_passes(results).passes
        assert [item.number for item in found][:2] == [1, 2], name
        assert [item.identity_problem for item in found] == [None] * len(found), name
        if release != "0.18.1":
            numbered = [step for step, _ in steps].index("number there")
            assert (len(found) == 3) is (
                name != "solving" and [s for s, _ in steps].index(name) >= numbered
            ), name
