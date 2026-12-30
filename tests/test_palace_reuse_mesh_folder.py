"""The run folder of ``reuse_mesh``: it is a true copy of the returned run's, and is handed on only as it was written."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
from palace_reuse_mesh_support import (
    eigenmode_child,
    electrostatic_child,
    one_pass,
    returned_run,
    run_handoff,
    tree_hashes,
)

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    MESH,
    REUSED_MESH_RECORD,
    read_json,
    sha256,
)
from scgsim.palace.results import pass_mesh

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)


@pytest.fixture(scope="module")
def parent(tmp_path_factory):
    """One returned three-pass run, shared by the tests that read it and never change it."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        yield returned_run(monkeypatch, tmp_path_factory.mktemp("returned"))


def test_a_changed_geometry_record_is_refused_before_a_folder_is_made(
    parent, monkeypatch, tmp_path
):
    """So the same call works once the record is back."""
    record = parent.handoff.run_dir / "geometry" / "design.stack.json"
    original = record.read_bytes()
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    for spoil in (lambda: record.write_bytes(original + b" "), record.unlink):
        spoil()
        try:
            with pytest.raises(ValueError, match="changed since the run was handed"):
                sim.reuse_mesh(parent.result, pass_number=2)
        finally:
            record.write_bytes(original)
        assert not (tmp_path / "child").exists()
    assert sim.reuse_mesh(parent.result, pass_number=2).is_file()


@pytest.mark.parametrize("call", ["mesh", "reuse_mesh"])
def test_of_two_calls_that_find_one_folder_empty_one_is_refused(
    parent, monkeypatch, tmp_path, call
):
    """The second comes in after the first has looked: it has the folder, and the first writes nothing into it."""
    folder = tmp_path / "child"
    first, second = (eigenmode_child(monkeypatch, folder) for _ in range(2))
    make, of_second = Path.mkdir, {}

    def second_comes_in(path: Path, *given, **named) -> None:
        if path.parent == folder and not of_second:
            of_second["started"] = ""
            second.reuse_mesh(parent.result, pass_number=2)
            of_second.update(tree_hashes(folder))
        make(path, *given, **named)

    with monkeypatch.context() as between:
        between.setattr(Path, "mkdir", second_comes_in)
        with pytest.raises(ValueError, match="must be empty before mesh"):
            if call == "mesh":
                first.mesh()
            else:
                first.reuse_mesh(parent.result, pass_number=1)
    del of_second["started"]
    assert tree_hashes(folder) == of_second
    assert second.write_config().is_file()


def test_a_mesh_replaced_once_it_was_compared_is_refused(parent, monkeypatch, tmp_path):
    """The copy is compared with the record of the returned run, not with what the file holds by then."""
    mesh = parent.handoff.run_dir / MESH
    original = mesh.read_bytes()

    def compared_then_replaced(path: Path) -> str:
        digest = sha256(path)
        path.write_bytes(original + b"changed")
        return digest

    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    try:
        with monkeypatch.context() as replaced:
            replaced.setattr(pass_mesh, "sha256", compared_then_replaced)
            with pytest.raises(ValueError, match="changed since the run") as found:
                sim.reuse_mesh(parent.result, pass_number=1)
    finally:  # the tests of this file share the returned run
        mesh.write_bytes(original)
    assert "empty it or choose another before you call" in str(found.value)
    with pytest.raises(ValueError, match="empty"):
        sim.reuse_mesh(parent.result, pass_number=1)
    shutil.rmtree(tmp_path / "child")
    assert sim.reuse_mesh(parent.result, pass_number=1).is_file()


@pytest.mark.parametrize("pass_number", [1, 2])
def test_a_reused_mesh_changed_before_the_handoff_is_refused(
    parent, monkeypatch, tmp_path, pass_number
):
    """Its record would name a mesh the run does not solve; what an earlier handoff and run left is still there."""
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    mesh = sim.reuse_mesh(parent.result, pass_number=pass_number)
    child = run_handoff(sim, tmp_path, one_pass)
    mesh.write_bytes(mesh.read_bytes() + b"changed")
    before = tree_hashes(tmp_path / "child")
    assert "results/palace/palace.json" in before
    archive = sha256(child.handoff.archive_path)
    with pytest.raises(ValueError, match=r"changed since reuse_mesh\(\) copied it"):
        sim.prepare_handoff(
            profile="direct-local",
            executable="palace",
            resources={"processes": 1, "threads": 1},
        )
    assert tree_hashes(tmp_path / "child") == before
    assert sha256(child.handoff.archive_path) == archive


CALLS = {
    "write_config": lambda sim, _: sim.write_config(),
    "write_input_package": lambda sim, folder: sim.write_input_package(
        folder / "input.tar.gz"
    ),
    "prepare_handoff": lambda sim, _: sim.prepare_handoff(
        profile="direct-local",
        executable="palace",
        resources={"processes": 1, "threads": 1},
    ),
}


@pytest.mark.parametrize("call", CALLS)
def test_a_run_whose_reused_mesh_record_is_gone_is_not_taken_for_one_that_was_meshed(
    parent, monkeypatch, tmp_path, call
):
    """On pass 1 the mesh is ``palace.msh``, as after ``mesh()``; the simulation knows it was reused."""
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    sim.reuse_mesh(parent.result, pass_number=1)
    sim.write_config()
    (tmp_path / "child" / REUSED_MESH_RECORD).unlink()
    before = tree_hashes(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"reused_mesh\.json.*is missing"):
        CALLS[call](sim, tmp_path)
    assert tree_hashes(tmp_path) == before


@pytest.mark.parametrize("call", CALLS)
def test_a_mesh_and_record_of_another_pass_in_their_place_are_refused(
    parent, monkeypatch, tmp_path, call
):
    """They fit each other, and only the simulation knows that it reused another pass."""
    sim, other = (
        eigenmode_child(monkeypatch, tmp_path / n) for n in ("child", "other")
    )
    sim.reuse_mesh(parent.result, pass_number=2)
    sim.write_config()
    other.reuse_mesh(parent.result, pass_number=3)
    for relative in ("palace.meshgz", REUSED_MESH_RECORD):
        shutil.copyfile(tmp_path / "other" / relative, tmp_path / "child" / relative)
    before = tree_hashes(tmp_path)
    with pytest.raises(
        ValueError, match=r"is not the one reuse_mesh\(\) wrote"
    ) as found:
        CALLS[call](sim, tmp_path)
    for said in ("source.pass", "3", "2", "into an empty folder"):
        assert said in str(found.value)
    assert tree_hashes(tmp_path) == before


def _uniform_level(config: dict) -> None:
    config["Model"]["Refinement"]["UniformLevels"] = 1


def _terminal_to_ground(config: dict) -> None:
    terminal = config["Boundaries"]["Terminal"].pop()
    ground = config["Boundaries"].setdefault("Ground", {"Attributes": []})
    ground["Attributes"] += terminal["Attributes"]


def _another_mesh(config: dict) -> None:
    config["Model"]["Mesh"] = MESH


@pytest.mark.parametrize(
    ("change", "section"),
    [
        (_uniform_level, "Model"),
        (_terminal_to_ground, "Boundaries"),
        (_another_mesh, "Model"),
    ],
)
def test_a_config_that_could_change_the_cells_of_a_reused_mesh_is_refused(
    parent, monkeypatch, tmp_path, change, section
):
    """The record says on which cells the run solves; what an earlier handoff and run left is still there."""
    folder = tmp_path / "child"
    sim = electrostatic_child(monkeypatch, folder)
    sim.reuse_mesh(parent.result, pass_number=2)
    child = run_handoff(sim, tmp_path, one_pass)
    shutil.copyfile(parent.handoff.run_dir / MESH, folder / MESH)
    change_config(folder, change)
    before = tree_hashes(folder)
    assert "results/palace/palace.json" in before
    archive = sha256(child.handoff.archive_path)
    with pytest.raises(ValueError, match=rf"wrote in {section}, which") as found:
        CALLS["prepare_handoff"](sim, tmp_path)
    assert "call write_config() again" in str(found.value)
    assert tree_hashes(folder) == before
    assert sha256(child.handoff.archive_path) == archive
    sim.write_config()
    CALLS["prepare_handoff"](sim, tmp_path)


def test_a_solver_option_set_in_the_config_by_hand_is_handed_off(
    parent, monkeypatch, tmp_path
):
    """It cannot change the cells, and SCGSim has no argument for each; nor does it matter how the file is laid out."""
    folder = tmp_path / "child"
    sim = electrostatic_child(monkeypatch, folder)
    sim.reuse_mesh(parent.result, pass_number=2)
    sim.write_config()
    change_config(folder, lambda config: config["Solver"]["Linear"].update(MaxIts=7))
    CALLS["prepare_handoff"](sim, tmp_path)
    assert read_json(folder / CONFIG)["Solver"]["Linear"]["MaxIts"] == 7


def test_a_config_that_names_another_mesh_is_refused_after_mesh_too(
    parent, monkeypatch, tmp_path
):
    """Palace would solve that one.  Another value is the user's: such a run promises no cells."""
    folder = tmp_path / "child"
    sim = eigenmode_child(monkeypatch, folder)
    sim.mesh()
    sim.write_config()
    change_config(folder, _uniform_level)
    CALLS["prepare_handoff"](sim, tmp_path)
    change_config(folder, lambda config: config["Model"].update(Mesh="other.msh"))
    shutil.copyfile(folder / MESH, folder / "other.msh")
    before = tree_hashes(tmp_path)
    with pytest.raises(ValueError, match=r"Model\.Mesh of config\.json") as found:
        CALLS["prepare_handoff"](sim, tmp_path)
    for said in ("palace.msh", "other.msh", "write_config() again"):
        assert said in str(found.value)
    assert tree_hashes(tmp_path) == before


def change_config(folder: Path, change) -> None:
    """Make ``change`` in the config of the run folder ``folder``, as someone who edits the file does."""
    config = read_json(folder / CONFIG)
    change(config)
    (folder / CONFIG).write_text(json.dumps(config, indent=1), encoding="utf-8")
