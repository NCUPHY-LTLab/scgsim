"""The run folder of ``reuse_mesh``: what a failed call leaves in it, and that it stays the one the call wrote."""

from __future__ import annotations

import errno
import shutil
import sys
from pathlib import Path

import pytest
from palace_reuse_mesh_support import (
    eigenmode_child,
    electrostatic_child,
    returned_run,
    tree_hashes,
)

from scgsim.contracts.palace_run_folder import MESH, MESH_MANIFEST, REUSED_MESH_RECORD
from scgsim.palace.mesh import reuse

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)


@pytest.fixture(scope="module")
def parent(tmp_path_factory):
    """One returned three-pass run, shared by the tests that read it and never change it."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        yield returned_run(monkeypatch, tmp_path_factory.mktemp("returned"))


@pytest.mark.parametrize("child", [eigenmode_child, electrostatic_child])
@pytest.mark.parametrize("empty", [True, False], ids=["empty", "absent"])
def test_a_copy_that_fails_leaves_the_folder_as_it_was(
    parent, monkeypatch, tmp_path, child, empty
):
    """Here the disk is full when the mesh is copied, after the records; the same call then works."""
    folder = tmp_path / "child"
    if empty:
        folder.mkdir()
    sim = child(monkeypatch, folder)

    def copy_or_full(source: Path, target: Path) -> None:
        target.write_bytes(source.read_bytes())
        if target.name == "palace.meshgz":
            assert list(folder.rglob(Path(MESH_MANIFEST).name))
            raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as full:
        full.setattr("scgsim.palace.mesh.reuse.shutil.copyfile", copy_or_full)
        with pytest.raises(OSError, match="No space left"):
            sim.reuse_mesh(parent.result, pass_number=2)
    assert folder.exists() == empty
    assert not empty or not list(folder.iterdir())
    assert sim.reuse_mesh(parent.result, pass_number=2).is_file()
    assert not list(folder.glob(".*"))


@pytest.mark.parametrize("empty", [True, False], ids=["empty", "absent"])
def test_a_folder_that_cannot_be_made_leaves_the_run_folder_as_it_was(
    parent, monkeypatch, tmp_path, empty
):
    """The disk can be full before the first copy too."""
    folder = tmp_path / "child"
    if empty:
        folder.mkdir()

    def one_folder_then_full(run_dir: Path) -> None:
        (run_dir / "geometry").mkdir()
        raise OSError(errno.ENOSPC, "No space left on device")

    sim = eigenmode_child(monkeypatch, folder)
    monkeypatch.setattr(reuse, "make_run_subfolders", one_folder_then_full)
    with pytest.raises(OSError, match="No space left"):
        sim.reuse_mesh(parent.result, pass_number=2)
    assert folder.exists() == empty
    assert not empty or not list(folder.iterdir())


@pytest.mark.parametrize("copies", ["fail", "are made"])
def test_two_calls_on_one_empty_folder_keep_the_files_of_the_other(
    parent, monkeypatch, tmp_path, copies
):
    """The second one starts and ends after the first found the folder empty; what the first does then is its own."""
    folder = tmp_path / "child"
    folder.mkdir()
    first, second = (eigenmode_child(monkeypatch, folder) for _ in range(2))
    find_empty = reuse.require_empty_run_folder

    def empty_then_the_second_call(run_dir: Path) -> None:
        find_empty(run_dir)
        monkeypatch.setattr(reuse, "require_empty_run_folder", find_empty)
        second.reuse_mesh(parent.result, pass_number=2)
        found.update(tree_hashes(folder))
        if copies == "fail":
            monkeypatch.setattr(reuse.shutil, "copyfile", full)

    def full(*_: Path) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    found: dict[str, str] = {}
    monkeypatch.setattr(reuse, "require_empty_run_folder", empty_then_the_second_call)
    with pytest.raises((OSError, ValueError), match=r"No space left|must stay empty"):
        first.reuse_mesh(parent.result, pass_number=1)
    assert "palace.meshgz" in found
    assert tree_hashes(folder) == found
    assert second.write_config().is_file()


def test_a_prepared_folder_in_one_that_cannot_be_written_is_used(
    parent, monkeypatch, tmp_path
):
    """Nothing is written beside the output folder, which can be a disk of its own."""
    outer = tmp_path / "outer"
    folder = outer / "child"
    folder.mkdir(parents=True)
    outer.chmod(0o555)
    try:
        sim = eigenmode_child(monkeypatch, folder)
        assert sim.reuse_mesh(parent.result, pass_number=2).is_file()
    finally:
        outer.chmod(0o755)


@pytest.mark.parametrize("failing", ["the second folder", "the mesh"])
@pytest.mark.parametrize("empty", [True, False], ids=["empty", "absent"])
def test_a_move_that_fails_leaves_the_folder_as_it_was(
    parent, monkeypatch, tmp_path, empty, failing
):
    """What was moved up before goes back, and the same call then works."""
    folder = tmp_path / "child"
    if empty:
        folder.mkdir()
    sim = eigenmode_child(monkeypatch, folder)
    rename, up = Path.rename, []

    def rename_or_fail(path: Path, target: Path) -> Path:
        if target.parent == folder:
            up.append(path.name)
            if path.name == MESH if failing == "the mesh" else len(up) == 2:
                raise OSError(errno.EIO, "Input/output error")
        return rename(path, target)

    with monkeypatch.context() as broken:
        broken.setattr(Path, "rename", rename_or_fail)
        with pytest.raises(OSError, match="Input/output error"):
            sim.reuse_mesh(parent.result, pass_number=1)
    assert len(up) > 1
    assert folder.exists() == empty
    assert not empty or not list(folder.iterdir())
    assert sim.reuse_mesh(parent.result, pass_number=1).is_file()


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
