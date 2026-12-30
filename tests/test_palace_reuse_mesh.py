"""``EigenmodeSim.reuse_mesh``: a new run on the mesh a returned Eigenmode run solved at one pass.

The returned run is the one of ``palace_reuse_mesh_support``: prepared and recorded for real, its solve a stand-in.
"""

from __future__ import annotations

import errno
import gzip
import hashlib
import json
import shutil
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
from palace_input_package_support import (
    RECORD,
    Packed,
    change_json,
    listed,
    packed,
    repacked,
    state_contents,
)
from palace_mesh_file_support import (
    PER_VOLUME,
    vertices_of,
)
from palace_reuse_mesh_support import (
    CELLS,
    PORT,
    eigenmode_child,
    electrostatic_child,
    one_pass,
    returned_run,
    reuse_plan,
    reused_package,
    run_handoff,
    tree_hashes,
)
from palace_saved_mesh_support import (
    MEMBER_HEAD,
    OTHER_HEADS,
    SPOILED_ANYWHERE,
    compressed,
    refined_mesh,
)
from palace_sgb_support import FILM

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    HANDOFF_METADATA,
    MESH,
    MESH_MANIFEST,
    NUMERICAL_CONTROLS,
    REUSED_MESH_RECORD,
    REUSED_MESH_SCHEMA,
    canonical_json,
    read_json,
    sha256,
)
from scgsim.palace import resolve_palace_result
from scgsim.palace.input_package.summary import InputPackageSize
from scgsim.palace.mesh import reuse
from scgsim.palace.results import pass_mesh

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)


@pytest.fixture(scope="module")
def parent(tmp_path_factory):
    """One returned three-pass run, shared by the tests that read it and never change it."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        yield returned_run(monkeypatch, tmp_path_factory.mktemp("returned"))


# ---- The run on a reused mesh ------------------------------------------------------------------------------


def test_a_child_run_solves_the_saved_mesh_of_pass_2_with_its_own_inductance(
    parent, monkeypatch, tmp_path
):
    """The child holds pass 2's mesh, its config reads it with the new L and no refinement, and it resolves on its own."""
    before = tree_hashes(parent.handoff.run_dir)
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    mesh = sim.reuse_mesh(parent.result, pass_number=2)

    returned_mesh = parent.handoff.run_dir / "results/palace/iteration2/palace.meshgz"
    assert mesh == tmp_path / "child" / "palace.meshgz"
    assert mesh.read_bytes() == returned_mesh.read_bytes()
    assert sim.mesh_summary()["status"] == "not_recorded"
    child = run_handoff(sim, tmp_path, one_pass)

    config = read_json(tmp_path / "child" / CONFIG)
    assert config["Model"]["Mesh"] == "palace.meshgz"
    assert config["Model"]["Refinement"]["MaxIts"] == 0
    assert config["Boundaries"]["LumpedPort"][0]["L"] == 2e-9
    record = read_json(tmp_path / "child" / REUSED_MESH_RECORD)
    assert record["schema"] == REUSED_MESH_SCHEMA
    assert record["mesh"]["path"] == "palace.meshgz"
    assert record["mesh"]["sha256"] == sha256(returned_mesh)
    source = record["source"]
    assert source["handoff_id"] == parent.handoff.handoff_id
    assert (source["pass"], source["mesh_elements"]) == (2, CELLS[2])
    assert source["mesh"]["path"] == "results/palace/iteration2/palace.meshgz"
    assert source["palace"] == {"git_tag": "v0.18.1", "release": "0.18.1"}
    assert record["changed_values"] == [
        {"element": PORT, "index": 1, "key": "L", "unit": "H", "from": 1e-9, "to": 2e-9}
    ]
    sealed = [
        entry["path"]
        for entry in read_json(tmp_path / "child" / HANDOFF_METADATA)["hashes"]
    ]
    assert sealed[0] == "palace.meshgz"
    assert REUSED_MESH_RECORD in sealed

    result = child.result
    assert result.status == "completed"
    assert result.provenance.reused_mesh == record
    assert result.convergence.verdict.state == "not_declared"
    assert result.cost.mesh_elements == CELLS[2]
    assert result.mesh_summary()["status"] == "not_recorded"
    assert result.mesh_summary()["mesh_sha256"] == sha256(returned_mesh)
    assert tree_hashes(parent.handoff.run_dir) == before


def test_pass_1_reuses_the_returned_runs_own_mesh_input(parent, monkeypatch, tmp_path):
    """Pass 1 solved the sealed ``palace.msh``: the child holds it under that name, and its summary is the manifest's."""
    sim = eigenmode_child(monkeypatch, tmp_path / "child", inductance_h=1e-9)
    mesh = sim.reuse_mesh(parent.result, pass_number=1)
    assert mesh.name == MESH
    assert mesh.read_bytes() == (parent.handoff.run_dir / MESH).read_bytes()
    record = read_json(tmp_path / "child" / REUSED_MESH_RECORD)
    assert (record["source"]["pass"], record["source"]["mesh"]["path"]) == (1, MESH)
    assert record["changed_values"] == []
    assert sim.mesh_summary()["status"] == "recorded"

    # Palace may refine ``palace.msh`` at a conductor sheet as it reads it, so the cells it recorded need not be
    # in the file: a package states what the file holds.
    assert record["source"]["mesh_elements"] == CELLS[1]
    sim.write_config()
    package = packed(sim, tmp_path / "child.tar.gz")
    assert package.check().size.mesh_tetrahedra == 3 * PER_VOLUME


def test_the_last_pass_reuses_the_top_level_mesh(parent, monkeypatch, tmp_path):
    """The last pass's mesh is the one at the top of ``results/palace``."""
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    sim.reuse_mesh(parent.result, pass_number=3)
    record = read_json(tmp_path / "child" / REUSED_MESH_RECORD)
    assert record["source"]["mesh"]["path"] == "results/palace/palace.meshgz"
    assert record["source"]["mesh_elements"] == CELLS[3]


@pytest.mark.parametrize("iteration", [1, None])
def test_a_child_of_a_child_reuses_the_childs_mesh_input(
    parent, monkeypatch, tmp_path, iteration
):
    """A child is a completed run too: its pass 1 is the mesh it reused, under the same name.

    It solved one pass, so its cells are known also when Palace did not number the pass.
    """
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    sim.reuse_mesh(parent.result, pass_number=2)
    child = run_handoff(sim, tmp_path, partial(one_pass, iteration=iteration))
    grandchild = eigenmode_child(
        monkeypatch, tmp_path / "grandchild", inductance_h=3e-9
    )
    mesh = grandchild.reuse_mesh(child.result, pass_number=1)
    assert mesh.name == "palace.meshgz"
    record = read_json(tmp_path / "grandchild" / REUSED_MESH_RECORD)
    assert record["source"]["handoff_id"] == child.handoff.handoff_id
    assert record["changed_values"][0]["from"] == 2e-9
    assert record["source"]["mesh_elements"] == CELLS[2]
    grandchild.write_config()
    package = packed(grandchild, tmp_path / "grandchild.tar.gz")
    assert package.check().size.mesh_tetrahedra == CELLS[2]


def test_a_package_carries_a_reused_mesh_and_a_run_from_a_package_gives_one(
    monkeypatch, tmp_path
):
    """Both runs are prepared from input packages; the second one's holds the mesh that Palace refined in the first."""
    first = returned_run(monkeypatch, tmp_path, package=tmp_path / "first.tar.gz")
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    mesh = sim.reuse_mesh(first.result, pass_number=2)
    second = run_handoff(sim, tmp_path, one_pass, package=tmp_path / "second.tar.gz")

    # The package describes the refined mesh it holds, not the one SCGSim built; its nodes are not counted.
    package = Packed(tmp_path / "second.tar.gz", second.result.source_input["input_id"])
    assert package.check().size == InputPackageSize(
        mesh_bytes=mesh.stat().st_size,
        mesh_nodes=None,
        mesh_tetrahedra=CELLS[2],
        finite_element_order=1,
        max_refinement_passes=0,
    )
    record = second.result.provenance.reused_mesh
    assert record == read_json(tmp_path / "child" / REUSED_MESH_RECORD)
    assert record["source"]["handoff_id"] == first.handoff.handoff_id
    assert second.result.mesh_summary()["mesh_sha256"] == sha256(mesh)

    def refusal(change) -> list[tuple[str, str]]:
        return repacked(package, tmp_path, change).problems()

    def other_mesh(record: dict) -> None:
        record["mesh"]["sha256"] = "0" * 64

    for change in (
        other_mesh,
        # The size of a package is counted, so a record that states another one is a problem of the record.
        lambda record: record["source"].update(mesh_elements=CELLS[2] - 1),
        lambda record: record["source"].pop("mesh_elements"),
    ):
        assert refusal(change_json(REUSED_MESH_RECORD, change)) == [
            (REUSED_MESH_RECORD, "inconsistent_records")
        ]
    assert refusal(lambda files: files.pop(REUSED_MESH_RECORD)) == [
        ("palace.meshgz", "inconsistent_records")
    ]
    assert refusal(
        change_json(
            REUSED_MESH_RECORD,
            lambda record: record["changed_values"][0].update(to=3e-9),
        )
    ) == [(REUSED_MESH_RECORD, "inconsistent_records")]
    built = (first.handoff.run_dir / MESH).read_bytes()
    assert refusal(lambda files: files.update({MESH: built})) == [
        ("input_package.json#/files", "inconsistent_records")
    ]


def test_a_package_carries_the_reused_mesh_of_a_model_without_elements(
    monkeypatch, tmp_path
):
    """Its config has no lumped port and its record of the reused mesh no changed value."""
    plan = reuse_plan(monkeypatch, inductance_h=None)
    first = returned_run(monkeypatch, tmp_path, plan=plan)
    sim = eigenmode_child(monkeypatch, tmp_path / "child", inductance_h=None)
    sim.reuse_mesh(first.result, pass_number=2)
    sim.write_config()
    assert "LumpedPort" not in read_json(tmp_path / "child" / CONFIG)["Boundaries"]
    package = packed(sim, tmp_path / "child.tar.gz")
    assert package.check().size.mesh_tetrahedra == CELLS[2]


@pytest.mark.parametrize(
    ("pass_number", "mesh"), [(1, "palace.msh"), (2, "palace.meshgz")]
)
def test_a_package_that_would_refine_its_reused_mesh_is_refused(
    parent, monkeypatch, tmp_path, pass_number, mesh
):
    """The result would name the reused mesh, and the solve would end on another one."""
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    assert sim.reuse_mesh(parent.result, pass_number=pass_number).name == mesh
    sim.write_config()
    package = packed(sim, tmp_path / "child.tar.gz")
    package.check()

    def refine(files: dict) -> None:
        refinement = {"MaxIts": 1, "Tol": 1e-3, "UpdateFraction": 0.7}
        controls = {
            "amr_max_passes": 1,
            "amr_tolerance": 1e-3,
            "amr_update_fraction": 0.7,
        }
        change_json(CONFIG, lambda c: c["Model"]["Refinement"].update(refinement))(
            files
        )
        change_json(NUMERICAL_CONTROLS, lambda record: record.update(controls))(files)
        state_contents(files)

    (problem,) = repacked(package, tmp_path, refine).refusal().problems
    assert (problem["path"], problem["code"]) == (
        NUMERICAL_CONTROLS,
        "inconsistent_records",
    )
    assert "a reused mesh is not refined again" in problem["message"]


@pytest.mark.parametrize("name", ["palace.meshgz", "palace.mesh"])
def test_a_reused_mesh_with_anything_palace_did_not_write_is_refused(
    parent, monkeypatch, tmp_path, name
):
    """Every record states the file as it is.  Palace could not read it, would solve another model, or it carries text."""
    package = reused_package(parent, monkeypatch, tmp_path)

    def with_mesh(change=lambda mesh: mesh, pack=lambda mesh: mesh) -> Packed:
        """The package with its mesh, in the form its name says, changed by ``change`` and then by ``pack``."""

        def put_mesh(files: dict) -> None:
            mesh = change(gzip.decompress(files.pop("palace.meshgz")))
            files[name] = pack(compressed(mesh) if name == "palace.meshgz" else mesh)
            change_json(CONFIG, lambda config: config["Model"].update(Mesh=name))(files)
            _state_mesh(files, name)
            record = json.loads(files[RECORD])
            record["size"]["mesh_bytes"] = len(files[name])
            record["files"] = listed(files)
            files[RECORD] = canonical_json(record)

        return repacked(package, tmp_path, put_mesh)

    assert with_mesh().check().size.mesh_tetrahedra == CELLS[2]
    changes = {
        "no surfaces": lambda mesh: mesh[: mesh.index(b"\n# attr geom nodes")],
        "no nodes": lambda mesh: mesh[: mesh.index(b"\n# mesh curvature")],
        "no last line": lambda mesh: mesh.removesuffix(b"\nmfem_mesh_end\n"),
        **SPOILED_ANYWHERE,
    }
    refused = {what: with_mesh(change).problems() for what, change in changes.items()}
    assert refused == dict.fromkeys(changes, [(name, "not_a_mesh")])
    if name == "palace.meshgz":
        packs = [lambda mesh: mesh[:-8], lambda mesh: mesh[:-1]]
        for head in OTHER_HEADS.values():
            packs += [
                lambda mesh, head=head: mesh.replace(MEMBER_HEAD, head, 1),
                lambda mesh, head=head: head.join(mesh.rsplit(MEMBER_HEAD, 1)),
            ]
        for pack in packs:
            assert with_mesh(pack=pack).problems() == [(name, "not_a_mesh")]


def _state_mesh(files: dict, name: str) -> None:
    """Write the reused-mesh record that is correct for the mesh ``name`` of ``files``."""
    data = files[name]
    digest = hashlib.sha256(data).hexdigest()
    stated = {"path": name, "bytes": len(data), "sha256": digest}

    def of_this_mesh(record: dict) -> None:
        record["mesh"].update(stated)
        saved = f"results/palace/iteration2/{name}"
        record["source"]["mesh"].update(stated, path=saved)

    change_json(REUSED_MESH_RECORD, of_this_mesh)(files)


def test_a_reused_mesh_of_another_model_is_refused(parent, monkeypatch, tmp_path):
    """Its own record names the mesh, so only what the mesh manifest states of the mesh before can refuse it."""
    package = reused_package(parent, monkeypatch, tmp_path)
    manifest = read_json(tmp_path / "child" / MESH_MANIFEST)
    regions = manifest["meshing"]["statistics"]["physical_regions"]
    model = vertices_of(tmp_path / "child")
    assert [regions[k]["dimension"] for k in (0, 1, -2, -1)] == [2, 2, 3, 3]

    def refusal(regions: list[dict], **options) -> str:
        """The message for the mesh of ``regions``, with as many elements as the package's."""

        def put_mesh(files: dict) -> None:
            mesh = refined_mesh(CELLS[2], regions, **{"vertices": model, **options})
            files["palace.meshgz"] = compressed(mesh)
            _state_mesh(files, "palace.meshgz")
            state_contents(files)

        (problem,) = repacked(package, tmp_path, put_mesh).refusal().problems
        assert (problem["path"], problem["code"]) == (
            MESH_MANIFEST,
            "inconsistent_records",
        )
        return problem["message"]

    def with_moved(elements: int, source: int, target: int) -> list[dict]:
        moved = [dict(region) for region in regions]
        moved[source]["element_count"] -= elements
        moved[target]["element_count"] += elements
        return moved

    assert "of the mesh Palace refined" in refusal(regions[1:])
    # The mesh has as many elements in all, so its size does not show the change.
    refined_from = f"the mesh was refined from {2 * PER_VOLUME + 7}"
    assert refined_from in refusal(with_moved(7, -1, -2))
    assert "of dimension 2 had" in refusal(with_moved(1, 1, 0))
    assert "geometry_order" in refusal(regions, order=2)
    # As many elements in each group, of a model that is larger, of one that is turned, and with two surfaces
    # exchanged, as in a model that has the same vertices after a turn.
    larger, turned = (
        {name: [moved(*place) for place in model[name]] for name in model}
        for moved in (
            lambda x, y, z: (1.001 * x, 1.001 * y, 1.001 * z),
            lambda x, y, z: (-y, x, z),
        )
    )
    top, bottom = (f"EXT::VACUUM_REGION__{side}" for side in ("top", "bottom"))
    exchanged = {**model, top: model[bottom], bottom: model[top]}
    for other in (larger, turned, exchanged):
        message = refusal(regions, vertices=other)
        assert "its triangles in the mesh have no corner at" in message


# ---- Refusals ------------------------------------------------------------------------------------------------


def test_the_source_must_be_a_resolved_completed_eigenmode_run(
    parent, monkeypatch, tmp_path
):
    """A path, a run of another problem and a run that is not completed are refused before anything is written."""
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    with pytest.raises(TypeError, match="the result resolve_palace_result returned"):
        sim.reuse_mesh(parent.handoff.run_dir, pass_number=2)
    with pytest.raises(
        ValueError, match="completed Electrostatic run; reuse_mesh reuses"
    ):
        sim.reuse_mesh(replace(parent.result, problem="Electrostatic"), pass_number=2)
    with pytest.raises(ValueError, match="is a failed Eigenmode run"):
        sim.reuse_mesh(replace(parent.result, status="failed"), pass_number=2)
    assert not (tmp_path / "child").exists()


def test_a_pass_the_run_did_not_solve_is_refused(parent, monkeypatch, tmp_path):
    """Pass 4 was never solved, and a pass number is an integer."""
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    with pytest.raises(ValueError, match=r"its solved passes are \[1, 2, 3\]"):
        sim.reuse_mesh(parent.result, pass_number=4)
    with pytest.raises(TypeError, match="pass_number must be an integer"):
        sim.reuse_mesh(parent.result, pass_number="2")  # type: ignore[arg-type]


def test_a_saved_mesh_changed_since_the_run_returned_is_refused(
    parent, monkeypatch, tmp_path
):
    """The receipt binds the saved mesh; changed or missing bytes are refused, and nothing is copied."""
    mesh = parent.handoff.run_dir / "results/palace/iteration2/palace.meshgz"
    original = mesh.read_bytes()
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    try:
        mesh.write_bytes(original + b"changed")
        with pytest.raises(
            ValueError, match="is missing or changed since the receipt recorded it"
        ):
            sim.reuse_mesh(parent.result, pass_number=2)
        mesh.unlink()
        with pytest.raises(
            ValueError, match="is missing or changed since the receipt recorded it"
        ):
            sim.reuse_mesh(parent.result, pass_number=2)
    finally:
        mesh.write_bytes(original)
    assert not (tmp_path / "child").exists()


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


def test_a_mesh_replaced_once_it_was_compared_is_refused(parent, monkeypatch, tmp_path):
    """The copy is compared with the record of the returned run, not with what the file holds by then."""
    mesh = parent.handoff.run_dir / MESH
    original = mesh.read_bytes()

    def compared_then_replaced(path: Path) -> str:
        digest = sha256(path)
        path.write_bytes(original + b"changed")
        return digest

    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    with monkeypatch.context() as replaced:
        replaced.setattr(pass_mesh, "sha256", compared_then_replaced)
        with pytest.raises(ValueError, match="changed since the run was handed off"):
            sim.reuse_mesh(parent.result, pass_number=1)
    mesh.write_bytes(original)
    assert not (tmp_path / "child").exists()
    assert sim.reuse_mesh(parent.result, pass_number=1).is_file()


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


@pytest.mark.parametrize("call", ["prepare_handoff", "write_input_package"])
def test_a_run_whose_reused_mesh_record_is_gone_is_not_taken_for_one_that_was_meshed(
    parent, monkeypatch, tmp_path, call
):
    """On pass 1 the mesh is ``palace.msh``, as after ``mesh()``; the simulation knows it was reused."""
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    sim.reuse_mesh(parent.result, pass_number=1)
    sim.write_config()
    (tmp_path / "child" / REUSED_MESH_RECORD).unlink()
    before = tree_hashes(tmp_path)

    def handed_on() -> None:
        if call == "write_input_package":
            sim.write_input_package(tmp_path / "input.tar.gz")
        else:
            sim.prepare_handoff(
                profile="direct-local",
                executable="palace",
                resources={"processes": 1, "threads": 1},
            )

    with pytest.raises(FileNotFoundError, match=r"reused_mesh\.json.*is missing"):
        handed_on()
    assert tree_hashes(tmp_path) == before


def test_a_saved_mesh_that_is_not_the_one_the_pass_solved_is_refused(
    monkeypatch, tmp_path
):
    """``SavedAdaptedMesh`` must count the cells the pass solved on: a mesh one pass ahead is refused."""
    returned = returned_run(monkeypatch, tmp_path, cells_of_pass_2=CELLS[3])
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    with pytest.raises(
        ValueError, match="records a saved mesh of 1400 cells and a solve on 700"
    ):
        sim.reuse_mesh(returned.result, pass_number=2)
    sim.reuse_mesh(returned.result, pass_number=3)


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"gap_um": 12.0}, r"the layout \(its GDS, cell names included\)"),
        ({"specs": {"MA": FILM}}, "the Surface-EPR specs"),
    ],
    ids=["layout", "surface-epr"],
)
def test_a_plan_that_builds_other_geometry_is_refused(
    parent, monkeypatch, tmp_path, change, named
):
    """Only the lumped elements' R, L and C may change: another layout or Surface-EPR spec is other geometry."""
    sim = eigenmode_child(monkeypatch, tmp_path / "child", **change)
    with pytest.raises(
        ValueError, match=f"builds other geometry than the mesh it reuses: {named}"
    ):
        sim.reuse_mesh(parent.result, pass_number=2)
    assert not (tmp_path / "child").exists()


def test_another_route_is_refused(parent, monkeypatch, tmp_path):
    """Route A builds sheets where the returned run built volumes."""
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    sim.set_route("A")
    with pytest.raises(ValueError, match=r"the route \(set_route\)"):
        sim.reuse_mesh(parent.result, pass_number=2)


def test_a_returned_run_that_did_not_record_its_build_input_is_refused(
    parent, monkeypatch, tmp_path
):
    """A mesh manifest written before SCGSim recorded ``build_input`` cannot be compared, so it is refused."""
    manifest = {
        key: value
        for key, value in parent.result.provenance.mesh_manifest.items()
        if key != "build_input"
    }
    older = replace(
        parent.result,
        provenance=replace(parent.result.provenance, mesh_manifest=manifest),
    )
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    with pytest.raises(
        ValueError, match=r"does not record what its geometry was built from"
    ):
        sim.reuse_mesh(older, pass_number=2)


def test_refinement_on_a_reused_mesh_is_refused(parent, monkeypatch, tmp_path):
    """The run does not refine the mesh: ``write_config()`` refuses ``amr_max_passes`` other than 0."""
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    sim.reuse_mesh(parent.result, pass_number=2)
    sim.set_numerical(amr_max_passes=1, amr_tolerance=1e-3, amr_update_fraction=0.7)
    with pytest.raises(ValueError, match="a reused mesh is not refined again"):
        sim.write_config()
    sim.set_numerical(amr_max_passes=0)
    sim.write_config()


def test_an_output_folder_that_overlaps_the_returned_run_is_refused(
    parent, monkeypatch, tmp_path
):
    """A folder inside the returned run, the run itself, or a link that resolves into it is refused untouched."""
    root = parent.handoff.run_dir
    before = tree_hashes(root)
    link = tmp_path / "link"
    link.symlink_to(root / "results")
    for output in (root / "child", root, link / "child", root.parent):
        sim = eigenmode_child(monkeypatch, output)
        with pytest.raises(ValueError, match="overlaps the returned run folder"):
            sim.reuse_mesh(parent.result, pass_number=2)
    assert not (root / "child").exists()
    assert tree_hashes(root) == before


def test_a_folder_that_is_not_empty_is_refused(parent, monkeypatch, tmp_path):
    """As for mesh(), the output folder must be empty."""
    (tmp_path / "child").mkdir()
    (tmp_path / "child" / "old.txt").write_text("an earlier run")
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    with pytest.raises(ValueError, match="must be empty before mesh"):
        sim.reuse_mesh(parent.result, pass_number=2)


def test_a_mesh_in_another_length_unit_is_refused(parent, monkeypatch, tmp_path):
    """Palace writes a saved mesh in ``Model.L0`` metres; the new config must read it in the same unit."""
    config = json.loads(json.dumps(parent.result.provenance.config))
    config["Model"]["L0"] = 1e-3
    other = replace(
        parent.result, provenance=replace(parent.result.provenance, config=config)
    )
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    with pytest.raises(ValueError, match=r"writes its mesh in Model.L0 = 0.001 m"):
        sim.reuse_mesh(other, pass_number=2)


def test_a_reused_mesh_record_the_handoff_did_not_seal_is_refused(
    parent, monkeypatch, tmp_path
):
    """Result reading reads the record only as the handoff sealed it, since it names the run's mesh input."""
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    sim.reuse_mesh(parent.result, pass_number=2)
    child = run_handoff(sim, tmp_path, one_pass)
    record = tmp_path / "child" / REUSED_MESH_RECORD
    record.write_text(record.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="is not the record .* sealed"):
        resolve_palace_result(
            child.handoff.run_dir, expected_handoff_id=child.handoff.handoff_id
        )
    record.unlink()
    with pytest.raises(FileNotFoundError, match=f"missing: .*{record.name}"):
        resolve_palace_result(
            child.handoff.run_dir, expected_handoff_id=child.handoff.handoff_id
        )
    shutil.rmtree(tmp_path / "child")
