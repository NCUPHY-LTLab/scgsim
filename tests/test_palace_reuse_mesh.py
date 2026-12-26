"""``EigenmodeSim.reuse_mesh``: a new run on the mesh a returned Eigenmode run solved at one pass.

The returned run is prepared for real on the two-pad plan of ``test_simulation_drc`` with its port as a 1 nH
element: the real preparation and SGB build, with Gmsh's two steps replaced by stand-in files, so the mesh
manifest and its ``build_input`` are the ones ``mesh()`` writes.  The run script runs for real; the ``palace`` it
starts is a stand-in that copies pass folders in Palace 0.18.1's layout into ``results/palace``: three passes,
``iteration1`` without a mesh, ``iteration2`` and the top level each with its ``palace.meshgz`` and the
``SavedAdaptedMesh`` that describes it, and the copied recorder writes the receipt.  The mesh files hold as many
elements as their pass: these tests check what ``reuse_mesh`` finds, copies, seals and refuses.  That Palace reads a
saved mesh and solves it again is checked by a native run, not here.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from palace_convergence_support import write_eigenmode_pass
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
    without_gmsh,
)
from palace_saved_mesh_support import (
    MEMBER_HEAD,
    OTHER_HEADS,
    SPOILED_ANYWHERE,
    compressed,
    refined_mesh,
)
from palace_sgb_support import FILM, MATERIALS
from palace_stop_support import isolated_python
from test_simulation_drc import LAYER_STACK, two_pads

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    HANDOFF_METADATA,
    INDEX_MAP,
    MESH,
    MESH_MANIFEST,
    NUMERICAL_CONTROLS,
    REUSED_MESH_RECORD,
    REUSED_MESH_SCHEMA,
    canonical_json,
    read_json,
    sha256,
)
from scgsim.geometry import GeometryPlan, LumpedElement
from scgsim.palace import EigenmodeSim, resolve_palace_result
from scgsim.palace.input_package.summary import InputPackageSize
from scgsim.palace.results import pass_mesh
from scgsim.palace.results.tables import count_index_entries

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)

PORT = "chip/P1"
CELLS = {1: 640, 2: 700, 3: 1400}
"""The cells of each pass.  Refining a tetrahedron adds seven, so the passes with a mesh have 630 and a multiple of 7."""
_COMPONENTS: dict[float, object] = {}
_FAKE_PALACE = """#!/usr/bin/env bash
# A stand-in for Palace: it reports the supported release, accepts the dry run, and copies the pass folders
# of a solve into the output folder.
if [ "$1" = "--version" ]; then
  printf 'Palace version: 0.18.1\\nSchema version: 1-7-0\\n'
  exit 0
fi
if [ "$1" = "--dry-run" ]; then
  exit 0
fi
cp -R "{solve}"/. results/palace/
echo 'Completed 0 iterations of adaptive mesh refinement (AMR):'
"""


# ---- A returned run, prepared and recorded for real -----------------------------------------------------


def _plan(monkeypatch, *, inductance_h=1e-9, gap_um=10.0, specs=None):
    """The two-pad plan with its port sheet as one lumped element of ``inductance_h``, or with None as none.

    Each layout is built once and kept, as a PDK cell is: an unnamed component built again gets a new cell
    name, so its GDS, and the plan's identity, would differ.
    """
    if gap_um not in _COMPONENTS:
        _COMPONENTS[gap_um] = two_pads(monkeypatch, gap_um=gap_um, port=True)
    plan = GeometryPlan(
        _COMPONENTS[gap_um],
        root_id="chip",
        layer_stack=LAYER_STACK,
        # The materials of the config tests: every solution material has a permittivity and a loss tangent.
        material_records={**MATERIALS, "PEC": {"kind": "conductor"}},
        coupon_padding_um=0.0,
    )
    plan.set_nets({"pad": ("chip/pad",), "electrode": ("chip/electrode",)})
    if specs is not None:
        plan.set_surface_epr(specs)
    if inductance_h is not None:
        plan.set_lumped_elements([LumpedElement(PORT, inductance_h=inductance_h)])
    return plan


def _attributes(manifest: dict) -> dict[str, list[int]]:
    """The volume and surface attributes of the mesh ``manifest``, as ``SavedAdaptedMesh`` lists them."""
    groups = manifest["groups"]
    return {
        key: sorted(
            a for g in groups if g["dimension"] == dimension for a in g["attributes"]
        )
        for key, dimension in (("DomainAttributes", 3), ("BoundaryAttributes", 2))
    }


def _write_pass(folder: Path, number: int, counts, run_dir, *, cells=None) -> None:
    """The tables and ``palace.json`` of pass ``number`` of ``run_dir``; a later pass has its saved mesh beside them.

    ``cells`` is what ``SavedAdaptedMesh`` records, the ``CELLS`` of the pass unless given.
    """
    write_eigenmode_pass(folder, number, counts, (5.0 + number / 100,), 0.1 / number)
    metadata = folder / "palace.json"
    payload = read_json(metadata)
    payload["Problem"]["MeshElements"] = CELLS[number]
    metadata.write_text(json.dumps(payload), encoding="utf-8")
    if number == 1:
        return
    manifest = read_json(run_dir / MESH_MANIFEST)
    payload["SavedAdaptedMesh"] = {
        "Cells": {"tetrahedron": CELLS[number] if cells is None else cells},
        "Dimension": 3,
        **_attributes(manifest),
    }
    metadata.write_text(json.dumps(payload), encoding="utf-8")
    regions = manifest["meshing"]["statistics"]["physical_regions"]
    mesh = refined_mesh(CELLS[number], regions, vertices=vertices_of(run_dir))
    (folder / "palace.meshgz").write_bytes(compressed(mesh))


def _run(
    sim: EigenmodeSim, tmp_path: Path, write_solve, *, package: Path | None = None
) -> SimpleNamespace:
    """Write the config and handoff, run the script with a Palace that returns ``write_solve``'s folders.

    The handoff is the simulation's own, or with ``package`` one prepared from the input package written there.
    """
    sim.write_config()
    counts = count_index_entries(read_json(sim.output_dir / INDEX_MAP))
    solve = tmp_path / f"solve-{sim.output_dir.name}"
    write_solve(solve, counts, sim.output_dir)
    palace = tmp_path / f"palace-{sim.output_dir.name}"
    palace.write_text(_FAKE_PALACE.replace("{solve}", str(solve)), encoding="utf-8")
    palace.chmod(0o755)
    settings = {
        "profile": "direct-local",
        "executable": str(palace),
        "resources": {"processes": 1, "threads": 1},
    }
    handoff = (
        sim.prepare_handoff(**settings)
        if package is None
        else sim.write_input_package(package).prepare_handoff(
            tmp_path / f"job-{sim.output_dir.name}", **settings
        )
    )
    python = isolated_python(tmp_path / "bin")
    completed = subprocess.run(
        ["bash", str(handoff.script_path)],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": f"{python}{os.pathsep}{os.environ['PATH']}"},
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return SimpleNamespace(
        handoff=handoff,
        result=resolve_palace_result(
            handoff.run_dir, expected_handoff_id=handoff.handoff_id
        ),
    )


def _three_passes(*, cells_of_pass_2=None):
    """A solve of three passes: ``iteration1``, ``iteration2`` and the top level, each later one with its mesh."""

    def write(solve: Path, counts, run_dir) -> None:
        _write_pass(solve / "iteration1", 1, counts, run_dir)
        _write_pass(solve / "iteration2", 2, counts, run_dir, cells=cells_of_pass_2)
        _write_pass(solve, 3, counts, run_dir)

    return write


def _one_pass(solve: Path, counts, run_dir, *, iteration=1) -> None:
    """A solve of one pass on the cells of pass 2, at the top level, as Palace leaves a run with ``MaxIts`` 0."""
    _write_pass(solve, 1, counts, run_dir)
    metadata = solve / "palace.json"
    payload = read_json(metadata)
    payload["Problem"].update(MeshElements=CELLS[2], Iteration=iteration)
    metadata.write_text(json.dumps(payload), encoding="utf-8")


def returned_run(
    monkeypatch,
    tmp_path: Path,
    *,
    package: Path | None = None,
    inductance_h: float | None = 1e-9,
    **solve,
) -> SimpleNamespace:
    """A returned three-pass Eigenmode run on the two-pad plan, which saved every pass's mesh."""
    without_gmsh(monkeypatch)
    sim = EigenmodeSim()
    sim.set_plan(_plan(monkeypatch, inductance_h=inductance_h).prepare())
    sim.set_output_dir(tmp_path / "parent")
    sim.set_eigenmode(num_modes=1, target=4e9)
    sim.set_numerical(
        amr_max_passes=2,
        amr_tolerance=1e-12,
        amr_update_fraction=0.7,
        save_adapt_mesh=True,
        save_adapt_iterations=True,
    )
    sim.mesh()
    return _run(sim, tmp_path, _three_passes(**solve), package=package)


@pytest.fixture(scope="module")
def parent(tmp_path_factory):
    """One returned three-pass run, shared by the tests that read it and never change it."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        yield returned_run(monkeypatch, tmp_path_factory.mktemp("returned"))


def _child(monkeypatch, output_dir: Path, *, inductance_h=2e-9, **plan) -> EigenmodeSim:
    """A simulation of the plan with a new inductance, ready for reuse_mesh: its settings, no refinement."""
    sim = EigenmodeSim()
    sim.set_plan(_plan(monkeypatch, inductance_h=inductance_h, **plan).prepare())
    sim.set_output_dir(output_dir)
    sim.set_eigenmode(num_modes=1, target=4e9)
    sim.set_numerical(amr_max_passes=0)
    return sim


def _tree_hashes(root: Path) -> dict[str, str]:
    """The SHA-256 of every file under ``root``, by relative path."""
    return {
        path.relative_to(root).as_posix(): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


# ---- The run on a reused mesh ------------------------------------------------------------------------------


def test_a_child_run_solves_the_saved_mesh_of_pass_2_with_its_own_inductance(
    parent, monkeypatch, tmp_path
):
    """The child holds pass 2's mesh, its config reads it with the new L and no refinement, and it resolves on its own."""
    before = _tree_hashes(parent.handoff.run_dir)
    sim = _child(monkeypatch, tmp_path / "child")
    mesh = sim.reuse_mesh(parent.result, pass_number=2)

    returned_mesh = parent.handoff.run_dir / "results/palace/iteration2/palace.meshgz"
    assert mesh == tmp_path / "child" / "palace.meshgz"
    assert mesh.read_bytes() == returned_mesh.read_bytes()
    assert sim.mesh_summary()["status"] == "not_recorded"
    child = _run(sim, tmp_path, _one_pass)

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
    assert _tree_hashes(parent.handoff.run_dir) == before


def test_pass_1_reuses_the_returned_runs_own_mesh_input(parent, monkeypatch, tmp_path):
    """Pass 1 solved the sealed ``palace.msh``: the child holds it under that name, and its summary is the manifest's."""
    sim = _child(monkeypatch, tmp_path / "child", inductance_h=1e-9)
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
    sim = _child(monkeypatch, tmp_path / "child")
    sim.reuse_mesh(parent.result, pass_number=3)
    record = read_json(tmp_path / "child" / REUSED_MESH_RECORD)
    assert record["source"]["mesh"]["path"] == "results/palace/palace.meshgz"
    assert record["source"]["mesh_elements"] == CELLS[3]


@pytest.mark.parametrize(("iteration", "recorded"), [(1, CELLS[2]), (None, None)])
def test_a_child_of_a_child_reuses_the_childs_mesh_input(
    parent, monkeypatch, tmp_path, iteration, recorded
):
    """A child is a completed run too: its pass 1 is the mesh it reused, under the same name.

    Its package counts the mesh itself, also when the child kept no record of its pass and the cells are unknown.
    """
    sim = _child(monkeypatch, tmp_path / "child")
    sim.reuse_mesh(parent.result, pass_number=2)
    child = _run(sim, tmp_path, partial(_one_pass, iteration=iteration))
    grandchild = _child(monkeypatch, tmp_path / "grandchild", inductance_h=3e-9)
    mesh = grandchild.reuse_mesh(child.result, pass_number=1)
    assert mesh.name == "palace.meshgz"
    record = read_json(tmp_path / "grandchild" / REUSED_MESH_RECORD)
    assert record["source"]["handoff_id"] == child.handoff.handoff_id
    assert record["changed_values"][0]["from"] == 2e-9
    assert record["source"]["mesh_elements"] == recorded
    grandchild.write_config()
    package = packed(grandchild, tmp_path / "grandchild.tar.gz")
    assert package.check().size.mesh_tetrahedra == CELLS[2]


def test_a_package_carries_a_reused_mesh_and_a_run_from_a_package_gives_one(
    monkeypatch, tmp_path
):
    """Both runs are prepared from input packages; the second one's holds the mesh that Palace refined in the first."""
    first = returned_run(monkeypatch, tmp_path, package=tmp_path / "first.tar.gz")
    sim = _child(monkeypatch, tmp_path / "child")
    mesh = sim.reuse_mesh(first.result, pass_number=2)
    second = _run(sim, tmp_path, _one_pass, package=tmp_path / "second.tar.gz")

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
    first = returned_run(monkeypatch, tmp_path, inductance_h=None)
    sim = _child(monkeypatch, tmp_path / "child", inductance_h=None)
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
    sim = _child(monkeypatch, tmp_path / "child")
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
    assert "a reused mesh is solved as it is" in problem["message"]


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


def reused_package(parent, monkeypatch, tmp_path: Path, pass_number=2) -> Packed:
    """The package of a simulation on the mesh of a pass of the returned run."""
    sim = _child(monkeypatch, tmp_path / "child")
    sim.reuse_mesh(parent.result, pass_number=pass_number)
    sim.write_config()
    package = packed(sim, tmp_path / "child.tar.gz")
    package.check()
    return package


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
    sim = _child(monkeypatch, tmp_path / "child")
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
    sim = _child(monkeypatch, tmp_path / "child")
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
    sim = _child(monkeypatch, tmp_path / "child")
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


def test_a_mesh_replaced_once_it_was_compared_is_refused(parent, monkeypatch, tmp_path):
    """The copy is compared with the record of the returned run, not with what the file holds by then."""
    mesh = parent.handoff.run_dir / MESH
    original = mesh.read_bytes()

    def compared_then_replaced(path: Path) -> str:
        digest = sha256(path)
        path.write_bytes(original + b"changed")
        return digest

    monkeypatch.setattr(pass_mesh, "sha256", compared_then_replaced)
    sim = _child(monkeypatch, tmp_path / "child")
    with pytest.raises(ValueError, match="changed since the run was handed off"):
        sim.reuse_mesh(parent.result, pass_number=1)
    mesh.write_bytes(original)


def test_a_saved_mesh_that_is_not_the_one_the_pass_solved_is_refused(
    monkeypatch, tmp_path
):
    """``SavedAdaptedMesh`` must count the cells the pass solved on: a mesh one pass ahead is refused."""
    returned = returned_run(monkeypatch, tmp_path, cells_of_pass_2=CELLS[3])
    sim = _child(monkeypatch, tmp_path / "child")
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
    sim = _child(monkeypatch, tmp_path / "child", **change)
    with pytest.raises(
        ValueError, match=f"builds other geometry than the mesh it reuses: {named}"
    ):
        sim.reuse_mesh(parent.result, pass_number=2)
    assert not (tmp_path / "child").exists()


def test_another_route_is_refused(parent, monkeypatch, tmp_path):
    """Route A builds sheets where the returned run built volumes."""
    sim = _child(monkeypatch, tmp_path / "child")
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
    sim = _child(monkeypatch, tmp_path / "child")
    with pytest.raises(
        ValueError, match=r"does not record what its geometry was built from"
    ):
        sim.reuse_mesh(older, pass_number=2)


def test_refinement_on_a_reused_mesh_is_refused(parent, monkeypatch, tmp_path):
    """The mesh is solved as it is: ``write_config()`` refuses ``amr_max_passes`` other than 0."""
    sim = _child(monkeypatch, tmp_path / "child")
    sim.reuse_mesh(parent.result, pass_number=2)
    sim.set_numerical(amr_max_passes=1, amr_tolerance=1e-3, amr_update_fraction=0.7)
    with pytest.raises(ValueError, match="a reused mesh is solved as it is"):
        sim.write_config()
    sim.set_numerical(amr_max_passes=0)
    sim.write_config()


def test_an_output_folder_that_overlaps_the_returned_run_is_refused(
    parent, monkeypatch, tmp_path
):
    """A folder inside the returned run, the run itself, or a link that resolves into it is refused untouched."""
    root = parent.handoff.run_dir
    before = _tree_hashes(root)
    link = tmp_path / "link"
    link.symlink_to(root / "results")
    for output in (root / "child", root, link / "child", root.parent):
        sim = _child(monkeypatch, output)
        with pytest.raises(ValueError, match="overlaps the returned run folder"):
            sim.reuse_mesh(parent.result, pass_number=2)
    assert not (root / "child").exists()
    assert _tree_hashes(root) == before


def test_a_folder_that_is_not_empty_is_refused(parent, monkeypatch, tmp_path):
    """As for mesh(), the output folder must be empty."""
    (tmp_path / "child").mkdir()
    (tmp_path / "child" / "old.txt").write_text("an earlier run")
    sim = _child(monkeypatch, tmp_path / "child")
    with pytest.raises(ValueError, match="must be empty before mesh"):
        sim.reuse_mesh(parent.result, pass_number=2)


def test_a_mesh_in_another_length_unit_is_refused(parent, monkeypatch, tmp_path):
    """Palace writes a saved mesh in ``Model.L0`` metres; the new config must read it in the same unit."""
    config = json.loads(json.dumps(parent.result.provenance.config))
    config["Model"]["L0"] = 1e-3
    other = replace(
        parent.result, provenance=replace(parent.result.provenance, config=config)
    )
    sim = _child(monkeypatch, tmp_path / "child")
    with pytest.raises(ValueError, match=r"writes its mesh in Model.L0 = 0.001 m"):
        sim.reuse_mesh(other, pass_number=2)


def test_an_adapted_mesh_of_conforming_refinement_is_refused(
    parent, monkeypatch, tmp_path
):
    """Palace prepares a conforming saved mesh again when it reads it, which no run has checked."""
    config = json.loads(json.dumps(parent.result.provenance.config))
    config["Model"]["Refinement"]["Nonconformal"] = False
    other = replace(
        parent.result, provenance=replace(parent.result.provenance, config=config)
    )
    sim = _child(monkeypatch, tmp_path / "child")
    with pytest.raises(ValueError, match="come from conforming refinement"):
        sim.reuse_mesh(other, pass_number=2)


def test_a_reused_mesh_record_the_handoff_did_not_seal_is_refused(
    parent, monkeypatch, tmp_path
):
    """Result reading reads the record only as the handoff sealed it, since it names the run's mesh input."""
    sim = _child(monkeypatch, tmp_path / "child")
    sim.reuse_mesh(parent.result, pass_number=2)
    child = _run(sim, tmp_path, _one_pass)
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
