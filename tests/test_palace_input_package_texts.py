"""The texts of a package: none is a path of a computer, and a field nobody writes is not taken for a missing one.

A package goes to other people, so what SCGSim writes about the computer it ran on must not be in it.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from palace_input_package_support import (
    change_json,
    files_of,
    packed,
    repacked,
    simulation,
)
from test_palace_input_package_variants import Model, meshed

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    INDEX_MAP,
    MESH_MANIFEST,
    NUMERICAL_CONTROLS,
    route_provenance,
)
from scgsim.meshing import driver
from scgsim.palace import InputPackageError

PROVENANCE = route_provenance("B")


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    """An Eigenmode package."""
    directory = tmp_path_factory.mktemp("eigenmode")
    sim = simulation("Eigenmode", directory / "model")
    sim.write_config()
    return packed(sim, directory / "input.tar.gz")


@pytest.mark.parametrize(
    "path",
    [
        "/home/user/chip.gds",
        " /home",
        "~/chip.gds",
        "~user/chip.gds",
        "C:\\chip.gds",
        "c:/chip.gds",
        "\\\\server\\chips",
        "file:chip.gds",
    ],
)
def test_a_path_of_a_computer_is_refused_wherever_it_is(package, tmp_path, path):
    """The place is named, also when it is a parameter of a recipe, whose names the check does not know."""

    def as_value(manifest: Any) -> None:
        manifest["meshing"]["recipe"]["parameters"]["sizes"] = [{"file": path}]

    def as_name(manifest: Any) -> None:
        manifest["meshing"]["recipe"]["parameters"][path] = 1.0

    for change, place in ((as_value, "sizes/0/file"), (as_name, "")):
        changed = repacked(package, tmp_path, change_json(MESH_MANIFEST, change))
        (problem,) = changed.refusal().problems
        assert problem["code"] == "not_allowed_value"
        start = f"{MESH_MANIFEST}#/meshing/recipe/parameters/{place}"
        assert problem["path"].startswith(start)


@pytest.mark.parametrize("text", ["sizes/fine", "a ~ b", "~air", "1:2", "x/", "a: b"])
def test_a_text_that_is_no_path_of_a_computer_is_accepted(package, tmp_path, text):
    """A recipe of the user has parameters of any name and value."""

    def change(manifest: Any) -> None:
        manifest["meshing"]["recipe"]["parameters"]["note"] = text

    repacked(package, tmp_path, change_json(MESH_MANIFEST, change)).check()


def test_the_cell_a_mesh_before_4_3_0_names_is_no_path(package, tmp_path):
    """``reuse_mesh`` copies the provenance of a returned run, which stated the cell of the layout until 4.3.0."""

    def with_cell(name: object):
        change = change_json(
            PROVENANCE, lambda record: record.update(component_top_cell=name)
        )
        return repacked(package, tmp_path, change)

    with_cell("two_pads_G10$1").check()
    for name in ("chips/two_pads", "chips\\two_pads", 7, None):
        assert with_cell(name).problems() == [(PROVENANCE, "inconsistent_records")]


def test_a_simulation_with_a_path_for_a_name_writes_no_package(tmp_path):
    """The user chooses some of the names, such as that of a recipe's parameter."""
    sim = simulation("Eigenmode", tmp_path / "model")
    sim.write_config()
    manifest = sim.output_dir / MESH_MANIFEST
    text = manifest.read_text(encoding="utf-8")
    manifest.write_text(text.replace('"features"', '"/home/user/recipe"'))
    with pytest.raises(InputPackageError, match="path of a computer"):
        sim.write_input_package(tmp_path / "input.tar.gz")
    assert not (tmp_path / "input.tar.gz").exists()


@pytest.mark.parametrize(
    ("path", "place", "field"),
    [
        (CONFIG, ("Model", "Refinement"), "MaxNCLevels"),
        (CONFIG, ("Solver", "Linear"), "ComplexCoarseSolve"),
        (NUMERICAL_CONTROLS, (), "note"),
        (INDEX_MAP, (), "note"),
    ],
)
def test_a_value_that_says_there_is_none_is_a_value(
    package, tmp_path, path, place, field
):
    """The words a refusal uses for a missing field are no way to add one."""

    def change(record: Any) -> None:
        for step in place:
            record = record[step]
        assert field not in record
        record[field] = "no such field"

    changed = repacked(package, tmp_path, change_json(path, change))
    assert {code for _, code in changed.problems()} == {"inconsistent_records"}


def test_what_gmsh_said_when_it_failed_stays_here(monkeypatch, tmp_path):
    """Its message can name a folder; the package says which algorithm failed, and the quality report has it all."""
    said = 'File "/home/user/scgsim/meshing/worker.py", line 1'
    launch = driver.launch_worker
    failed = []

    def fail_once(arguments, timeout_seconds=None):
        if arguments[0] == "mesh" and not failed:
            failed.append(arguments)
            return driver.WorkerExit(-6, said)
        return launch(arguments, timeout_seconds)

    monkeypatch.setattr(driver, "launch_worker", fail_once)
    sim = meshed("Eigenmode", "B", Model(), tmp_path / "model")
    sim.write_config()
    package = packed(sim, tmp_path / "input.tar.gz")
    package.check()
    files = files_of(package)
    linear_mesh = json.loads(files[MESH_MANIFEST])["meshing"]["linear_mesh"]
    assert failed
    assert linear_mesh["fallback"] == "algorithm 1 made no mesh"
    assert not any(b"/home/user" in data for data in files.values())
    (report,) = (sim.output_dir / "mesh").glob("*.quality.json")
    assert said in json.loads(report.read_text(encoding="utf-8"))["mesh"]["fallback"]
