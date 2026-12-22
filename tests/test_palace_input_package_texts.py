"""The texts of a package: none is a path of a computer, and a field nobody writes is not taken for a missing one.

A package goes to other people, so what SCGSim writes about the computer it ran on must not be in it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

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
from scgsim.meshing import GlobalSizeRecipe, driver
from scgsim.palace import EigenmodeSim, InputPackageError

PROVENANCE = route_provenance("B")


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    """An Eigenmode package."""
    directory = tmp_path_factory.mktemp("eigenmode")
    sim = simulation("Eigenmode", directory / "model")
    sim.write_config()
    return packed(sim, directory / "input.tar.gz")


@dataclass(frozen=True)
class OwnSizes(GlobalSizeRecipe):
    """A recipe of the user's own: SCGSim cannot know what its parameters are."""

    name: ClassVar[str] = "own-sizes"
    version: ClassVar[str] = "own-sizes/1"

    note: str = "sizes/fine"


def with_own_sizes(directory: Path, note: str) -> EigenmodeSim:
    """A simulation meshed with the user's own recipe, its config written."""
    sim = meshed(
        "Eigenmode", "B", Model(mesh={"recipe": OwnSizes(note=note)}), directory
    )
    sim.write_config()
    return sim


@pytest.fixture(scope="module")
def own_sizes(tmp_path_factory):
    """The package of such a simulation."""
    directory = tmp_path_factory.mktemp("own")
    sim = with_own_sizes(directory / "model", "sizes/fine")
    return packed(sim, directory / "input.tar.gz")


@pytest.mark.parametrize(
    "path",
    [
        "/home/user/chip.gds",
        " /home",
        "//server/chips",
        "~/chip.gds",
        "~user/chip.gds",
        "$HOME/chip.gds",
        "%TEMP%\\chip.gds",
        "C:\\chip.gds",
        "c:/chip.gds",
        "\\\\server\\chips",
        "file:chip.gds",
        "../local/mesh-sizing.json",
        "./mesh-sizing.json",
        "..\\local\\mesh-sizing.json",
        ".\\mesh-sizing.json",
        "sizes/../../mesh-sizing.json",
        "sizes from /home/user/chip.gds",
        "sizes=../mesh-sizing.json",
        'File "/home/user/chip.gds"',
    ],
)
def test_a_path_of_a_computer_is_refused_wherever_it_is(own_sizes, tmp_path, path):
    """The place is named, also when it is a parameter of the user's own recipe."""

    def as_value(manifest: Any) -> None:
        manifest["meshing"]["recipe"]["parameters"]["sizes"] = [{"file": path}]

    def as_name(manifest: Any) -> None:
        manifest["meshing"]["recipe"]["parameters"][path] = 1.0

    for change, place in ((as_value, "sizes/0/file"), (as_name, "")):
        changed = repacked(own_sizes, tmp_path, change_json(MESH_MANIFEST, change))
        (problem,) = changed.refusal().problems
        assert problem["code"] == "not_allowed_value"
        start = f"{MESH_MANIFEST}#/meshing/recipe/parameters/{place}"
        assert problem["path"].startswith(start)


@pytest.mark.parametrize(
    "text",
    [
        "sizes/fine",
        "chip/pad_0000",
        "https://example.org/sizes",
        "a ~ b",
        "~air",
        "1:2",
        "1/um",
        "a / b",
        "x/",
        "a: b",
        "50 %",
        "P1..P2",
        "...",
    ],
)
def test_a_text_that_is_no_path_of_a_computer_is_accepted(own_sizes, tmp_path, text):
    """An entity has a name such as ``chip/pad``, so a slash alone does not make a path."""

    def change(manifest: Any) -> None:
        manifest["meshing"]["recipe"]["parameters"]["note"] = text

    repacked(own_sizes, tmp_path, change_json(MESH_MANIFEST, change)).check()


def test_a_simulation_whose_recipe_names_a_file_writes_no_package(tmp_path):
    """The manifest has every parameter of the recipe; the message says which one to change."""
    sim = with_own_sizes(tmp_path / "model", "../local/mesh-sizing.json")
    with pytest.raises(InputPackageError, match="path of a computer") as refusal:
        sim.write_input_package(tmp_path / "input.tar.gz")
    (problem,) = refusal.value.problems
    assert problem["path"] == f"{MESH_MANIFEST}#/meshing/recipe/parameters/note"
    assert not (tmp_path / "input.tar.gz").exists()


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
