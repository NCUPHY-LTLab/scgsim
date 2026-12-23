"""The texts of a package: none is a path of a computer, and a field nobody writes is not taken for a missing one.

A package goes to other people, so what SCGSim writes about the computer it ran on must not be in it.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import pytest
from palace_input_package_support import (
    Packed,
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
    note = "sizes/fine, with a tolerance of +/-sigma"
    sim = with_own_sizes(directory / "model", note)
    return packed(sim, directory / "input.tar.gz")


PATHS = (
    "/data/me/chip.gds",
    "//server/chips",
    "///data",
    "/-scratch/chip.gds",
    "/+/chip.gds",
    "\\data\\chip.gds",
    "\\\\server\\chips",
    "\\\\\\\\server\\\\chips",
    "C:\\chip.gds",
    "c:/chip.gds",
    "D:\\",
    "~/chip.gds",
    "~me/chip.gds",
    "$DATA/chip.gds",
    "${DATA}/chip.gds",
    "%TEMP%\\chip.gds",
    "$env:TEMP\\chip.gds",
    "./chip.gds",
    "../local/chip.gds",
    ".\\chip.gds",
    "..\\chip.gds",
    "file:chip.gds",
    "FILE:///data/chip.gds",
)
"""Each form of a path that is not the place of a file in the run folder."""
BEFORE = (
    *(
        "",
        " ",
        "sizes from ",
        "sizes\n",
        "sizes\t",
        "sizes:",
        "sizes=",
        "sizes,",
        "sizes;",
    ),
    *(
        "(",
        "[",
        "{",
        "<",
        '"',
        "'",
        "`",
        "|",
        ")",
        "]",
        "}",
        ">",
        "-",
        "+",
        "*",
        "&",
        "@",
        "#",
    ),
    *(
        "sizes (",
        'sizes "',
        "sizes -",
        "sizes |",
        "sizes >",
        "sizes @",
        "\u2192",
        "\u200b",
    ),
)
"""What can stand before it: not a letter, a digit, or a symbol right after one, which would make it part of a name."""


def with_texts(package: Packed, directory: Path, texts: list[str]) -> Packed:
    """The package with these ``texts`` as a parameter of the user's own recipe."""

    def change(manifest: Any) -> None:
        manifest["meshing"]["recipe"]["parameters"]["note"] = texts

    return repacked(package, directory, change_json(MESH_MANIFEST, change))


def test_a_path_of_a_computer_is_refused_wherever_it_is(own_sizes, tmp_path):
    """Every form of a path, after everything that can stand before it; the place of each is named."""
    signs = {"+/-", "-/+"}  # Of a tolerance.
    texts = [
        before + path
        for before in BEFORE
        for path in PATHS
        if before[-1:] + path[:2] not in signs
    ]
    texts += ['sizes from r"/data/chip.gds"', "Path(b'/data')", 'r"\\data\\chip.gds"']
    texts += ['sizes from "/ data/chip.gds"', "'/ data/chip.gds'"]
    texts += ["sizes/../../chip.gds", "chips\\..\\..\\chip.gds", "chips/.."]
    texts += ["-I/home/me/chips", "chips/Users/me/chip.gds"]
    refusal = with_texts(own_sizes, tmp_path, texts).refusal(max_problems=len(texts))
    assert {problem["code"] for problem in refusal.problems} == {"not_allowed_value"}
    place = f"{MESH_MANIFEST}#/meshing/recipe/parameters/note/"
    named = {problem["path"].removeprefix(place) for problem in refusal.problems}
    assert [text for number, text in enumerate(texts) if str(number) not in named] == []


def test_a_path_is_refused_after_any_mark_of_unicode(own_sizes, tmp_path):
    """Such as the quotation marks of a language; only a mark of a unit or a name can have a slash of its own after it."""
    marks = [
        mark
        for mark in map(chr, range(0x110000))
        if unicodedata.category(mark)[0] in "PS" and mark not in "$%\u00b0_/"
    ]
    for path in ("/data/chip.gds", "/ data/chip.gds"):
        texts = [f"sizes from {mark}{path}" for mark in marks]
        changed = with_texts(own_sizes, tmp_path, texts)
        refusal = changed.refusal(max_problems=len(texts))
        assert {problem["code"] for problem in refusal.problems} == {
            "not_allowed_value"
        }
        assert refusal.problem_count == len(texts) > 5000


def test_a_name_that_is_a_path_is_refused(own_sizes, tmp_path):
    """A parameter can be a table by file."""

    def change(manifest: Any) -> None:
        manifest["meshing"]["recipe"]["parameters"]["/data/chip.gds"] = 1.0

    changed = repacked(own_sizes, tmp_path, change_json(MESH_MANIFEST, change))
    (problem,) = changed.refusal().problems
    assert problem["code"] == "not_allowed_value"
    assert problem["path"].startswith(f"{MESH_MANIFEST}#/meshing/recipe/parameters/")


def test_a_text_that_is_no_path_of_a_computer_is_accepted(own_sizes, tmp_path):
    """An entity has a name such as ``chip/pad``, so a slash alone does not make a path."""
    texts = [
        *(
            "sizes/fine",
            "sizes/fine.json",
            "chip/pad_0000",
            "chip\\pad",
            "homes/x",
            "users",
        ),
        *("https://example.org/sizes", "see http://example.org/a/b", "1:2", "a: b"),
        *(
            "1/um",
            "5 %/K",
            "10 \u00b0/mm",
            "50 %",
            "a / b",
            "a \\ b",
            "x/",
            "1.0/2",
            "a//b",
        ),
        *(
            "|S11|/|S21|",
            "(a+b)/c",
            "C[a][b]/C[b][b]",
            "+/-5 %",
            "+/- 0.1",
            "-/+",
            "x +/-.5",
            "tolerance +/-sigma",
            # As the record of a Surface-EPR correction has them.
            "near [0, x0/2), middle [x0/2, x0), where MA/MS end",
            'joined by "/"',
            "C'/C",
            "f(x))/2",
        ),
        *("a ~ b", "~air", "$x", "P1..P2", "...", ".../fine", "pad./plane"),
    ]
    with_texts(own_sizes, tmp_path, texts).check()


@pytest.mark.parametrize(
    "note",
    [
        "../local/mesh-sizing.json",
        'sizes from r"/data/mesh-sizing.json"',
        'sizes from "/ data/mesh-sizing.json"',
        "sizes from \u201c/ data/mesh-sizing.json\u201d",
        "sizes from /-data/mesh-sizing.json",
    ],
)
def test_a_simulation_whose_recipe_names_a_file_writes_no_package(tmp_path, note):
    """The manifest has every parameter of the recipe; the message says which one to change."""
    sim = with_own_sizes(tmp_path / "model", note)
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
