"""A package is refused when values that only one record states contradict each other.

``test_palace_input_package_every_value`` lists what no other file tells.  Some of those values still belong
together, because ``mesh()``, ``reuse_mesh()`` and ``write_config()`` take them from one source: the constants of a
material that a volume and a film share, the outcome of the meshing, the pass a reused mesh was solved at.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from palace_input_package_support import (
    Files,
    Packed,
    change_json,
    files_of,
    packed,
    repacked,
    simulation,
)
from palace_reuse_mesh_support import returned_run, reused_package
from palace_sgb_support import FILM
from test_palace_input_package_variants import MODELS, Model, meshed

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    INDEX_MAP,
    MESH_MANIFEST,
    REUSED_MESH_RECORD,
)
from scgsim.meshing import GlobalSizeRecipe, MesherOptions
from scgsim.meshing.report import recipe_record
from scgsim.palace.input_package.element_nodes import element_nodes

OF_SILICON = {"film_thickness_m": 3e-9, "material_id": "Si"}

# ---- One material ------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def silicon(tmp_path_factory):
    """The mesh of a model whose substrate and ``MA`` film are both of silicon."""
    films = {"MA": {**OF_SILICON, "loss_tangent": 0.002}, "SA": FILM}
    directory = tmp_path_factory.mktemp("silicon")
    sim = meshed("Eigenmode", "B", Model(surfaces=films), directory)
    sim.write_config()
    return packed(sim, directory / "input.tar.gz")


def set_volumes(permittivity: float) -> Callable[[Files], None]:
    """The change of the constant of the silicon substrate."""

    def change(config: Any) -> None:
        (row,) = (
            row
            for row in config["Domains"]["Materials"]
            if row["Permittivity"] == 11.45
        )
        row["Permittivity"] = permittivity

    return change_json(CONFIG, change)


def set_films(permittivity: float) -> Callable[[Files], None]:
    """The change of the constant of the silicon films, in both files that state it."""

    def in_config(config: Any) -> None:
        for row in config["Boundaries"]["Postprocessing"]["Dielectric"]:
            if row["Permittivity"] == 11.45:
                row["Permittivity"] = permittivity

    def in_index_map(index_map: Any) -> None:
        for entry in index_map["entries"]:
            if (entry.get("epr_spec") or {}).get("material_id") == "Si":
                entry["epr_spec"]["permittivity"] = permittivity

    def change(files: Files) -> None:
        change_json(CONFIG, in_config)(files)
        change_json(INDEX_MAP, in_index_map)(files)

    return change


def test_a_volume_and_a_film_of_one_material_have_one_permittivity(silicon, tmp_path):
    """The plan gives the material one constant; the loss of a film may be another than the material's."""
    silicon.check()
    for change in (set_volumes(9.0), set_films(9.0)):
        problems = repacked(silicon, tmp_path, change).problems()
        assert problems
        assert {code for _, code in problems} == {"inconsistent_records"}

    def both(files: Files) -> None:
        set_volumes(9.0)(files)
        set_films(9.0)(files)

    repacked(silicon, tmp_path, both).check()


# ---- The outcome of the meshing ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    """An Electrostatic package, whose mesh has no element below the threshold."""
    directory = tmp_path_factory.mktemp("electrostatic")
    sim = simulation("Electrostatic", directory / "model")
    sim.write_config()
    return packed(sim, directory / "input.tar.gz")


def with_meshing(package: Packed, directory, changed: dict[str, object]) -> Packed:
    """``package`` with the values of ``meshing`` named in ``changed``."""

    def change(manifest: Any) -> None:
        for name, value in changed.items():
            *path, field = name.split(".")
            inside = manifest["meshing"]
            for step in path:
                inside = inside[step]
            assert field in inside
            inside[field] = value

    return repacked(package, directory, change_json(MESH_MANIFEST, change))


BELOW = {"linear_mesh.min_quality": 0.001, "linear_mesh.bad_count": 1}
REPAIRED = {
    "rounds": 2,
    "linear_mesh.local_sizes": 3,
    "linear_mesh.smallest_local_size_um": 0.5,
}
MOVED = {"linear_mesh.bad_before_moves": 5, "linear_mesh.moved_nodes": 3}
OTHER_ALGORITHM = {
    "linear_mesh.algorithm_3d": 10,
    "linear_mesh.fallback": "algorithm 1 made no mesh",
}


@pytest.mark.parametrize(
    "changed",
    [
        OTHER_ALGORITHM,
        {
            "mesher.algorithm_3d": 10,
            "linear_mesh.fallback": "algorithm 10 made no mesh",
        },
        {"mesher.algorithm_3d": 4, "linear_mesh.algorithm_3d": 4},
        {"mesher.algorithm_2d": 6},
        REPAIRED,
        MOVED,
        {"linear_mesh.bad_before_moves": 1, "linear_mesh.moved_nodes": 1},
        {"budgets.max_rounds": 0},
        {"gmsh_version": "4.16.0-git-1a2b3c"},
        {"recipe.name": "my-sizes", "recipe.parameters": {"chip": 3}},
    ],
    ids=lambda changed: ", ".join(changed),
)
def test_the_record_of_a_mesh_that_is_delivered_is_accepted(package, tmp_path, changed):
    """``mesh()`` can record each of these."""
    with_meshing(package, tmp_path, changed).check()


@pytest.mark.parametrize(
    "changed",
    [
        BELOW,
        {"stop": "report_only"},
        {"stop": "rounds"},
        {**BELOW, "stop": "report_only"},  # The recipe does not only report.
        {"linear_mesh.bad_count": 1},
        {"linear_mesh.min_quality": 0.001},
        {"threshold": 0.9},
        {"linear_mesh.algorithm_3d": 10},
        {"linear_mesh.fallback": "algorithm 1 made no mesh"},
        {**OTHER_ALGORITHM, "linear_mesh.fallback": None},
        {**OTHER_ALGORITHM, "linear_mesh.fallback": "Segmentation fault"},
        # A round is tried again with 10 in place of 1 or 1 in place of 10, and with no other.
        {**OTHER_ALGORITHM, "linear_mesh.algorithm_3d": 4},
        {
            "mesher.algorithm_3d": 4,
            "linear_mesh.fallback": "algorithm 4 made no mesh",
        },
        # A move is kept only when it leaves fewer elements below the threshold.
        {"linear_mesh.bad_before_moves": 1},
        {"linear_mesh.moved_nodes": 1},
        {**MOVED, "linear_mesh.moved_nodes": 0},
        {**MOVED, "linear_mesh.moved_nodes": 6},
        {**MOVED, "linear_mesh.moved_nodes": 1.5},
        {"linear_mesh.bad_before_moves": -1},
        {"repair.edge_fraction": 0.25},
        {"quality_report.sha256": "of the report"},
        {"mesher.algorithm_2d": "6"},
        {"mesher.algorithm_3d": "1", "linear_mesh.algorithm_3d": "1"},
        {"mesher.high_order_optimize": "yes"},
        {"threshold": True},
        {"budgets.max_rounds": 1.5},
        {"budgets.time_limit_seconds": 0},
        # The recipe of that version has these parameters, and the model that many curves.
        {"recipe.name": "gmsh-default"},
        {"recipe.name": 1, "recipe.version": "mine/1"},
        {"recipe.parameters": {}},
        {"recipe.parameters.gradation": "1.0"},
        {"recipe.parameters.conductor_outline": 0},
        {"recipe.parameters.band_mesh_size_multiple": -1.0},
        {"linear_mesh.sized_curves": 10**6},
        {"linear_mesh.sized_curves": -1},
        {"linear_mesh.min_gamma": 0.0},
        {**REPAIRED, "budgets.max_rounds": 1},
        {**REPAIRED, "rounds": 0},
        {**REPAIRED, "linear_mesh.local_sizes": 0},
        {**REPAIRED, "linear_mesh.smallest_local_size_um": None},
        {**REPAIRED, "linear_mesh.smallest_local_size_um": -1.0},
        {"linear_mesh.bad_before_moves": 10**9},
        {"linear_mesh.moved_nodes": 10**9},
        {"linear_mesh.sized_curves": "many"},
        {"linear_mesh.min_quality": 1.5},
        {"linear_mesh.min_gamma": "good"},
        {"gmsh_version": 4.15},
        {"gmsh_version": "of mine"},
        {"budgets.max_tetrahedra": 1},
        {"rounds": -1},
        {"quality_measure": "gamma"},
    ],
    ids=lambda changed: ", ".join(changed),
)
def test_the_record_of_a_mesh_that_is_not_delivered_is_refused(
    package, tmp_path, changed
):
    """``mesh()`` stops with an error then, or records it otherwise; a report would show the numbers."""
    problems = with_meshing(package, tmp_path, changed).problems()
    assert problems == [(MESH_MANIFEST, "inconsistent_records")]


@pytest.fixture(scope="module")
def reported(tmp_path_factory):
    """A package whose recipe only reports the quality, with elements of its mesh below the threshold."""
    directory = tmp_path_factory.mktemp("reported")
    model = MODELS["Eigenmode"]["a mesh of any quality"]
    sim = meshed("Eigenmode", "B", model, directory)
    sim.write_config()
    meshing = sim.mesh_summary()["meshing"]
    assert meshing["stop"] == "report_only"
    assert meshing["linear_mesh"]["bad_count"] > 0
    return packed(sim, directory / "input.tar.gz")


def test_a_mesh_below_the_threshold_is_of_the_recipe_that_only_reports(
    reported, tmp_path
):
    """``GmshDefaultRecipe`` sizes nothing, meshes once, moves no node, and counts the elements that are below."""
    reported.check()
    stated = json.loads(files_of(reported)[MESH_MANIFEST])["meshing"]["linear_mesh"]
    below = stated["bad_count"]
    for changed in (
        {"linear_mesh.moved_nodes": 1},
        {"linear_mesh.bad_before_moves": below + 1},
        {"linear_mesh.bad_before_moves": below + 1, "linear_mesh.moved_nodes": 1},
        {"linear_mesh.sized_curves": 1},
        {"recipe.parameters": {"note": 1}},
        {"recipe.name": "features"},
        # Without a repair, but of a recipe that asks for one.
        {
            f"recipe.{field}": value
            for field, value in recipe_record(GlobalSizeRecipe()).items()
        },
        {"stop": "clean"},
        REPAIRED,
        *({"linear_mesh.bad_count": count} for count in (0, -1, 1.5, 10**9, True)),
    ):
        problems = with_meshing(reported, tmp_path, changed).problems()
        assert problems == [(MESH_MANIFEST, "inconsistent_records")], changed


def test_the_reference_points_are_in_the_order_gmsh_numbers_the_nodes(tmp_path):
    """A view of a mesh of order 3 looks up by them which node of a row goes where, so another order draws another shape."""
    model = Model(mesh={"mesher": MesherOptions(geometry_order=3)})
    sim = meshed("Eigenmode", "B", model, tmp_path / "model")
    sim.write_config()
    package = packed(sim, tmp_path / "input.tar.gz")
    package.check()
    for kind, dimension in ((0, 2), (1, 3)):

        def swapped(
            manifest: Any, kind: int = kind, dimension: int = dimension
        ) -> None:
            points = manifest["meshing"]["statistics"]["element_types"][kind][
                "reference_coordinates"
            ]
            fifth, sixth = (
                slice(at * dimension, (at + 1) * dimension) for at in (5, 6)
            )
            points[fifth], points[sixth] = points[sixth], points[fifth]

        changed = repacked(package, tmp_path, change_json(MESH_MANIFEST, swapped))
        assert changed.problems() == [(MESH_MANIFEST, "inconsistent_records")]


@pytest.mark.parametrize("order", range(1, 11))
@pytest.mark.parametrize(("family", "dimension"), [("Triangle", 2), ("Tetrahedron", 3)])
def test_the_nodes_of_an_element_are_where_gmsh_has_them(family, dimension, order):
    """The check has no Gmsh, so the order is written down again; Gmsh has these elements up to order 10."""
    gmsh = pytest.importorskip("gmsh", reason="compares with Gmsh (extra: palace)")
    gmsh.initialize(interruptible=False)
    try:
        code = gmsh.model.mesh.getElementType(family, order)
        reference = gmsh.model.mesh.getElementProperties(code)[4]
    finally:
        gmsh.finalize()
    nodes = [place for node in element_nodes(dimension, order) for place in node]
    assert [place * order for place in reference] == pytest.approx(nodes, abs=1e-9)


@pytest.mark.parametrize("kind", [0, 1], ids=["triangle", "tetrahedron"])
def test_the_reference_points_are_the_nodes_of_the_element(package, tmp_path, kind):
    """A view of the fields puts the nodes of a curved element in place by them."""
    for spoil in (
        lambda points: points.reverse(),
        lambda points: points.pop(),
        lambda points: points.extend([0.0] * 3),
        lambda points: points.__setitem__(-1, 0.5),
        lambda points: points.__setitem__(0, "0"),
    ):

        def change(manifest: Any, spoil: Any = spoil) -> None:
            types = manifest["meshing"]["statistics"]["element_types"]
            spoil(types[kind]["reference_coordinates"])

        changed = repacked(package, tmp_path, change_json(MESH_MANIFEST, change))
        assert changed.problems() == [(MESH_MANIFEST, "inconsistent_records")]


# ---- The pass of a reused mesh -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reused(tmp_path_factory):
    """The packages that solve the mesh of pass 1 and of pass 2 of one returned run again."""
    directory = tmp_path_factory.mktemp("reused")
    with pytest.MonkeyPatch.context() as patch:
        returned = returned_run(patch, directory)
        return {
            number: reused_package(
                returned, patch, directory / str(number), pass_number=number
            )
            for number in (1, 2)
        }


def with_source(
    package: Packed, directory, number: object, path: str, **other
) -> Packed:
    """``package`` with a reused mesh of pass ``number`` that was at ``path`` in the returned run."""

    def change(record: Any) -> None:
        source = record["source"]
        source["mesh"]["path"] = path
        source.update({"pass": number, **other})

    return repacked(package, directory, change_json(REUSED_MESH_RECORD, change))


@pytest.mark.parametrize(
    ("of_pass", "number", "path"),
    [
        (1, 1, "palace.msh"),
        (2, 2, "results/palace/iteration2/palace.meshgz"),
        (2, 12, "results/palace/iteration12/palace.meshgz"),
        # The last pass is at the top of the results.
        (2, 3, "results/palace/palace.meshgz"),
        # The returned run solved a reused mesh itself.
        (2, 1, "palace.meshgz"),
    ],
)
def test_the_mesh_of_a_pass_is_where_a_run_has_it(
    reused, tmp_path, of_pass, number, path
):
    """The mesh here is of pass ``of_pass``, and the record states another pass that has such a mesh."""
    with_source(reused[of_pass], tmp_path, number, path).check()


@pytest.mark.parametrize(
    ("of_pass", "number", "path"),
    [
        *((1, number, "palace.msh") for number in (2, 0, -1, True, 1.0, "1", None)),
        (1, 2, "results/palace/iteration2/palace.msh"),
        (2, 2, "palace.meshgz"),
        (2, 3, "results/palace/iteration2/palace.meshgz"),
        (2, 1, "results/palace/iteration1/palace.meshgz"),
        (2, 1, "results/palace/palace.meshgz"),
        (2, 2, "elsewhere/iteration2/palace.meshgz"),
        (2, 2, "other/results/palace/iteration2/palace.meshgz"),
    ],
)
def test_a_pass_no_run_has_that_mesh_of_is_refused(
    reused, tmp_path, of_pass, number, path
):
    """The returned run is not in the package, but no run could have given these."""
    package = with_source(reused[of_pass], tmp_path, number, path)
    assert package.problems() == [(REUSED_MESH_RECORD, "inconsistent_records")]


def test_the_elements_a_pass_solved_are_those_of_its_mesh(reused, tmp_path):
    """Only for ``palace.msh`` may the first pass have no record, or more elements: Palace refines it as it reads it."""

    def solved(of_pass: int, path: str, elements: object) -> Packed:
        number = 2 if path.startswith("results") else 1
        package = reused[of_pass]
        return with_source(package, tmp_path, number, path, mesh_elements=elements)

    saved = "results/palace/iteration2/palace.meshgz"
    for accepted in (
        (1, "palace.msh", None),
        (1, "palace.msh", 10**6),
    ):
        solved(*accepted).check()
    for refused in (
        (1, "palace.msh", 1),
        (1, "palace.msh", "many"),
        (2, "palace.meshgz", 10**6),
        (2, "palace.meshgz", None),
        (2, saved, 10**6),
        (2, saved, None),
    ):
        assert solved(*refused).problems() == [
            (REUSED_MESH_RECORD, "inconsistent_records")
        ]


def set_before(value: object) -> Callable[[Any], None]:
    """The change of the inductance the returned run had."""
    return lambda record: record["changed_values"][0].update({"from": value})


def set_palace(**stated: object) -> Callable[[Any], None]:
    """The change of the Palace that wrote the mesh."""
    return lambda record: record["source"]["palace"].update(stated)


@pytest.mark.parametrize(
    "change",
    [
        *(set_before(value) for value in ("1e-9", -1e-9, 0.0, True, [1e-9])),
        set_palace(git_tag=18),
        set_palace(release=["0.20.0"]),
        lambda record: record["source"].pop("palace"),
        lambda record: record["source"].update(handoff_id="none"),
        lambda record: record["source"].pop("handoff_id"),
        lambda record: record.update(changed_values=""),
        lambda record: record.update(changed_values={}),
    ],
)
def test_a_returned_run_that_is_not_stated_as_one_is_refused(reused, tmp_path, change):
    """No other file has these values, but each has a form."""
    package = repacked(reused[2], tmp_path, change_json(REUSED_MESH_RECORD, change))
    assert package.problems() == [(REUSED_MESH_RECORD, "inconsistent_records")]


def test_what_a_returned_run_did_not_have_is_none(reused, tmp_path):
    """An element without that value before, and a Palace that did not say which it is."""
    for change in (set_before(None), set_palace(git_tag=None, release=None)):
        repacked(reused[2], tmp_path, change_json(REUSED_MESH_RECORD, change)).check()
