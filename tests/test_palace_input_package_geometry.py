"""The mesh, its manifest, the geometry sidecar and the records made from it must come from one model.

Each package here is written by a simulation and passes the check.  Then one takes records of another, each of
which is valid on its own, and the mesh manifest names the sidecar it is given with, so only a comparison of their
content can refuse the pair.
"""

from __future__ import annotations

import hashlib
import json
import re

import palace_convergence_support
import pytest
from palace_input_package_support import (
    change_json,
    files_of,
    packed,
    repacked,
    simulation,
)
from test_palace_input_package_variants import MODELS, meshed

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    INDEX_MAP,
    MATERIAL_RESOLUTION,
    MESH,
    MESH_MANIFEST,
    PORT_INFORMATION,
    canonical_json,
    route_provenance,
)

SIDECAR = "geometry/semantic_geometry_route_b.sidecar.json"
PROVENANCE = route_provenance("B")
OTHER_MARGINS = {
    # The same bands, so the same group names, at another distance from the edge.
    "same names": {"MA": [0.25, 1.0], "MS": [0.25, 1.0], "SA": None},
    # No bands on the metal-air surfaces, so other groups.
    "other groups": {"MA": None, "MS": [0.5, 1.0], "SA": None},
}


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    """A package of the usual model, and one of each other: the same layout with other Surface-EPR margins."""
    root = tmp_path_factory.mktemp("models")
    models = {"usual": simulation("Eigenmode", root / "usual")}
    for name, margins in OTHER_MARGINS.items():
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(palace_convergence_support, "MARGINS", margins)
            models[name] = simulation("Eigenmode", root / name)
    packages = {
        name: packed(sim, root / f"{name}.tar.gz") for name, sim in models.items()
    }
    for package in packages.values():
        package.check()
    return packages


@pytest.mark.parametrize("other", OTHER_MARGINS)
@pytest.mark.parametrize(
    ("taken", "refused"),
    [
        # The manifest names another model than the sidecar's.
        ([SIDECAR], MESH_MANIFEST),
        ([MESH_MANIFEST], MESH_MANIFEST),
        # The two agree, and the index map and the config are of the other model.
        ([SIDECAR, MESH_MANIFEST], INDEX_MAP),
        ([INDEX_MAP, CONFIG, MATERIAL_RESOLUTION], INDEX_MAP),
    ],
)
def test_records_of_two_models_are_refused(models, tmp_path, other, taken, refused):
    """Reading the result would take the conductors of the wrong model, or find no group of that name."""
    records = files_of(models[other])

    def change(files: dict) -> None:
        files.update({path: records[path] for path in taken})
        manifest = json.loads(files[MESH_MANIFEST])
        digest = hashlib.sha256(files[SIDECAR]).hexdigest()
        manifest["source"]["sidecar"]["sha256"] = digest
        files[MESH_MANIFEST] = canonical_json(manifest)

    package = repacked(models["usual"], tmp_path, change)
    assert (refused, "inconsistent_records") in package.problems()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sidecar_schema", "scgsim.sgb.sidecar.v9"),
        ("model_identity_digest", "model:0000000000000000"),
        ("sidecar", {"path": SIDECAR, "sha256": "0" * 64}),
    ],
)
def test_a_manifest_of_another_sidecar_is_refused_by_field(
    models, tmp_path, field, value
):
    """The manifest names its sidecar by file, schema and model; each is compared."""

    def change(files: dict) -> None:
        manifest = json.loads(files[MESH_MANIFEST])
        manifest["source"][field] = value
        files[MESH_MANIFEST] = canonical_json(manifest)

    refusal = repacked(models["usual"], tmp_path, change).refusal()
    assert [(item["path"], item["code"]) for item in refusal.problems] == [
        (MESH_MANIFEST, "inconsistent_records")
    ]
    assert f"source.{field}" in refusal.problems[0]["message"]


def test_a_mesh_with_the_surfaces_of_two_terminals_exchanged_is_refused(tmp_path):
    """It has as many nodes and elements and every group; the charge of one terminal would be the other's."""
    package = packed(simulation("Electrostatic", tmp_path / "sim"), tmp_path / "a.gz")
    rows = json.loads(files_of(package)[CONFIG])["Boundaries"]["Terminal"]
    pad, plane = (str(row["Attributes"][0]).encode() for row in rows)

    def exchange(files: dict) -> None:
        other = {pad: plane, plane: pad}
        files[MESH] = re.sub(
            rb"(?m)^([0-9]+ 2 2 )([0-9]+)(?= )",
            lambda row: row[1] + other.get(row[2], row[2]),
            files[MESH],
        )

    problems = repacked(package, tmp_path, exchange).refusal().problems
    assert [(item["path"], item["code"]) for item in problems] == [
        (MESH_MANIFEST, "inconsistent_records")
    ]
    assert "its physical group" in problems[0]["message"]


@pytest.mark.parametrize(
    "change",
    [
        lambda region, _group: region.update(element_count=region["element_count"] + 1),
        lambda region, _group: region.update(name="another"),
        lambda region, _group: region.update(attribute=99),
        lambda _region, group: group.update(tags=[*group["tags"], 99]),
    ],
)
def test_a_manifest_that_states_another_group_than_the_mesh_has_is_refused(
    models, tmp_path, change
):
    """Each group is compared by its attribute, name, elements and geometry entities."""

    def change_a_group(manifest: dict) -> None:
        region = manifest["meshing"]["statistics"]["physical_regions"][0]
        key = region["dimension"], region["attribute"]
        (group,) = [
            group
            for group in manifest["groups"]
            if (group["dimension"], group["attributes"][0]) == key
        ]
        change(region, group)

    changed = change_json(MESH_MANIFEST, change_a_group)
    problems = repacked(models["usual"], tmp_path, changed).problems()
    assert (MESH_MANIFEST, "inconsistent_records") in problems


def state(*steps, value):
    """The change that puts ``value`` at the place ``steps`` leads to in a record, or drops what is there (None)."""

    def change(record: dict) -> None:
        *way, last = steps
        for step in way:
            record = record[step]
        if value is None:
            del record[last]
        else:
            assert record[last] != value
            record[last] = value

    return change


STATISTICS = ("meshing", "statistics")
CHORDS = "corner_chord_edge_lengths"


@pytest.mark.parametrize(
    "change",
    [
        state(*STATISTICS, "node_count", value=7),
        state(*STATISTICS, "element_count", value=7),
        *(
            state(*STATISTICS, "tetrahedral_topology", field, value=7)
            for field in ("vertices", "edges", "faces", "tetrahedra")
        ),
        state(*STATISTICS, "element_types", 1, "count", value=7),
        state(*STATISTICS, "element_types", 1, "name", value="Hexahedron 8"),
        state(*STATISTICS, CHORDS, "maximum", value=0.5),
        state(*STATISTICS, "physical_regions", 0, "element_types", "2", value=7),
        state(*STATISTICS, "physical_regions", 0, CHORDS, "mean", value=0.5),
        state(*STATISTICS, "physical_regions", 0, CHORDS, value=None),
        # A report would show the group twice.
        lambda manifest: manifest["meshing"]["statistics"]["physical_regions"].append(
            manifest["meshing"]["statistics"]["physical_regions"][0]
        ),
        # The mesh before its order was raised has the same corners and tetrahedra, and the order it was raised to.
        state("meshing", "linear_mesh", "tetrahedra", value=7),
        state("meshing", "linear_mesh", "nodes", value=7),
        state("meshing", "linear_mesh", "geometry_order", value=2),
        state("meshing", "mesher", "geometry_order", value=2),
        # A report needs these, and the result would be read after the solve only.
        *(
            state("meshing", field, value=None)
            for field in (
                "recipe",
                "mesher",
                "budgets",
                "threshold",
                "quality_measure",
                "stop",
                "rounds",
                "linear_mesh",
                "gmsh_version",
            )
        ),
        state("meshing", "linear_mesh", "min_quality", value=None),
    ],
)
def test_a_manifest_a_report_would_show_another_mesh_from_is_refused(
    models, tmp_path, change
):
    """A result shows these numbers and estimates its unknowns from them, and no longer has Gmsh to count again."""
    package = repacked(models["usual"], tmp_path, change_json(MESH_MANIFEST, change))
    assert package.problems() == [(MESH_MANIFEST, "inconsistent_records")]


@pytest.mark.parametrize(
    ("path", "change"),
    [
        # What reuse_mesh() makes the paths of the new run from: without them it fails, with others it points away.
        *(
            (PROVENANCE, state(field, value=value))
            for field in ("stack_path", "xao_path")
            for value in (None, "geometry/another.file")
        ),
        *(
            (MESH_MANIFEST, state("meshing", "quality_report", "path", value=value))
            for value in (None, "mesh/notes.json")
        ),
        # What the sidecar gives of the manifest.
        (MESH_MANIFEST, state("mesh_file", value="another.msh")),
        (MESH_MANIFEST, state("curved_wall_faces", value=7)),
        (MESH_MANIFEST, state("arrangement", value={})),
        (MESH_MANIFEST, state("insets", 0, "margins_um", value=[0.5, 2.0])),
        (MESH_MANIFEST, state("groups", 0, "adjacent_volumes", value=None)),
        (MESH_MANIFEST, state("route_policy", "conductor_sheets", value=True)),
    ],
)
def test_a_record_the_sidecar_does_not_give_is_refused(models, tmp_path, path, change):
    """These are written again from the sidecar and compared, whether or not a check reads the field."""
    package = repacked(models["usual"], tmp_path, change_json(path, change))
    assert (path, "inconsistent_records") in package.problems()


# ---- Ports ------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def with_a_port(tmp_path_factory):
    """A package of each problem with a port, from a sheet along x."""
    root = tmp_path_factory.mktemp("ports")
    return {
        problem: packed(simulation(problem, root / problem), root / f"{problem}.tar.gz")
        for problem in ("Eigenmode", "Driven")
    }


def pointed(direction: list[float], row: int = 0):
    """The change that gives the port of ``row`` ``direction`` in the config and in the record of the ports."""

    def change(files: dict) -> None:
        for path, change_record in (
            (
                CONFIG,
                state("Boundaries", "LumpedPort", row, "Direction", value=direction),
            ),
            (PORT_INFORMATION, state("ports", row, "direction", value=direction)),
        ):
            change_json(path, change_record)(files)

    return change


@pytest.mark.parametrize("problem", ["Eigenmode", "Driven"])
@pytest.mark.parametrize(
    "direction", [[0.0, 1.0, 0.0], [0.6, 0.8, 0.0], [2.0, 0.0, 0.0], [0, 0, 1]]
)
def test_a_port_that_points_away_from_its_sheet_is_refused(
    with_a_port, tmp_path, problem, direction
):
    """Palace takes a port across the sheet and solves another circuit, so two records that agree are not enough."""
    package = repacked(with_a_port[problem], tmp_path, pointed(direction))
    refusal = package.refusal()
    assert {(item["path"], item["code"]) for item in refusal.problems} == {
        (CONFIG, "inconsistent_records"),
        (PORT_INFORMATION, "inconsistent_records"),
    }
    assert "LumpedPort[0].Direction" in refusal.problems[0]["message"]


def reversed_row(row: int):
    """The change that turns the port of ``row`` around in the config and in the record of the ports."""

    def change(files: dict) -> None:
        way = json.loads(files[PORT_INFORMATION])["ports"][row]["direction"]
        pointed([0.0 - value for value in way], row)(files)

    return change


@pytest.fixture(scope="module")
def port_and_load(tmp_path_factory):
    """A Driven package of an excited port, the first row, and of a lumped element, the second."""
    root = tmp_path_factory.mktemp("port_and_load")
    model = MODELS["Driven"]["a port and a load"]
    sim = meshed("Driven", "B", model, root)
    sim.write_config()
    return packed(sim, root / "package.tar.gz")


def test_an_excited_port_may_point_either_way_along_its_sheet(port_and_load, tmp_path):
    """Driven points it from its signal conductor to its reference, which only the config says."""
    package = repacked(port_and_load, tmp_path, reversed_row(0))
    assert package.check().problem == "Driven"


@pytest.mark.parametrize("problem", ["Eigenmode", "Driven"])
def test_a_port_that_is_not_excited_points_as_its_sheet_was_drawn(
    with_a_port, port_and_load, tmp_path, problem
):
    """No simulation turns a lumped element around, so the records are not the ones it writes."""
    package, row = (
        (with_a_port[problem], 0) if problem == "Eigenmode" else (port_and_load, 1)
    )
    changed = repacked(package, tmp_path, reversed_row(row))
    assert (CONFIG, "inconsistent_records") in changed.problems()


@pytest.mark.parametrize("problem", ["Eigenmode", "Driven"])
@pytest.mark.parametrize(
    ("path", "change"),
    [
        (PORT_INFORMATION, state("ports", 0, "name", value="P2")),
        (PORT_INFORMATION, state("ports", 0, "source_layer", value="1/0")),
        (PORT_INFORMATION, state("ports", 0, "direction", value=[0.0, 1.0, 0.0])),
        (PORT_INFORMATION, state("ports", value=[])),
        *(
            (
                INDEX_MAP,
                lambda index_map, field=field: next(
                    entry
                    for entry in index_map["entries"]
                    if entry["section"] == "Boundaries.LumpedPort"
                )["metadata"].update({field: "another"}),
            )
            for field in ("port_sheet_id", "host_entity_ids", "host_volumes")
        ),
    ],
)
def test_a_record_of_another_port_is_refused(
    with_a_port, tmp_path, problem, path, change
):
    """The result names the port and its conductors from these records."""
    package = repacked(with_a_port[problem], tmp_path, change_json(path, change))
    assert (path, "inconsistent_records") in package.problems()


@pytest.mark.parametrize("problem", ["Electrostatic", "Eigenmode", "Driven"])
def test_an_index_map_without_entries_is_a_problem_and_no_crash(tmp_path, problem):
    """Every comparison looks its fields up itself, so a missing one is noted as any other problem."""
    package = packed(simulation(problem, tmp_path / "sim"), tmp_path / "a.gz")
    changed = change_json(INDEX_MAP, lambda index_map: index_map.pop("entries"))
    problems = repacked(package, tmp_path, changed).problems()
    assert (INDEX_MAP, "inconsistent_records") in problems
