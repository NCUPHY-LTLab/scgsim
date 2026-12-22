"""The mesh, its manifest, the geometry sidecar and the index map of a package must come from one model.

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

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    INDEX_MAP,
    MATERIAL_RESOLUTION,
    MESH,
    MESH_MANIFEST,
    canonical_json,
)

SIDECAR = "geometry/semantic_geometry_route_b.sidecar.json"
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
    assert problems == [(MESH_MANIFEST, "inconsistent_records")]


@pytest.mark.parametrize("problem", ["Electrostatic", "Eigenmode", "Driven"])
def test_an_index_map_without_entries_is_a_problem_and_no_crash(tmp_path, problem):
    """Every comparison looks its fields up itself, so a missing one is noted as any other problem."""
    package = packed(simulation(problem, tmp_path / "sim"), tmp_path / "a.gz")
    changed = change_json(INDEX_MAP, lambda index_map: index_map.pop("entries"))
    problems = repacked(package, tmp_path, changed).problems()
    assert (INDEX_MAP, "inconsistent_records") in problems
