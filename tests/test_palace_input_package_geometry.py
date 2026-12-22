"""The geometry sidecar, the mesh manifest and the index map of a package must come from one model.

Each package here is written by a simulation and passes the check.  Then one takes records of another, each of
which is valid on its own, and the mesh manifest names the sidecar it is given with, so only a comparison of their
content can refuse the pair.
"""

from __future__ import annotations

import hashlib
import json

import palace_convergence_support
import pytest
from palace_input_package_support import files_of, packed, repacked, simulation

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    INDEX_MAP,
    MATERIAL_RESOLUTION,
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
