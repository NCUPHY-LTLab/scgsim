"""A config names only physical groups of the mesh, in the dimension its section needs (needs Gmsh for the real mesh)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from palace_convergence_support import electrostatic

from scgsim.palace.config.mesh_attributes import require_attributes_in_mesh

VOLUME_ATTRIBUTE = 1
SURFACE_ATTRIBUTE = 2


def mesh_manifest_of_a_real_mesh(directory: Path) -> dict:
    """The mesh manifest fragment of a real Gmsh box: tetrahedra in group 1 (3D), its faces in group 2 (2D).

    The groups are read back from the written ``palace.msh``, as ``mesh()`` records them.
    """
    import gmsh  # noqa: PLC0415 -- Gmsh is optional and loaded only where a native mesh is built.

    gmsh.initialize(["-noenv"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        box = gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
        gmsh.model.occ.synchronize()
        faces = [tag for _, tag in gmsh.model.getBoundary([(3, box)], oriented=False)]
        gmsh.model.addPhysicalGroup(3, [box], tag=VOLUME_ATTRIBUTE, name="vacuum")
        gmsh.model.addPhysicalGroup(2, faces, tag=SURFACE_ATTRIBUTE, name="EXT")
        gmsh.model.mesh.generate(3)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.write(str(directory / "palace.msh"))
        gmsh.clear()
        gmsh.open(str(directory / "palace.msh"))
        regions = [
            {"dimension": dim, "attribute": tag}
            for dim, tag in gmsh.model.getPhysicalGroups()
        ]
    finally:
        gmsh.finalize()
    return {"meshing": {"statistics": {"physical_regions": regions}}}


@pytest.fixture(scope="module")
def manifest(tmp_path_factory):
    """The mesh manifest fragment of one real Gmsh mesh."""
    return mesh_manifest_of_a_real_mesh(tmp_path_factory.mktemp("box"))


def config_of(*, domain: list[int], boundary: list[int]) -> dict:
    """The sections of a config that carry ``Attributes``, with ``domain`` in the domains and ``boundary`` in the boundaries."""
    return {
        "Domains": {
            "Materials": [{"Attributes": domain}],
            "Postprocessing": {"Energy": [{"Index": 1, "Attributes": domain}]},
        },
        "Boundaries": {"PEC": {"Attributes": boundary}},
    }


def test_a_config_naming_the_groups_of_the_mesh_is_accepted(manifest):
    """A 3D group in the domains and a 2D group in the boundaries pass."""
    require_attributes_in_mesh(
        config_of(domain=[VOLUME_ATTRIBUTE], boundary=[SURFACE_ATTRIBUTE]), manifest
    )


def test_an_attribute_the_mesh_lacks_is_refused(manifest):
    """An attribute that is no physical group of the mesh is refused, with the row that names it."""
    with pytest.raises(ValueError, match=r"attribute 9 at Boundaries\.PEC"):
        require_attributes_in_mesh(
            config_of(domain=[VOLUME_ATTRIBUTE], boundary=[SURFACE_ATTRIBUTE, 9]),
            manifest,
        )


def test_a_surface_group_named_as_a_volume_is_refused(manifest):
    """A 2D group named by a domain row is refused: the wrong dimension."""
    with pytest.raises(ValueError, match=r"not a 3D physical group.*dimension \[2\]"):
        require_attributes_in_mesh(
            config_of(domain=[SURFACE_ATTRIBUTE], boundary=[SURFACE_ATTRIBUTE]),
            manifest,
        )


def test_a_volume_group_named_as_a_boundary_is_refused(manifest):
    """A 3D group named by a boundary row is refused: the wrong dimension."""
    with pytest.raises(ValueError, match=r"not a 2D physical group.*dimension \[3\]"):
        require_attributes_in_mesh(
            config_of(domain=[VOLUME_ATTRIBUTE], boundary=[VOLUME_ATTRIBUTE]), manifest
        )


def test_a_manifest_without_the_groups_of_the_mesh_is_refused():
    """A manifest that records no physical groups cannot confirm a config, so it is refused."""
    with pytest.raises(ValueError, match="records no physical groups"):
        require_attributes_in_mesh(
            config_of(domain=[1], boundary=[2]), {"meshing": {"statistics": {}}}
        )


@pytest.mark.parametrize("dimension", [3, 2])
def test_write_config_refuses_a_group_the_mesh_lost_and_writes_nothing(
    tmp_path, dimension
):
    """The config of a real build, against a mesh manifest that lacks the groups of one dimension: nothing is written."""
    sim = electrostatic(tmp_path)
    manifest_path = sim._mesh_result.mesh_manifest_path  # noqa: SLF001
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    regions = manifest["meshing"]["statistics"]["physical_regions"]
    regions[:] = [r for r in regions if r["dimension"] != dimension]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    config_path = sim._mesh_result.output_dir / "config.json"  # noqa: SLF001
    with pytest.raises(ValueError, match=rf"not a {dimension}D physical group"):
        sim.write_config()
    assert not config_path.exists()
