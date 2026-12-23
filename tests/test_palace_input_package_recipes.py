"""A mesh of a recipe of the user's own travels in a package as one of SCGSim's recipes does.

``mesh()`` takes any object with a name, a version and sizes.  Such a recipe is often derived from one of SCGSim's,
and then has what that one has unless it states its own.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

import pytest
from palace_input_package_support import change_json, files_of, packed, repacked
from test_palace_input_package_variants import Model, meshed

from scgsim.contracts.palace_run_folder import MESH_MANIFEST
from scgsim.meshing import (
    FeatureRecipe,
    GlobalSizeRecipe,
    GmshDefaultRecipe,
    SizingRecipe,
)
from scgsim.meshing.sizing import SizeRequests
from scgsim.palace import EigenmodeSim, InputPackageError


@dataclass(frozen=True)
class NamedSizes(GlobalSizeRecipe):
    """The sizes of a recipe of SCGSim's under a name of its own, with one more parameter."""

    name: ClassVar[str] = "named-sizes"

    chip: int = 3


@dataclass(frozen=True)
class ChangedSizes(FeatureRecipe):
    """Other rules under the name of a recipe of SCGSim's, so with a version of its own."""

    version: ClassVar[str] = "changed-sizes/1"

    regions: tuple[str, ...] = ("chip/pad", "chip/gap")
    note: str | None = None


@dataclass(frozen=True)
class NamedReport(GmshDefaultRecipe):
    """A recipe that only reports the quality, as the one it is derived from does."""

    name: ClassVar[str] = "named-report"

    chip: int = 3


@dataclass(frozen=True)
class OwnReport(GmshDefaultRecipe):
    """One that also has other rules, so a version of its own."""

    name: ClassVar[str] = "own-report"
    version: ClassVar[str] = "own-report/1"


@dataclass(frozen=True)
class RepairedSizes(GlobalSizeRecipe):
    """Sizes whose mesh is repaired, with the name or the version of the recipe that only reports."""

    name: ClassVar[str] = GmshDefaultRecipe.name
    version: ClassVar[str] = "repaired-sizes/1"


@dataclass(frozen=True)
class RenamedRepairedSizes(GlobalSizeRecipe):
    """The same with the other one of the two."""

    name: ClassVar[str] = "repaired-sizes"
    version: ClassVar[str] = GmshDefaultRecipe.version


class PlainSizes:
    """No dataclass, so the record has no parameter of it."""

    name = "plain-sizes"
    version = "plain-sizes/1"

    def size_requests(self, features: Any, bounding_box: Any) -> SizeRequests:
        """One size everywhere."""
        return SizeRequests(5.0, 1.0, MappingProxyType({}))


@dataclass(frozen=True)
class UnnamedSizes(GlobalSizeRecipe):
    """One more parameter, and still the name and the version of the recipe of SCGSim's."""

    chip: int = 3


def with_recipe(
    directory: Path, recipe: SizingRecipe, threshold: float
) -> EigenmodeSim:
    """A simulation meshed with the ``recipe``, its config written."""
    model = Model(mesh={"recipe": recipe, "quality_threshold": threshold})
    sim = meshed("Eigenmode", "B", model, directory)
    sim.write_config()
    return sim


@pytest.mark.parametrize(
    ("recipe", "threshold", "stop"),
    [
        (NamedSizes(5.0), 0.01, "clean"),
        (ChangedSizes(), 0.01, "clean"),
        (PlainSizes(), 0.01, "clean"),
        (NamedReport(), 0.01, "clean"),
        (NamedReport(), 0.3, "report_only"),
        (OwnReport(), 0.3, "report_only"),
    ],
    ids=lambda value: getattr(value, "name", None),
)
def test_a_mesh_of_a_recipe_of_the_users_own_is_accepted(
    tmp_path, recipe, threshold, stop
):
    """The writer and the reader take it, and the record has the name, the version and the parameters."""
    sim = with_recipe(tmp_path / "model", recipe, threshold)
    package = packed(sim, tmp_path / "input.tar.gz")
    package.check()
    meshing = json.loads(files_of(package)[MESH_MANIFEST])["meshing"]
    assert (meshing["stop"], meshing["recipe"]["name"]) == (stop, recipe.name)


@pytest.mark.parametrize("recipe", [NamedReport(), OwnReport()], ids=lambda r: r.name)
def test_a_recipe_that_only_reports_repairs_nothing_under_another_name(
    tmp_path, recipe
):
    """``mesh()`` neither refines the mesh of a recipe derived from ``GmshDefaultRecipe`` nor moves a node of it."""
    sim = with_recipe(tmp_path / "model", recipe, 0.3)
    package = packed(sim, tmp_path / "input.tar.gz")

    def moved(manifest: Any) -> None:
        linear = manifest["meshing"]["linear_mesh"]
        linear.update(moved_nodes=1, bad_before_moves=linear["bad_count"] + 1)

    def refined(manifest: Any) -> None:
        manifest["meshing"]["rounds"] = 1
        manifest["meshing"]["linear_mesh"].update(
            local_sizes=4, smallest_local_size_um=0.5
        )

    def called_clean(manifest: Any) -> None:
        manifest["meshing"]["stop"] = "clean"

    for change in (moved, refined, called_clean):
        changed = repacked(package, tmp_path, change_json(MESH_MANIFEST, change))
        assert changed.problems() == [(MESH_MANIFEST, "inconsistent_records")]


@pytest.mark.parametrize("recipe", [RepairedSizes(5.0), RenamedRepairedSizes(5.0)])
def test_a_repaired_mesh_can_have_half_the_identity_of_the_recipe_that_only_reports(
    tmp_path, recipe
):
    """``mesh()`` repairs the mesh of a recipe by what it is derived from, whatever it is called."""
    sim = with_recipe(tmp_path / "model", recipe, 0.3)
    package = packed(sim, tmp_path / "input.tar.gz")
    package.check()
    meshing = json.loads(files_of(package)[MESH_MANIFEST])["meshing"]
    assert meshing["stop"] == "clean"
    assert meshing["rounds"] > 0 or meshing["linear_mesh"]["moved_nodes"] > 0


def test_the_parameters_are_a_table(tmp_path):
    """Also those of a recipe that has none, or whose names SCGSim cannot know."""
    sim = with_recipe(tmp_path / "model", PlainSizes(), 0.01)
    package = packed(sim, tmp_path / "input.tar.gz")
    for parameters in (3.0, "sizes", [], None):

        def change(manifest: Any, parameters: object = parameters) -> None:
            manifest["meshing"]["recipe"]["parameters"] = parameters

        changed = repacked(package, tmp_path, change_json(MESH_MANIFEST, change))
        assert changed.problems() == [(MESH_MANIFEST, "inconsistent_records")]


def test_other_parameters_need_a_name_or_a_version_of_their_own(tmp_path):
    """Whoever reads the record would take the mesh for one of the recipe of SCGSim's."""
    sim = with_recipe(tmp_path / "model", UnnamedSizes(5.0), 0.01)
    with pytest.raises(InputPackageError, match="a name or a version of its own"):
        sim.write_input_package(tmp_path / "input.tar.gz")
    assert not (tmp_path / "input.tar.gz").exists()
