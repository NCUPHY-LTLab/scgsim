"""A package is refused when any one value of any of its records is another one, or a record has another field.

The check writes the records again and compares them whole.  Here each value of each record is changed by itself, so a
field that a new version adds and the check leaves out fails this test.  What the check cannot know is stated: it
follows from no other file, and only the input id tells that it is the expected one.  ``config.json`` has the same
test in ``test_palace_input_package_settings``, and the mesh manifest holds the SHA-256 of the geometry sidecar.  Of
a Surface-EPR correction, ``test_palace_input_package_pairing`` says what is compared.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from fnmatch import fnmatchcase
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from palace_input_package_support import (
    PROBLEMS,
    Packed,
    change_json,
    files_of,
    packed,
    repacked,
    simulation,
)
from test_palace_input_package_settings import accepts, at, every_setting
from test_palace_reuse_mesh import returned_run, reused_package

from scgsim.contracts.palace_run_folder import (
    CONVERGENCE_PLAN,
    INDEX_MAP,
    MATERIAL_RESOLUTION,
    MESH_MANIFEST,
    NUMERICAL_CONTROLS,
    PORT_INFORMATION,
    REUSED_MESH_RECORD,
    route_provenance,
)
from scgsim.palace import ModeFrequency, SMatrix, SurfaceEpr
from scgsim.palace.input_package.contents import is_sha256

PROVENANCE = route_provenance("B")
CRITERIA = {
    "Electrostatic": SurfaceEpr("MA").within(percent=1),
    "Eigenmode": ModeFrequency().within(percent=1),
    "Driven": SMatrix().within(delta_s=0.02),
}
RECORDS = {
    INDEX_MAP,
    MATERIAL_RESOLUTION,
    MESH_MANIFEST,
    NUMERICAL_CONTROLS,
    PORT_INFORMATION,
    PROVENANCE,
}
"""The records of every package; one that belongs to a feature has a package of its own below."""
STATED_ONCE = {
    # What the geometry was built from, and how Gmsh made the mesh: the mesh does not tell.
    MESH_MANIFEST: (
        "build_input.stack_sha256",
        "meshing.budgets.*",
        "meshing.gmsh_version",
        "meshing.linear_mesh.bad_before_moves",
        "meshing.linear_mesh.min_gamma",
        "meshing.linear_mesh.min_quality",
        "meshing.linear_mesh.moved_nodes",
        "meshing.linear_mesh.sized_curves",
        "meshing.mesher.algorithm_2d",
        "meshing.mesher.high_order_optimize",
        "meshing.quality_report.sha256",
        "meshing.recipe.*",
        "meshing.repair.*",
        "meshing.threshold",
    ),
    PROVENANCE: ("scgsim_version",),
    # The returned run the mesh was copied from, which is not in the package.
    REUSED_MESH_RECORD: (
        "changed_values.*.from",
        "source.handoff_id",
        "source.palace.*",
    ),
}
"""Some of them bound each other: ``test_palace_input_package_related_values`` has those."""


def values(record: Any, place: tuple = ()) -> Iterator[tuple]:
    """The place of each value in ``record``."""
    if isinstance(record, dict | list) and record:
        steps = record if isinstance(record, dict) else range(len(record))
        for step in steps:
            yield from values(record[step], (*place, step))
    else:
        yield place


def name_of(place: tuple) -> str:
    """The name the values at ``place`` share: the number of a row is no part of it."""
    return ".".join("*" if isinstance(step, int) else step for step in place)


def another(value: object) -> object:
    """A value of the same kind."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return 0.9 * value or 1.0
    if is_sha256(value):
        return value[::-1]
    return f"{value}x" if isinstance(value, str) else "x"


def with_another(package: Packed, directory, path: str, place: tuple) -> Packed:
    """``package`` with the value at ``place`` of the record at ``path`` changed."""

    def change(record: Any) -> None:
        inside = at(record, place[:-1])
        inside[place[-1]] = another(inside[place[-1]])

    return repacked(package, directory, change_json(path, change))


def declared(problem: str, directory: Path) -> Packed:
    """A package of ``problem`` with a declared convergence, which has a record of its own."""
    sim = simulation(problem, directory / "model")
    sim.set_numerical(amr_max_passes=3, amr_update_fraction=0.7)
    sim.set_convergence(CRITERIA[problem])
    sim.write_config()
    return packed(sim, directory / "input.tar.gz")


def reused(directory: Path) -> Packed:
    """A package that solves the mesh of a returned run's second pass again with another inductance."""
    with pytest.MonkeyPatch.context() as patch:
        returned = returned_run(patch, directory)
        return reused_package(returned, patch, directory)


PACKAGES = {
    **{problem: (partial(every_setting, problem), RECORDS) for problem in PROBLEMS},
    **{
        f"{problem}, a convergence": (partial(declared, problem), {CONVERGENCE_PLAN})
        for problem in PROBLEMS
    },
    # The mesh manifest beside it is of the mesh before, of which no result shows a number.
    "a reused mesh": (reused, {REUSED_MESH_RECORD}),
}
"""How each package is written, and the records of it whose values are changed."""


@pytest.mark.parametrize("name", PACKAGES)
def test_no_other_value_is_accepted_than_the_stated_ones(tmp_path, name):
    """One value of each name is changed, in the last row that has it."""
    write, records = PACKAGES[name]
    package = write(tmp_path)
    files = files_of(package)
    for path in sorted(files.keys() & records):
        last = {name_of(place): place for place in values(json.loads(files[path]))}
        stated_once = {
            name
            for name in last
            if any(fnmatchcase(name, known) for known in STATED_ONCE.get(path, ()))
        }
        accepted = {
            name
            for name, place in last.items()
            if accepts(with_another(package, tmp_path, path, place))
        }
        assert accepted == stated_once, path


def objects(record: Any, place: tuple = ()) -> Iterator[tuple]:
    """The place of each object in ``record``, itself included."""
    if isinstance(record, dict):
        yield place
    if isinstance(record, dict | list):
        steps = record if isinstance(record, dict) else range(len(record))
        for step in steps:
            yield from objects(record[step], (*place, step))


@pytest.mark.parametrize("name", PACKAGES)
def test_a_field_scgsim_does_not_write_is_refused(tmp_path, name):
    """Nothing reads such a field, so it could carry anything, such as a folder of the computer it was written on.

    Only the parameters of a recipe have names the check cannot know: a sizing recipe can be the user's own.
    """
    write, records = PACKAGES[name]
    package = write(tmp_path)
    files = files_of(package)
    # The check does not count the mesh again that the manifest of a reused one describes.
    for path in sorted(files.keys() & {*records, MESH_MANIFEST}):
        last = {name_of(place): place for place in objects(json.loads(files[path]))}
        accepted = {
            found
            for found, place in last.items()
            if accepts(
                repacked(
                    package,
                    tmp_path,
                    change_json(
                        path,
                        lambda record, place=place: (
                            at(record, place) if place else record
                        ).update(note="text"),
                    ),
                )
            )
        }
        free = {"meshing.recipe.parameters"} if path == MESH_MANIFEST else set()
        assert accepted == free, path
