"""A package is refused when any one value of any of its records is another one.

The check writes the records again and compares them whole.  Here each value of each record is changed by itself, so a
field that a new version adds and the check leaves out fails this test.  What the check cannot know is stated: it
follows from no other file, and only the input id tells that it is the expected one.  ``config.json`` has the same
test in ``test_palace_input_package_settings``, and the mesh manifest holds the SHA-256 of the geometry sidecar.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from fnmatch import fnmatchcase
from typing import Any

import pytest
from palace_input_package_support import (
    PROBLEMS,
    Packed,
    change_json,
    files_of,
    repacked,
)
from test_palace_input_package_settings import accepts, at, every_setting

from scgsim.contracts.palace_run_folder import (
    INDEX_MAP,
    MATERIAL_RESOLUTION,
    MESH_MANIFEST,
    NUMERICAL_CONTROLS,
    PORT_INFORMATION,
    route_provenance,
)

PROVENANCE = route_provenance("B")
RECORDS = {
    INDEX_MAP,
    MATERIAL_RESOLUTION,
    MESH_MANIFEST,
    NUMERICAL_CONTROLS,
    PORT_INFORMATION,
    PROVENANCE,
}
STATED_ONCE = {
    # What the geometry was built from, and how Gmsh made the mesh: the mesh does not tell.
    MESH_MANIFEST: (
        "build_input.*",
        "meshing.budgets.*",
        "meshing.gmsh_version",
        "meshing.linear_mesh.*",
        "meshing.mesher.algorithm_?d",
        "meshing.mesher.high_order_optimize",
        "meshing.quality_measure",
        "meshing.quality_report.sha256",
        "meshing.recipe.*",
        "meshing.repair.*",
        "meshing.rounds",
        "meshing.stop",
        "meshing.threshold",
    ),
    # The choices of set_surface_epr that change no number of the calculation.
    INDEX_MAP: (
        "entries.*.epr_spec.preset",
        "entries.*.epr_spec.required",
        "entries.*.epr_spec.source",
    ),
    PROVENANCE: ("component_top_cell", "scgsim_version"),
}
OF_THE_MESH = {
    f"meshing.linear_mesh.{field}"
    for field in ("geometry_order", "nodes", "tetrahedra")
}
"""The values of ``linear_mesh`` that the mesh does tell."""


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
    if isinstance(value, int | float):
        return value + 1
    return f"{value}x" if isinstance(value, str) else "x"


def with_another(package: Packed, directory, path: str, place: tuple) -> Packed:
    """``package`` with the value at ``place`` of the record at ``path`` changed."""

    def change(record: Any) -> None:
        inside = at(record, place[:-1])
        inside[place[-1]] = another(inside[place[-1]])

    return repacked(package, directory, change_json(path, change))


@pytest.mark.parametrize("problem", PROBLEMS)
def test_every_other_value_of_a_record_is_refused(tmp_path, problem):
    """One value of each name is changed, in the last row that has it."""
    package = every_setting(problem, tmp_path / "package")
    files = files_of(package)
    unknown = []
    for path in sorted(files.keys() & RECORDS):
        last = {name_of(place): place for place in values(json.loads(files[path]))}
        for name, place in last.items():
            stated_once = name not in OF_THE_MESH and any(
                fnmatchcase(name, known) for known in STATED_ONCE.get(path, ())
            )
            if not stated_once and accepts(
                with_another(package, tmp_path, path, place)
            ):
                unknown.append(f"{path} {name}")
    assert not unknown
