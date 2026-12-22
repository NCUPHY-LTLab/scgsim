"""Whether the ``meshing`` block of a mesh manifest is one ``mesh()`` writes of a mesh it delivers.

The block tells how the mesh was made, and most of that is stated nowhere else: the recipe, the budgets, the worst
element.  What of it follows from the mesh is compared with the mesh (``mesh_records``).  Here the rest is held to
what the meshing module can record: every field it has and no other, and an outcome the settings allow.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import fields
from itertools import chain, product
from typing import Any

from scgsim.meshing import GmshDefaultRecipe
from scgsim.meshing.findings import QUALITY_MEASURE
from scgsim.meshing.mesher import MesherOptions
from scgsim.meshing.repair import (
    STOP_CLEAN,
    STOP_REPORT_ONLY,
    Budgets,
    RepairPolicy,
)
from scgsim.meshing.report import MEASURED_ON
from scgsim.palace.mesh.manifest import fallback_text
from scgsim.palace.source.transforms import validate_positive_number
from scgsim.refusal import found_text

from .problems import require_equal

_BLOCK = (
    "budgets",
    "gmsh_version",
    "linear_mesh",
    "mesher",
    "quality_measure",
    "quality_report",
    "recipe",
    "repair",
    "rounds",
    "statistics",
    "stop",
    "threshold",
)
_LINEAR_MESH = (
    "algorithm_3d",
    "bad_before_moves",
    "bad_count",
    "fallback",
    "geometry_order",
    "local_sizes",
    "measured_on",
    "min_gamma",
    "min_quality",
    "moved_nodes",
    "nodes",
    "sized_curves",
    "smallest_local_size_um",
    "tetrahedra",
)
_STATISTICS = (
    "corner_chord_edge_lengths",
    "element_count",
    "element_types",
    "node_count",
    "physical_regions",
    "tetrahedral_topology",
)
_REGION = (
    "attribute",
    "corner_chord_edge_lengths",
    "dimension",
    "element_count",
    "element_types",
    "name",
)
_ELEMENT_TYPE = (
    "code",
    "count",
    "dimension",
    "name",
    "nodes_per_element",
    "order",
    "primary_nodes",
    "reference_coordinates",
)
_LENGTHS = ("count", "interpretation", "maximum", "mean", "minimum", "unit")
_TOPOLOGY = ("edges", "faces", "tetrahedra", "vertices")


def require_meshing_record(meshing: Mapping[str, Any]) -> None:
    """Refuse a ``meshing`` block that ``mesh()`` does not write of a mesh it delivers."""
    require_fields("meshing", meshing, _BLOCK)
    for name, expected in (
        ("recipe", ("name", "parameters", "version")),
        ("repair", _names(RepairPolicy)),
        ("mesher", _names(MesherOptions)),
        ("budgets", _names(Budgets)),
        ("linear_mesh", _LINEAR_MESH),
        ("quality_report", ("path", "sha256")),
    ):
        require_fields(f"meshing.{name}", meshing[name], expected)
    order = meshing["mesher"]["geometry_order"]
    _require_statistics_fields(meshing["statistics"], order)
    _require_linear_mesh(meshing)
    _require_outcome(meshing)
    _require_numbers(meshing)


def require_fields(
    what: str, record: Mapping[str, Any], expected: Iterable[str]
) -> None:
    """Refuse a ``record`` that lacks one of the ``expected`` fields or has another."""
    require_equal(f"the fields of {what}", sorted(record), sorted(expected))


def _names(settings: Any) -> tuple[str, ...]:
    return tuple(field.name for field in fields(settings))


def _require_statistics_fields(statistics: Mapping[str, Any], order: int) -> None:
    """The numbers of ``palace.msh`` are counted again when it is in the package; their fields are the same always."""
    what = "meshing.statistics"
    require_fields(what, statistics, _STATISTICS)
    require_fields(
        f"{what}.tetrahedral_topology", statistics["tetrahedral_topology"], _TOPOLOGY
    )
    dimensions = sorted(kind["dimension"] for kind in statistics["element_types"])
    require_equal(f"{what}.element_types.dimension", dimensions, [2, 3])
    for kind in statistics["element_types"]:
        require_fields(f"{what}.element_types", kind, _ELEMENT_TYPE)
        require_equal(f"{what}.element_types.order", kind["order"], order)
        _require_reference_points(kind)
    codes = {
        (kind["dimension"], str(kind["code"])) for kind in statistics["element_types"]
    }
    for region in statistics["physical_regions"]:
        require_fields(f"{what}.physical_regions", region, _REGION)
        types = region["element_types"]
        require_equal(
            f"{what}.physical_regions.element_types",
            [
                sorted({(region["dimension"], code) for code in types} - codes),
                sum(types.values()),
            ],
            [[], region["element_count"]],
        )
    for record in (statistics, *statistics["physical_regions"]):
        lengths = record["corner_chord_edge_lengths"]
        require_fields(f"{what}.corner_chord_edge_lengths", lengths, _LENGTHS)


def _require_reference_points(kind: Mapping[str, Any]) -> None:
    """The nodes of the element Gmsh numbers its elements by: the corners, then the others, at equal steps.

    A view of the fields puts the nodes of a curved element in place with them.
    """
    dimension, order = kind["dimension"], kind["order"]
    steps = [order * place for place in kind["reference_coordinates"]]
    points = [
        tuple(steps[start : start + dimension])
        for start in range(0, len(steps), dimension)
    ]
    corners = [(0,) * dimension]
    corners += [
        tuple(order * (axis == step) for axis in range(dimension))
        for step in range(dimension)
    ]
    every = {
        point
        for point in product(range(order + 1), repeat=dimension)
        if sum(point) <= order
    }
    rounded = [tuple(map(round, point)) for point in points]
    exact = all(
        math.isclose(step, whole, abs_tol=1e-9)
        for step, whole in zip(chain(*points), chain(*rounded), strict=True)
    )
    if not (
        exact
        and rounded[: len(corners)] == corners
        and len(rounded) == len(every)
        and set(rounded) == every
    ):
        raise ValueError(
            f"meshing.statistics.element_types.reference_coordinates: not the nodes of a {kind['name']!r}"
        )


def _require_linear_mesh(meshing: Mapping[str, Any]) -> None:
    """The mesh before its order was raised has the same corners and tetrahedra."""
    stated, counted = (
        meshing["linear_mesh"],
        meshing["statistics"]["tetrahedral_topology"],
    )
    for field, expected in (
        ("nodes", counted["vertices"]),
        ("tetrahedra", counted["tetrahedra"]),
        ("geometry_order", meshing["mesher"]["geometry_order"]),
    ):
        require_equal(f"meshing.linear_mesh.{field}", stated[field], expected)


def _require_outcome(meshing: Mapping[str, Any]) -> None:
    """The mesh is one ``mesh()`` delivers: every element reaches the threshold, unless the recipe only reports.

    ``GmshDefaultRecipe`` is the one that only reports the quality: it meshes once and has elements below.
    """
    stated, recipe = meshing["linear_mesh"], meshing["recipe"]
    reports_only = recipe["name"] == GmshDefaultRecipe.name
    clean = stated["min_quality"] >= meshing["threshold"]
    if not (clean or reports_only):
        found = found_text(stated["min_quality"], f"at least {meshing['threshold']}")
        raise ValueError(f"meshing.linear_mesh.min_quality: {found}")
    asked = meshing["mesher"]["algorithm_3d"]
    fallback = None if stated["algorithm_3d"] == asked else fallback_text(asked)
    refined = meshing["rounds"] != 0
    for field, found, expected in (
        ("quality_measure", meshing["quality_measure"], QUALITY_MEASURE),
        ("linear_mesh.measured_on", stated["measured_on"], MEASURED_ON),
        ("stop", meshing["stop"], STOP_CLEAN if clean else STOP_REPORT_ONLY),
        ("linear_mesh.fallback", stated["fallback"], fallback),
        ("whether linear_mesh.bad_count is 0", stated["bad_count"] == 0, clean),
        ("whether rounds is 0", not refined, reports_only or not refined),
        (
            "whether linear_mesh.local_sizes is 0",
            stated["local_sizes"] == 0,
            not refined,
        ),
        (
            "whether linear_mesh.smallest_local_size_um is null",
            stated["smallest_local_size_um"] is None,
            not refined,
        ),
    ):
        require_equal(f"meshing.{field}", found, expected)


def _require_numbers(meshing: Mapping[str, Any]) -> None:
    """Each count is a whole number within what it counts, and the mesh is within the budgets."""
    stated, budgets = meshing["linear_mesh"], Budgets(**meshing["budgets"])
    tetrahedra = stated["tetrahedra"]
    for field, found, most in (
        ("linear_mesh.sized_curves", stated["sized_curves"], math.inf),
        ("linear_mesh.local_sizes", stated["local_sizes"], math.inf),
        ("rounds", meshing["rounds"], budgets.max_rounds),
        ("linear_mesh.tetrahedra", tetrahedra, budgets.max_tetrahedra),
        ("linear_mesh.bad_count", stated["bad_count"], tetrahedra),
        ("linear_mesh.bad_before_moves", stated["bad_before_moves"], tetrahedra),
        ("linear_mesh.moved_nodes", stated["moved_nodes"], stated["nodes"]),
    ):
        if type(found) is not int or not 0 <= found <= most:
            expected = f"a whole number from 0 to {most}"
            raise ValueError(f"meshing.{field}: {found_text(found, expected)}")
    if (smallest := stated["smallest_local_size_um"]) is not None:
        validate_positive_number(smallest, "linear_mesh.smallest_local_size_um")
    if not isinstance(meshing["gmsh_version"], str):
        found = found_text(meshing["gmsh_version"], "a text")
        raise ValueError(f"meshing.gmsh_version: {found}")
    for field in ("min_quality", "min_gamma"):
        if type(stated[field]) not in (int, float) or not -1 <= stated[field] <= 1:
            found = found_text(stated[field], "a number from -1 to 1")
            raise ValueError(f"meshing.linear_mesh.{field}: {found}")


__all__ = ["require_fields", "require_meshing_record"]
