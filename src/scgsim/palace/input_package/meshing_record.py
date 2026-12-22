"""Whether the ``meshing`` block of a mesh manifest is one ``mesh()`` writes of a mesh it delivers.

The block tells how the mesh was made, and most of that is stated nowhere else: the recipe, the budgets, the worst
element.  What of it follows from the mesh is compared with the mesh (``mesh_records``).  Here the rest is held to
what the meshing module can record: every field it has and no other, and an outcome the settings allow.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, fields
from itertools import chain, product
from numbers import Real
from typing import Any

from scgsim.meshing import (
    FeatureRecipe,
    GlobalSizeRecipe,
    GmshDefaultRecipe,
    UniformBoundaryRecipe,
)
from scgsim.meshing.findings import QUALITY_MEASURE
from scgsim.meshing.mesher import RETRY_WITH, MesherOptions
from scgsim.meshing.repair import (
    STOP_CLEAN,
    STOP_REPORT_ONLY,
    Budgets,
    RepairPolicy,
)
from scgsim.meshing.report import MEASURED_ON, recipe_record
from scgsim.palace.mesh.manifest import fallback_text
from scgsim.palace.source.transforms import validate_positive_number
from scgsim.refusal import found_text

from .contents import is_sha256
from .problems import require_equal

_OWN_RECIPES = {
    (recipe.name, recipe.version): recipe
    for recipe in (
        FeatureRecipe,
        GlobalSizeRecipe,
        GmshDefaultRecipe,
        UniformBoundaryRecipe,
    )
}
"""SCGSim's recipes.

Any other is the user's own, also one that inherits the name or the version of one of these, and has any parameters.
"""
_GMSH_VERSION = re.compile(r"[0-9]+(?:\.[0-9]+)+[\w.+-]*")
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


def require_meshing_record(meshing: Mapping[str, Any], curves: int) -> None:
    """Refuse a ``meshing`` block that ``mesh()`` does not write of a mesh it delivers of a model of so many ``curves``."""
    require_fields("meshing", meshing, _BLOCK)
    for name, expected in (
        ("recipe", ("name", "parameters", "version")),
        ("mesher", _names(MesherOptions)),
        ("budgets", _names(Budgets)),
        ("linear_mesh", _LINEAR_MESH),
        ("quality_report", ("path", "sha256")),
    ):
        require_fields(f"meshing.{name}", meshing[name], expected)
    order = meshing["mesher"]["geometry_order"]
    _require_statistics_fields(meshing["statistics"], order)
    _require_settings(meshing)
    _require_linear_mesh(meshing)
    _require_outcome(meshing)
    _require_node_moves(meshing)
    _require_numbers(meshing)
    _require_sized_curves(meshing, curves)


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


def _require_settings(meshing: Mapping[str, Any]) -> None:
    """The settings are ones ``mesh()`` takes, which has no choice of the repair policy, and each value has its form."""
    require_equal("meshing.repair", meshing["repair"], asdict(RepairPolicy()))
    mesher = MesherOptions(**meshing["mesher"])
    threshold, version = meshing["threshold"], meshing["gmsh_version"]
    report = meshing["quality_report"]["sha256"]
    for field, found, fits, expected in (
        (
            "mesher.algorithm_2d",
            mesher.algorithm_2d,
            mesher.algorithm_2d is None or type(mesher.algorithm_2d) is int,
            "a whole number or null",
        ),
        (
            "mesher.algorithm_3d",
            mesher.algorithm_3d,
            type(mesher.algorithm_3d) is int,
            "a whole number",
        ),
        (
            "mesher.high_order_optimize",
            mesher.high_order_optimize,
            isinstance(mesher.high_order_optimize, bool),
            "true or false",
        ),
        ("threshold", threshold, _is_number(threshold), "a finite number"),
        ("quality_report.sha256", report, is_sha256(report), "a SHA-256"),
        (
            "gmsh_version",
            version,
            isinstance(version, str) and _GMSH_VERSION.fullmatch(version) is not None,
            "a version number",
        ),
    ):
        if not fits:
            raise ValueError(f"meshing.{field}: {found_text(found, expected)}")
    _require_recipe(meshing["recipe"])


def _require_recipe(recipe: Mapping[str, Any]) -> None:
    """A recipe of SCGSim's has the parameters its version has; one of the user's own has any."""
    for field in ("name", "version"):
        if not isinstance(recipe[field], str):
            found = found_text(recipe[field], "a text")
            raise ValueError(f"meshing.recipe.{field}: {found}")
    own = _own_recipe(recipe)
    if own is None:
        names, versions = zip(*_OWN_RECIPES, strict=True)
        if recipe["name"] in names and recipe["version"] in versions:
            raise ValueError(
                f"meshing.recipe: the name of one recipe and the version of another; {found_text(recipe)}"
            )
        return
    usual = asdict(own())
    if recipe["parameters"].keys() != usual.keys():
        found = found_text(sorted(recipe["parameters"]), sorted(usual))
        raise ValueError(
            f"meshing.recipe.parameters: {recipe['version']!r} is a recipe of SCGSim's, and these are not its "
            f"parameters; {found}. Give a recipe of your own a name or a version of its own"
        )
    for name, value in recipe["parameters"].items():
        flag = isinstance(usual.get(name), bool)
        if not (isinstance(value, bool) if flag else _is_number(value)):
            expected = "true or false" if flag else "a finite number"
            raise ValueError(
                f"meshing.recipe.parameters.{name}: {found_text(value, expected)}"
            )
    require_equal(
        "meshing.recipe",
        recipe,
        recipe_record(own(**recipe["parameters"])),
    )


def _own_recipe(recipe: Mapping[str, Any]) -> Any:
    """The recipe of SCGSim's that this is, or ``None`` for one of the user's own."""
    return _OWN_RECIPES.get((recipe["name"], recipe["version"]))


def _reports_only(meshing: Mapping[str, Any]) -> bool:
    """Whether the recipe is ``GmshDefaultRecipe`` or one derived from it: ``mesh()`` repairs no mesh of these.

    What a recipe of the user's own is derived from shows in what it inherits, or in the reason to stop.
    """
    recipe = meshing["recipe"]
    return (
        recipe["name"] == GmshDefaultRecipe.name
        or recipe["version"] == GmshDefaultRecipe.version
        or (_own_recipe(recipe) is None and meshing["stop"] == STOP_REPORT_ONLY)
    )


def _is_number(value: object) -> bool:
    return (
        isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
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

    One that only reports the quality meshes once and can have elements below.
    """
    stated, reports_only = meshing["linear_mesh"], _reports_only(meshing)
    clean = stated["min_quality"] >= meshing["threshold"]
    if not (clean or reports_only):
        found = found_text(stated["min_quality"], f"at least {meshing['threshold']}")
        raise ValueError(f"meshing.linear_mesh.min_quality: {found}")
    asked = meshing["mesher"]["algorithm_3d"]
    retried = stated["algorithm_3d"] != asked
    refined = meshing["rounds"] != 0
    for field, found, expected in (
        ("quality_measure", meshing["quality_measure"], QUALITY_MEASURE),
        ("linear_mesh.measured_on", stated["measured_on"], MEASURED_ON),
        ("stop", meshing["stop"], STOP_CLEAN if clean else STOP_REPORT_ONLY),
        (
            "linear_mesh.algorithm_3d",
            stated["algorithm_3d"],
            RETRY_WITH.get(asked, asked) if retried else asked,
        ),
        (
            "linear_mesh.fallback",
            stated["fallback"],
            fallback_text(asked) if retried else None,
        ),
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


def _require_node_moves(meshing: Mapping[str, Any]) -> None:
    """Each moved node took at least one element from those below the threshold: a move is kept for nothing else.

    A recipe that only reports has its nodes where Gmsh put them.
    """
    stated = meshing["linear_mesh"]
    raised, moved = (
        stated["bad_before_moves"] - stated["bad_count"],
        stated["moved_nodes"],
    )
    none = raised == 0 or _reports_only(meshing)
    if not (raised == moved == 0 if none else 1 <= moved <= raised):
        fields_of_moves = ("bad_before_moves", "bad_count", "moved_nodes")
        found = found_text({name: stated[name] for name in fields_of_moves})
        raise ValueError(f"meshing.linear_mesh: no moves of nodes give these; {found}")


def _require_sized_curves(meshing: Mapping[str, Any], curves: int) -> None:
    """The recipe gives each curve of the model one size or none."""
    least, most = {
        GlobalSizeRecipe: (0, 0),
        GmshDefaultRecipe: (0, 0),
        UniformBoundaryRecipe: (curves, curves),
    }.get(_own_recipe(meshing["recipe"]), (0, curves))
    found = meshing["linear_mesh"]["sized_curves"]
    if type(found) is not int or not least <= found <= most:
        expected = f"a whole number from {least} to {most}"
        raise ValueError(
            f"meshing.linear_mesh.sized_curves: {found_text(found, expected)}"
        )


def _require_numbers(meshing: Mapping[str, Any]) -> None:
    """Each count is a whole number within what it counts, and the mesh is within the budgets."""
    stated, budgets = meshing["linear_mesh"], Budgets(**meshing["budgets"])
    tetrahedra = stated["tetrahedra"]
    for field, found, most in (
        ("budgets.max_rounds", budgets.max_rounds, math.inf),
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
    for field in ("min_quality", "min_gamma"):
        if type(stated[field]) not in (int, float) or not -1 <= stated[field] <= 1:
            found = found_text(stated[field], "a number from -1 to 1")
            raise ValueError(f"meshing.linear_mesh.{field}: {found}")
    if stated["min_gamma"] <= 0 < stated["min_quality"]:  # Neither has a flat element.
        found = found_text(stated["min_gamma"], "a number above 0")
        raise ValueError(f"meshing.linear_mesh.min_gamma: {found}")


__all__ = ["require_fields", "require_meshing_record"]
