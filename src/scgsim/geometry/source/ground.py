"""Source-owned construction of positive Ground regions from local source facts.

Both the stack adapter and GeometryPlan occurrence lowering use this recipe.
The caller supplies the actual local plane outline when one exists; occurrence
transforms remain at the occurrence boundary and are applied exactly once.

A Ground is its plane minus its mask, plus the metal it includes.  When the
stack cuts flux-trap holes (its metadata ``flux_trap_holes``), the holes drawn
on the layer the Ground's PDK level names (``flux_trap_hole_layer``) are cut
with the mask.  SCGSim reads the holes only from that field; it never
evaluates the PDK's own derived M1 layer, which always subtracts them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any, cast

from scgsim.geometry.grid.booleans import polygon_boolean, polygon_rings
from scgsim.geometry.grid.loops import canonical_loop_sort_key
from scgsim.geometry.grid.planar_loops import PlanarLoop
from scgsim.geometry.grid.polygon_ops import (
    FIX_SELECTOR,
    fused_gdstk_components,
    layout_polygon_region,
    point_in_layout_polygon,
    realized_on_lattice,
    selector_place,
)
from scgsim.geometry.grid.scope import GridScope
from scgsim.geometry.models.input import LayoutPolygonSpec, SemanticEntitySpec
from scgsim.geometry.source.normalization import gds_layer
from scgsim.refusal import Declared

FLUX_TRAP_HOLES = "flux_trap_holes"
"""The stack metadata field that says whether the Grounds' flux-trap holes are cut; a stack without it cuts none."""


def cuts_flux_trap_holes(
    metadata: Mapping[str, Any], layers: Sequence[Any], owner: Declared
) -> bool:
    """Whether a stack cuts its Grounds' flux-trap holes: its ``metadata`` field, False when absent.

    Holes on need a Ground that names the layer they are drawn on.  Without one nothing would be cut,
    and the stack would record holes its model does not have, so ``owner``, which sets the field, is
    refused.  A Ground that names the layer and draws no hole there is the Ground without holes.
    """
    value = metadata.get(FLUX_TRAP_HOLES, False)
    if not isinstance(value, bool):
        raise TypeError(owner.expected(FLUX_TRAP_HOLES, "True or False", value))
    if value and not any(_names_hole_layer(record) for record in layers):
        raise ValueError(
            owner.refusal(
                "it turns flux-trap holes on, but no die-face Ground's PDK level names a "
                "flux_trap_hole_layer, so no hole would be cut; use a PDK whose die-face "
                "M1 levels name it, or leave the holes off"
            )
        )
    return value


def _names_hole_layer(record: Any) -> bool:
    """Whether a stack layer record is a die-face Ground whose geometry names its flux-trap hole layer."""
    geometry = record.get("geometry") if isinstance(record, Mapping) else None
    return (
        isinstance(geometry, Mapping)
        and geometry.get("geometry_source") == "die_face_minus_ground_mask"
        and geometry.get("flux_trap_hole_layer") is not None
    )


def _ground(entity: SemanticEntitySpec) -> Declared:
    """A Ground's declaration, which its stack layer states."""
    return Declared(f"Ground {entity.semantic_id!r}", "its stack layer's geometry")


def _mask_key(entity: SemanticEntitySpec) -> tuple[int, int]:
    """The GDS layer a Ground's mask is drawn on, which its derived polygons carry."""
    mask_layer = entity.geometry.get("mask_layer")
    if mask_layer is None:
        return (int(entity.geometry["gds_layer"]), int(entity.geometry["gds_datatype"]))
    return (int(mask_layer[0]), int(mask_layer[1]))


@dataclass(frozen=True)
class DrawnPlane:
    """The plane outline a component draws, and the GDS layer it is drawn on, which a refusal of it names."""

    polygons: Sequence[Any]
    layer: Sequence[int] | None = None


@dataclass(frozen=True)
class PlaneBounds:
    """Where a Ground's plane lies when nothing draws it: the solution region it names, else the cell's bounds."""

    cell_bounds_um: Mapping[str, float]
    domain_bounds_by_semantic_id: Mapping[str, Mapping[str, Any]]


def derived_ground_polygons(
    scope: GridScope,
    entity: SemanticEntitySpec,
    *,
    polygons_by_layer: Mapping[tuple[int, int], tuple[Any, ...]],
    plane: DrawnPlane | PlaneBounds,
    cut_flux_trap_holes: bool = False,
) -> tuple[LayoutPolygonSpec, ...]:
    """Derive one positive Ground from its plane, mask and explicit includes.

    A declared source recipe: its callers run it through ``audited_declared_source``.
    The refusals of the drawn polygons it reads name the Ground and its mask layer; a
    refusal of a drawn plane outline names the plane's layer instead.  With
    ``cut_flux_trap_holes`` the holes on the Ground's ``flux_trap_hole_layer`` are cut
    with the mask, so the metal it includes stays, and their refusals name that layer.
    """
    import gdstk  # noqa: PLC0415 -- Ground construction is the boundary that requires the optional native GDS kernel

    mask_key = _mask_key(entity)
    named = scope.naming(entity.semantic_id, f"{mask_key[0]}/{mask_key[1]}")
    base = _ground_plane(named, gdstk, entity, plane)
    cuts = [*realized_on_lattice(named, polygons_by_layer.get(mask_key, ()))]
    if cut_flux_trap_holes:
        cuts.extend(_flux_trap_holes(scope, entity, polygons_by_layer))
    without_mask = polygon_boolean(
        named,
        base,
        _merged_gdstk_polygons(named, cuts),
        "not",
        precision=1e-9,
    )
    included = _ground_includes(named, gdstk, entity, mask_key, polygons_by_layer)
    regions = polygon_boolean(
        named, without_mask or (), tuple(included), "or", precision=1e-9
    )
    normalized_regions = sorted(
        (_region_loops(named, region) for region in regions or ()),
        key=lambda region: (
            canonical_loop_sort_key(region[0]),
            tuple(canonical_loop_sort_key(hole) for hole in region[1]),
        ),
    )
    if not normalized_regions:
        corners = [corner for polygon in base for corner in polygon.bounding_box()]
        raise ValueError(
            named.refusal(
                f"{entity.semantic_id} derived ground must lower to at least one planar region",
                [
                    f"the ground mask on this layer covers its whole plane, at {named.place(corners)}"
                ],
                "Fix the layout or the declaration: leave part of the plane outside the "
                "ground mask, or include the metal the Ground keeps.",
            )
        )
    return _ground_polygon_records(entity, mask_key, normalized_regions)


def _ground_polygon_records(
    entity: SemanticEntitySpec,
    mask_key: tuple[int, int],
    regions: Sequence[tuple[PlanarLoop, tuple[PlanarLoop, ...]]],
) -> tuple[LayoutPolygonSpec, ...]:
    """The Ground's regions as its layout polygons, on its mask layer."""
    return tuple(
        LayoutPolygonSpec(
            polygon_id=f"{entity.semantic_id}__P{index:04d}",
            layer=f"{mask_key[0]}/{mask_key[1]}",
            exterior=outer,
            holes=holes,
            object_name=entity.semantic_id,
            net_name=entity.net_id,
            metadata={
                "gds_layer": mask_key[0],
                "gds_datatype": mask_key[1],
                "source": "die_face_minus_ground_mask",
                "include_layer": entity.geometry.get("include_layer"),
            },
        )
        for index, (outer, holes) in enumerate(regions)
    )


def _ground_plane(
    scope: GridScope,
    gdstk: ModuleType,
    entity: SemanticEntitySpec,
    plane: DrawnPlane | PlaneBounds,
) -> tuple[Any, ...]:
    """The plane the Ground is cut from: its drawn outline on the grid, or its bounds rectangle."""
    if isinstance(plane, PlaneBounds):
        exterior = _rectangle_ring(
            _ground_plane_bounds(
                entity, plane.domain_bounds_by_semantic_id, plane.cell_bounds_um
            )
        )
        return (gdstk.Polygon(exterior),)
    base = tuple(realized_on_lattice(scope, plane.polygons))
    if plane.layer is not None:
        _read_rings_on_layer(scope, entity, plane.layer, base)
    return base


def _flux_trap_holes(
    scope: GridScope,
    entity: SemanticEntitySpec,
    polygons_by_layer: Mapping[tuple[int, int], tuple[Any, ...]],
) -> Sequence[Any]:
    """The holes drawn on the layer the Ground's PDK level names, on the grid; none when it names no layer."""
    layer = entity.geometry.get("flux_trap_hole_layer")
    if layer is None:
        return ()
    key = gds_layer(layer, _ground(entity), "flux_trap_hole_layer")
    # The holes are drawn on their own layer, so their refusals name it.
    named = scope.naming(entity.semantic_id, f"{key[0]}/{key[1]}")
    return realized_on_lattice(named, polygons_by_layer.get(key, ()))


def _ground_includes(
    scope: GridScope,
    gdstk: ModuleType,
    entity: SemanticEntitySpec,
    mask_key: tuple[int, int],
    polygons_by_layer: Mapping[tuple[int, int], tuple[Any, ...]],
) -> list[Any]:
    """The metal the Ground keeps inside its mask: occurrence contributions or selected include regions."""
    include_layer = entity.geometry.get("include_layer")
    include_points = entity.geometry.get("include_selector_points_um", ())
    if include_layer is None and include_points:
        raise ValueError(
            _ground(entity).refusal("include_selector_points_um requires include_layer")
        )
    included: list[Any] = []
    source_includes = entity.geometry.get("source_occurrence_includes", ())
    if source_includes and (include_layer is not None or include_points):
        raise ValueError(
            _ground(entity).refusal(
                "it mixes source contributions with global includes"
            )
        )
    included.extend(
        _source_include_regions(scope, gdstk, entity, mask_key, source_includes)
    )
    if include_layer is not None:
        if (
            not isinstance(include_layer, Sequence)
            or isinstance(include_layer, str | bytes)
            or len(include_layer) != 2
        ):
            raise TypeError(
                _ground(entity).expected(
                    "include_layer", "a GDS layer pair", include_layer
                )
            )
        include_key = (int(include_layer[0]), int(include_layer[1]))
        # The include polygons are drawn on the include layer, so their refusals name it.
        included.extend(
            _selected_includes(
                scope.naming(entity.semantic_id, f"{include_key[0]}/{include_key[1]}"),
                entity,
                gdstk,
                polygons_by_layer.get(include_key, ()),
                include_points,
            )
        )
    return included


def _read_rings_on_layer(
    scope: GridScope,
    entity: SemanticEntitySpec,
    layer: Sequence[int],
    polygons: Sequence[Any],
) -> None:
    """Read each polygon's rings as the grid-bound Boolean that follows will, naming ``layer``.

    The Boolean reads the plane and the mask together under the mask's name; reading the
    plane's rings first refuses exactly the same outlines, on the layer they are drawn on.
    """
    named = scope.naming(entity.semantic_id, f"{int(layer[0])}/{int(layer[1])}")
    for polygon in polygons:
        polygon_rings(named, polygon)


def _selected_includes(
    scope: GridScope,
    entity: SemanticEntitySpec,
    gdstk: ModuleType,
    drawn: Sequence[Any],
    include_points: Sequence[Any],
) -> list[Any]:
    """The include-layer components the Ground's selector points pick, one per point."""
    candidates = realized_on_lattice(scope, drawn)
    # Fuse exact contacts before applying an explicit selector; ownership
    # still comes from the authored layer and selector, not proximity.
    components = fused_gdstk_components(scope, candidates)
    included: list[Any] = []
    for point in include_points:
        if (
            not isinstance(point, Sequence)
            or isinstance(point, str | bytes)
            or len(point) != 2
        ):
            raise TypeError(
                _ground(entity).expected(
                    "include_selector_points_um", "2D points", point
                )
            )
        selector = (float(point[0]), float(point[1]))
        matches = [
            component.polygon
            for component in components
            if point_in_layout_polygon(selector, component.polygon)
        ]
        if len(matches) != 1:
            raise ValueError(
                scope.refusal(
                    f"{entity.semantic_id} include selector {tuple(point)!r} matched "
                    f"{len(matches)} source polygons",
                    [
                        selector_place(
                            scope,
                            selector,
                            [polygon.exterior for polygon in matches],
                            [component.polygon.exterior for component in components],
                        )
                    ],
                    FIX_SELECTOR,
                )
            )
        included.extend(layout_polygon_region(scope, gdstk, matches[0]))
    return included


def _source_include_regions(
    scope: GridScope,
    native: ModuleType,
    entity: SemanticEntitySpec,
    mask_key: tuple[int, int],
    contributions: Iterable[object],
) -> list[Any]:
    """The declared occurrence polygons, as native pieces in their original source order."""
    included: list[Any] = []
    for contribution in contributions:
        polygon = (
            contribution.get("polygon") if isinstance(contribution, Mapping) else None
        )
        if not isinstance(polygon, Mapping):
            raise ValueError(
                _ground(entity).expected(
                    "source contribution", "a mapping with its polygon", contribution
                )
            )
        included.extend(
            layout_polygon_region(
                scope,
                native,
                LayoutPolygonSpec(
                    polygon_id=f"{entity.semantic_id}__INCLUDE__{len(included):04d}",
                    layer=f"{mask_key[0]}/{mask_key[1]}",
                    exterior=polygon["exterior"],
                    holes=polygon["holes"],
                ),
            )
        )
    return included


def _merged_gdstk_polygons(
    scope: GridScope, polygons: Sequence[Any]
) -> tuple[Any, ...]:
    if not polygons:
        return ()

    merged = polygon_boolean(
        scope,
        polygons,
        (),
        "or",
        precision=1e-9,
    )
    return tuple(merged or ())


def _region_loops(
    scope: GridScope, region: Any
) -> tuple[PlanarLoop, tuple[PlanarLoop, ...]]:
    """Read one Boolean region's exterior and holes as planar loops.

    Under a grid the Boolean already returns each region as its exterior and
    holes, so they are read as they are. Rebuilding them from the region's
    cutline walk loses that split: a hole that touches the exterior or another
    hole at one vertex, and the unrounded source reference's vertex pairs one
    float step apart, no longer form simple loops (Issue #87). Only a native
    gdstk polygon, from an unbound Boolean, has its walk split.
    """
    # The grid's ring type admits points of any length; ground regions are XY.
    return cast(
        "tuple[PlanarLoop, tuple[PlanarLoop, ...]]", polygon_rings(scope, region)
    )


def _ground_plane_bounds(
    entity: SemanticEntitySpec,
    domain_bounds_by_semantic_id: Mapping[str, Mapping[str, Any]],
    cell_bounds_um: Mapping[str, float],
) -> Mapping[str, Any]:
    plane_bounds_ref = entity.geometry.get("plane_bounds_ref")
    if plane_bounds_ref is None:
        return cell_bounds_um
    if not isinstance(plane_bounds_ref, str):
        raise TypeError(
            _ground(entity).expected("plane_bounds_ref", "a string", plane_bounds_ref)
        )
    try:
        return domain_bounds_by_semantic_id[plane_bounds_ref]
    except KeyError as exc:
        raise ValueError(
            _ground(entity).expected(
                "plane_bounds_ref", "a solution region of the stack", plane_bounds_ref
            )
        ) from exc


def _rectangle_ring(bounds: Mapping[str, float]) -> tuple[tuple[float, float], ...]:
    return (
        (float(bounds["x_min_um"]), float(bounds["y_min_um"])),
        (float(bounds["x_max_um"]), float(bounds["y_min_um"])),
        (float(bounds["x_max_um"]), float(bounds["y_max_um"])),
        (float(bounds["x_min_um"]), float(bounds["y_max_um"])),
    )
