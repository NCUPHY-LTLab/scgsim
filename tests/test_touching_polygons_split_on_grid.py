"""Touching drawn polygons that the grid cuts apart are a located layout refusal, not an internal error (Issue #334).

A lead lands on a round island with a concave fillet, as a junction arm lands on a qubit island.
The island is a 256-gon of radius 25 um; the fillet is a 1 um quarter circle of 256 points,
tangent to the island's circle at 95 % of the island edge from V to W (V at 25/256 of a turn).
The lead stands on the island's own vertices up to V, then closes from V straight to the
fillet's tangent point P. Every vertex lies on the 1 nm grid, as a GDS stores it.

P lies 0.50 nm outside the island's edge V-W, so the lead's closing edge V-P runs along that
edge less than one grid step from it: a slit narrower than the grid. Two fillet vertices near
P lie 0.31 nm and 0.44 nm from V-P, inside the lead: a neck narrower than the grid. On the
grid the edge V-P passes through those vertices and a 2.5 nm^2 triangle of the lead, between
(20.106, 14.848) and (20.113, 14.858) um, splits off. The layout breaks the rule that snapping
to the grid changes no topology (Supported scope: keep every gap, neck and slit wider than one
grid step), so ``prepare()`` refuses it there, drawn as two polygons, merged into one, or the
lead alone. Drawn so that the lead reaches into the island instead, the same lead and island
prepare.

The issue's layout moved the error to a grounded cone in its pocket when drawn with coarser
curves. The last test draws that kind: a cone whose side runs from its tip a fiftieth of a grid
step inside the pocket's edge. As drawn the cone touches the ground only at the tip; on the grid
the gap closes and the two merge, which the Ground's grid audit refuses at the tip.
"""

from __future__ import annotations

import math

import gdstk
import pytest
from test_located_refusals import GRID, on, places
from test_simulation_drc import layout_plan

from scgsim.geometry import SemanticEntitySpec
from scgsim.geometry.grid.scope import GridScope
from scgsim.geometry.source.ground import DrawnPlane, derived_ground_polygons
from scgsim.geometry.source.recipes import audited_declared_source

ISLAND_RADIUS_UM = 25.0
ISLAND_VERTICES = 256
FILLET_RADIUS_UM = 1.0
FILLET_VERTICES = 256
EDGE = 25  # The island edge from V = vertex 25 to W = vertex 26 the fillet lands on.
TANGENT_AT = 0.95  # Where along that edge's turn the fillet touches the circle.
# The lead stands on this many island edges before V, and rises this high above its fillet.
LEAD_EDGES = 3
LEAD_HEIGHT_UM = 3.0
# Where the triangle splits off, with a grid step around it.
DEFECT = (20.097, 14.847, 20.114, 14.869)


def on_grid(point):
    """A point on the 1 nm grid, as a GDS stores it."""
    return (round(point[0], 3), round(point[1], 3))


def island():
    """The island: a 256-gon of radius 25 um about the origin, counter-clockwise."""
    return [
        on_grid(
            (
                ISLAND_RADIUS_UM * math.cos(2 * math.pi * i / ISLAND_VERTICES),
                ISLAND_RADIUS_UM * math.sin(2 * math.pi * i / ISLAND_VERTICES),
            )
        )
        for i in range(ISLAND_VERTICES)
    ]


def fillet():
    """The lead's fillet from its tangent point P on the island's circle up to the lead's side.

    The fillet circle touches the island's circle from outside at P; the lead's metal lies
    between the fillet and the island, as in a concave fillet.
    """
    angle = 2 * math.pi * (EDGE + TANGENT_AT) / ISLAND_VERTICES
    radial = (math.cos(angle), math.sin(angle))
    along = (-radial[1], radial[0])
    # The fillet circle's centre lies this far out along the radius through P.
    centre = ISLAND_RADIUS_UM + FILLET_RADIUS_UM
    arc = []
    for j in range(FILLET_VERTICES):
        turn = (math.pi / 2) * j / (FILLET_VERTICES - 1)
        towards = [
            radial[axis] * math.cos(turn) + along[axis] * math.sin(turn)
            for axis in (0, 1)
        ]
        arc.append(
            on_grid(
                tuple(
                    centre * radial[axis] - FILLET_RADIUS_UM * towards[axis]
                    for axis in (0, 1)
                )
            )
        )
    return arc, radial


def lead(*, reaching_in=False):
    """The lead: on the island's vertices up to V, then V-P and the fillet; or reaching 0.2 um into the island."""
    ring = island()
    arc, radial = fillet()
    start = ring[EDGE - LEAD_EDGES]
    side = arc[-1]
    top = [
        on_grid((x + radial[0] * height, y + radial[1] * height))
        for (x, y), height in (
            (side, LEAD_HEIGHT_UM),
            (start, LEAD_HEIGHT_UM + FILLET_RADIUS_UM),
        )
    ]
    if reaching_in:
        inside = [
            on_grid((x - 0.2 * radial[0], y - 0.2 * radial[1]))
            for x, y in (start, arc[0])
        ]
        return [*inside, *arc, *top]
    return [*ring[EDGE - LEAD_EDGES : EDGE + 1], *arc, *top]


def island_and_lead(monkeypatch, outlines):
    """A component drawing ``outlines`` on layer 1/0, read as the one conductor ``island``."""
    import gdsfactory as gf  # noqa: PLC0415 -- optional layout stack, imported only by the tests that need it

    # Restore process-local PDK state after this public generic fixture.
    monkeypatch.setattr(
        gf.pdk,
        "_ACTIVE_PDK",
        gf.pdk._ACTIVE_PDK,  # noqa: SLF001 -- preserve the active PDK during test setup
    )
    gf.gpdk.PDK.activate()
    component = gf.Component()
    for outline in outlines:
        component.add_polygon(outline, layer=(1, 0))
    component.info["component_semantics"] = {
        "schema_version": 2,
        "conductor_regions": [
            {"semantic_id": "island", "level": "metal", "gds_layer": [1, 0]}
        ],
    }
    return component


def merged(*outlines):
    """The outlines joined into one polygon on the 1 nm grid, as a layout tool merges them."""
    (polygon,) = gdstk.boolean(
        [gdstk.Polygon(outline) for outline in outlines], [], "or", precision=0.001
    )
    return [tuple(map(float, point)) for point in polygon.points]


@pytest.mark.parametrize(
    "outlines",
    [(island(), lead()), (merged(island(), lead()),), (lead(),)],
    ids=["island-and-lead", "merged", "lead-alone"],
)
def test_a_lead_split_by_the_grid_is_refused_where_it_splits(monkeypatch, outlines):
    """``prepare()`` names the conductor, its layer and the split, with the rule and its fix."""
    plan = layout_plan(island_and_lead(monkeypatch, outlines))
    with pytest.raises(ValueError) as error:
        plan.prepare()
    message = str(error.value)
    assert message.startswith(
        "fused source polygon component/hole topology changed at grid: "
        "chip/island on layer 1/0 (grid g = 0.001 um): of the drawn polygons on the layer, "
        "the touching ones within"
    )
    assert "fuse into 2 regions on the grid" in message
    assert (
        "where polygons of one Net meet, let them overlap by more than one grid step"
        in message
    )
    assert any(on(place, DEFECT) for place in places(message))


def test_the_same_lead_reaching_into_the_island_prepares(monkeypatch):
    """The fix the refusal names: the lead overlaps the island, so no slit or neck is left where they meet."""
    plan = layout_plan(island_and_lead(monkeypatch, (island(), lead(reaching_in=True))))
    plan.prepare()


# A grounded cone in its pocket, with its tip at the pocket's corner A = (30, 30) um. The pocket's
# edge from A to (70, 61) um meets a grid point every 40 nm along x; the cone's side runs from A
# to a grid point C near that edge, 1 / 50.6 nm = 0.02 nm inside the pocket, on the edge, or
# 0.02 nm into the ground.
POCKET = ((30.0, 30.0), (70.0, 61.0), (70.0, 80.0), (30.0, 80.0))
CONE_SIDE_ENDS = {
    "inside": (50.009, 45.507),
    "on-the-edge": (50.0, 45.5),
    "into-the-ground": (50.031, 45.524),
}


def cone_in_pocket(side):
    """The Ground's recipe on a 100 um die with the pocket cut and the cone, selected by a point inside it, kept."""
    ground = SemanticEntitySpec(
        "chip/ground",
        "metal",
        "PEC",
        "conductor",
        1,
        "layout_extrusion",
        net_id="Ground",
        geometry={
            "geometry_source": "die_face_minus_ground_mask",
            "gds_layer": 110,
            "gds_datatype": 0,
            "mask_layer": (110, 0),
            "include_layer": (1, 0),
            "include_selector_points_um": ((40.0, 50.0),),
        },
    )
    cone = ((30.0, 30.0), CONE_SIDE_ENDS[side], (45.0, 60.0), (32.0, 45.0))
    return audited_declared_source(
        derived_ground_polygons,
        GridScope(GRID),
        ground,
        polygons_by_layer={
            (110, 0): (gdstk.Polygon(POCKET),),
            (1, 0): (gdstk.Polygon(cone),),
        },
        plane=DrawnPlane((gdstk.rectangle((0, 0), (100, 100)),)),
    )


def test_a_cone_a_fraction_of_a_grid_step_inside_its_pocket_is_refused_at_its_tip():
    """As drawn the cone meets the ground only at A; the gap along its side closes on the grid."""
    with pytest.raises(ValueError) as error:
        cone_in_pocket("inside")
    message = str(error.value)
    assert message.startswith(
        "declared physical source component/hole topology changed at grid: "
        "chip/ground on layer 110/0 (grid g = 0.001 um): 2 drawn components merge"
    )
    assert (
        "the narrowest drawn gap between them is 0 nm = 0 grid steps, at (30.000, 30.000) um"
        in message
    )


@pytest.mark.parametrize("side", ["on-the-edge", "into-the-ground"])
def test_a_cone_whose_side_meets_the_ground_is_one_ground(side):
    """Drawn on the pocket's edge or overlapping the ground, the cone joins the ground as drawn."""
    (ground,) = cone_in_pocket(side).value
    assert ground.holes
