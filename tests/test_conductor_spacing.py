"""``conductor_spacing``: the narrowest width w and gap g of each conductor, the worked examples of its module.

Each layout is drawn by hand on a 1 nm grid, in micrometres, and every expected length is worked out from the
drawing: the module's definition, not a solver, decides it.
"""

from __future__ import annotations

import math

from scgsim.geometry.models.input import (
    GeometryBuildInput,
    LayoutPolygonSpec,
    SemanticEntitySpec,
)
from scgsim.geometry.source.conductor_spacing import (
    ConductorSpacing,
    conductor_spacing,
)

GRID = {
    "schema_version": "scgsim.geometry.grid.v1",
    "grid_size_um": 0.001,
    "coordinate_frame": "assembly_xy",
}


def conductor(name, exterior, *holes, z_um=0.0):
    """One conductor Entity drawn as one polygon, its metal starting at ``z_um``."""
    polygon = LayoutPolygonSpec(
        polygon_id=f"{name}__P0000",
        layer="1/0",
        exterior=tuple(exterior),
        holes=tuple(tuple(hole) for hole in holes),
    )
    entity = SemanticEntitySpec(
        semantic_id=name,
        role="metal",
        material_id="PEC",
        material_kind="conductor",
        priority=0,
        geometry_kind="layout_extrusion",
        polygon_ids=(polygon.polygon_id,),
        geometry={"z_um": z_um, "thickness_um": 0.1},
    )
    return polygon, entity


def spacing(*conductors):
    """``conductor_spacing`` of the conductors, each a pair from ``conductor``."""
    return conductor_spacing(
        GeometryBuildInput(
            polygons=tuple(polygon for polygon, _ in conductors),
            entities=tuple(entity for _, entity in conductors),
            metadata={"geometry_grid": GRID},
        )
    )


def box(x0, y0, x1, y1):
    """The rectangle from (x0, y0) to (x1, y1), in µm, counter-clockwise."""
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def test_a_7_um_line_in_6_um_gaps_is_7_um_wide_and_6_um_from_the_ground():
    """A line 7 µm wide and 300 µm long, a ground plane 6 µm from each long side."""
    found = spacing(
        conductor("line", box(0, 0, 300, 7)),
        conductor("ground_low", box(0, -106, 300, -6)),
        conductor("ground_high", box(0, 13, 300, 113)),
    )
    assert found["line"] == ConductorSpacing(width_um=7.0, gap_um=6.0)
    assert found["ground_low"] == ConductorSpacing(width_um=100.0, gap_um=6.0)


def test_a_200_um_pad_in_a_30_um_gap_reads_200_and_30_and_its_corners_do_not_count():
    """A 200 µm square pad; the ground around it, 30 µm away on every side, is 100 µm wide.

    The pad's corners, and the hole's, are corners of 90°: two sides meeting there are no width and no gap.
    The diagonal from the pad's corner to the hole's corner, 30√2 µm, is longer than the 30 µm gap.
    """
    found = spacing(
        conductor("pad", box(0, 0, 200, 200)),
        conductor("ground", box(-130, -130, 330, 330), box(-30, -30, 230, 230)),
    )
    assert found["pad"] == ConductorSpacing(width_um=200.0, gap_um=30.0)
    assert found["ground"] == ConductorSpacing(width_um=100.0, gap_um=30.0)


def test_a_pad_with_a_2_um_lead_reads_2_um_wide():
    """The 200 µm pad with a lead 2 µm wide and 20 µm long, drawn as one outline from the middle of its top side."""
    pad_with_lead = (
        (0, 0),
        (200, 0),
        (200, 200),
        (101, 200),
        (101, 220),
        (99, 220),
        (99, 200),
        (0, 200),
    )
    found = spacing(conductor("pad", pad_with_lead))
    assert found["pad"].width_um == 2.0


def test_a_lead_drawn_against_the_pad_is_no_gap_and_reads_its_own_width():
    """The lead as an Entity of its own touching the pad along y 200: their common edge borders metal.

    With no other metal the two have no gap; the lead is 2 µm wide and the pad 200 µm.
    """
    found = spacing(
        conductor("pad", box(0, 0, 200, 200)),
        conductor("lead", box(99, 200, 101, 220)),
    )
    assert found["pad"] == ConductorSpacing(width_um=200.0, gap_um=None)
    assert found["lead"] == ConductorSpacing(width_um=2.0, gap_um=None)


def test_corners_of_any_angle_do_not_read_narrow():
    """An L with 5 µm arms, an octagon whose corners are cut at 45°, a 64-sided circle and a rounded line end.

    Each reads its width between its opposite sides: the L 5 µm, the octagon 14√2 µm between its cut corners
    (which lie 28 µm apart along x - y), the circle its diameter less the sagitta of a side, and the 7 µm line
    with a round end 7 µm.  No corner, convex or reflex, reads narrower.
    """
    octagon = ((6, 0), (14, 0), (20, 6), (20, 14), (14, 20), (6, 20), (0, 14), (0, 6))
    ell = ((0, 0), (40, 0), (40, 5), (5, 5), (5, 40), (0, 40))
    circle = [
        (
            round(300 + 10 * math.cos(2 * math.pi * k / 64), 3),
            round(10 * math.sin(2 * math.pi * k / 64), 3),
        )
        for k in range(64)
    ]
    rounded_end = [(400, 0), (450, 0)]
    rounded_end += [
        (
            round(450 + 3.5 * math.sin(math.pi * k / 32), 3),
            round(3.5 - 3.5 * math.cos(math.pi * k / 32), 3),
        )
        for k in range(1, 32)
    ]
    rounded_end += [(450, 7), (400, 7)]
    found = spacing(
        conductor("octagon", octagon),
        conductor("ell", [(x + 100, y) for x, y in ell]),
        conductor("circle", circle),
        conductor("rounded_end", rounded_end),
    )
    assert math.isclose(found["octagon"].width_um, 14 * math.sqrt(2), rel_tol=1e-12)
    assert found["ell"].width_um == 5.0
    assert math.isclose(
        found["circle"].width_um, 20 * math.cos(math.pi / 64), abs_tol=0.003
    )
    assert math.isclose(
        found["rounded_end"].width_um, 7 * math.cos(math.pi / 64), abs_tol=0.003
    )


def test_a_gap_of_exactly_10_um_is_10_um():
    """Two pads 10 µm apart at x 1234.567 and 1244.567: exactly 10 µm, not a rounding below it."""
    found = spacing(
        conductor("left", box(1034.567, 0, 1234.567, 200)),
        conductor("right", box(1244.567, 0, 1444.567, 200)),
    )
    assert found["left"].gap_um == 10.0
    assert found["right"].gap_um == 10.0


def test_corners_that_meet_diagonally_make_no_gap_and_a_tip_at_a_side_does():
    """Two 20 µm pads offset by 5 µm in x and 10 µm in y: no side of one lies straight across from the other.

    A square pad turned 45° with its tip 5 µm above a ground plane: the edges at the tip lie straight across from
    the plane, so the gap is 5 µm.
    """
    corners = spacing(
        conductor("low", box(0, 0, 20, 20)), conductor("high", box(25, 30, 45, 50))
    )
    tip = spacing(
        conductor("diamond", ((20, 5), (30, 15), (20, 25), (10, 15))),
        conductor("plane", box(-20, -100, 60, 0)),
    )
    assert corners["low"].gap_um is None
    assert corners["high"].gap_um is None
    assert tip["diamond"].gap_um == 5.0
    assert tip["plane"].gap_um == 5.0


def test_a_hole_inside_one_conductor_is_no_gap():
    """A 100 µm ground square with a 4 µm hole, beside a pad 50 µm away: the hole is no gap, the pad's 50 µm is.

    The hole's sides, 48 µm from the outer sides, make the ground 48 µm wide there.
    """
    found = spacing(
        conductor("ground", box(0, 0, 100, 100), box(48, 48, 52, 52)),
        conductor("pad", box(150, 0, 170, 100)),
    )
    assert found["ground"] == ConductorSpacing(width_um=48.0, gap_um=50.0)


def test_metal_on_another_level_makes_no_gap():
    """A bridge 3 µm above the line does not count as a gap: only metal starting at the same height does."""
    found = spacing(
        conductor("line", box(0, 0, 100, 10)),
        conductor("bridge", box(40, 2, 60, 8), z_um=3.0),
    )
    assert found["line"].gap_um is None
    assert found["bridge"].gap_um is None


def test_a_triangle_has_no_width():
    """Every two sides of a triangle meet at a corner, so no two face each other."""
    found = spacing(conductor("triangle", ((0, 0), (30, 0), (0, 30))))
    assert found["triangle"] == ConductorSpacing(width_um=None, gap_um=None)


def test_a_conductor_touching_at_a_tip_is_no_gap_and_hides_none():
    """A pointed bar 2 µm wide whose tip touches the plane, and a pad 7 µm above the plane.

    The tip's two sides run against the plane's top and meet it at the tip: touching metal, no gap, whatever the
    ranking in floating point makes of it.  The plane's gap is the pad's 7 µm, and the bar's to the pad.
    """
    tip = 13.337
    bar = ((tip, 0), (tip + 1, 3), (tip + 1, 30), (tip - 1, 30), (tip - 1, 3))
    found = spacing(
        conductor("plane", box(-50, -100, 100, 0)),
        conductor("bar", bar),
        conductor("pad", box(60, 7, 80, 27)),
    )
    assert found["plane"].gap_um == 7.0
    assert found["pad"].gap_um == 7.0
    assert math.isclose(found["bar"].gap_um, 60 - (tip + 1), rel_tol=1e-12)
