"""Palace makes every lumped port the central rectangle of its drawn sheet (the shared junction partition).

Each layout goes through ``EigenmodeSim``'s own preparation, and, where a claim is about the built
model, through the SGB geometry build that ``simulation_drc`` and ``mesh()`` share.  No mesher or
solver runs.
"""

from __future__ import annotations

import dataclasses
import json
import math

import pytest
from test_simulation_drc import MATERIALS, NO_VACUUM_STACK, layout_plan, two_pads

import scgsim.palace.source.workflow as workflow
from scgsim.geometry import (
    GeometryPlan,
    LumpedElement,
    LumpedPort,
    RectangularJunctionSpec,
)
from scgsim.geometry.models.regions import LUMPED_SHEET_KEY
from scgsim.palace import EigenmodeSim, ElectrostaticSim

# (x, y, z) padding in um for the vacuum a model needs; the tests read ports, not the air around them.
VACUUM_PADDING_UM = (0.0, 0.0, 1000.0)
PAD_RADIUS_UM = 100.0
PAD_VERTICES = 1024
# The PDK's circular pad draws its circles with 256 points.
OPENING_VERTICES = 256
ELECTRODE_X_UM = 120.0
SHEET_HALF_WIDTH_UM = 1.0
GRID_UM = 0.001
# The class A wall-column limit of the meshing stage, 10 grid steps (issue 125).
STEP_LIMIT_UM = 10 * GRID_UM
NETS = {"pad": ("chip/pad",), "electrode": ("chip/electrode",)}


def pad_and_electrode(
    monkeypatch,
    *,
    round_pad: bool,
    exact_arc: bool = False,
    round_back: bool = False,
    chord_facing_sides: int | None = None,
):
    """A pad and a straight electrode 20 um away, joined by a 2 um lumped-port sheet.

    The round pad is a 1024-sided polygon of radius 100 um; with ``exact_arc`` it also carries
    the authored circle, as the PDK's circular pad does, so SGB builds the exact arc.  The square
    pad has a straight edge at x = 100 um; with ``round_back`` its back half, away from the
    port, is a semicircle of radius 100 um declared as an exact arc.  ``chord_facing_sides``
    draws the round pad with that many sides instead, turned by half a side so that a chord's
    midpoint faces the port.  The sheet starts inside the pad and ends 1 um inside the
    electrode.
    """
    import gdsfactory as gf  # noqa: PLC0415 -- optional layout stack, imported only by the tests that need it

    monkeypatch.setattr(
        gf.pdk,
        "_ACTIVE_PDK",
        gf.pdk._ACTIVE_PDK,  # noqa: SLF001 -- preserve the active PDK during test setup
    )
    gf.gpdk.PDK.activate()
    component = gf.Component()
    if round_pad:
        sides = chord_facing_sides or PAD_VERTICES
        turn = math.pi / sides if chord_facing_sides else 0.0
        pad = [
            (
                PAD_RADIUS_UM * math.cos(2 * math.pi * i / sides + turn),
                PAD_RADIUS_UM * math.sin(2 * math.pi * i / sides + turn),
            )
            for i in range(sides)
        ]
        sheet_start = PAD_RADIUS_UM * math.cos(turn) - 0.1
    elif round_back:
        back = [
            (
                -PAD_RADIUS_UM * math.sin(math.pi * i / PAD_VERTICES),
                PAD_RADIUS_UM * math.cos(math.pi * i / PAD_VERTICES),
            )
            for i in range(1, PAD_VERTICES)
        ]
        pad = [(0, -100), (100, -100), (100, 100), (0, 100), *back]
        sheet_start = 99.0
    else:
        pad = [(-100, -100), (100, -100), (100, 100), (-100, 100)]
        sheet_start = 99.0
    component.add_polygon(pad, layer=(1, 0))
    component.add_polygon(
        [(ELECTRODE_X_UM, -30), (150, -30), (150, 30), (ELECTRODE_X_UM, 30)],
        layer=(2, 0),
    )
    # An undeclared die outline keeps the substrate edge clear of the pad: a polygon circle
    # touching it would leave a wedge of half a vertex turn, which the meshing stage refuses.
    component.add_polygon(
        [(-110, -110), (160, -110), (160, 110), (-110, 110)], layer=(50, 0)
    )
    sheet_end = ELECTRODE_X_UM + 1.0
    component.add_polygon(
        [
            (sheet_start, -SHEET_HALF_WIDTH_UM),
            (sheet_end, -SHEET_HALF_WIDTH_UM),
            (sheet_end, SHEET_HALF_WIDTH_UM),
            (sheet_start, SHEET_HALF_WIDTH_UM),
        ],
        layer=(9, 0),
    )
    component.add_port(
        name="P1",
        center=((sheet_start + sheet_end) / 2, 0),
        width=2 * SHEET_HALF_WIDTH_UM,
        orientation=0,
        layer=(9, 0),
    )
    semantics = {
        "schema_version": 2,
        "conductor_regions": [
            {
                "semantic_id": "pad",
                "level": "metal",
                "gds_layer": [1, 0],
                "geometry": {
                    "geometry_source": "gds_polygon",
                    "selector_point_um": (0.0, 0.0),
                },
            },
            {
                "semantic_id": "electrode",
                "level": "metal",
                "gds_layer": [2, 0],
                "geometry": {
                    "geometry_source": "gds_polygon",
                    "selector_point_um": (135.0, 0.0),
                },
            },
        ],
        "ports": [{"name": "P1", "layer": [9, 0], "target_layer": "metal"}],
    }
    if exact_arc:
        r = PAD_RADIUS_UM
        semantics["boundary_curves"] = [
            {
                "boundary_id": "PAD_OUTER",
                "entity_id": "pad",
                "selector_point_um": (0.0, 0.0),
                "role": "outer",
                "curves": [
                    {"kind": "circular_arc", "points_um": [[r, 0], [0, r], [-r, 0]]},
                    {"kind": "circular_arc", "points_um": [[-r, 0], [0, -r], [r, 0]]},
                ],
            }
        ]
    if round_back:
        r = PAD_RADIUS_UM
        semantics["boundary_curves"] = [
            {
                "boundary_id": "PAD_OUTER",
                "entity_id": "pad",
                "selector_point_um": (0.0, 0.0),
                "role": "outer",
                "curves": [
                    {"kind": "line_segment", "points_um": [[0, -r], [r, -r]]},
                    {"kind": "line_segment", "points_um": [[r, -r], [r, r]]},
                    {"kind": "line_segment", "points_um": [[r, r], [0, r]]},
                    {"kind": "circular_arc", "points_um": [[0, r], [-r, 0], [0, -r]]},
                ],
            }
        ]
    component.info["component_semantics"] = semantics
    return component


def eigenmode_sim(component, nets=NETS):
    """An ``EigenmodeSim`` on the component's plan with its one lumped port, as a user sets it up."""
    plan = GeometryPlan(
        component,
        root_id="chip",
        layer_stack=NO_VACUUM_STACK,
        material_records=MATERIALS,
        coupon_padding_um=0.0,
    )
    plan.set_nets(nets)
    plan.set_vacuum_region(VACUUM_PADDING_UM)
    sim = EigenmodeSim()
    plan.set_lumped_elements([LumpedElement("chip/P1", inductance_h=1e-9)])
    sim.set_plan(plan.prepare())
    return sim


def prepared_port(sim):
    """The prepared geometry input of the simulation, with its one port region and partition record."""
    request = sim._geometry_request(sim._plan)  # noqa: SLF001 -- the preparation mesh() runs
    prepared = request.source.geometry_input
    (region,) = prepared.port_sheet_regions
    record = prepared.metadata["junction_partitions"][
        region.metadata["rectangular_junction_partition"]
    ]
    return prepared, region, record


def built_sidecar(monkeypatch, component, nets=NETS):
    """The sidecar of the SGB build ``simulation_drc`` makes, read before its folder is removed."""
    sidecars = []
    real = EigenmodeSim._build_geometry  # noqa: SLF001 -- the geometry half the check runs

    def recording(self, output_dir):
        geometry = real(self, output_dir)
        sidecars.append(json.loads(geometry.artifacts.sidecar.read_bytes()))
        return geometry

    monkeypatch.setattr(EigenmodeSim, "_build_geometry", recording)
    assert EigenmodeSim.simulation_drc(
        layout_plan(component, layer_stack=NO_VACUUM_STACK, nets=nets)
    ).passed
    (sidecar,) = sidecars
    return sidecar


def port_group(sidecar):
    """The one lumped-port physical group of a sidecar."""
    (group,) = [
        group for name, group in sidecar["group"].items() if name.startswith("PORT::")
    ]
    return group


def assert_rectangle_along_x(exterior):
    """Four corners, two x and two y: its bounding-box length is its length along the port direction."""
    xs = {x for x, _ in exterior}
    ys = {y for _, y in exterior}
    assert len(exterior) == 4
    assert len(xs) == 2
    assert ys == {-SHEET_HALF_WIDTH_UM, SHEET_HALF_WIDTH_UM}
    return min(xs), max(xs)


def end_piece(prepared, end):
    """The emitted end piece of one partition end: its x range, y range and corner count."""
    (polygon,) = [p for p in prepared.polygons if p.polygon_id == end["polygon_id"]]
    xs = {x for x, _ in polygon.exterior}
    ys = {y for _, y in polygon.exterior}
    return (min(xs), max(xs)), (min(ys), max(ys)), len(polygon.exterior)


@pytest.mark.parametrize("exact_arc", [False, True], ids=["polyline", "exact-arc"])
def test_a_port_on_a_round_pad_is_a_rectangle_whose_ends_join_their_conductors(
    monkeypatch, exact_arc
):
    """The port face is the central rectangle; the end piece on the round pad is pad metal.

    Where SGB rebuilds the pad as an exact circle the end piece is the drawn sheet from its start
    to the cut, overlapping the pad; on the polygon pad it is the free part of the sheet up to
    the cut.  The straight electrode edge is the cut itself, so its end piece is empty.
    """
    component = pad_and_electrode(monkeypatch, round_pad=True, exact_arc=exact_arc)
    prepared, region, record = prepared_port(eigenmode_sim(component))
    start, end = assert_rectangle_along_x(region.exterior)
    assert end == pytest.approx(ELECTRODE_X_UM)
    assert start > PAD_RADIUS_UM
    entities = {entity.semantic_id: entity for entity in prepared.entities}
    pad_end, electrode_end = record["ends"]
    assert (pad_end["source_entity_id"], pad_end["net_id"]) == ("chip/pad", "pad")
    assert pad_end["polygon_id"] in entities["chip/pad"].polygon_ids
    assert (electrode_end["source_entity_id"], electrode_end["net_id"]) == (
        "chip/electrode",
        "electrode",
    )
    assert electrode_end["empty_residual"]
    assert not electrode_end["landing"]
    assert pad_end["landing"] == exact_arc
    half = (-SHEET_HALF_WIDTH_UM, SHEET_HALF_WIDTH_UM)
    xs, ys, corners = end_piece(prepared, pad_end)
    assert ys == half
    assert xs[1] == pytest.approx(start)
    if exact_arc:
        assert (xs[0], corners) == (pytest.approx(PAD_RADIUS_UM - 0.1), 4)
    else:
        # The free part starts where the pad polygon leaves the sheet sides, near 99.995 um.
        assert PAD_RADIUS_UM - 0.01 < xs[0] < PAD_RADIUS_UM
    # SGB builds the same rectangle as the port face: its area is the rectangle's.
    group = port_group(built_sidecar(monkeypatch, component))
    assert group["area_um2"] == pytest.approx(
        (end - start) * 2 * SHEET_HALF_WIDTH_UM, abs=1e-9
    )


def test_a_round_pad_whose_chord_faces_the_port_is_cut_beyond_its_exact_arc(
    monkeypatch,
):
    """A 64-sided pad turns a chord to the port, 120 nm inside the exact circle SGB builds.

    The cut is measured from the arc, not the chord: it lies beyond the arc's reach at the
    sheet's centre line, 10 grid steps past where the arc meets the sheet sides, as on the
    1024-sided pad, so the port face stays clear of the pad and SGB builds it.
    """
    component = pad_and_electrode(
        monkeypatch, round_pad=True, exact_arc=True, chord_facing_sides=64
    )
    _, region, record = prepared_port(eigenmode_sim(component))
    start, end = assert_rectangle_along_x(region.exterior)
    assert start == pytest.approx(99.995 + STEP_LIMIT_UM)
    assert end == pytest.approx(ELECTRODE_X_UM)
    pad_end, _ = record["ends"]
    assert pad_end["landing"]
    group = port_group(built_sidecar(monkeypatch, component))
    assert group["area_um2"] == pytest.approx(
        (end - start) * 2 * SHEET_HALF_WIDTH_UM, abs=1e-9
    )


@pytest.mark.parametrize("exact_arc", [False, True], ids=["polyline", "exact-arc"])
def test_the_cut_on_a_round_pad_is_the_first_whose_steps_reach_the_class_a_limit(
    monkeypatch, exact_arc
):
    """From the largest rectangle the pad-side cut moves one grid step at a time until both side steps are 10 steps."""
    component = pad_and_electrode(monkeypatch, round_pad=True, exact_arc=exact_arc)
    _, region, record = prepared_port(eigenmode_sim(component))
    checks = [
        check
        for check in record["candidate_checks"]
        if check["side"] == "A" and check["valid"]
    ]
    largest, *moved = checks
    assert moved, (
        "the largest rectangle already passed; the case does not test the rule"
    )
    assert all(step < STEP_LIMIT_UM for step in largest["side_steps_um"])
    chosen = checks[-1]
    assert all(step >= STEP_LIMIT_UM - 1e-12 for step in chosen["side_steps_um"])
    assert all(
        any(step < STEP_LIMIT_UM - 1e-12 for step in check["side_steps_um"])
        for check in checks[:-1]
    )
    assert [check["index"] for check in checks] == list(
        range(largest["index"], chosen["index"] + 1)
    )
    assert record["terminal_step_limit_um"] == pytest.approx(STEP_LIMIT_UM)
    start, _ = assert_rectangle_along_x(region.exterior)
    assert start == pytest.approx(
        record["local_origin_projection_um"][0] + chosen["actual_s_um"]
    )
    if exact_arc:
        # Measured where SGB builds the arc: it meets y = +-1 um at sqrt(100^2 - 1), on the grid at 99.995 um.
        assert start == pytest.approx(99.995 + STEP_LIMIT_UM)


@pytest.mark.parametrize("round_back", [False, True], ids=["square", "round-back"])
def test_a_port_between_straight_edges_keeps_its_face_and_conductors(
    monkeypatch, round_back
):
    """On straight edges the cuts are the conductor edges: the face and the conductors are those built before.

    An exact arc elsewhere on the pad, away from the port, changes nothing at the port.
    """
    component = pad_and_electrode(monkeypatch, round_pad=False, round_back=round_back)
    prepared, region, record = prepared_port(eigenmode_sim(component))
    assert assert_rectangle_along_x(region.exterior) == pytest.approx(
        (100.0, ELECTRODE_X_UM)
    )
    assert [(end["empty_residual"], end["landing"]) for end in record["ends"]] == [
        (True, False),
        (True, False),
    ]
    partitioned = built_sidecar(monkeypatch, component)
    monkeypatch.undo()
    # Preparation as it was before every port was partitioned: the sheet whole, its landings cut by SGB.  A
    # whole sheet is no lumped sheet, whose bands need its rectangle; this model has no bands anyway.
    monkeypatch.setattr(
        workflow,
        "with_rectangular_ports",
        lambda build_input, _sheet_ids: build_input,
    )
    monkeypatch.setattr(
        workflow, "with_lumped_sheets", lambda build_input, _sheet_ids: build_input
    )
    component = pad_and_electrode(monkeypatch, round_pad=False, round_back=round_back)
    whole = built_sidecar(monkeypatch, component)

    def conductors_and_port(sidecar):
        return {
            name: (group.get("area_um2"), group.get("entities"), group.get("face_kind"))
            for name, group in sidecar["group"].items()
        }

    assert conductors_and_port(partitioned) == conductors_and_port(whole)
    assert partitioned["summary"]["counts"] == whole["summary"]["counts"]


def test_a_port_on_conductors_without_a_net_joins_each_end_to_its_own_conductor(
    monkeypatch,
):
    """A conductor without a Net is a Net of its own, keyed by its Entity, as SGB keys it."""
    component = two_pads(monkeypatch, gap_um=10.0, port=True)
    plan = GeometryPlan(
        component,
        root_id="chip",
        layer_stack=NO_VACUUM_STACK,
        material_records=MATERIALS,
        coupon_padding_um=0.0,
    )
    plan.set_vacuum_region(VACUUM_PADDING_UM)
    sim = EigenmodeSim()
    plan.set_lumped_elements([LumpedElement("chip/P1", inductance_h=1e-9)])
    sim.set_plan(plan.prepare())
    _, _, record = prepared_port(sim)
    assert [(end["source_entity_id"], end["net_id"]) for end in record["ends"]] == [
        ("chip/pad_0000", "chip/pad_0000"),
        ("chip/electrode_0000", "chip/electrode_0000"),
    ]
    assert EigenmodeSim.simulation_drc(
        layout_plan(component, layer_stack=NO_VACUUM_STACK)
    ).passed


def pad_in_round_opening(monkeypatch, boundary_selectors=((0.0, 0.0), (160.0, 0.0))):
    """A round pad in a round ground opening, both declared as exact circles, as the PDK's circular pad.

    Pad radius 100 um, opening radius 120 um, 256-sided polygons; the 2 um sheet enters the pad
    by 1 nm at its corners and the ground by 1 nm at its centre line.  ``boundary_selectors``
    are the selector points of the pad's and the ground's exact boundaries.
    """
    import gdsfactory as gf  # noqa: PLC0415 -- optional layout stack, imported only by the tests that need it
    import gdstk  # noqa: PLC0415 -- optional layout stack, imported only by the tests that need it

    monkeypatch.setattr(
        gf.pdk,
        "_ACTIVE_PDK",
        gf.pdk._ACTIVE_PDK,  # noqa: SLF001 -- preserve the active PDK during test setup
    )
    gf.gpdk.PDK.activate()

    def circle(radius):
        return [
            (
                radius * math.cos(2 * math.pi * i / OPENING_VERTICES),
                radius * math.sin(2 * math.pi * i / OPENING_VERTICES),
            )
            for i in range(OPENING_VERTICES)
        ]

    def arcs(radius, sign):
        return [
            {
                "kind": "circular_arc",
                "points_um": [[radius, 0], [0, sign * radius], [-radius, 0]],
            },
            {
                "kind": "circular_arc",
                "points_um": [[-radius, 0], [0, -sign * radius], [radius, 0]],
            },
        ]

    component = gf.Component()
    component.add_polygon(circle(PAD_RADIUS_UM), layer=(1, 0))
    (ground,) = gdstk.boolean(
        gdstk.rectangle((-200, -200), (200, 200)),
        gdstk.Polygon(circle(ELECTRODE_X_UM)),
        "not",
    )
    component.add_polygon(ground.points, layer=(2, 0))
    sheet_start = math.sqrt(PAD_RADIUS_UM**2 - SHEET_HALF_WIDTH_UM**2) - 0.001
    sheet_end = ELECTRODE_X_UM + 0.001
    component.add_polygon(
        [
            (sheet_start, -SHEET_HALF_WIDTH_UM),
            (sheet_end, -SHEET_HALF_WIDTH_UM),
            (sheet_end, SHEET_HALF_WIDTH_UM),
            (sheet_start, SHEET_HALF_WIDTH_UM),
        ],
        layer=(9, 0),
    )
    component.add_port(
        name="P1",
        center=((sheet_start + sheet_end) / 2, 0),
        width=2 * SHEET_HALF_WIDTH_UM,
        orientation=0,
        layer=(9, 0),
    )
    ground_selector = (160.0, 0.0)
    component.info["component_semantics"] = {
        "schema_version": 2,
        "conductor_regions": [
            {
                "semantic_id": "pad",
                "level": "metal",
                "gds_layer": [1, 0],
                "geometry": {
                    "geometry_source": "gds_polygon",
                    "selector_point_um": (0.0, 0.0),
                },
            },
            {
                "semantic_id": "ground",
                "level": "metal",
                "gds_layer": [2, 0],
                "geometry": {
                    "geometry_source": "gds_polygon",
                    "selector_point_um": ground_selector,
                },
            },
        ],
        "ports": [{"name": "P1", "layer": [9, 0], "target_layer": "metal"}],
        "boundary_curves": [
            {
                "boundary_id": "PAD_OUTER",
                "entity_id": "pad",
                "selector_point_um": boundary_selectors[0],
                "role": "outer",
                "curves": arcs(PAD_RADIUS_UM, 1),
            },
            {
                "boundary_id": "GROUND_OPENING",
                "entity_id": "ground",
                "selector_point_um": boundary_selectors[1],
                "role": "hole",
                "hole_index": 0,
                "curves": arcs(ELECTRODE_X_UM, -1),
            },
        ],
    }
    return component


def test_a_port_ending_in_a_round_opening_meets_the_exact_arc(monkeypatch):
    """The ground end piece reaches the sheet's end, so it meets the exact opening, not only the polygon's chords.

    Cut from the polygon alone, the end piece would touch the exact ground at one point, a
    non-manifold pinch.  Both steps are 10 grid steps on the arcs SGB builds.
    """
    component = pad_in_round_opening(monkeypatch)
    nets = {"pad": ("chip/pad",), "ground": ("chip/ground",)}
    prepared, region, record = prepared_port(eigenmode_sim(component, nets))
    start, end = assert_rectangle_along_x(region.exterior)
    # The exact arcs meet y = +-1 um at 99.99499987 and 119.99583326 um, on the grid 99.995 and 119.996.
    assert (start, end) == pytest.approx(
        (99.995 + STEP_LIMIT_UM, 119.996 - STEP_LIMIT_UM)
    )
    pad_end, ground_end = record["ends"]
    assert pad_end["landing"] and ground_end["landing"]
    # Both end pieces reach the sheet's own ends, inside the exact pad and the exact ground.
    assert end_piece(prepared, pad_end)[0][1] == pytest.approx(start)
    assert end_piece(prepared, ground_end)[0] == pytest.approx(
        (end, ELECTRODE_X_UM + 0.001)
    )
    group = port_group(built_sidecar(monkeypatch, component, nets))
    assert group["area_um2"] == pytest.approx(
        (end - start) * 2 * SHEET_HALF_WIDTH_UM, abs=1e-9
    )


def test_a_boundary_selector_inside_a_landing_end_binds_the_authored_ring(monkeypatch):
    """A selector point a landing end piece overlaps still names one polygon: the authored one.

    The pad's boundary selector lies at (99.997, 0) and the ground's at (120.0005, 0): inside the
    drawn terminals and inside their landing end pieces.  SGB builds, and the exact arcs it
    carries are those of the authored polygons (index 0), not of the end pieces.
    """
    component = pad_in_round_opening(
        monkeypatch, boundary_selectors=((99.997, 0.0), (120.0005, 0.0))
    )
    nets = {"pad": ("chip/pad",), "ground": ("chip/ground",)}
    _, _, record = prepared_port(eigenmode_sim(component, nets))
    assert all(end["landing"] for end in record["ends"])
    carriers = json.dumps(built_sidecar(monkeypatch, component, nets)["carrier"])
    assert "chip/pad/polygon0/ring0/arc" in carriers
    assert "chip/ground/polygon0/ring1/arc" in carriers
    assert "/polygon1/ring0/arc" not in carriers


def test_a_plan_request_for_a_port_the_simulation_did_not_select_is_dropped(
    monkeypatch,
):
    """The plan may name more port sheets than the simulation selects; only the selected ones are partitioned."""
    component = pad_and_electrode(monkeypatch, round_pad=False)
    inputs = []
    real = workflow.with_rectangular_ports

    def recording(build_input, sheet_ids):
        inputs.append(build_input)
        return real(build_input, sheet_ids)

    monkeypatch.setattr(workflow, "with_rectangular_ports", recording)
    prepared, region, _ = prepared_port(eigenmode_sim(component))
    (selected,) = (
        RectangularJunctionSpec.from_payload(item)
        for item in prepared.metadata["rectangular_junctions"]
    )
    unselected = dataclasses.replace(
        selected,
        junction_id=f"{selected.junction_id}_unselected",
        port_sheet_id="chip/P2",
    )
    (before,) = inputs
    with_stale = dataclasses.replace(
        before,
        metadata={
            **before.metadata,
            "rectangular_junctions": (unselected.to_payload(),),
        },
    )
    result = real(with_stale)
    assert [
        item["port_sheet_id"] for item in result.metadata["rectangular_junctions"]
    ] == [region.port_sheet_id]


@pytest.mark.parametrize(
    "element",
    [
        LumpedElement("chip/P1", inductance_h=1e-9),
        LumpedElement("chip/P1", resistance_ohm=50.0),
        LumpedElement("chip/P1", capacitance_f=1e-15),
        LumpedPort("chip/P1", reference_net="electrode", impedance_ohm=50.0),
    ],
    ids=["junction", "resistor", "capacitor", "excitation-port"],
)
def test_electrostatic_cuts_and_marks_every_lumped_sheet_as_eigenmode_does(
    monkeypatch, element
):
    """An Electrostatic model cuts the sheet of every lumped element to the rectangle Eigenmode cuts, so both build
    the same metal.

    The sheet is drawn 1 um into the pad, so the cut moves its end to the pad's edge in both, and the sheet is marked
    as a lumped sheet in both, so the SA bands beside it are measured from its edges, whatever the element: a
    junction, an R or a C alone, or an excitation port (#358, #359, #361).  The rectangle stays open in
    Electrostatic.
    """
    component = pad_and_electrode(monkeypatch, round_pad=False)
    plan = GeometryPlan(
        component,
        root_id="chip",
        layer_stack=NO_VACUUM_STACK,
        material_records=MATERIALS,
        coupon_padding_um=0.0,
    )
    plan.set_nets(NETS)
    plan.set_vacuum_region(VACUUM_PADDING_UM)
    plan.set_lumped_elements([element])
    snapshot = plan.prepare()
    prepared = {}
    for problem in (ElectrostaticSim, EigenmodeSim):
        sim = problem()
        sim.set_plan(snapshot)
        prepared[problem] = sim._geometry_request(snapshot).source.geometry_input  # noqa: SLF001 -- the preparation mesh() runs
    electrostatic, eigenmode = prepared[ElectrostaticSim], prepared[EigenmodeSim]
    (es_sheet,) = electrostatic.port_sheet_regions
    (em_sheet,) = eigenmode.port_sheet_regions
    (authored,) = snapshot.geometry_input.port_sheet_regions
    assert em_sheet.metadata[LUMPED_SHEET_KEY] is True
    assert es_sheet.metadata[LUMPED_SHEET_KEY] is True
    assert es_sheet.exterior == em_sheet.exterior != authored.exterior
    assert electrostatic.polygons == eigenmode.polygons


def test_electrostatic_keeps_a_sheet_that_carries_no_element_as_drawn(monkeypatch):
    """A sheet the plan declares no element on is no lumped sheet: Electrostatic keeps it as drawn, unmarked and uncut."""
    component = pad_and_electrode(monkeypatch, round_pad=False)
    plan = GeometryPlan(
        component,
        root_id="chip",
        layer_stack=NO_VACUUM_STACK,
        material_records=MATERIALS,
        coupon_padding_um=0.0,
    )
    plan.set_nets(NETS)
    plan.set_vacuum_region(VACUUM_PADDING_UM)
    snapshot = plan.prepare()
    sim = ElectrostaticSim()
    sim.set_plan(snapshot)
    prepared = sim._geometry_request(snapshot).source.geometry_input  # noqa: SLF001 -- the preparation mesh() runs
    (sheet,) = prepared.port_sheet_regions
    (authored,) = snapshot.geometry_input.port_sheet_regions
    assert sheet.exterior == authored.exterior
    assert LUMPED_SHEET_KEY not in sheet.metadata
    assert "rectangular_junction_partition" not in sheet.metadata
