"""A plan cuts its Grounds' flux-trap holes only when asked, and records that it did (Issue #341).

The OrcaPen SC PDK names, in each die-face M1 level's geometry, the layer that face's flux-trap holes are
drawn on (``flux_trap_hole_layer``).  ``GeometryPlan.set_flux_trap_holes`` decides whether they are cut from
the Ground; it is off by default.  Each case is a 200 um die drawn with GDSFactory: an 80 um opening in its
ground mask around a 40 um pad, and two 2 um holes in the ground.  The layer stack is a small public stand-in
for the PDK's, with or without the hole layer, and the Ground is the root's own or a registered child's.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from geometry_grid_fixtures import rectangle, ring_area

from scgsim.geometry import PhysicalLayerDeclaration, build_gds_stack_geometry_input

gf = pytest.importorskip("gdsfactory")

DIE_LAYER = (99, 0)
PAD_LAYER = (1, 0)
MASK_LAYER = (45, 0)
HOLE_LAYER = (44, 0)
DIE = rectangle(0.0, 0.0, 200.0, 200.0)
OPENING = rectangle(60.0, 60.0, 140.0, 140.0)
PAD = rectangle(80.0, 80.0, 120.0, 120.0)
HOLES = (rectangle(20.0, 20.0, 22.0, 22.0), rectangle(170.0, 30.0, 172.0, 32.0))
# The child occurrence is placed 300 um to the right of the root's origin.
SHIFT_UM = 300.0


def _level(name, material, interval, role, geometry=None):
    """One layer-stack level carrying its neutral physical declaration and, for M1, the PDK's Ground recipe."""
    declaration = PhysicalLayerDeclaration(
        name, name, {"level": name}, interval, material, "finite_volume", {}, {}
    )
    return SimpleNamespace(
        material=material,
        zmin=interval[0],
        thickness=interval[1] - interval[0],
        mesh_order=1,
        layer=gf.technology.LogicalLayer(layer=DIE_LAYER),
        info={
            "simulation_role": role,
            "include_in_component_simulation": True,
            "part_role": "signal",
            "physical_layer": declaration.to_payload(),
            **({"geometry": geometry} if geometry is not None else {}),
        },
    )


def _layer_stack(*, hole_layer):
    """The stand-in stack; M1 names the hole layer as the PDK does, or names none as a PDK before it."""
    recipe = {
        "geometry_source": "die_face_minus_ground_mask",
        "plane_bounds_ref": "substrate",
        **({"flux_trap_hole_layer": HOLE_LAYER} if hole_layer else {}),
    }
    return SimpleNamespace(
        layers={
            "VACUUM_REGION": _level(
                "VACUUM_REGION", "vacuum", (-10, 12), "solution_region"
            ),
            "substrate": _level("substrate", "Si", (-5, 0), "solution_region"),
            "M1": _level("M1", "PEC", (0, 0.2), "conductor", recipe),
        }
    )


def _die(*, holes):
    """The die: its outline, the mask opening, the pad and the flux-trap ``holes``."""
    die = gf.Component()
    die.add_polygon(DIE, layer=DIE_LAYER)
    die.add_polygon(OPENING, layer=MASK_LAYER)
    die.add_polygon(PAD, layer=PAD_LAYER)
    for hole in holes:
        die.add_polygon(hole, layer=HOLE_LAYER)
    die.info["component_semantics"] = {
        "schema_version": 2,
        "conductor_regions": [
            {
                "semantic_id": "PAD",
                "level": "M1",
                "gds_layer": list(PAD_LAYER),
                "geometry": {"geometry_source": "gds_polygon"},
            },
            {"semantic_id": "GROUND", "level": "M1", "gds_layer": list(MASK_LAYER)},
        ],
    }
    return die


def make_plan(monkeypatch, *, where, holes=HOLES, hole_layer=True):
    """A real, unprepared plan of the die, whose Ground is the root's own or a registered child's.

    Returns the plan and the qualified id prefix of the die's Entities.
    """
    from scgsim.geometry import GeometryPlan  # noqa: PLC0415 -- the plan needs the optional layout stack

    # Restore process-local PDK state after this public generic fixture.
    monkeypatch.setattr(
        gf.pdk,
        "_ACTIVE_PDK",
        gf.pdk._ACTIVE_PDK,  # noqa: SLF001 -- preserve the active PDK during test setup
    )
    gf.gpdk.PDK.activate()
    die = _die(holes=holes)
    if where == "root":
        component, prefix = die, "chip"
    else:
        component, prefix = gf.Component(), "chip/die"
        reference = component << die
        reference.move((SHIFT_UM, 0.0))
        component.info["component_semantics"] = {"schema_version": 2}
    plan = GeometryPlan(
        component,
        root_id="chip",
        layer_stack=_layer_stack(hole_layer=hole_layer),
        material_records={
            "PEC": {"kind": "conductor"},
            "vacuum": {"kind": "vacuum"},
            "Si": {"kind": "dielectric", "permittivity": 11.45},
        },
        coupon_padding_um=0.0,
    )
    if where != "root":
        plan.register_instance("chip/die", reference)
    plan.set_nets({"pad": (f"{prefix}/PAD",), "ground": (f"{prefix}/GROUND",)})
    return plan, prefix


def placed(ring, where):
    """A ring of the die where the plan places it: as drawn for the root, shifted for the child."""
    shift = 0.0 if where == "root" else SHIFT_UM
    return {(x + shift, y) for x, y in ring}


def ground_polygon(build_input, prefix):
    """The Ground's one polygon: the die, with the openings cut from it."""
    (polygon,) = (
        polygon
        for polygon in build_input.polygons
        if polygon.object_name == f"{prefix}/GROUND"
    )
    return polygon


def metal_area(polygon):
    """The metal of a polygon: its exterior minus its holes."""
    return ring_area(polygon.exterior) - sum(ring_area(hole) for hole in polygon.holes)


def rings(build_input):
    """Every polygon of an input as its id, exterior and holes, the geometry a solver receives."""
    return [
        (polygon.polygon_id, polygon.exterior, polygon.holes)
        for polygon in build_input.polygons
    ]


WHERE = pytest.mark.parametrize("where", ("root", "occurrence"))


@WHERE
def test_holes_off_by_default_give_the_ground_without_a_hole_layer(monkeypatch, where):
    """Acceptance 1: by default the drawn holes stay metal, exactly as in a layout and PDK without them."""
    plan, prefix = make_plan(monkeypatch, where=where)
    default = plan.prepare().geometry_input
    bare_plan, _ = make_plan(monkeypatch, where=where, holes=(), hole_layer=False)
    bare = bare_plan.prepare().geometry_input
    assert rings(default) == rings(bare)
    ground = ground_polygon(default, prefix)
    assert [set(hole) for hole in ground.holes] == [placed(OPENING, where)]
    assert metal_area(ground) == pytest.approx(200.0 * 200.0 - 80.0 * 80.0)


@WHERE
def test_holes_on_leave_no_metal_at_the_holes(monkeypatch, where):
    """Acceptance 2: with the holes on, the Ground is open at each hole and nothing else changes."""
    plan, prefix = make_plan(monkeypatch, where=where)
    plan.set_flux_trap_holes(True)
    cut = plan.prepare().geometry_input
    ground = ground_polygon(cut, prefix)
    assert sorted(map(sorted, map(set, ground.holes))) == sorted(
        sorted(placed(ring, where)) for ring in (OPENING, *HOLES)
    )
    assert metal_area(ground) == pytest.approx(
        200.0 * 200.0 - 80.0 * 80.0 - 2 * 2.0 * 2.0
    )
    plan.set_flux_trap_holes(False)
    kept = plan.prepare().geometry_input
    others = [row for row in rings(cut) if row[0] != ground.polygon_id]
    assert others == [row for row in rings(kept) if row[0] != ground.polygon_id]


@pytest.mark.parametrize("enabled", (False, True))
def test_the_choice_is_recorded_in_the_stack_and_the_input(monkeypatch, enabled):
    """Acceptance 3: the snapshot's stack, which a Palace run folder keeps beside its GDS, and its input record it."""
    plan, _ = make_plan(monkeypatch, where="root")
    plan.set_flux_trap_holes(enabled)
    snapshot = plan.prepare()
    assert snapshot.stack["metadata"]["flux_trap_holes"] is enabled
    assert snapshot.geometry_input.metadata["flux_trap_holes"] is enabled


def test_a_saved_stack_cuts_the_holes_it_records_and_none_without_the_field(
    monkeypatch, tmp_path
):
    """The saved pair is lowered as prepare() lowered it; a stack written before the field cuts no hole."""
    plan, prefix = make_plan(monkeypatch, where="root")
    plan.set_flux_trap_holes(True)
    snapshot = plan.prepare()
    gds = tmp_path / "design.gds"
    gds.write_bytes(snapshot.gds_bytes)
    saved = tmp_path / "design.stack.json"
    saved.write_text(json.dumps(snapshot.stack), encoding="utf-8")
    reread = build_gds_stack_geometry_input(gds_file=gds, stack_file=saved)
    assert (
        ground_polygon(reread, prefix).holes
        == ground_polygon(snapshot.geometry_input, prefix).holes
    )
    older = snapshot.stack
    del older["metadata"]["flux_trap_holes"]
    saved.write_text(json.dumps(older), encoding="utf-8")
    without = build_gds_stack_geometry_input(gds_file=gds, stack_file=saved)
    assert [set(hole) for hole in ground_polygon(without, prefix).holes] == [
        set(OPENING)
    ]
    assert "flux_trap_holes" not in without.metadata


def test_holes_on_without_a_hole_layer_are_refused(monkeypatch):
    """A PDK that names no hole layer would cut nothing while the record says holes; prepare() refuses."""
    plan, _ = make_plan(monkeypatch, where="root", hole_layer=False)
    plan.set_flux_trap_holes(True)
    with pytest.raises(ValueError, match="set_flux_trap_holes.*no die-face Ground"):
        plan.prepare()


def test_a_hole_breaking_a_layout_rule_is_refused_only_when_cut(monkeypatch):
    """A hole is a ground opening like any other: a crossed outline is refused on its layer when cut, unread when not."""
    bowtie = ((40.0, 20.0), (44.0, 24.0), (44.0, 20.0), (40.0, 24.0))
    plan, _ = make_plan(monkeypatch, where="root", holes=(*HOLES, bowtie))
    plan.prepare()
    plan.set_flux_trap_holes(True)
    with pytest.raises(ValueError, match="crosses itself: chip/GROUND on layer 44/0"):
        plan.prepare()


def test_the_switch_and_the_stack_field_take_only_booleans(monkeypatch, tmp_path):
    """``set_flux_trap_holes`` and a stack file's ``flux_trap_holes`` refuse anything but True or False."""
    plan, _ = make_plan(monkeypatch, where="root")
    with pytest.raises(TypeError, match="True or False"):
        plan.set_flux_trap_holes(1)
    snapshot = plan.prepare()
    gds = tmp_path / "design.gds"
    gds.write_bytes(snapshot.gds_bytes)
    stack = snapshot.stack
    stack["metadata"]["flux_trap_holes"] = "yes"
    saved = tmp_path / "design.stack.json"
    saved.write_text(json.dumps(stack), encoding="utf-8")
    with pytest.raises(TypeError, match="flux_trap_holes must be True or False"):
        build_gds_stack_geometry_input(gds_file=gds, stack_file=saved)


@pytest.mark.occt
@pytest.mark.parametrize("enabled", (False, True))
def test_an_aedt_handoff_records_the_choice_with_its_model(
    monkeypatch, tmp_path, enabled
):
    """Acceptance 3 for AEDT: the handoff's spec carries the choice in its model, which the receipt binds.

    Every AEDT handoff from a plan carries the SGB model prepared from the snapshot; Q3D stands for them here.
    """
    pytest.importorskip("OCP", reason="AEDT preparation exports the SGB STEP")
    from scgsim.aedt import (  # noqa: PLC0415 -- AEDT preparation needs the optional OCP
        MatrixRunControl,
        prepare_q3d_from_geometry,
    )
    from scgsim.aedt.preparation.sgb_model import PreparedSgbModel  # noqa: PLC0415 -- as above
    from scgsim.aedt.specs.parse import parse_aedt_spec  # noqa: PLC0415 -- as above

    plan, _ = make_plan(monkeypatch, where="root")
    plan.set_vacuum_region(padding=(0.0, 0.0, 10.0))
    plan.set_flux_trap_holes(enabled)
    handoff = prepare_q3d_from_geometry(
        plan.prepare(),
        aedt_version="2024.2",
        modeling="solid",
        output_dir=tmp_path / "run",
        project_name="Holes",
        design_name="Q3d",
        net_types={"pad": "Signal", "ground": "Ground"},
        physical_ground_nets=("ground",),
        run_control=MatrixRunControl("Setup1", frequency_ghz=6.0, maximum_passes=2),
    )
    payload = json.loads(handoff.spec_path.read_text())
    assert payload["model"]["flux_trap_holes"] is enabled
    spec = parse_aedt_spec(payload, base_dir=handoff.run_dir)
    assert spec.model.flux_trap_holes is enabled
    receipt = json.loads(handoff.receipt_path.read_text())
    assert receipt["source"]["sgb_model_sha256"] == spec.model.identity_sha256
    # A model payload written before the field is a model with no hole cut.
    older = dict(payload["model"])
    del older["flux_trap_holes"]
    assert PreparedSgbModel.from_payload(older).flux_trap_holes is False
