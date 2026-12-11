"""A component's ports reach the plan only through its ``component_semantics`` (Issue #342).

A PDK may draw ports for display, such as one on each conductor that names it in KLayout's Show Ports.
The plan reads only the ports the record names: a lumped element's sheet in ``ports``, and a conductor's
``selector_port``, whose center selects the conductor's polygon as ``selector_point_um`` would.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from test_simulation_drc import layout_plan

# Two pads on one layer, so each conductor needs a selector; the sheet across the gap is a lumped element.
METAL = (1, 0)
SHEET = (9, 0)
LABELS = (99, 0)
CENTERS = {"pad": (10.0, 10.0), "electrode": (45.0, 10.0)}


def device(monkeypatch, *, select_by_port=False, display_ports=False):
    """The two pads and their sheet, each conductor selected by its center point or by a port there.

    ``select_by_port`` draws a port named after each conductor at its center, on a label layer, and names
    it as the conductor's ``selector_port``.  ``display_ports`` adds ports the record never names: one of
    each kind a PDK might draw, on the label layer, on the metal edge and on the sheet's layer.
    """
    import gdsfactory as gf  # noqa: PLC0415 -- optional layout stack, imported only by the tests that need it

    # Restore process-local PDK state after this public generic fixture.
    monkeypatch.setattr(
        gf.pdk,
        "_ACTIVE_PDK",
        gf.pdk._ACTIVE_PDK,  # noqa: SLF001 -- preserve the active PDK during test setup
    )
    gf.gpdk.PDK.activate()
    component = gf.Component()
    component.add_polygon(((0, 0), (20, 0), (20, 20), (0, 20)), layer=METAL)
    component.add_polygon(((30, 0), (60, 0), (60, 20), (30, 20)), layer=METAL)
    component.add_polygon(((15, 8), (35, 8), (35, 12), (15, 12)), layer=SHEET)
    component.add_port(name="P1", center=(25, 10), width=4, orientation=0, layer=SHEET)
    if select_by_port:
        for conductor, center in CENTERS.items():
            component.add_port(
                name=conductor,
                center=center,
                width=1,
                orientation=0,
                layer=LABELS,
                port_type="placement",
            )
    if display_ports:
        component.add_port(
            name="label_pad", center=(10, 10), width=1, orientation=90, layer=LABELS
        )
        component.add_port(
            name="pad_edge",
            center=(0, 10),
            width=4,
            orientation=180,
            layer=METAL,
            port_type="electrical",
        )
        component.add_port(
            name="sheet_edge",
            center=(15, 10),
            width=4,
            orientation=180,
            layer=SHEET,
            port_type="optical",
        )
    component.info["component_semantics"] = {
        "schema_version": 2,
        "conductor_regions": [
            {
                "semantic_id": conductor,
                "level": "metal",
                "gds_layer": list(METAL),
                "geometry": (
                    {"selector_port": conductor}
                    if select_by_port
                    else {"selector_point_um": center}
                ),
            }
            for conductor, center in CENTERS.items()
        ],
        "ports": [{"name": "P1", "layer": list(SHEET), "target_layer": "metal"}],
    }
    return component


def placed(device_cell):
    """A chip holding ``device_cell`` turned by 90 degrees and moved, so a local point must be transformed."""
    import gdsfactory as gf  # noqa: PLC0415 -- optional layout stack, imported only by the tests that need it

    chip = gf.Component()
    reference = chip << device_cell
    reference.rotate(90)
    reference.move((100, 50))
    chip.info["component_semantics"] = {"schema_version": 2, "conductor_regions": []}
    return chip, {"chip/device": reference}


# What names the layout rather than the model: the GDS digest, which changes with every port the
# component draws, and the cell names, which two layouts built side by side cannot share.
LAYOUT_IDENTITY = {"gds_sha256", "top_cell_name", "selected_cell_name"}


def model(plan):
    """What the plan builds the model from: its prepared geometry, stack and lumped elements.

    The layout's identity is left out; the geometry, the stack and the elements must not change.
    """
    snapshot = plan.prepare()
    geometry = snapshot.geometry_input
    stack = snapshot.stack
    return (
        replace(geometry, metadata=_without_identity(geometry.metadata)),
        {**stack, "metadata": _without_identity(stack["metadata"])},
        snapshot.lumped_elements,
    )


def _without_identity(metadata):
    kept = {key: value for key, value in metadata.items() if key not in LAYOUT_IDENTITY}
    kept["source_occurrences"] = [
        {**row, "cell_name": None} for row in kept["source_occurrences"]
    ]
    return kept


def test_ports_the_record_does_not_name_leave_the_model_unchanged(monkeypatch):
    """Ports drawn for display, on a label layer, the metal or the sheet's layer, change nothing the plan builds."""
    bare = model(layout_plan(device(monkeypatch)))
    shown = model(layout_plan(device(monkeypatch, display_ports=True)))

    assert shown == bare


def test_a_conductor_selected_by_a_port_is_the_one_its_center_point_selects(
    monkeypatch,
):
    """A port at each pad's center selects the pad exactly as the center point does."""
    by_point = model(layout_plan(device(monkeypatch)))
    by_port = model(layout_plan(device(monkeypatch, select_by_port=True)))

    assert by_port == by_point


def test_a_selector_port_is_placed_with_its_occurrence(monkeypatch):
    """In a turned and moved occurrence, the port's center is placed as the point is: (10, 10) lands at (90, 60)."""
    chip, instances = placed(device(monkeypatch))
    by_point = model(layout_plan(chip, instances=instances))
    chip, instances = placed(device(monkeypatch, select_by_port=True))
    by_port = model(layout_plan(chip, instances=instances))
    pad = next(
        record
        for record in by_point[1]["layers"]
        if record["semantic_id"] == "chip/device/pad"
    )

    assert pad["geometry"]["selector_point_um"] == pytest.approx([90.0, 60.0])
    assert by_port == by_point


def test_a_conductor_that_gives_both_selectors_is_refused(monkeypatch):
    """A conductor gives one selector; a port and a point together are refused, not ranked."""
    component = device(monkeypatch, select_by_port=True)
    record = component.info["component_semantics"]["conductor_regions"][0]
    record["geometry"]["selector_point_um"] = CENTERS["pad"]

    with pytest.raises(
        ValueError, match="gives both selector_port and selector_point_um"
    ):
        _ = layout_plan(component).entities


def test_a_selector_port_the_component_lacks_is_refused_with_its_ports(monkeypatch):
    """A selector port the component does not have is refused with the conductor and the ports it has."""
    component = device(monkeypatch, select_by_port=True)
    record = component.info["component_semantics"]["conductor_regions"][0]
    record["geometry"]["selector_port"] = "PAD"

    with pytest.raises(
        ValueError,
        match=r"conductor_regions 'pad' selector_port: the port name must be a port of "
        r"the component, one of \['P1', 'electrode', 'pad'\], not 'PAD'",
    ):
        _ = layout_plan(component).entities


def test_a_lumped_port_the_component_lacks_is_refused_with_its_ports(monkeypatch):
    """A lumped element's port the component does not have is refused the same way, not with a KeyError."""
    component = device(monkeypatch)
    component.info["component_semantics"]["ports"][0]["name"] = "P2"

    with pytest.raises(
        ValueError,
        match=r"the port name must be a port of the component, one of \['P1'\]",
    ):
        _ = layout_plan(component).entities


def test_a_selector_port_outside_the_metal_selects_nothing(monkeypatch):
    """A port whose center misses the metal is refused where it lies, as a selector point there would be."""
    component = device(monkeypatch, select_by_port=True)
    component.ports["pad"].center = (25, 2)

    with pytest.raises(
        ValueError,
        match=r"chip/pad selector point \(25\.0, 2\.0\) matched 0 fused polygons",
    ):
        layout_plan(component).prepare()
