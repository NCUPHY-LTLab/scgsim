"""A component's ports reach the plan only through its ``component_semantics`` (Issue #342).

A PDK may draw ports for display, such as OrcaPen SC PDK's Net ports, one ``net:<semantic_id>`` port at
each conductor's selector point for KLayout's Show Ports.  The plan reads only the ports the record's
``ports`` name, the sheets of lumped elements.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from test_simulation_drc import layout_plan

# Two pads on one layer, each picked by its center; the sheet across the gap is a lumped element.
METAL = (1, 0)
SHEET = (9, 0)
CENTERS = {"pad": (10.0, 10.0), "electrode": (45.0, 10.0)}
# What names the layout rather than the model: the GDS digest, which changes with every port the
# component draws, and the cell names, which two layouts built side by side cannot share.
LAYOUT_IDENTITY = {"gds_sha256", "top_cell_name", "selected_cell_name"}


def device(monkeypatch, *, display_ports=False):
    """The two pads and their sheet; ``display_ports`` adds ports the record never names.

    The display ports are one of each kind a PDK might draw: a Net port on the metal at each
    conductor's selector point, a routing port on the metal's edge and a port on the sheet's layer.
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
    if display_ports:
        for conductor, center in CENTERS.items():
            component.add_port(
                name=f"net:{conductor}",
                center=center,
                width=1,
                orientation=0,
                layer=METAL,
                port_type="placement",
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
                "geometry": {"selector_point_um": center},
            }
            for conductor, center in CENTERS.items()
        ],
        "ports": [{"name": "P1", "layer": list(SHEET), "target_layer": "metal"}],
    }
    return component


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
    """Net ports at the selector points, a routing port and a port on the sheet's layer change nothing."""
    bare = model(layout_plan(device(monkeypatch)))
    shown = model(layout_plan(device(monkeypatch, display_ports=True)))

    assert shown == bare


def test_a_lumped_port_the_component_lacks_is_refused_with_its_ports(monkeypatch):
    """A lumped element's port the component does not have is refused with the ports it has, not a KeyError."""
    component = device(monkeypatch)
    component.info["component_semantics"]["ports"][0]["name"] = "P2"

    with pytest.raises(
        ValueError,
        match=r"ports: name must be a port of the component, one of \['P1'\], not 'P2'",
    ):
        _ = layout_plan(component).entities
