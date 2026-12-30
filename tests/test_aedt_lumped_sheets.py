"""HFSS and Q3D prepare the plan's lumped sheets as Palace does: each marked, and cut to its rectangle (#361).

A lumped sheet is the sheet of a lumped element the plan declares: a ``LumpedPort`` or a ``LumpedElement`` of any R,
L and C.  Each layout goes through the AEDT preparation's own input step (``modeled_input`` for HFSS,
``q3d_input`` for Q3D) and the physical interpretation ``prepare_sgb_model`` runs on it, and through Palace
Electrostatic's preparation.  No model is built and AEDT never runs.
"""

from __future__ import annotations

import pytest
from test_palace_rectangular_ports import NETS, VACUUM_PADDING_UM, pad_and_electrode
from test_simulation_drc import MATERIALS, NO_VACUUM_STACK

from scgsim.aedt.preparation.lumped_elements import (
    hfss_driven_inputs,
    hfss_eigenmode_inputs,
    modeled_input,
    q3d_input,
)
from scgsim.aedt.preparation.modeling import interpret_geometry
from scgsim.geometry import GeometryPlan, LumpedElement, LumpedPort
from scgsim.geometry.models.regions import LUMPED_SHEET_KEY
from scgsim.palace import ElectrostaticSim

PARTITION_KEY = "rectangular_junction_partition"


def pad_snapshot(monkeypatch, elements):
    """The prepared plan of a square pad and an electrode joined by one sheet, with ``elements`` declared on it."""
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
    plan.set_lumped_elements(elements)
    return plan.prepare()


def interpreted(build_input, snapshot):
    """``build_input`` as the AEDT ``solid`` modeling interprets it, its sheets cut where they are bound."""
    effective, _, _ = interpret_geometry(build_input, snapshot.stack, "solid")
    return effective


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
def test_hfss_and_q3d_mark_and_cut_every_lumped_sheet_as_palace_does(
    monkeypatch, element
):
    """Whatever the element, HFSS and Q3D mark its sheet and cut it to the rectangle Palace Electrostatic cuts.

    The sheet is drawn 1 um into the pad, so the cut moves its end to the pad's edge: the sheet is the same in all
    three, and Q3D's metal is HFSS's.  Q3D leaves the element open, as Electrostatic does.
    """
    snapshot = pad_snapshot(monkeypatch, [element])
    hfss = interpreted(modeled_input(snapshot), snapshot)
    q3d = interpreted(q3d_input(snapshot), snapshot)
    sim = ElectrostaticSim()
    sim.set_plan(snapshot)
    palace = sim._geometry_request(snapshot).source.geometry_input  # noqa: SLF001 -- the preparation mesh() runs
    (authored,) = snapshot.geometry_input.port_sheet_regions
    sheets = [
        sheet for model in (hfss, q3d, palace) for sheet in model.port_sheet_regions
    ]
    assert len(sheets) == 3
    for sheet in sheets:
        assert sheet.metadata[LUMPED_SHEET_KEY] is True
        assert PARTITION_KEY in sheet.metadata
        assert sheet.exterior == sheets[0].exterior != authored.exterior
    assert q3d.polygons == hfss.polygons


def test_q3d_takes_an_open_element_and_hfss_refuses_it_by_name(monkeypatch):
    """Q3D leaves every element open, so its input is that of one with a value; neither HFSS calculation has an open one."""
    opened = pad_snapshot(monkeypatch, [LumpedElement("chip/P1", open_circuit=True)])
    given = pad_snapshot(monkeypatch, [LumpedElement("chip/P1", inductance_h=1e-9)])
    assert q3d_input(opened).polygons == q3d_input(given).polygons
    assert q3d_input(opened).port_sheet_regions == q3d_input(given).port_sheet_regions
    for inputs, calculation in (
        (hfss_eigenmode_inputs, "HFSS Eigenmode"),
        (hfss_driven_inputs, "HFSS Driven Terminal"),
    ):
        with pytest.raises(
            ValueError,
            match=rf"lumped element 'chip/P1' \(open circuit\), its sheet on layer .*: {calculation} does not take "
            "an open element",
        ):
            inputs(opened)


def test_q3d_keeps_a_sheet_that_carries_no_element_as_drawn(monkeypatch):
    """A sheet the plan declares nothing on is no lumped sheet: Q3D keeps it as drawn, as Palace Electrostatic does,
    and HFSS leaves it out."""
    snapshot = pad_snapshot(monkeypatch, [])
    (authored,) = snapshot.geometry_input.port_sheet_regions
    (sheet,) = q3d_input(snapshot).port_sheet_regions
    assert sheet == authored
    assert LUMPED_SHEET_KEY not in sheet.metadata
    assert modeled_input(snapshot).port_sheet_regions == ()
