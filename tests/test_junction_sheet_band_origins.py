"""A junction's sheet on the public PDK pads: one model in Electrostatic and Eigenmode, its edges SA band origins (#359).

Each model is built as ``mesh()`` builds it, up to the SGB geometry: the simulation's preparation
(``layout_geometry_request``) and the geometry build (``build_route_geometry``).  Nothing is meshed or solved.  The
Electrostatic config is built from the groups of its sidecar, as ``write_config`` builds it from the mesh's.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import scgsim.palace.source.workflow as workflow
from scgsim.contracts.sgb_sidecar import read_sidecar
from scgsim.geometry import GeometryPlan, LumpedElement
from scgsim.palace import ElectrostaticSim
from scgsim.palace.config.config import build_electrostatic_config
from scgsim.palace.config.config_records import (
    ConfigInput,
    ElectrostaticSettings,
    TerminalBinding,
)
from scgsim.palace.mesh.build import build_route_geometry
from scgsim.palace.mesh.physical_groups import groups_from_sidecar
from scgsim.palace.source.layout_ports import layout_geometry_request
from scgsim.palace.source.lumped_elements import eigenmode_ports
from scgsim.palace.source.workflow import GeometrySettings

MARGINS_UM = [0.5, 1.0]
JUNCTION = "chip/o_junction_lumped"
JUNCTION_WIDTH_UM = 2.0
SA_BANDS = "SA::D0_SUBSTRATE|VACUUM_REGION__interface::band="
# The plan vacuum of the PDK's single-die Palace notebooks.
NOTEBOOK_VACUUM_UM = (250.0, 250.0, 1000.0)


def pad_plan(cell: str):
    """The prepared plan of a public PDK pad with a 10 nH junction, banded at 0.5 and 1 um on MA, MS and SA."""
    pytest.importorskip("gdsfactory", reason="the PDK cells need gdsfactory")
    pdk = pytest.importorskip(
        "orcapen_sc_pdk", reason="public OrcaPen SC PDK is not installed"
    )
    from orcapen_sc_pdk.cells.simulation import scgsim as cells  # noqa: PLC0415 -- optional PDK, imported only when installed.
    from orcapen_sc_pdk.materials import get_material_records  # noqa: PLC0415 -- optional PDK, imported only when installed.
    from orcapen_sc_pdk.tech import get_single_die_layer_stack  # noqa: PLC0415 -- optional PDK, imported only when installed.

    pdk.activate()
    component = (
        cells.circular_pad_capacitor(junction_width_um=JUNCTION_WIDTH_UM)
        if cell == "circular"
        else cells.square_pad_capacitor(
            pad_side_um=200.0,
            gap_um=20.0,
            die_side_um=1000.0,
            junction_width_um=JUNCTION_WIDTH_UM,
        )
    )
    plan = GeometryPlan(
        component=component,
        root_id="chip",
        layer_stack=get_single_die_layer_stack(),
        material_records=get_material_records(),
        coupon_padding_um=0.0,
    )
    plan.set_nets({"pad": ("chip/PAD",), "ground": ("chip/GROUND",)})
    plan.set_vacuum_region(padding=NOTEBOOK_VACUUM_UM)
    presets = pdk.validate_interface_preset_records(pdk.get_interface_preset_records())
    plan.set_surface_epr(
        {
            kind: {
                **{
                    key: presets[f"LiteratureCentral_{kind}"][key]
                    for key in ("thickness", "permittivity", "loss_tangent", "source")
                },
                "inset_margins_um": MARGINS_UM,
            }
            for kind in ("MA", "MS", "SA")
        }
    )
    plan.set_lumped_elements([LumpedElement(JUNCTION, inductance_h=10e-9)])
    return plan.prepare()


def built(snapshot, problem: str, directory: Path):
    """The prepared request and the decoded sidecar of ``problem``'s Route B model of ``snapshot``."""
    request = layout_geometry_request(
        plan=snapshot,
        ports=eigenmode_ports(snapshot) if problem == "Eigenmode" else None,
        settings=GeometrySettings(route="B", approximation_profile=None),
    )
    geometry = build_route_geometry(request.source, output_dir=directory / problem)
    return request, read_sidecar(geometry.artifacts.sidecar)


@pytest.mark.pdk
def test_electrostatic_and_eigenmode_build_one_model_around_a_junction(tmp_path):
    """On the circular pad the junction lands on two round edges; both problems build the same model, file for file.

    Before #358 the Electrostatic sheet stayed as drawn and the leads kept their round ends, so the metal, the port
    face and every band near the junction differed.  Now the sidecars are equal, and the junction's long edges are
    origins of the SA bands in both.  In the Electrostatic config the junction stays open: its face is in no
    Terminal and no Ground, and the pad and the ground are a Terminal and a Ground of their own.
    """
    snapshot = pad_plan("circular")
    request, electrostatic = built(snapshot, "Electrostatic", tmp_path)
    _, eigenmode = built(snapshot, "Eigenmode", tmp_path)
    assert electrostatic == eigenmode
    (sa_family,) = [k for k in electrostatic["band_family"] if k.startswith("epr_SA")]
    (port,) = electrostatic["port"]
    sheet_edges = [
        primitive["length_um"]
        for ring in electrostatic["support_ring"].values()
        if ring["family"] == sa_family
        for primitive in map(electrostatic["support_primitive"].get, ring["primitives"])
        if primitive["origin"]
        and {electrostatic["source_curve"][s]["entity"] for s in primitive["sources"]}
        == {port}
    ]
    sheet_area = electrostatic["group"][f"PORT::{port}"]["area_um2"]
    assert sheet_edges == pytest.approx([sheet_area / JUNCTION_WIDTH_UM] * 2)

    groups = groups_from_sidecar(electrostatic)
    config = build_electrostatic_config(
        ConfigInput(
            problem="Electrostatic",
            groups=groups,
            mesh_path=Path("palace.msh"),
            materials=request.materials,
            surface_epr_specs=None,
            numerical=ElectrostaticSim().numerical,
        ),
        terminals=[TerminalBinding("pad", "pad")],
        ground_net_ids=["ground"],
        electrostatic=ElectrostaticSettings(),
    ).config
    boundaries = config["Boundaries"]
    (terminal,) = boundaries["Terminal"]
    (sheet_record,) = groups["port_surfaces"].values()
    assert sheet_record["port_sheet_id"] == port
    sheet = set(sheet_record["attributes"])
    assert not sheet & set(terminal["Attributes"])
    assert not sheet & set(boundaries["Ground"]["Attributes"])
    assert not set(terminal["Attributes"]) & set(boundaries["Ground"]["Attributes"])
    assert "LumpedPort" not in boundaries


@pytest.mark.pdk
def test_the_sa_within_half_the_inner_margin_of_a_junction_is_band_0(
    tmp_path, monkeypatch
):
    """On the square pad the junction is a 20 x 2 um rectangle between two straight edges; only the SA bands move.

    Measured from its long edges too, band 0 gains the strips 0.5 um wide along the 19 um of each long edge that lie
    farther than 0.5 um from the metal (19 um2); band 1 gains the strips 0.5 to 1 um out along the 18 um farther than
    1 um (18 um2) less the four 0.5 um squares at the ends that pass to band 0 (1 um2); band 2 gives up both.  The
    rule of develop is the same build with the sheet left unmarked: every metal band is the same.
    """
    snapshot = pad_plan("square")
    _, junction = built(snapshot, "Eigenmode", tmp_path)
    monkeypatch.setattr(
        workflow, "with_junction_sheets", lambda build_input, _sheet_ids: build_input
    )
    _, unmarked = built(snapshot, "Eigenmode", tmp_path / "unmarked")

    def areas(sidecar, prefix):
        return {
            name: group["area_um2"]
            for name, group in sidecar["group"].items()
            if name.startswith(prefix)
        }

    gained = {
        int(name.removeprefix(SA_BANDS)): area - areas(unmarked, SA_BANDS)[name]
        for name, area in areas(junction, SA_BANDS).items()
    }
    assert gained == pytest.approx({0: 19.0, 1: 17.0, 2: -36.0}, abs=1e-6)
    for kind in ("MA::", "MS::"):
        assert areas(junction, kind) == areas(unmarked, kind)
