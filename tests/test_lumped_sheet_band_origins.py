"""Lumped sheets on public PDK layouts: one model in every solver, their edges SA band origins (#359, #361).

A lumped sheet is the sheet of a lumped element the plan declares: a ``LumpedPort`` or a ``LumpedElement`` of any R,
L and C.  Each Palace model is built as ``mesh()`` builds it, up to the SGB geometry: the simulation's preparation
(``layout_geometry_request``) and the geometry build (``build_route_geometry``).  Each AEDT model is the one the
preparation writes into its handoff (HFSS Eigenmode's ``prepare_handoff`` and ``prepare_q3d_from_geometry``),
which exports a STEP and so needs OCP.  Nothing is meshed, solved or run in AEDT.  The Electrostatic config is built
from the groups of its sidecar, as ``write_config`` builds it from the mesh's.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from palace_driven_support import launcher_plan

import scgsim.palace.source.workflow as workflow
from scgsim.contracts.sgb_sidecar import read_sidecar
from scgsim.geometry import GeometryPlan, LumpedElement, LumpedPort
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
from scgsim.palace.source.lumped_elements import driven_ports, eigenmode_ports
from scgsim.palace.source.workflow import GeometrySettings

MARGINS_UM = [0.5, 1.0]
SHEET = "chip/o_junction_lumped"
SHEET_WIDTH_UM = 2.0
# The element on the pad's sheet: a 10 nH junction, or a 50 ohm excitation port to the ground.
ELEMENTS = {
    "junction": LumpedElement(SHEET, inductance_h=10e-9),
    "port": LumpedPort(SHEET, reference_net="ground", impedance_ohm=50.0),
}
SA_BANDS = "SA::D0_SUBSTRATE|VACUUM_REGION__interface::band="
# The plan vacuum of the PDK's single-die Palace notebooks.
NOTEBOOK_VACUUM_UM = (250.0, 250.0, 1000.0)
PALACE_PROBLEMS = {
    "Electrostatic": lambda snapshot: None,
    "Eigenmode": eigenmode_ports,
    "Driven": driven_ports,
}
# The launcher layout's two sheets: the left one a 50 ohm port to the ground, the right one a 10 nH junction.
LAUNCHER_ELEMENTS = [
    LumpedPort("chip/o_lumped_left", reference_net="ground", impedance_ohm=50.0),
    LumpedElement("chip/o_lumped_right", inductance_h=10e-9),
]
# Each launcher sheet is 85 um along its direction: the two edges of that length face the bare substrate.
LAUNCHER_SHEET_EDGE_UM = 85.0


@pytest.fixture(autouse=True)
def _pdk_installed():
    """Skip a selected test without the PDK; the public suite deselects these tests, so nothing skips there."""
    pytest.importorskip("gdsfactory", reason="the PDK cells need gdsfactory")
    pytest.importorskip(
        "orcapen_sc_pdk", reason="public OrcaPen SC PDK is not installed"
    )


def pad_plan(cell: str, element: str):
    """The prepared plan of a public PDK pad, its sheet carrying ``ELEMENTS[element]``, banded at 0.5 and 1 um."""
    import orcapen_sc_pdk as pdk  # noqa: PLC0415 -- optional PDK, imported only when installed.
    from orcapen_sc_pdk.cells.simulation import scgsim as cells  # noqa: PLC0415 -- optional PDK, imported only when installed.
    from orcapen_sc_pdk.materials import get_material_records  # noqa: PLC0415 -- optional PDK, imported only when installed.
    from orcapen_sc_pdk.tech import get_single_die_layer_stack  # noqa: PLC0415 -- optional PDK, imported only when installed.

    pdk.activate()
    component = (
        cells.circular_pad_capacitor(junction_width_um=SHEET_WIDTH_UM)
        if cell == "circular"
        else cells.square_pad_capacitor(
            pad_side_um=200.0,
            gap_um=20.0,
            die_side_um=1000.0,
            junction_width_um=SHEET_WIDTH_UM,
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
    plan.set_lumped_elements([ELEMENTS[element]])
    return plan.prepare()


def built(snapshot, problem: str, directory: Path):
    """The prepared request and the decoded sidecar of ``problem``'s Route B model of ``snapshot``."""
    request = layout_geometry_request(
        plan=snapshot,
        ports=PALACE_PROBLEMS[problem](snapshot),
        settings=GeometrySettings(route="B", approximation_profile=None),
    )
    geometry = build_route_geometry(request.source, output_dir=directory / problem)
    return request, read_sidecar(geometry.artifacts.sidecar)


def hfss_sidecar(snapshot, directory: Path):
    """The sidecar of the ``solid`` model HFSS Eigenmode's ``prepare_handoff`` writes for ``snapshot``."""
    from scgsim.aedt import EigenmodeSim  # noqa: PLC0415 -- the optional AEDT adapter, loaded only for its own check

    sim = EigenmodeSim(
        modeling="solid",
        aedt_version="2024.2",
        output_dir=directory / "hfss",
        project_name="Lumped",
        design_name="Eigenmode",
    )
    sim.set_plan(snapshot)
    sim.prepare_handoff()
    assert sim.prepared_model is not None
    return read_sidecar(sim.prepared_model.path("sidecar"))


def q3d_sidecar(snapshot, directory: Path, nets: dict[str, str]):
    """The sidecar of the ``solid`` model ``prepare_q3d_from_geometry`` writes into its handoff for ``snapshot``."""
    from scgsim.aedt import prepare_q3d_from_geometry  # noqa: PLC0415 -- the optional AEDT adapter, loaded only for its own check

    plan = prepare_q3d_from_geometry(
        snapshot,
        aedt_version="2024.2",
        modeling="solid",
        output_dir=directory / "q3d",
        project_name="Lumped",
        design_name="Capacitance",
        net_types=nets,
        physical_ground_nets=("ground",),
    )
    (sidecar,) = (plan.run_dir / "model").glob("*.sidecar.json")
    return read_sidecar(sidecar)


def sheet_origins(sidecar) -> dict[str, list[float]]:
    """The length of each origin primitive of the SA bands drawn along a port sheet, by the sheet's Entity."""
    (sa_family,) = [k for k in sidecar["band_family"] if k.startswith("epr_SA")]
    origins: dict[str, list[float]] = {}
    for ring in sidecar["support_ring"].values():
        if ring["family"] != sa_family:
            continue
        for primitive in map(sidecar["support_primitive"].get, ring["primitives"]):
            entities = {
                sidecar["source_curve"][s]["entity"] for s in primitive["sources"]
            }
            if primitive["origin"] and entities <= set(sidecar["port"]):
                (entity,) = entities
                origins.setdefault(entity, []).append(primitive["length_um"])
    return {entity: sorted(lengths) for entity, lengths in origins.items()}


def band_faces(sidecar) -> dict[str, tuple]:
    """Every exposed-dielectric face of the model with its bands and group, by face id."""
    return {
        face_id: (face["bands"], face["group"])
        for face_id, face in sidecar["face"].items()
        if str(face.get("group", "")).startswith("SA::")
    }


def bands_around_the_sheets(sidecar) -> dict[str, object]:
    """What decides the bands around the lumped sheets: the band families, their supports and origins, the band
    faces and the port records.  Physical tags are left out: Route B and Route C number their groups apart."""
    return {
        "band_family": sidecar["band_family"],
        "support_ring": sidecar["support_ring"],
        "support_primitive": sidecar["support_primitive"],
        "band_faces": band_faces(sidecar),
        "port": sidecar["port"],
    }


def metal_and_sheets(sidecar) -> dict[str, tuple]:
    """Each physical group that is no Surface-EPR row (conductors, dielectrics, the lumped sheets) with its size."""
    return {
        name: (group.get("area_um2"), group.get("volume_um3"), group.get("entities"))
        for name, group in sidecar["group"].items()
        if not name.startswith(("SA::", "MA::", "MS::"))
    }


@pytest.mark.pdk
def test_every_solver_builds_one_model_around_a_port_on_a_round_pad(tmp_path):
    """On the circular pad the port's sheet lands on two round edges; every solver cuts it to the same rectangle.

    Before #361 the Electrostatic and Q3D sheets of a port stayed as drawn and the leads kept their round ends, so
    the metal, the port face and every band near the sheet differed from Eigenmode's and HFSS's.  Now the Palace
    sidecars are equal, file for file, and the sheet's long edges are origins of the SA bands in both.  HFSS builds
    the same bands around the sheet, and Q3D, which reads no Surface-EPR spec and so has no bands, the same metal and
    sheet as HFSS.  In the Electrostatic config the port stays open: its face is in no Terminal and no Ground, and
    the pad and the ground are a Terminal and a Ground of their own.
    """
    pytest.importorskip("OCP", reason="the AEDT preparation exports a STEP")
    snapshot = pad_plan("circular", "port")
    request, electrostatic = built(snapshot, "Electrostatic", tmp_path)
    _, eigenmode = built(snapshot, "Eigenmode", tmp_path)
    assert electrostatic == eigenmode
    (port,) = electrostatic["port"]
    sheet_area = electrostatic["group"][f"PORT::{port}"]["area_um2"]
    assert sheet_origins(electrostatic) == {
        port: pytest.approx([sheet_area / SHEET_WIDTH_UM] * 2)
    }
    hfss = hfss_sidecar(snapshot, tmp_path)
    assert bands_around_the_sheets(hfss) == bands_around_the_sheets(electrostatic)
    q3d = q3d_sidecar(snapshot, tmp_path, {"pad": "Signal", "ground": "Ground"})
    assert q3d["band_family"] == {}
    assert q3d["port"] == hfss["port"]
    assert metal_and_sheets(q3d) == metal_and_sheets(hfss)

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
@pytest.mark.parametrize("element", sorted(ELEMENTS))
def test_the_sa_within_half_the_inner_margin_of_a_lumped_sheet_is_band_0(
    tmp_path, monkeypatch, element
):
    """On the square pad the sheet is a 20 x 2 um rectangle between two straight edges; only the SA bands move.

    Measured from its long edges too, band 0 gains the strips 0.5 um wide along the 19 um of each long edge that lie
    farther than 0.5 um from the metal (19 um2); band 1 gains the strips 0.5 to 1 um out along the 18 um farther than
    1 um (18 um2) less the four 0.5 um squares at the ends that pass to band 0 (1 um2); band 2 gives up both.  A port
    moves the bands exactly as a junction does.  The rule before #359 is the same build with the sheet left
    unmarked: every metal band is the same.
    """
    snapshot = pad_plan("square", element)
    _, marked = built(snapshot, "Eigenmode", tmp_path)
    monkeypatch.setattr(
        workflow, "with_lumped_sheets", lambda build_input, _sheet_ids: build_input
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
        for name, area in areas(marked, SA_BANDS).items()
    }
    assert gained == pytest.approx({0: 19.0, 1: 17.0, 2: -36.0}, abs=1e-6)
    for kind in ("MA::", "MS::"):
        assert areas(marked, kind) == areas(unmarked, kind)


@pytest.mark.pdk
def test_every_solver_prepares_the_same_bands_around_a_port_and_a_junction(tmp_path):
    """The launcher layout with a 50 ohm port on its left sheet and a 10 nH junction on its right one.

    The same plan is prepared for Palace Electrostatic, Eigenmode and Driven (Route B), for HFSS Eigenmode and for
    Q3D (``solid``, Route C).  The long edges of both sheets are origins of the SA bands in every banded model.
    Electrostatic and Eigenmode build one sidecar, file for file.  Driven and HFSS build the same band families,
    supports and origins, the same SA faces in the same bands, and the same sheets.  Q3D reads no Surface-EPR spec,
    so its model has no bands; its metal and sheets are HFSS's.
    """
    pytest.importorskip("OCP", reason="the AEDT preparation exports a STEP")
    snapshot = launcher_plan(
        surface_epr=True, bands=True, lumped_elements=LAUNCHER_ELEMENTS
    ).prepare()
    palace = {
        problem: built(snapshot, problem, tmp_path)[1] for problem in PALACE_PROBLEMS
    }
    electrostatic = palace["Electrostatic"]
    assert palace["Eigenmode"] == electrostatic
    assert sheet_origins(electrostatic) == {
        port: [LAUNCHER_SHEET_EDGE_UM] * 2 for port in electrostatic["port"]
    }
    assert len(electrostatic["port"]) == 2
    expected = bands_around_the_sheets(electrostatic)
    assert bands_around_the_sheets(palace["Driven"]) == expected
    hfss = hfss_sidecar(snapshot, tmp_path)
    assert bands_around_the_sheets(hfss) == expected
    q3d = q3d_sidecar(snapshot, tmp_path, {"signal": "Signal", "ground": "Ground"})
    assert q3d["band_family"] == {}
    assert q3d["port"] == hfss["port"]
    assert metal_and_sheets(q3d) == metal_and_sheets(hfss)
