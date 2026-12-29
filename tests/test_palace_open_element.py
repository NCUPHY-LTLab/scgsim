"""``LumpedElement(sheet, open_circuit=True)`` in Palace: the sheet is in the mesh, and nothing is on it (issue #459).

The layout is the two pads of ``test_simulation_drc`` with three port sheets between them, so an element can be open
between two others.  A run is prepared and recorded for real and its solve is a stand-in (``palace_reuse_mesh_support``),
which writes the port tables for the ``LumpedPort`` rows of the config, each column under the row's ``Index``: they show
that names, numbers and values go together.  That Palace solves a sheet without a condition is checked by a native run.
"""

from __future__ import annotations

import functools
import hashlib
import json
import sys

import pytest
from palace_input_package_support import change_json, packed, repacked
from palace_mesh_file_support import without_gmsh
from palace_reuse_mesh_support import one_pass, returned_run, run_handoff
from palace_sgb_support import FILM, MATERIALS
from test_palace_surface_correction_run import run_record
from test_simulation_drc import LAYER_STACK, two_pads

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    INDEX_MAP,
    MESH,
    MESH_MANIFEST,
    PORT_INFORMATION,
    REUSED_MESH_RECORD,
    read_json,
)
from scgsim.geometry import GeometryPlan, LumpedElement, LumpedPort
from scgsim.palace import DrivenSim, EigenmodeSim, ElectrostaticSim, Points
from scgsim.palace.results.index_contract import (
    RouteConsistency,
    validate_lumped_port_numbers,
)
from scgsim.palace.results.tables import count_index_entries

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)

SHEETS = ("chip/P1", "chip/P2", "chip/P3")
VALUE = 1e-9
"""The inductance of an element that is not open; ``None`` in the tests' lists is an open one."""


@functools.cache
def layout():
    """The two pads with three sheets, built once: another object would have another cell name."""
    with pytest.MonkeyPatch.context() as patch:
        component = two_pads(patch, gap_um=10.0, port=True)
        for name, y, layer in (("P2", 14, (10, 0)), ("P3", 2, (11, 0))):
            component.add_polygon(
                ((15, y), (35, y), (35, y + 4), (15, y + 4)), layer=layer
            )
            component.add_port(
                name=name, center=(25, y + 2), width=4, orientation=0, layer=layer
            )
            component.info["component_semantics"]["ports"].append(
                {"name": name, "layer": list(layer), "target_layer": "metal"}
            )
    return component


def element(sheet: str, inductance_h: float | None) -> LumpedElement:
    """The element of ``inductance_h`` on ``sheet``, or with None the open one."""
    if inductance_h is None:
        return LumpedElement(sheet, open_circuit=True)
    return LumpedElement(sheet, inductance_h=inductance_h)


def plan_of(*inductances: float | None, films: bool = False) -> GeometryPlan:
    """The plan with the first sheets carrying elements of these ``inductances``, None for an open one."""
    plan = GeometryPlan(
        layout(),
        root_id="chip",
        layer_stack=LAYER_STACK,
        material_records={**MATERIALS, "PEC": {"kind": "conductor"}},
        coupon_padding_um=0.0,
    )
    plan.set_nets({"pad": ("chip/pad",), "electrode": ("chip/electrode",)})
    if films:
        plan.set_surface_epr({"SA": FILM})
    plan.set_lumped_elements(
        [
            element(sheet, value)
            for sheet, value in zip(SHEETS, inductances, strict=False)
        ]
    )
    return plan


def eigenmode(plan: GeometryPlan, folder, route: str = "B") -> EigenmodeSim:
    """The Eigenmode simulation of ``plan`` in ``folder``, without refinement."""
    sim = EigenmodeSim()
    sim.set_plan(plan.prepare())
    sim.set_output_dir(folder)
    sim.set_route(route)
    sim.set_eigenmode(num_modes=1, target=4e9)
    sim.set_numerical(amr_max_passes=0)
    return sim


def electrostatic(plan: GeometryPlan, folder, route: str = "B") -> ElectrostaticSim:
    """The Electrostatic simulation of ``plan`` in ``folder``, both pads its terminals."""
    sim = ElectrostaticSim()
    sim.set_plan(plan.prepare())
    sim.set_output_dir(folder)
    sim.set_route(route)
    for net in ("pad", "electrode"):
        sim.add_terminal(net, net_id=net)
    return sim


# ---- The model and its mesh ----------------------------------------------------------------------------------


@pytest.mark.parametrize("route", ["A", "B"])
def test_an_open_element_changes_no_byte_of_the_mesh(tmp_path, route):
    """Gmsh meshes a value, an open circuit and Electrostatic to one file, and the first two have one build identity."""
    sims = {
        "value": eigenmode(plan_of(VALUE, VALUE, VALUE), tmp_path / "value", route),
        "open": eigenmode(plan_of(VALUE, None, VALUE), tmp_path / "open", route),
        "electrostatic": electrostatic(
            plan_of(VALUE, None, VALUE), tmp_path / "electrostatic", route
        ),
    }
    built = {}
    for name, sim in sims.items():
        mesh = sim.mesh()
        model = f"geometry/semantic_geometry_route_{route.lower()}"
        built[name] = [
            hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                mesh,
                tmp_path / name / f"{model}.sidecar.json",
                tmp_path / name / f"{model}.xao",
            )
        ]
    assert built["value"] == built["open"] == built["electrostatic"]
    identity = {
        name: read_json(tmp_path / name / MESH_MANIFEST)["build_input"]
        for name in ("value", "open")
    }
    assert identity["value"] == identity["open"]


@pytest.mark.parametrize("route", ["A", "B"])
def test_an_open_sheet_is_in_no_surface_row(monkeypatch, tmp_path, route):
    """The substrate-air rows leave out the area of an open sheet, as with a value and as Electrostatic does."""
    without_gmsh(monkeypatch)
    rows = {}
    for name, sim in {
        "value": eigenmode(plan_of(VALUE, films=True), tmp_path / "value", route),
        "open": eigenmode(plan_of(None, films=True), tmp_path / "open", route),
        "electrostatic": electrostatic(
            plan_of(None, films=True), tmp_path / "electrostatic", route
        ),
    }.items():
        sim.mesh()
        sim.write_config()
        config = read_json(tmp_path / name / CONFIG)
        rows[name] = {
            attribute
            for row in config["Boundaries"]["Postprocessing"]["Dielectric"]
            for attribute in row["Attributes"]
        }
    groups = read_json(tmp_path / "open" / MESH_MANIFEST)["groups"]
    (sheet,) = (
        group["attributes"] for group in groups if group["group"].startswith("PORT::")
    )
    assert rows["open"]
    assert not rows["open"] & set(sheet)
    assert rows["value"] == rows["open"]
    # Electrostatic has the undeclared sheets in its model too, so its attribute numbers are its own.
    groups = read_json(tmp_path / "electrostatic" / MESH_MANIFEST)["groups"]
    sheets = {
        attribute
        for group in groups
        if group["group"].startswith("PORT::")
        for attribute in group["attributes"]
    }
    assert rows["electrostatic"]
    assert not rows["electrostatic"] & sheets


# ---- A run ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "inductances", [(VALUE, None, 2 * VALUE), (None, VALUE), (VALUE, None)]
)
def test_the_other_elements_keep_their_names_numbers_and_values(
    monkeypatch, tmp_path, inductances
):
    """An open element has no row in any record of the run; the result gives the others' participations by name."""
    run = returned_run(monkeypatch, tmp_path, plan=plan_of(*inductances))
    root = run.handoff.run_dir
    given = {
        number: (SHEETS[number - 1], value)
        for number, value in enumerate(inductances, start=1)
        if value is not None
    }
    config = read_json(root / CONFIG)
    assert {row["Index"]: row["L"] for row in config["Boundaries"]["LumpedPort"]} == {
        number: value for number, (_, value) in given.items()
    }
    entries = [
        (entry["index"], entry["entry_name"], entry["port_name"])
        for entry in read_json(root / INDEX_MAP)["entries"]
        if entry["section"] == "Boundaries.LumpedPort"
    ]
    assert entries == [(k, f"P{k}", name) for k, (name, _) in given.items()]
    information = read_json(root / PORT_INFORMATION)["ports"]
    assert [port["portnumber"] for port in information] == list(given)

    for palace_iteration in (None, 1):
        (row,) = run.result.epr_result(palace_iteration=palace_iteration).rows
        assert {
            item["port_name"]: item["participation"] for item in row["junction"]
        } == {name: pytest.approx(0.9 / k) for k, (name, _) in given.items()}
    # The report of all results lists the ports the run has, with their gap.
    run.result.show_all_results()
    summary = tmp_path / "summary.json"
    run.result.write_summary(summary)
    for sheet, value in zip(SHEETS, inductances, strict=False):
        assert (json.dumps(sheet) in summary.read_text(encoding="utf-8")) == (
            value is not None
        )


def test_a_run_with_every_element_open_is_one_without_ports(monkeypatch, tmp_path):
    """The config has no ``LumpedPort`` section, the run no port table, and its result no port."""
    run = returned_run(monkeypatch, tmp_path, plan=plan_of(None, None))
    config = read_json(run.handoff.run_dir / CONFIG)
    assert "LumpedPort" not in config["Boundaries"]
    assert read_json(run.handoff.run_dir / PORT_INFORMATION)["ports"] == []
    assert run.result.status == "completed"
    (row,) = run.result.epr_result().rows
    assert not row["junction"]
    assert not row["external"]
    run.result.show_all_results()


def _checked_index_map(sim, *lost: int, config: dict | None = None) -> None:
    """Check the index map ``sim`` wrote against its mesh manifest, without the port entries numbered ``lost``."""
    root = sim.output_dir
    index_map = read_json(root / INDEX_MAP)
    index_map["entries"] = [
        entry
        for entry in index_map["entries"]
        if entry["section"] != "Boundaries.LumpedPort" or entry["index"] not in lost
    ]
    manifest = read_json(root / MESH_MANIFEST)
    validate_lumped_port_numbers(index_map, sim.problem, manifest, config)
    run = {"route": "B", "problem": sim.problem, "route_a_thin_film": None}
    counts = count_index_entries(index_map)
    RouteConsistency("B", run, run, manifest, index_map, counts, sim.problem).validate()


def test_a_driven_index_map_with_a_gap_is_refused(monkeypatch, tmp_path):
    """Driven takes no open element, so a missing number is a lost entry though the mesh has its sheet."""
    without_gmsh(monkeypatch)
    plan = plan_of(VALUE)
    plan.set_lumped_elements(
        [LumpedPort(sheet, reference_net="pad", impedance_ohm=50.0) for sheet in SHEETS]
    )
    sim = DrivenSim()
    sim.set_plan(plan.prepare())
    sim.set_output_dir(tmp_path / "run")
    sim.set_driven([Points([5e9])])
    sim.set_numerical(amr_max_passes=0)
    sim.mesh()
    sim.write_config()
    _checked_index_map(sim)
    with pytest.raises(ValueError, match=r"must be numbered 1\.\.N.*\[1, 3\]"):
        _checked_index_map(sim, 2)


def test_an_eigenmode_index_map_has_a_gap_only_for_an_open_element(
    monkeypatch, tmp_path
):
    """A missing number needs its port sheet in the mesh manifest, and no row in the config."""
    without_gmsh(monkeypatch)
    sim = eigenmode(plan_of(VALUE, None, VALUE), tmp_path / "run")
    sim.mesh()
    sim.write_config()
    config = read_json(tmp_path / "run" / CONFIG)
    _checked_index_map(sim, config=config)
    with pytest.raises(ValueError, match=r"lack the numbers \[1\]"):
        _checked_index_map(sim, 1, config=config)

    manifest_path = tmp_path / "run" / MESH_MANIFEST
    manifest = read_json(manifest_path)
    manifest["groups"] = [g for g in manifest["groups"] if g.get("port_index") != 2]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=r"lack the numbers \[2\]"):
        _checked_index_map(sim, config=config)


# ---- What the simulation says --------------------------------------------------------------------------------


def test_the_report_and_the_summary_say_the_element_is_open():
    """Eigenmode states that the sheet is meshed without a ``LumpedPort``; Electrostatic opens every element anyway."""
    plan = plan_of(VALUE, None)
    line = (
        "open circuit: its sheet stays in the mesh, and the config has no LumpedPort and no boundary condition "
        "on it"
    )
    assert EigenmodeSim.simulation_drc(plan).lumped_elements == (
        "P1 chip/P1: LumpedPort, L 1e-09 H",
        f"P2 chip/P2: {line}",
        "chip/P3: no lumped element on the plan; not modeled",
    )
    sim = EigenmodeSim()
    sim.set_plan(plan.prepare())
    given, opened = sim.input_summary().data["backend"]["lumped_elements"]
    assert "open_circuit" not in given
    assert (opened["name"], opened["number"]) == ("chip/P2", 2)
    assert (opened["open_circuit"], opened["realization"]) == (True, line)
    second = ElectrostaticSim.simulation_drc(plan).lumped_elements[1]
    assert second.startswith("lumped element 'chip/P2' (open circuit): not realized")


def test_an_epr_request_for_an_open_element_is_refused(monkeypatch, tmp_path):
    """It has no participation to report; the refusal says that it is open, not that its name is unknown."""
    without_gmsh(monkeypatch)
    sim = eigenmode(plan_of(VALUE, None), tmp_path / "run")
    sim.set_epr_request(port_names=["chip/P1", "chip/P2"])
    sim.mesh()
    with pytest.raises(
        ValueError, match=r"\['chip/P2'\], which the plan declares as open circuits"
    ):
        sim.write_config()
    sim.set_epr_request(port_names=["chip/P1"])
    assert sim.write_config().is_file()


def test_driven_refuses_an_open_element_before_anything_is_built(tmp_path):
    """The mesh, the check and the summary all name the element, and no file is written."""
    plan = plan_of(VALUE, None)
    port = LumpedPort("chip/P1", reference_net="pad", impedance_ohm=50.0)
    plan.set_lumped_elements([port, LumpedElement("chip/P2", open_circuit=True)])
    sim = DrivenSim()
    sim.set_plan(plan.prepare())
    sim.set_output_dir(tmp_path / "run")
    refusal = (
        r"lumped element 'chip/P2' \(open circuit\), its sheet on layer 10/0 .*: Palace Driven does not take an "
        "open element"
    )
    for call in (sim.mesh, sim.input_summary, lambda: DrivenSim.simulation_drc(plan)):
        with pytest.raises(ValueError, match=refusal):
            call()
    assert not (tmp_path / "run").exists()


# ---- reuse_mesh and the input package ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("before", "after", "changed"),
    [
        ((VALUE,), (None,), [(1, VALUE, None)]),
        ((None,), (VALUE,), [(1, None, VALUE)]),
        (
            (VALUE, VALUE, None),
            (None, 2 * VALUE, VALUE),
            [(1, VALUE, None), (2, VALUE, 2 * VALUE), (3, None, VALUE)],
        ),
    ],
)
def test_opening_an_element_and_closing_it_only_changes_its_value(
    monkeypatch, tmp_path, before, after, changed
):
    """Another simulation takes the mesh of pass 2, records null on the open side, and packs and runs."""
    parent = returned_run(monkeypatch, tmp_path, plan=plan_of(*before))
    sim = eigenmode(plan_of(*after), tmp_path / "child")
    sim.reuse_mesh(parent.result, pass_number=2)
    record = read_json(tmp_path / "child" / REUSED_MESH_RECORD)
    assert record["changed_values"] == [
        {
            "element": SHEETS[number - 1],
            "index": number,
            "key": "L",
            "unit": "H",
            "from": old,
            "to": new,
        }
        for number, old, new in changed
    ]
    child = run_handoff(sim, tmp_path, one_pass, package=tmp_path / "child.tar.gz")
    (row,) = child.result.epr_result().rows
    assert [item["port_name"] for item in row["junction"]] == [
        sheet for sheet, value in zip(SHEETS, after, strict=False) if value is not None
    ]


def test_a_correction_record_on_the_plan_does_not_keep_a_mesh_from_being_reused(
    monkeypatch, tmp_path
):
    """The junctions it is sealed with differ between a value and an open circuit; the mesh is built from neither."""

    def with_correction(plan: GeometryPlan) -> GeometryPlan:
        plan.set_surface_epr_correction(run_record())
        return plan

    given = with_correction(plan_of(VALUE))
    opened = with_correction(plan_of(None))
    leads = [
        [facts.junctions for facts in plan.prepare().surface_epr_correction.conductors]
        for plan in (given, opened)
    ]
    assert leads == [[("chip/P1",)] * 2, [()] * 2]
    parent = returned_run(monkeypatch, tmp_path, plan=given)
    sim = eigenmode(opened, tmp_path / "child")
    assert sim.reuse_mesh(parent.result, pass_number=1).name == MESH


@pytest.mark.parametrize("inductances", [(VALUE, None, VALUE), (None,)])
def test_an_input_package_carries_an_open_element(monkeypatch, tmp_path, inductances):
    """The check reads a port sheet without a row as open, and the run prepared from the package is the same one."""
    direct = returned_run(monkeypatch, tmp_path / "direct", plan=plan_of(*inductances))
    package = tmp_path / "model.tar.gz"
    carried = returned_run(
        monkeypatch, tmp_path / "carried", plan=plan_of(*inductances), package=package
    )
    assert carried.result.source_input is not None
    assert carried.result.epr_result().rows == direct.result.epr_result().rows


def test_a_package_whose_records_disagree_about_an_open_element_is_refused(
    monkeypatch, tmp_path
):
    """Taking the row of an element from the config alone does not make it open: the index map still has it."""
    without_gmsh(monkeypatch)
    sim = eigenmode(plan_of(VALUE, VALUE), tmp_path / "run")
    sim.mesh()
    sim.write_config()
    package = packed(sim, tmp_path / "model.tar.gz")
    package.check()
    drop_row = change_json(
        CONFIG, lambda config: config["Boundaries"]["LumpedPort"].pop(0)
    )
    changed = repacked(package, tmp_path, drop_row)
    assert {path for path, _ in changed.problems()} >= {INDEX_MAP, PORT_INFORMATION}
