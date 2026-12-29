"""``ElectrostaticSim.reuse_mesh``: a capacitance run on the mesh a returned Eigenmode or Electrostatic run solved.

The returned runs are those of ``palace_reuse_mesh_support``: prepared and recorded for real, their solve a stand-in.
What only a solver can show, that Palace solves the mesh for the same capacitance, is checked by a native run.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
from palace_input_package_support import Packed, change_json, packed, repacked
from palace_reuse_mesh_support import (
    CELLS,
    eigenmode_child,
    electrostatic_child,
    one_pass,
    returned_electrostatic_run,
    returned_run,
    run_handoff,
    tree_hashes,
)
from palace_sgb_support import FILM, MATERIALS
from test_palace_input_package_pairing import layout
from test_simulation_drc import LAYER_STACK

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    MESH,
    MESH_MANIFEST,
    REUSED_MESH_RECORD,
    REUSED_MESH_SCHEMA,
    read_json,
    route_provenance,
    sha256,
)
from scgsim.geometry import GeometryPlan, LumpedElement, LumpedPort
from scgsim.palace import DrivenSim, EigenmodeSim, ElectrostaticSim
from scgsim.palace.mesh import build

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)


@pytest.fixture(scope="module")
def eigenmode(tmp_path_factory):
    """One returned three-pass Eigenmode run of a 1 nH element, shared by the tests that never change it."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        yield returned_run(monkeypatch, tmp_path_factory.mktemp("eigenmode"))


@pytest.fixture(scope="module")
def electrostatic(tmp_path_factory):
    """One returned three-pass Electrostatic run with nonconforming refinement, prepared with SCGSim 5.2.0."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(build, "scgsim_version", lambda: "5.2.0")
        folder = tmp_path_factory.mktemp("electrostatic")
        yield returned_electrostatic_run(monkeypatch, folder)


@pytest.fixture(params=["eigenmode", "electrostatic"])
def parent(request):
    """Each of the two returned runs."""
    return request.getfixturevalue(request.param)


# ---- The same model in both problems ----------------------------------------------------------------------


def two_sheet_plan(elements):
    """The two pads joined by the sheets ``P1`` and ``P2``, which carry ``elements``."""
    plan = GeometryPlan(
        layout(10.0),
        root_id="chip",
        layer_stack=LAYER_STACK,
        material_records={**MATERIALS, "PEC": {"kind": "conductor"}},
        coupon_padding_um=0.0,
    )
    plan.set_nets({"pad": ("chip/pad",), "electrode": ("chip/electrode",)})
    plan.set_lumped_elements(elements)
    return plan


def build_input(simulation, snapshot, route: str) -> dict:
    """What a mesh of ``simulation`` records that it was built from."""
    sim = simulation()
    sim.set_plan(snapshot)
    sim.set_route(route)
    return sim._geometry_request(snapshot).source.identity()  # noqa: SLF001 -- no mesh is needed for it


@pytest.mark.parametrize("route", ["A", "B"])
@pytest.mark.parametrize(
    "elements",
    [
        [LumpedElement(f"chip/{name}", inductance_h=1e-9) for name in ("P1", "P2")],
        # Another order than the layout's: the sheets are numbered as the elements are.
        [LumpedElement(f"chip/{name}", inductance_h=1e-9) for name in ("P2", "P1")],
        [
            LumpedElement("chip/P1", inductance_h=1e-9),
            LumpedPort("chip/P2", reference_net="electrode", impedance_ohm=50.0),
        ],
    ],
    ids=["as authored", "other order", "a port"],
)
def test_every_problem_records_one_identity_of_a_plan_whose_sheets_all_carry_elements(
    elements, route
):
    """Then a mesh of one problem can be compared with a plan of another."""
    snapshot = two_sheet_plan(elements).prepare()
    of_eigenmode = build_input(EigenmodeSim, snapshot, route)
    assert build_input(ElectrostaticSim, snapshot, route) == of_eigenmode
    if any(isinstance(element, LumpedPort) for element in elements):
        assert build_input(DrivenSim, snapshot, route) == of_eigenmode


@pytest.mark.parametrize("route", ["A", "B"])
def test_a_sheet_without_an_element_is_another_model_in_each_problem(route):
    """Eigenmode leaves the sheet out and Electrostatic cuts it, so the identities have to differ."""
    snapshot = two_sheet_plan([LumpedElement("chip/P2", inductance_h=1e-9)]).prepare()
    assert build_input(EigenmodeSim, snapshot, route) != build_input(
        ElectrostaticSim, snapshot, route
    )


# ---- The run on a reused mesh ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pass_number", "path"),
    [
        (1, MESH),
        (2, "results/palace/iteration2/palace.meshgz"),
        (3, "results/palace/palace.meshgz"),
    ],
)
def test_a_capacitance_run_solves_the_mesh_of_any_pass(
    parent, monkeypatch, tmp_path, pass_number, path
):
    """The child holds the very mesh of the pass, says so, and accepts another L, which it does not use or record."""
    before = tree_hashes(parent.handoff.run_dir)
    sim = electrostatic_child(monkeypatch, tmp_path / "child", inductance_h=7e-9)
    mesh = sim.reuse_mesh(parent.result, pass_number=pass_number)
    digest = sha256(parent.handoff.run_dir / path)
    assert sha256(mesh) == digest
    child = run_handoff(sim, tmp_path, one_pass)

    record = child.result.provenance.reused_mesh
    assert record["schema"] == REUSED_MESH_SCHEMA
    assert record["mesh"]["sha256"] == record["source"]["mesh"]["sha256"] == digest
    assert record["source"]["mesh"]["path"] == path
    assert record["source"]["problem"] == parent.result.problem
    assert record["source"]["handoff_id"] == parent.handoff.handoff_id
    assert record["source"]["mesh_elements"] == CELLS[pass_number]
    assert record["changed_values"] == []
    config = read_json(tmp_path / "child" / CONFIG)
    assert config["Model"]["Mesh"] == mesh.name
    assert "LumpedPort" not in config["Boundaries"]
    result = child.result.electrostatic_result()
    assert result.terminals.names == ("pad", "electrode")
    assert child.result.mesh_summary()["mesh_sha256"] == digest
    assert tree_hashes(parent.handoff.run_dir) == before


def element(sheet: str, inductance_h: float | None) -> LumpedElement:
    """An element of that inductance on ``chip/<sheet>``, or an open one."""
    if inductance_h is None:
        return LumpedElement(f"chip/{sheet}", open_circuit=True)
    return LumpedElement(f"chip/{sheet}", inductance_h=inductance_h)


def capacitance_of(elements, folder) -> ElectrostaticSim:
    """An Electrostatic simulation of the two pads with ``elements``, ready for ``reuse_mesh``."""
    sim = ElectrostaticSim()
    sim.set_plan(two_sheet_plan(elements).prepare())
    sim.set_output_dir(folder)
    for net in ("pad", "electrode"):
        sim.add_terminal(net, net_id=net)
    sim.set_numerical(amr_max_passes=0)
    return sim


@pytest.mark.parametrize("sheets", [("P1", "P2"), ("P2", "P1")], ids="-".join)
@pytest.mark.parametrize("of_source", [(1e-9, None), (1e-9, 2e-9), (None, None)])
def test_values_and_open_elements_do_not_matter_to_a_capacitance_run(
    monkeypatch, tmp_path, of_source, sheets
):
    """Any values and open elements in the two plans fit, also declared in another order than the layout has them."""
    source = [element(*given) for given in zip(sheets, of_source, strict=True)]
    parent = returned_run(monkeypatch, tmp_path, plan=two_sheet_plan(source))
    digest = sha256(parent.handoff.run_dir / "results/palace/iteration2/palace.meshgz")
    for number, values in enumerate([(1e-9, None), (None, 3e-9), (None, None)]):
        elements = [element(*given) for given in zip(sheets, values, strict=True)]
        sim = capacitance_of(elements, tmp_path / f"child{number}")
        assert sha256(sim.reuse_mesh(parent.result, pass_number=2)) == digest
    child = run_handoff(sim, tmp_path, one_pass)
    assert child.result.provenance.reused_mesh["changed_values"] == []
    assert child.result.electrostatic_result().terminals.names == ("pad", "electrode")


def test_plans_that_declare_their_elements_in_another_order_are_refused(
    monkeypatch, tmp_path
):
    """The order numbers the sheets in the mesh, and the refusal names it."""
    source = [element("P1", 1e-9), element("P2", 1e-9)]
    parent = returned_run(monkeypatch, tmp_path, plan=two_sheet_plan(source))
    sim = capacitance_of(source[::-1], tmp_path / "child")
    with pytest.raises(
        ValueError, match="the sheets of the lumped elements or their order"
    ):
        sim.reuse_mesh(parent.result, pass_number=2)
    assert not (tmp_path / "child").exists()


def test_two_solvers_on_one_mesh_record_the_same_mesh(eigenmode, monkeypatch, tmp_path):
    """The records of an Eigenmode and an Electrostatic child name one source, one pass and one mesh."""
    records = []
    for name, child in (("L", eigenmode_child), ("C", electrostatic_child)):
        sim = child(monkeypatch, tmp_path / name)
        sim.reuse_mesh(eigenmode.result, pass_number=2)
        records.append(read_json(tmp_path / name / REUSED_MESH_RECORD))
    of_modes, of_capacitance = records
    assert of_modes["mesh"] == of_capacitance["mesh"]
    assert of_modes["source"] == of_capacitance["source"]
    assert [value["key"] for value in of_modes["changed_values"]] == ["L"]


def test_a_run_on_an_eigenmode_mesh_gives_it_to_another_capacitance_run(
    eigenmode, monkeypatch, tmp_path
):
    """Its record of the build is the Eigenmode run's, which compares also when an older SCGSim meshed it."""
    sim = electrostatic_child(monkeypatch, tmp_path / "child")
    sim.reuse_mesh(eigenmode.result, pass_number=2)
    child = run_handoff(sim, tmp_path, one_pass)
    again = electrostatic_child(monkeypatch, tmp_path / "again")
    mesh = again.reuse_mesh(child.result, pass_number=1)
    assert sha256(mesh) == child.result.provenance.reused_mesh["mesh"]["sha256"]
    other = electrostatic_child(monkeypatch, tmp_path / "other", gap_um=12.0)
    with pytest.raises(ValueError, match="builds other geometry than the mesh"):
        other.reuse_mesh(child.result, pass_number=1)


def test_an_input_package_carries_a_capacitance_model_on_a_reused_mesh(
    eigenmode, monkeypatch, tmp_path
):
    """It is written, checked and run elsewhere, and its records are compared with the mesh as an Eigenmode one's."""
    sim = electrostatic_child(monkeypatch, tmp_path / "child")
    mesh = sim.reuse_mesh(eigenmode.result, pass_number=2)
    archive = tmp_path / "input.tar.gz"
    child = run_handoff(sim, tmp_path, one_pass, package=archive)
    package = Packed(archive, child.result.source_input["input_id"])
    size = package.check().size
    assert (size.mesh_bytes, size.mesh_tetrahedra) == (mesh.stat().st_size, CELLS[2])
    record = child.result.provenance.reused_mesh
    assert record == read_json(tmp_path / "child" / REUSED_MESH_RECORD)

    def problems(change) -> list[tuple[str, str]]:
        return repacked(package, tmp_path, change).problems()

    changed_value = {
        "element": "chip/P1",
        "index": 1,
        "key": "L",
        "unit": "H",
        "from": 1e-9,
        "to": 2e-9,
    }
    for change in (
        lambda record: record["mesh"].update(sha256="0" * 64),
        lambda record: record["source"].update(problem="Driven"),
        lambda record: record["source"].update(mesh_elements=CELLS[2] - 1),
        lambda record: record["changed_values"].append(changed_value),
    ):
        assert problems(change_json(REUSED_MESH_RECORD, change)) == [
            (REUSED_MESH_RECORD, "inconsistent_records")
        ]
    assert problems(lambda files: files.pop(REUSED_MESH_RECORD)) == [
        ("palace.meshgz", "inconsistent_records")
    ]


def test_an_eigenmode_package_on_the_mesh_of_a_capacitance_run_is_refused(
    eigenmode, monkeypatch, tmp_path
):
    """``EigenmodeSim.reuse_mesh`` takes only an Eigenmode run, so no package can say otherwise."""
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    sim.reuse_mesh(eigenmode.result, pass_number=2)
    sim.write_config()
    package = packed(sim, tmp_path / "input.tar.gz")
    change = change_json(
        REUSED_MESH_RECORD,
        lambda record: record["source"].update(problem="Electrostatic"),
    )
    (problem,) = repacked(package, tmp_path, change).refusal().problems
    assert problem["path"] == REUSED_MESH_RECORD
    assert "source.problem" in problem["message"]


# ---- Refusals ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"problem": "Driven"}, "is a completed Driven run"),
        ({"status": "failed"}, "is a failed Eigenmode run"),
    ],
)
def test_the_source_is_a_completed_eigenmode_or_electrostatic_run(
    eigenmode, monkeypatch, tmp_path, change, named
):
    """A Driven run and one that did not complete are refused, and nothing is written."""
    sim = electrostatic_child(monkeypatch, tmp_path / "child")
    with pytest.raises(
        ValueError, match=f"{named}; .* completed Eigenmode or Electrostatic run"
    ):
        sim.reuse_mesh(replace(eigenmode.result, **change), pass_number=2)
    assert not (tmp_path / "child").exists()


def test_eigenmode_does_not_take_the_mesh_of_a_capacitance_run(
    electrostatic, monkeypatch, tmp_path
):
    """The other direction stays refused."""
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    with pytest.raises(ValueError, match="the mesh of a completed Eigenmode run"):
        sim.reuse_mesh(electrostatic.result, pass_number=2)


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"gap_um": 12.0}, r"the layout \(its GDS, cell names included\)"),
        ({"specs": {"MA": FILM}}, "the Surface-EPR specs"),
    ],
    ids=["layout", "surface-epr"],
)
def test_a_plan_that_builds_other_geometry_is_refused(
    parent, monkeypatch, tmp_path, change, named
):
    """The refusal says which part differs."""
    sim = electrostatic_child(monkeypatch, tmp_path / "child", **change)
    with pytest.raises(
        ValueError, match=f"builds other geometry than the mesh it reuses: {named}"
    ):
        sim.reuse_mesh(parent.result, pass_number=2)
    assert not (tmp_path / "child").exists()


def test_a_sheet_without_an_element_is_named(
    eigenmode, electrostatic, monkeypatch, tmp_path
):
    """Eigenmode would leave the sheet out: the refusal names it and says to declare the element."""
    sim = electrostatic_child(monkeypatch, tmp_path / "child", inductance_h=None)
    with pytest.raises(
        ValueError,
        match=r"no lumped element on the port sheets \['chip/P1'\].*Declare an element on each",
    ):
        sim.reuse_mesh(eigenmode.result, pass_number=2)
    with pytest.raises(
        ValueError, match=r"has no lumped element on the sheets \['chip/P1'\]"
    ):
        sim.reuse_mesh(electrostatic.result, pass_number=2)
    assert not (tmp_path / "child").exists()


def test_a_capacitance_run_without_an_element_gives_its_mesh_to_another(
    monkeypatch, tmp_path
):
    """Electrostatic cuts the sheet in both, so the model is the same."""
    parent = returned_electrostatic_run(monkeypatch, tmp_path, inductance_h=None)
    sim = electrostatic_child(monkeypatch, tmp_path / "child", inductance_h=None)
    assert sim.reuse_mesh(parent.result, pass_number=2).name == "palace.meshgz"


def older(run: SimpleNamespace, version: str):
    """The result of ``run`` as an SCGSim ``version`` before 5.2 prepared it: its stack hashed in another form."""
    provenance = run.handoff.run_dir / route_provenance("B")
    stated = {**read_json(provenance), "scgsim_version": version}
    provenance.write_text(json.dumps(stated), encoding="utf-8")
    manifest = json.loads(json.dumps(run.result.provenance.mesh_manifest))
    manifest["build_input"]["stack_sha256"] = "0" * 64
    return replace(
        run.result,
        provenance=replace(run.result.provenance, mesh_manifest=manifest),
    )


def test_a_capacitance_run_of_an_earlier_scgsim_is_refused_for_its_record(
    monkeypatch, tmp_path
):
    """Its layout may be the same, so the refusal names the version, not a difference of the layout."""
    parent = returned_electrostatic_run(monkeypatch, tmp_path)
    sim = electrostatic_child(monkeypatch, tmp_path / "child")
    with pytest.raises(
        ValueError, match=r"was prepared with SCGSim 5\.1\.0"
    ) as refusal:
        sim.reuse_mesh(older(parent, "5.1.0"), pass_number=2)
    assert "builds other geometry" not in str(refusal.value)
    assert "prepare and run it again" in str(refusal.value)
    with pytest.raises(ValueError, match="builds other geometry"):
        sim.reuse_mesh(older(parent, "5.2.0"), pass_number=2)


def test_refinement_on_a_reused_mesh_is_refused(eigenmode, monkeypatch, tmp_path):
    """The run does not refine the mesh: ``write_config()`` refuses ``amr_max_passes`` other than 0."""
    sim = electrostatic_child(monkeypatch, tmp_path / "child")
    sim.reuse_mesh(eigenmode.result, pass_number=2)
    sim.set_numerical(amr_max_passes=1)
    with pytest.raises(ValueError, match="a reused mesh is not refined again"):
        sim.write_config()
    assert not (tmp_path / "child" / CONFIG).exists()
    assert (tmp_path / "child" / MESH_MANIFEST).is_file()
