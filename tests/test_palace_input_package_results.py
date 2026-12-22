"""A run prepared from an input package gives the results, fields and reports of one prepared directly.

Both runs are of the same simulation, meshed for real with Gmsh, and their scripts run for real with the same
stand-in Palace: its tables and fields are synthetic and say nothing about physics.  What must be equal is
everything a user reads from a result, so a file the package leaves behind and a result needs would show here.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import plotly.graph_objects as go
import pytest
from palace_convergence_support import DRIVEN_FREQUENCIES_GHZ
from palace_field_fixtures import field, write_collections, write_mode_collections
from palace_input_package_support import packed
from palace_sgb_support import MATERIALS, surface_epr_specs
from palace_stop_support import prepared_run, run_of, run_script
from test_palace_surface_correction_run import run_record, write_cp
from test_simulation_drc import LAYER_STACK, two_pads

from scgsim.contracts.palace_run_folder import CONFIG, INDEX_MAP, read_json
from scgsim.geometry import GeometryPlan, LumpedElement, LumpedPort
from scgsim.palace import (
    DrivenSim,
    EigenmodeSim,
    ElectrostaticSim,
    Points,
    resolve_palace_result,
)
from scgsim.palace.results.tables import count_index_entries

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)

VOLTS = {1: 19.4, 2: 7.0}
PASSES = 2


def meshed_by_gmsh(problem: str, output_dir: Path, monkeypatch, *, route: str = "B"):
    """Two pads, joined by the port sheet ``P1`` when ``problem`` has a port, meshed as a user does."""
    plan = GeometryPlan(
        two_pads(monkeypatch, gap_um=10.0, port=problem != "Electrostatic"),
        root_id="chip",
        layer_stack=LAYER_STACK,
        material_records={**MATERIALS, "PEC": {"kind": "conductor"}},
        coupon_padding_um=0.0,
    )
    plan.set_nets({"pad": ("chip/pad",), "plane": ("chip/electrode",)})
    if problem != "Driven":  # The stand-in writes no surface table for a Driven run.
        plan.set_surface_epr(surface_epr_specs(MA=[0.5, 1.0], MS=[0.5, 1.0], SA=None))
    if problem == "Electrostatic":
        plan.set_surface_epr_correction(run_record())
        sim = ElectrostaticSim()
        sim.set_plan(plan.prepare())
        sim.add_terminal("pad", net_id="pad")
        sim.add_terminal("plane", net_id="plane")
    elif problem == "Eigenmode":
        plan.set_lumped_elements([LumpedElement("chip/P1", inductance_h=1e-9)])
        sim = EigenmodeSim()
        sim.set_plan(plan.prepare())
        sim.set_eigenmode(target=5e9)
    else:
        plan.set_lumped_elements(
            [LumpedPort("chip/P1", reference_net="plane", impedance_ohm=50.0)]
        )
        sim = DrivenSim()
        sim.set_plan(plan.prepare())
        sim.set_driven([Points([f * 1e9 for f in DRIVEN_FREQUENCIES_GHZ])])
    sim.set_output_dir(output_dir)
    sim.set_route(route)
    sim.mesh()
    return sim


def solved_run(problem: str, root: Path, monkeypatch) -> SimpleNamespace:
    """The simulation's own handoff, and what the stand-in Palace returns: tables, fields and Cp of two passes."""
    options = {
        "Electrostatic": {
            "values": [(100.0, 300.0), (101.0, 300.06)],
            "save_fields": "all",
        },
        "Eigenmode": {"values": [(5.0, 7.0), (5.2, 7.1)], "save_fields": 2},
        # A declared run of six passes, the stand-in's own for this problem.
        "Driven": {},
    }[problem]
    sim = meshed_by_gmsh(problem, root / "model", monkeypatch)
    run = prepared_run(
        root, problem=problem, sim=sim, declare=problem == "Driven", **options
    )
    counts = count_index_entries(read_json(run.root / INDEX_MAP))
    rows = read_json(run.root / CONFIG)["Domains"]["Materials"]
    attributes = (rows[0]["Attributes"][0], rows[-1]["Attributes"][0])
    for number in range(1, PASSES + 1):
        folder = root / "solve" / f"pass{number}"
        if problem == "Electrostatic":
            volts = "".join(f"{i},{v}\n" for i, v in VOLTS.items())
            (folder / "terminal-V.csv").write_text(f"i,V_inc[i] (V)\n{volts}")
            write_collections(folder, VOLTS, attributes)
            write_cp(folder, "domain-Cp", "Cp_elec", counts["domain"])
            write_cp(folder, "surface-Cp", "Cp_surf", counts["surface"])
        elif problem == "Eigenmode":
            modes = {m: lambda points, m=m: 1j * field(m, points) for m in (1, 2)}
            write_mode_collections(folder, modes, attributes)
    return run


def reports(result, monkeypatch) -> list[str]:
    """What a notebook shows of ``result``: the HTML and the figures of every report."""
    shown: list[str] = []

    def display(item) -> None:
        if hasattr(item, "_ipython_display_"):
            item._ipython_display_()  # noqa: SLF001 -- the notebook display hook
        else:
            shown.append(item.data)

    module = types.ModuleType("IPython.display")
    module.HTML = lambda data: SimpleNamespace(data=data)  # type: ignore[attr-defined]
    module.display = display  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "IPython.display", module)
    monkeypatch.setattr(
        go.Figure, "show", lambda figure, **_options: shown.append(figure.to_json())
    )
    result.show_all_results()
    return shown


def values(result, problem: str) -> dict[str, object]:
    """What a script reads of ``result``: the physics quantities, the fields' energies and the mesh summary."""
    found: dict[str, object] = {
        "mesh": result.mesh_summary(),
        "passes": result.convergence,
    }
    if problem == "Electrostatic":
        electrostatic = result.electrostatic_result()
        balance = {"differential": {"pad": 1.0, "plane": -1.0}}
        found |= {
            "capacitance": electrostatic.capacitance,
            "correction": electrostatic.surface_correction,
            "corrected": electrostatic.surface_correction_report(balance).to_payload(),
            "fields": result.electrostatic_field_basis().gram_f().tolist(),
        }
        assert electrostatic.surface_correction.origin == "sealed"
    elif problem == "Eigenmode":
        fields = result.eigenmode_fields()
        found |= {
            "rows": result.epr_result().rows,
            "fields": [fields.field(mode).energy_j() for mode in (1, 2)],
        }
    else:
        found |= {"s11": list(result.driven_result().s(1, 1))}
    return found


@pytest.mark.parametrize("problem", ["Electrostatic", "Eigenmode", "Driven"])
def test_a_run_from_a_package_reads_as_one_prepared_directly(
    tmp_path, monkeypatch, problem
):
    """Capacitance with its sealed correction, participations, S-parameters, saved fields, convergence, reports."""
    direct = solved_run(problem, tmp_path, monkeypatch)
    package = packed(direct.sim, tmp_path / "input.tar.gz")
    plan = package.check().prepare_handoff(
        tmp_path / "elsewhere",
        profile="direct-local",
        executable=str(tmp_path / "bin" / "palace"),
        resources={"processes": 1, "threads": 1},
    )
    read = []
    for run in (direct, run_of(direct, plan)):
        assert run_script(run) == 0, run.log
        result = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
        text = "\n".join([str(values(result, problem)), *reports(result, monkeypatch)])
        # Its own id, which a report shows the start of, and its folder are the run's; nothing else may be.
        for own in (run.handoff_id, run.handoff_id[:12], str(run.root)):
            text = text.replace(own, "OWN")
        read.append(text)
    assert read[0] == read[1]


@pytest.mark.parametrize("problem", ["Electrostatic", "Eigenmode"])
def test_a_package_with_conductor_sheets_is_taken(problem, tmp_path, monkeypatch):
    """On Route A one face carries a metal-air and a metal-substrate row, and the records of both agree."""
    sim = meshed_by_gmsh(problem, tmp_path / "model", monkeypatch, route="A")
    sim.set_numerical(amr_max_passes=0)
    sim.write_config()
    config = read_json(sim.output_dir / CONFIG)
    assert config["Model"]["CrackInternalBoundaryElements"] is True
    package = packed(sim, tmp_path / "input.tar.gz").check()
    assert (package.route, package.problem) == ("A", problem)
