"""A returned run whose mesh is reused, for the tests of ``reuse_mesh``.

The returned run is prepared for real on the two-pad plan of ``test_simulation_drc``, with its port as a lumped
element: the real preparation and SGB build, with Gmsh's two steps replaced by stand-in files, so the mesh manifest
and its ``build_input`` are the ones ``mesh()`` writes.  The run script runs for real; the ``palace`` it starts is a
stand-in that copies pass folders in Palace 0.18.1's layout into ``results/palace``: three passes, ``iteration1``
without a mesh, ``iteration2`` and the top level each with its ``palace.meshgz`` and the ``SavedAdaptedMesh`` that
describes it, and the copied recorder writes the receipt.  The mesh files hold as many elements as their pass: they
show what ``reuse_mesh`` finds, copies, seals and refuses.  That Palace reads a saved mesh and solves it again is
checked by a native run, not here.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

from palace_convergence_support import write_eigenmode_pass, write_electrostatic_pass
from palace_input_package_support import Packed, packed
from palace_mesh_file_support import vertices_of, without_gmsh
from palace_saved_mesh_support import by_processes, compressed, cut_mesh, refined_mesh
from palace_sgb_support import MATERIALS
from palace_stop_support import isolated_python
from test_simulation_drc import LAYER_STACK, two_pads

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    INDEX_MAP,
    MESH_MANIFEST,
    read_json,
    sha256,
)
from scgsim.contracts.sgb_sidecar import read_sidecar
from scgsim.geometry import GeometryPlan, LumpedElement
from scgsim.palace import EigenmodeSim, ElectrostaticSim, resolve_palace_result
from scgsim.palace.mesh.physical_groups import groups_from_sidecar
from scgsim.palace.results.tables import count_index_entries

PORT = "chip/P1"
CELLS = {1: 640, 2: 700, 3: 1400}
"""The cells of each pass.  Refining a tetrahedron adds seven, so the passes with a mesh have 630 and a multiple of 7."""
_THREE_SAVED_PASSES = {
    "amr_max_passes": 2,
    "amr_tolerance": 1e-12,
    "amr_update_fraction": 0.7,
    "save_adapt_mesh": True,
    "save_adapt_iterations": True,
}
_COMPONENTS: dict[float, object] = {}
_FAKE_PALACE = """#!/usr/bin/env bash
# A stand-in for Palace: it reports the supported release, accepts the dry run, and copies the pass folders
# of a solve into the output folder.
if [ "$1" = "--version" ]; then
  printf 'Palace version: 0.18.1\\nSchema version: 1-7-0\\n'
  exit 0
fi
if [ "$1" = "--dry-run" ]; then
  exit 0
fi
cp -R "{solve}"/. results/palace/
echo 'Completed 0 iterations of adaptive mesh refinement (AMR):'
"""


# ---- A returned run, prepared and recorded for real -----------------------------------------------------


def reuse_plan(monkeypatch, *, inductance_h=1e-9, gap_um=10.0, specs=None):
    """The two-pad plan with its port sheet as one lumped element of ``inductance_h``, or with None as none.

    Each layout is built once and kept, as a PDK cell is: an unnamed component built again gets a new cell
    name, so its GDS, and the plan's identity, would differ.
    """
    if gap_um not in _COMPONENTS:
        _COMPONENTS[gap_um] = two_pads(monkeypatch, gap_um=gap_um, port=True)
    plan = GeometryPlan(
        _COMPONENTS[gap_um],
        root_id="chip",
        layer_stack=LAYER_STACK,
        # The materials of the config tests: every solution material has a permittivity and a loss tangent.
        material_records={**MATERIALS, "PEC": {"kind": "conductor"}},
        coupon_padding_um=0.0,
    )
    plan.set_nets({"pad": ("chip/pad",), "electrode": ("chip/electrode",)})
    if specs is not None:
        plan.set_surface_epr(specs)
    if inductance_h is not None:
        plan.set_lumped_elements([LumpedElement(PORT, inductance_h=inductance_h)])
    return plan


def saved_attributes(manifest: dict) -> dict[str, list[int]]:
    """The volume and surface attributes of the mesh ``manifest``, as ``SavedAdaptedMesh`` lists them."""
    groups = manifest["groups"]
    return {
        key: sorted(
            a for g in groups if g["dimension"] == dimension for a in g["attributes"]
        )
        for key, dimension in (("DomainAttributes", 3), ("BoundaryAttributes", 2))
    }


def write_pass(folder: Path, number: int, counts, run_dir, *, cells=None) -> None:
    """The tables and ``palace.json`` of pass ``number`` of ``run_dir``; a later pass has its saved mesh beside them.

    ``cells`` is what ``SavedAdaptedMesh`` records, the ``CELLS`` of the pass unless given.
    """
    if read_json(run_dir / CONFIG)["Problem"]["Type"] == "Electrostatic":
        diagonal_ff = (80.0 + number / 100, 90.0)[: counts["terminal"]]
        write_electrostatic_pass(folder, number, counts, diagonal_ff, 0.1 / number)
    else:
        frequencies = (5.0 + number / 100,)
        write_eigenmode_pass(folder, number, counts, frequencies, 0.1 / number)
        _write_port_tables(folder, read_json(run_dir / CONFIG)["Boundaries"])
    metadata = folder / "palace.json"
    payload = read_json(metadata)
    payload["Problem"]["MeshElements"] = CELLS[number]
    metadata.write_text(json.dumps(payload), encoding="utf-8")
    if number == 1:
        return
    manifest = read_json(run_dir / MESH_MANIFEST)
    payload["SavedAdaptedMesh"] = {
        "Cells": {"tetrahedron": CELLS[number] if cells is None else cells},
        "Dimension": 3,
        **saved_attributes(manifest),
    }
    metadata.write_text(json.dumps(payload), encoding="utf-8")
    regions = manifest["meshing"]["statistics"]["physical_regions"]
    model = {"regions": regions, "vertices": vertices_of(run_dir)}
    if read_json(run_dir / CONFIG)["Model"]["Refinement"]["Nonconformal"]:
        mesh = by_processes(refined_mesh(CELLS[number], **model))
    else:
        mesh = cut_mesh(CELLS[number], **model, sheets=_sheets(run_dir, manifest))
    (folder / "palace.meshgz").write_bytes(compressed(mesh))


def _sheets(run_dir: Path, manifest: dict) -> dict[int, bool]:
    """The conductor sheets of the run by attribute, and whether Palace cuts the mesh open there: at all but a terminal.

    Without sheets, on Route B, there are none.
    """
    if manifest["route"] != "A":
        return {}
    sidecar = read_sidecar(run_dir / manifest["source"]["sidecar"]["path"])
    terminals = read_json(run_dir / CONFIG)["Boundaries"].get("Terminal", ())
    not_cut = {found for terminal in terminals for found in terminal["Attributes"]}
    return {
        attribute: attribute not in not_cut
        for conductor in groups_from_sidecar(sidecar)["pec_surfaces"].values()
        for attribute in conductor["attributes"]
    }


def _write_port_tables(folder: Path, boundaries: dict) -> None:
    """The port tables of one mode for the ``LumpedPort`` rows of ``boundaries``, as Palace writes them.

    A column is named by the port's ``Index``: ``port-EPR`` has those with an inductance, the participation of port k
    being 0.9 / k, and ``port-Q`` those with a resistance.  A table without a column is not written.
    """
    rows = boundaries.get("LumpedPort", [])
    inductive = [row["Index"] for row in rows if "L" in row]
    resistive = [row["Index"] for row in rows if "R" in row]
    every = [row["Index"] for row in rows]
    columns = {
        "port-EPR": [(f"p[{k}]", 0.9 / k) for k in inductive],
        "port-Q": [
            column
            for k in resistive
            for column in ((f"Q_ext[{k}]", 1e4), (f"\u03ba_ext[{k}] (GHz)", 5e-4))
        ],
        "port-I": [
            (f"{part}{{I[{k}]}} (A)", 1e-3) for k in every for part in ("Re", "Im")
        ],
        "port-V": [
            (f"{part}{{V[{k}]}} (V)", 1e-3) for k in every for part in ("Re", "Im")
        ],
    }
    for family, found in columns.items():
        path = folder / f"{family}.csv"
        if not found:
            path.unlink(missing_ok=True)
            continue
        names, values = zip(*found, strict=True)
        path.write_text(
            ",".join(("m", *names)) + "\n" + ",".join(map(str, (1, *values))) + "\n",
            encoding="utf-8",
        )


def run_handoff(
    sim: EigenmodeSim | ElectrostaticSim,
    tmp_path: Path,
    write_solve,
    *,
    package: Path | None = None,
) -> SimpleNamespace:
    """Write the config and handoff, run the script with a Palace that returns ``write_solve``'s folders.

    The handoff is the simulation's own, or with ``package`` one prepared from the input package written there.
    """
    sim.write_config()
    counts = count_index_entries(read_json(sim.output_dir / INDEX_MAP))
    solve = tmp_path / f"solve-{sim.output_dir.name}"
    write_solve(solve, counts, sim.output_dir)
    palace = tmp_path / f"palace-{sim.output_dir.name}"
    palace.write_text(_FAKE_PALACE.replace("{solve}", str(solve)), encoding="utf-8")
    palace.chmod(0o755)
    settings = {
        "profile": "direct-local",
        "executable": str(palace),
        "resources": {"processes": 1, "threads": 1},
    }
    handoff = (
        sim.prepare_handoff(**settings)
        if package is None
        else sim.write_input_package(package).prepare_handoff(
            tmp_path / f"job-{sim.output_dir.name}", **settings
        )
    )
    python = isolated_python(tmp_path / "bin")
    completed = subprocess.run(
        ["bash", str(handoff.script_path)],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": f"{python}{os.pathsep}{os.environ['PATH']}"},
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return SimpleNamespace(
        handoff=handoff,
        result=resolve_palace_result(
            handoff.run_dir, expected_handoff_id=handoff.handoff_id
        ),
    )


def three_passes(*, cells_of_pass_2=None):
    """A solve of three passes: ``iteration1``, ``iteration2`` and the top level, each later one with its mesh."""

    def write(solve: Path, counts, run_dir) -> None:
        write_pass(solve / "iteration1", 1, counts, run_dir)
        write_pass(solve / "iteration2", 2, counts, run_dir, cells=cells_of_pass_2)
        write_pass(solve, 3, counts, run_dir)

    return write


def one_pass(solve: Path, counts, run_dir, *, iteration=1) -> None:
    """A solve of one pass on the cells of pass 2, at the top level, as Palace leaves a run with ``MaxIts`` 0."""
    write_pass(solve, 1, counts, run_dir)
    metadata = solve / "palace.json"
    payload = read_json(metadata)
    payload["Problem"].update(MeshElements=CELLS[2], Iteration=iteration)
    metadata.write_text(json.dumps(payload), encoding="utf-8")


def returned_run(  # noqa: PLR0913 -- what a test can change of the run
    monkeypatch,
    tmp_path: Path,
    *,
    package: Path | None = None,
    plan: GeometryPlan | None = None,
    amr_nonconformal: bool = True,
    route: str = "B",
    **solve,
) -> SimpleNamespace:
    """A returned three-pass Eigenmode run which saved every pass's mesh, on the two-pad plan or the ``plan`` given."""
    without_gmsh(monkeypatch)
    sim = EigenmodeSim()
    plan = plan or reuse_plan(monkeypatch)
    sim.set_plan(plan.prepare())
    sim.set_output_dir(tmp_path / "parent")
    sim.set_route(route)
    sim.set_eigenmode(num_modes=1, target=4e9)
    sim.set_numerical(**_THREE_SAVED_PASSES, amr_nonconformal=amr_nonconformal)
    sim.mesh()
    return run_handoff(sim, tmp_path, three_passes(**solve), package=package)


def returned_electrostatic_run(
    monkeypatch, tmp_path: Path, *, amr_nonconformal: bool = True, **plan
) -> SimpleNamespace:
    """A returned three-pass Electrostatic run on the two-pad plan, which saved every pass's mesh.

    ``plan`` changes the simulation as ``electrostatic_child`` takes it.
    """
    without_gmsh(monkeypatch)
    sim = electrostatic_child(monkeypatch, tmp_path / "parent", **plan)
    sim.set_numerical(**_THREE_SAVED_PASSES, amr_nonconformal=amr_nonconformal)
    sim.mesh()
    return run_handoff(sim, tmp_path, three_passes())


def eigenmode_child(
    monkeypatch, output_dir: Path, *, inductance_h=2e-9, **plan
) -> EigenmodeSim:
    """A simulation of the plan with a new inductance, ready for reuse_mesh: its settings, no refinement."""
    sim = EigenmodeSim()
    sim.set_plan(reuse_plan(monkeypatch, inductance_h=inductance_h, **plan).prepare())
    sim.set_output_dir(output_dir)
    sim.set_eigenmode(num_modes=1, target=4e9)
    sim.set_numerical(amr_max_passes=0)
    return sim


def electrostatic_child(
    monkeypatch,
    output_dir: Path,
    *,
    inductance_h=2e-9,
    route: str = "B",
    grounds: tuple[str, ...] = (),
    **plan,
) -> ElectrostaticSim:
    """An Electrostatic simulation of the plan, both pads its terminals but for the Nets ``grounds``, ready for
    reuse_mesh: no refinement."""
    sim = ElectrostaticSim()
    sim.set_plan(reuse_plan(monkeypatch, inductance_h=inductance_h, **plan).prepare())
    sim.set_output_dir(output_dir)
    sim.set_route(route)
    for net in ("pad", "electrode"):
        if net in grounds:
            sim.add_ground(net_id=net)
        else:
            sim.add_terminal(net, net_id=net)
    sim.set_numerical(amr_max_passes=0)
    return sim


def tree_hashes(root: Path) -> dict[str, str]:
    """The SHA-256 of every file under ``root``, by relative path."""
    return {
        path.relative_to(root).as_posix(): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def reused_package(parent, monkeypatch, tmp_path: Path, pass_number=2) -> Packed:
    """The package of a simulation on the mesh of a pass of the returned run."""
    sim = eigenmode_child(monkeypatch, tmp_path / "child")
    sim.reuse_mesh(parent.result, pass_number=pass_number)
    sim.write_config()
    package = packed(sim, tmp_path / "child.tar.gz")
    package.check()
    return package
