"""One returned folder of each problem, three passes each, for the tests of what a reader needs in it.

Each run is prepared and recorded for real and its solve is a stand-in (``palace_reuse_mesh_support``).  The layout
is the one of ``test_palace_open_element``: two pads with three port sheets.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from palace_convergence_support import (
    DRIVEN_FREQUENCIES_GHZ,
    write_driven_pass,
    write_electrostatic_pass,
)
from palace_mesh_file_support import without_gmsh
from palace_reuse_mesh_support import run_handoff, three_passes
from test_palace_open_element import SHEETS, VALUE, eigenmode, electrostatic, plan_of

from scgsim.contracts.palace_run_folder import RETURNED_RECEIPT, read_json
from scgsim.geometry import LumpedPort
from scgsim.palace import Capacitance, DrivenSim, Points

_THREE_PASSES = {
    "amr_max_passes": 2,
    "amr_tolerance": 1e-12,
    "amr_update_fraction": 0.7,
}


def returned_eigenmode(
    directory: Path,
    *inductances: float | None,
    route: str = "B",
    package: bool = False,
) -> SimpleNamespace:
    """An Eigenmode run of elements with these ``inductances``, None for an open one, or one from its input package."""
    sim = eigenmode(plan_of(*inductances), directory / "run", route)
    sim.set_numerical(**_THREE_PASSES, save_adapt_mesh=True, save_adapt_iterations=True)
    archive = directory / "sent.tar.gz" if package else None
    return _returned(sim, directory, three_passes(), package=archive)


def returned_electrostatic(directory: Path, *, route: str = "B") -> SimpleNamespace:
    """An Electrostatic run that declared a convergence and did not reach it."""
    sim = electrostatic(plan_of(VALUE, None), directory / "run", route)
    sim.set_numerical(amr_max_passes=2)
    sim.set_convergence(Capacitance.diagonal().within(percent=1e-3))

    def write(folder: Path, number: int, counts: dict[str, int]) -> None:
        write_electrostatic_pass(
            folder, number, counts, (90 + number, 80 + number), 0.1 / number
        )

    return _returned(sim, directory, _solve_of(write))


def driven_sim(directory: Path, *, ports: int, route: str = "B") -> DrivenSim:
    """A Driven simulation of the first ``ports`` sheets, each a 50 ohm port."""
    plan = plan_of(VALUE)
    plan.set_lumped_elements(
        [
            LumpedPort(sheet, reference_net="pad", impedance_ohm=50.0)
            for sheet in SHEETS[:ports]
        ]
    )
    sim = DrivenSim()
    sim.set_plan(plan.prepare())
    sim.set_output_dir(directory / "run")
    sim.set_route(route)
    sim.set_driven([Points([ghz * 1e9 for ghz in DRIVEN_FREQUENCIES_GHZ])])
    sim.set_numerical(**_THREE_PASSES)
    return sim


def returned_driven(directory: Path, *, route: str = "B") -> SimpleNamespace:
    """A Driven run of one port."""

    def write(folder: Path, number: int, counts: dict[str, int]) -> None:
        write_driven_pass(folder, number, counts, (-20.0, 10.0), 0.1 / number)

    return _returned(
        driven_sim(directory, ports=1, route=route), directory, _solve_of(write)
    )


def _solve_of(write_pass: Callable[[Path, int, dict[str, int]], None]):
    """A solve of three passes, the last at the top level, each written by ``write_pass``."""

    def write(solve: Path, counts: dict[str, int], _run_dir: Path) -> None:
        for number, folder in enumerate(
            (solve / "iteration1", solve / "iteration2", solve), start=1
        ):
            write_pass(folder, number, counts)

    return write


def _returned(
    sim, directory: Path, write_solve, *, package: Path | None = None
) -> SimpleNamespace:
    """``sim`` meshed without Gmsh and run: the ``root`` of the run, its ``result`` and the ``sim``."""
    with pytest.MonkeyPatch.context() as patch:
        without_gmsh(patch)
        sim.mesh()
        run = run_handoff(sim, directory, write_solve, package=package)
    return SimpleNamespace(
        root=run.handoff.run_dir,
        result=run.result,
        sim=sim,
    )


def brought_back(
    root: Path,
    folder: Path,
    *,
    without: Iterable[str] = (RETURNED_RECEIPT,),
    change: Callable[[dict[str, Any]], None] | None = None,
    records: Iterable[str] = (),
) -> Path:
    """A copy of the run folder ``root`` in ``folder``, its ``records`` changed and the files ``without`` not there."""
    shutil.copytree(root, folder, symlinks=True)
    if change is not None:
        changed = {path: read_json(root / path) for path in records}
        change(changed)
        for path, record in changed.items():
            if record != read_json(root / path):
                (folder / path).write_text(json.dumps(record), encoding="utf-8")
    for path in without:
        (folder / path).unlink()
    return folder
