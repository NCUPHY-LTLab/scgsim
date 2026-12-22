"""Simulations at the meshed stage over a real Route B SGB build, for the convergence declaration tests.

The groups and the mesh manifest come from SGB's own sidecar of the pad-in-ground layout, banded at the
``MA`` and ``MS`` margins 0.5 and 1.0 um (``SA`` whole); ``palace.msh`` is a stand-in file, because
``write_config()`` and ``prepare_handoff()`` read only its name and bytes.  No Gmsh and no solver run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from palace_sgb_support import (
    MATERIALS,
    effective_input,
    regions_of,
    sidecar_of,
    surface_epr_specs,
)

from scgsim.contracts.palace_run_folder import (
    BUILD_INPUT_SCHEMA,
    MESH,
    MESH_MANIFEST,
    geometry_sidecar,
    route_provenance,
)
from scgsim.geometry.source.surface_epr_specs import normalize_surface_epr_specs
from scgsim.geometry.surface_epr.insets import inset_requests
from scgsim.palace import DrivenSim, EigenmodeSim, ElectrostaticSim, Points
from scgsim.palace.mesh.build import MeshBuildResult
from scgsim.palace.mesh.manifest import build_mesh_manifest
from scgsim.palace.mesh.physical_groups import groups_from_sidecar
from scgsim.palace.simulation.lifecycle import Stage
from scgsim.palace.source.ports import LayoutPortBinding

MARGINS = {"MA": [0.5, 1.0], "MS": [0.5, 1.0], "SA": None}
PORT = LayoutPortBinding(1, "P1", "metal", "9/0", (1.0, 0.0, 0.0), {"L": 1e-9})
# The same sheet as a Driven port: 50 ohm, its own excitation.
DRIVEN_PORT = LayoutPortBinding(
    1, "P1", "metal", "9/0", (1.0, 0.0, 0.0), {"R": 50.0}, excited=True
)
DRIVEN_FREQUENCIES_GHZ = (2.0, 4.0, 6.0)
# The mesher records the corner topology of the tetrahedra; a report estimates the unknowns of an ND problem from it.
MESHING = {
    "recipe": {"name": "feature", "version": "1"},
    "statistics": {
        "tetrahedral_topology": {
            "vertices": 100,
            "edges": 600,
            "faces": 900,
            "tetrahedra": 400,
        }
    },
}


def _banded_build(directory: Path) -> tuple[dict, dict]:
    """The banded sidecar of the Route B pad in ground, and its groups."""
    directory.mkdir(parents=True, exist_ok=True)
    effective = effective_input("B", directory)
    unbanded = sidecar_of(effective, "B", directory)
    specs = surface_epr_specs(**MARGINS)
    sidecar = sidecar_of(
        effective, "B", directory / "banded", inset_requests(specs, unbanded)
    )
    return sidecar, groups_from_sidecar(sidecar)


ONE_TETRAHEDRON = """$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
2
2 1 "face"
3 2 "volume"
$EndPhysicalNames
$Nodes
4
1 0 0 0
2 1 0 0
3 0 1 0
4 0 0 1
$EndNodes
$Elements
2
1 2 2 1 1 1 2 3
2 4 2 2 2 1 2 3 4
$EndElements
"""
"""A mesh file as Gmsh writes it, which stands for the mesh of the build: 4 nodes, 1 triangle, 1 tetrahedron."""


def meshed(sim, directory: Path, *, surface_epr: bool = True, correction=None):
    """``sim`` as ``mesh()`` leaves it on the banded build, with a run folder ``directory / "run"``.

    ``correction`` is the plan's sealed Surface-EPR correction record (``SealedSurfaceCorrection``), or None.
    """
    sidecar, groups = _banded_build(directory)
    run = directory / "run"
    (run / "metadata").mkdir(parents=True)
    (run / MESH).write_text(ONE_TETRAHEDRON, encoding="utf-8")
    # The sidecar is in the run folder where the manifest records it, as mesh() leaves it: a result reads it.
    (run / "geometry").mkdir()
    sidecar_bytes = json.dumps(sidecar).encode("utf-8")
    (run / geometry_sidecar("B")).write_bytes(sidecar_bytes)
    manifest = build_mesh_manifest(
        groups=groups,
        sidecar=sidecar,
        sidecar_file={
            "path": geometry_sidecar("B"),
            "sha256": hashlib.sha256(sidecar_bytes).hexdigest(),
        },
        mesh_name=MESH,
        route="B",
        route_a_thin_film=None,
        # Stands for the identity of a build; only reuse_mesh compares it.
        build_input={
            "schema": BUILD_INPUT_SCHEMA,
            "route": "B",
            "stack_sha256": "0" * 64,
            "surface_epr_specs_sha256": None,
        },
        meshing={
            **MESHING,
            "statistics": {
                **MESHING["statistics"],
                "physical_regions": regions_of(groups),
            },
        },
    )
    (run / MESH_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    (run / route_provenance("B")).write_text('{"route": "B"}\n', encoding="utf-8")
    sim.output_dir = run
    sim._materials = MATERIALS  # noqa: SLF001 -- stands for set_plan()
    # Stands for set_plan() of a plan prepared with these Surface-EPR specs, or with none.
    sim._plan = SimpleNamespace(  # noqa: SLF001
        surface_epr_specs=normalize_surface_epr_specs(
            {
                kind: {
                    "film_thickness_m": 2e-9,
                    "permittivity": 4,
                    "loss_tangent": 0.0,
                    **({"inset_margins_um": margins} if margins else {}),
                }
                for kind, margins in MARGINS.items()
            },
            materials=MATERIALS,
        )
        if surface_epr
        else None,
        surface_epr_correction=correction,
    )
    if isinstance(sim, EigenmodeSim):
        sim._resolved_ports = [PORT]  # noqa: SLF001 -- stands for mesh()
    elif isinstance(sim, DrivenSim):
        sim._resolved_ports = [DRIVEN_PORT]  # noqa: SLF001 -- stands for mesh()
    sim._mesh_result = MeshBuildResult(  # noqa: SLF001 -- stands for mesh()
        output_dir=run,
        mesh_path=run / MESH,
        groups=groups,
        mesh_manifest_path=run / MESH_MANIFEST,
        provenance_path=run / route_provenance("B"),
        stack_path=run / "geometry/design.stack.json",
        xao_path=run / "geometry.xao",
        sidecar_path=run / geometry_sidecar("B"),
        quality_report_path=run / "mesh/quality.json",
    )
    sim._stage = Stage.MESHED  # noqa: SLF001 -- stands for set_plan() and mesh()
    return sim


def electrostatic(
    directory: Path, *, surface_epr: bool = True, correction=None
) -> ElectrostaticSim:
    """A meshed Electrostatic simulation with terminals ``pad`` (Net P) and ``plane`` (Net G), in that order.

    ``correction`` is the plan's sealed Surface-EPR correction record, or None.
    """
    sim = meshed(
        ElectrostaticSim(), directory, surface_epr=surface_epr, correction=correction
    )
    sim.add_terminal("pad", net_id="P")
    sim.add_terminal("plane", net_id="G")
    return sim


def eigenmode(directory: Path, *, num_modes: int = 2) -> EigenmodeSim:
    """A meshed Eigenmode simulation with port ``P1`` and ``num_modes`` modes."""
    sim = meshed(EigenmodeSim(), directory)
    sim.set_eigenmode(num_modes=num_modes, target=5e9)
    return sim


def driven(directory: Path, *, adaptive: bool = False) -> DrivenSim:
    """A meshed Driven simulation, port ``P1`` its one 50 ohm excitation, swept at ``DRIVEN_FREQUENCIES_GHZ``.

    Without Surface EPR: a Driven run's report reads none.  The sweep solves each frequency in full, which
    Maximum Delta S compares; ``adaptive`` makes it Palace's adaptive sweep, of at most 3 full solves.
    """
    sim = meshed(DrivenSim(), directory, surface_epr=False)
    frequencies = [Points([f * 1e9 for f in DRIVEN_FREQUENCIES_GHZ])]
    if adaptive:
        sim.set_driven(frequencies, adaptive_tolerance=1e-3, adaptive_max_samples=3)
    else:
        sim.set_driven(frequencies)
    return sim


# ---- Pass tables in Palace's formats ---------------------------------------------------------------------


def _matrix(path: Path, prefix: str, unit: str, matrix: list[list[float]]) -> None:
    columns = ",".join(f"{prefix}{j}] ({unit})" for j in range(1, len(matrix) + 1))
    rows = "".join(
        f"{i},{','.join(f'{value:+.12e}' for value in row)}\n"
        for i, row in enumerate(matrix, start=1)
    )
    path.write_text(f"i,{columns}\n{rows}", encoding="utf-8")


def _surface_table(
    path: Path, index: str, rows: int, surfaces: int, number: int
) -> None:
    """``surface-Q.csv``: each participation grows by a factor 1 + 0.01 / pass, so its change settles."""
    headers = "".join(f",p_surf[{k}],Q_surf[{k}]" for k in range(1, surfaces + 1))
    path.write_text(
        f"{index}{headers}\n"
        + "".join(
            f"{row}"
            + "".join(
                f",{1e-3 * k * (1 + 0.01 / number) * row:.12e},+inf"
                for k in range(1, surfaces + 1)
            )
            + "\n"
            for row in range(1, rows + 1)
        ),
        encoding="utf-8",
    )


def _domain_table(
    path: Path, index: str, rows: int, domains: int, *, keys: tuple = ()
) -> None:
    """``domain-E.csv``, its rows keyed 1, 2, ... or by ``keys``: a Driven table's frequencies."""
    headers = "".join(
        f",E_elec[{k}] (J),p_elec[{k}],E_mag[{k}] (J),p_mag[{k}]"
        for k in range(1, domains + 1)
    )
    cells = ",1e-20,0.5,0.0,0.0" * domains
    path.write_text(
        f"{index},E_elec (J),E_mag (J),E_cap (J),E_ind (J){headers}\n"
        + "".join(
            f"{key},1e-20,0.0,0.0,0.0{cells}\n" for key in (keys or range(1, rows + 1))
        ),
        encoding="utf-8",
    )


def _indicators(path: Path, norm: float) -> None:
    path.write_text(
        f"Norm,Minimum,Maximum,Mean\n{norm},1e-9,{norm},{norm / 10}\n",
        encoding="utf-8",
    )


def write_palace_json(folder: Path, number: int) -> None:
    """The ``palace.json`` Palace writes beside the tables of pass ``number`` (1000 unknowns per pass)."""
    memory = {"Average": 10, "Max": 10, "Min": 10, "Total": 10}
    (folder / "palace.json").write_text(
        json.dumps(
            {
                "Problem": {
                    "DegreesOfFreedom": 1000 * number,
                    "MeshElements": 500 * number,
                    "MPISize": 1,
                    "OpenMPThreads": 1,
                    "Iteration": number,
                },
                "ElapsedTime": {
                    "Counts": {"Total": 1},
                    "Durations": {"Total": 2.0 * number, "Solve": 1.0 * number},
                },
                "PeakMemoryMegabytes": memory,
                "PeakNodeMemoryMegabytes": memory,
                "LinearSolver": {"TotalSolves": 2},
                "GitTag": "v0.18.1",
            }
        ),
        encoding="utf-8",
    )


def write_electrostatic_pass(
    folder: Path,
    number: int,
    counts: dict[str, int],
    diagonal_ff: tuple[float, float],
    norm: float,
) -> None:
    """Every Electrostatic table of pass ``number`` for terminals ``pad`` and ``plane``, in Palace's headers."""
    folder.mkdir(parents=True, exist_ok=True)
    c11, c22 = (value * 1e-15 for value in diagonal_ff)
    c12 = -5e-15
    maxwell = [[c11, c12], [c12, c22]]
    _matrix(folder / "terminal-C.csv", "C[i][", "F", maxwell)
    _matrix(folder / "terminal-Cm.csv", "C_m[i][", "F", maxwell)
    _matrix(
        folder / "terminal-Cinv.csv", "C⁻¹[i][", "1/F", [[1e13, 1e11], [1e11, 3e12]]
    )
    (folder / "terminal-V.csv").write_text(
        "i,V_inc[i] (V)\n1,1.0\n2,1.0\n", encoding="utf-8"
    )
    _domain_table(folder / "domain-E.csv", "i", 2, counts["domain"])
    _surface_table(folder / "surface-Q.csv", "i", 2, counts["surface"], number)
    _indicators(folder / "error-indicators.csv", norm)
    write_palace_json(folder, number)


def write_eigenmode_pass(
    folder: Path,
    number: int,
    counts: dict[str, int],
    frequencies_ghz: tuple[float, ...],
    norm: float,
) -> None:
    """Every Eigenmode table of pass ``number`` for the lumped ports, one row per mode, in Palace's headers."""
    folder.mkdir(parents=True, exist_ok=True)
    modes = len(frequencies_ghz)
    (folder / "eig.csv").write_text(
        "m,Re{f} (GHz),Im{f} (GHz),Q,Error (Bkwd.),Error (Abs.)\n"
        + "".join(
            f"{m},{f:+.12e},{f * 1e-6:+.12e},{5e5:+.12e},1e-12,1e-12\n"
            for m, f in enumerate(frequencies_ghz, start=1)
        ),
        encoding="utf-8",
    )
    ports = counts["lumped_port"]
    (folder / "port-EPR.csv").write_text(
        "m"
        + "".join(f",p[{k}]" for k in range(1, ports + 1))
        + "\n"
        + "".join(f"{m}" + ",0.9" * ports + "\n" for m in range(1, modes + 1)),
        encoding="utf-8",
    )
    for kind, unit in (("I", "A"), ("V", "V")):
        (folder / f"port-{kind}.csv").write_text(
            "m"
            + "".join(
                f",Re{{{kind}[{k}]}} ({unit}),Im{{{kind}[{k}]}} ({unit})"
                for k in range(1, ports + 1)
            )
            + "\n"
            + "".join(f"{m}" + ",1e-3,0.0" * ports + "\n" for m in range(1, modes + 1)),
            encoding="utf-8",
        )
    _domain_table(folder / "domain-E.csv", "m", modes, counts["domain"])
    _surface_table(folder / "surface-Q.csv", "m", modes, counts["surface"], number)
    _indicators(folder / "error-indicators.csv", norm)
    write_palace_json(folder, number)


def write_driven_pass(
    folder: Path,
    number: int,
    counts: dict[str, int],
    s11_db_deg: tuple[float, float],
    norm: float,
) -> None:
    """Every Driven table of pass ``number`` for port 1, one row per frequency of ``driven``, in Palace's headers.

    S11 is ``s11_db_deg``, its magnitude in dB and its phase in degrees, at every frequency.
    """
    folder.mkdir(parents=True, exist_ok=True)
    columns = {
        "port-S": (
            ("|S[1][1]| (dB)", s11_db_deg[0]),
            ("arg(S[1][1]) (deg.)", s11_db_deg[1]),
        ),
        "port-I": (
            ("I_inc[1] (A)", 0.1414),
            ("Re{I[1]} (A)", 0.14),
            ("Im{I[1]} (A)", 0.0),
        ),
        "port-V": (
            ("V_inc[1] (V)", 7.071),
            ("Re{V[1]} (V)", 7.0),
            ("Im{V[1]} (V)", 0.0),
        ),
    }
    for family, cells in columns.items():
        (folder / f"{family}.csv").write_text(
            "f (GHz)"
            + "".join(f",{header}" for header, _ in cells)
            + "\n"
            + "".join(
                f"{f:+.8e}" + "".join(f",{value:+.12e}" for _, value in cells) + "\n"
                for f in DRIVEN_FREQUENCIES_GHZ
            ),
            encoding="utf-8",
        )
    _domain_table(
        folder / "domain-E.csv",
        "f (GHz)",
        len(DRIVEN_FREQUENCIES_GHZ),
        counts["domain"],
        keys=DRIVEN_FREQUENCIES_GHZ,
    )
    _indicators(folder / "error-indicators.csv", norm)
    write_palace_json(folder, number)
