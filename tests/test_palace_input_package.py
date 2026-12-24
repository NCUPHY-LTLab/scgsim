"""An input package: what it holds, and the run folder prepared from it.

The packages are written by the three simulations of ``palace_convergence_support``; what the check refuses is in
``test_palace_input_package_refusals``, and what a failure leaves behind in ``test_palace_input_package_publish``.  Where a script runs, it runs for real with a stand-in Palace; no native Palace runs here.
"""

from __future__ import annotations

import getpass
import hashlib
import inspect
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import pytest
from palace_convergence_support import electrostatic
from palace_input_package_support import (
    RECORD,
    Packed,
    files_of,
    packed,
    simulation,
)
from palace_stop_support import (
    finish_script,
    prepared_run,
    run_of,
    run_script,
    start_script,
)

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    CONVERGENCE_PLAN,
    HANDOFF_METADATA,
    INDEX_MAP,
    MATERIAL_RESOLUTION,
    MESH_MANIFEST,
    NUMERICAL_CONTROLS,
    PORT_INFORMATION,
    SOURCE_INPUT_RECORD,
    SOURCE_INPUT_SCHEMA,
    read_json,
    sha256,
)
from scgsim.palace import (
    Capacitance,
    InputPackage,
    InputPackageError,
    resolve_palace_result,
)

SIDECAR = "geometry/semantic_geometry_route_b.sidecar.json"
ROUTE = "metadata/route_b_provenance.json"
COMMON = {
    CONFIG,
    INDEX_MAP,
    MATERIAL_RESOLUTION,
    MESH_MANIFEST,
    NUMERICAL_CONTROLS,
    ROUTE,
    SIDECAR,
    "palace.msh",
}
FILES = {
    "Electrostatic": {*COMMON, CONVERGENCE_PLAN},
    "Eigenmode": {*COMMON, PORT_INFORMATION},
    "Driven": {*COMMON, PORT_INFORMATION},
}


@pytest.fixture(scope="module")
def simulations(tmp_path_factory):
    """One simulation of each problem, shared by the tests that only write packages of it."""
    root = tmp_path_factory.mktemp("simulations")
    return {problem: simulation(problem, root / problem) for problem in FILES}


@pytest.fixture(scope="module")
def packages(simulations, tmp_path_factory):
    """The package of each problem, shared by the tests that change copies of it."""
    root = tmp_path_factory.mktemp("packages")
    return {
        problem: packed(sim, root / f"{problem}.tar.gz")
        for problem, sim in simulations.items()
    }


# ---- What a package holds -------------------------------------------------------------------------------


@pytest.mark.parametrize("problem", FILES)
def test_a_package_holds_exactly_the_files_of_its_problem(
    packages, simulations, problem
):
    """No script, program or setting of a computer; the record lists every other file and sums up the model."""
    package = packages[problem]
    files = files_of(package)
    text = files.pop(RECORD)
    record = json.loads(text)
    assert set(files) == FILES[problem]
    run_dir = simulations[problem].output_dir
    assert files == {path: (run_dir / path).read_bytes() for path in files}
    assert record == {
        "schema": "scgsim.palace.input-package.v1",
        "problem": problem,
        "route": "B",
        "scgsim_version": version("scgsim"),
        "config_schema": "1-7-0",
        "size": {
            "mesh_bytes": len(files["palace.msh"]),
            "mesh_nodes": 1050,
            "mesh_tetrahedra": 420,
            "finite_element_order": 2 if problem == "Driven" else 1,
            "max_refinement_passes": 3 if problem == "Electrostatic" else 0,
        },
        "convergence": {
            "minimum_converged_passes": 2,
            "criteria": [
                {
                    "quantity": "C diagonal",
                    "measure": "change_from_previous_pass",
                    "relation": "<=",
                    "limit": 1.0,
                    "unit": "%",
                }
            ],
        }
        if problem == "Electrostatic"
        else None,
        "files": [
            {
                "path": path,
                "bytes": len(files[path]),
                "sha256": sha256(run_dir / path),
            }
            for path in sorted(files)
        ],
    }
    # What `sha256sum input_package.json` prints is the id.
    assert package.input_id == hashlib.sha256(text).hexdigest()


def test_a_package_says_nothing_of_the_computer_it_was_written_on(tmp_path):
    """Two folders with the same files give the same bytes, and none of them is a path, a user, a host or a time."""
    archives = []
    for name in ("first", "second"):
        sim = simulation("Electrostatic", tmp_path / name)
        archives.append(packed(sim, tmp_path / f"{name}.tar.gz"))
        with tarfile.open(archives[-1].archive) as archive:
            for member in archive:
                assert (member.uid, member.gid, member.mtime) == (0, 0, 0)
                assert (member.uname, member.gname, member.mode) == ("", "", 0o644)
    assert archives[0].archive.read_bytes() == archives[1].archive.read_bytes()
    text = b"\n".join(files_of(archives[0]).values())
    words = set(text.replace(b'"', b" ").replace(b"/", b" ").split())
    assert not {getpass.getuser().encode(), socket.gethostname().encode()} & words
    for path in (str(tmp_path), str(Path.home()), tempfile.gettempdir()):
        assert path.encode() not in text


def test_a_package_describes_the_calculation(packages):
    """What a person reads before approving it, and the size a platform compares with its limits."""
    package = packages["Electrostatic"]
    found = package.check()
    record = json.loads(files_of(package)[RECORD])
    assert (found.problem, found.route) == ("Electrostatic", "B")
    assert asdict(found.size) == record["size"]
    assert [item.name for item in found.convergence.criteria] == ["C diagonal"]
    assert packages["Driven"].check().convergence is None
    assert str(found).splitlines() == [
        f"Input package {package.input_id}",
        "  problem: Electrostatic, Route B",
        f"  written with: SCGSim {version('scgsim')}",
        f"  mesh: {record['size']['mesh_bytes']:,} bytes, 1,050 nodes, 420 tetrahedra",
        "  finite-element order: 1",
        "  refinement passes at most: 3",
        "  convergence: ends when these hold at 2 passes in a row",
        "    C diagonal: changes by at most 1.0 %",
    ]


def test_a_declaration_is_shown_with_every_name_and_digit(tmp_path):
    """However long the names of the terminals are, and with the limit ``input_package.json`` has."""
    sim = electrostatic(tmp_path / "model")
    sim.terminals.clear()
    pad = "the pad of the first transmon, which the port drives"
    plane = "the ground plane around it, which the wirebonds hold"
    sim.add_terminal(pad, net_id="P")
    sim.add_terminal(plane, net_id="G")
    limits = [0.123456789, 1 / 3]
    pairs = [(pad, pad), (pad, plane), (plane, plane)]
    sim.set_numerical(amr_max_passes=3)
    sim.set_convergence(
        Capacitance.elements(pairs).within(percent=limits[0]),
        Capacitance.element(pad, plane).within(percent=limits[1]),
        minimum_converged_passes=2,
    )
    sim.write_config()
    package = packed(sim, tmp_path / "input.tar.gz")
    declared = json.loads(files_of(package)[RECORD])["convergence"]["criteria"]
    assert [criterion["limit"] for criterion in declared] == limits
    # A name with a comma or a bracket is in quotes, so that no two declarations look alike.
    names = ", ".join(f'C["{one}"]["{other}"]' for one, other in pairs)
    assert len(names) > 300
    assert str(package.check()).splitlines()[-2:] == [
        f"    C {names}: changes by at most 0.123456789 %",
        f'    C["{pad}"]["{plane}"]: changes by at most 0.3333333333333333 %',
    ]


def test_writing_needs_a_config_and_a_free_name(simulations, tmp_path):
    """An existing file keeps its bytes, and a sim without a config writes none."""
    sim = electrostatic(tmp_path / "model")
    with pytest.raises((RuntimeError, ValueError), match="write_config"):
        sim.write_input_package(tmp_path / "input.tar.gz")
    taken = tmp_path / "taken.tar.gz"
    taken.write_text("someone's")
    with pytest.raises(FileExistsError, match="is not replaced"):
        simulations["Driven"].write_input_package(taken)
    assert taken.read_text() == "someone's"
    assert {path.name for path in tmp_path.iterdir()} == {"model", "taken.tar.gz"}


def test_a_simulation_a_package_cannot_carry_says_so(tmp_path):
    """The writer runs the reader's check, so what it wrote passes; what does not is refused and not left there."""
    sim = simulation("Driven", tmp_path / "model")
    change_file(sim.output_dir / CONFIG, lambda config: config.update({"A/b": 1}))
    with pytest.raises(
        InputPackageError, match="A~1b: is not a key SCGSim writes"
    ) as refusal:
        sim.write_input_package(tmp_path / "input.tar.gz")
    assert "wrote nothing" in refusal.value.__notes__[0]
    (sim.output_dir / "palace.msh").write_text("no mesh\n")
    with pytest.raises(InputPackageError, match="not_a_mesh") as refusal:
        sim.write_input_package(tmp_path / "input.tar.gz")
    assert "wrote nothing" in refusal.value.__notes__[0]
    assert [path.name for path in tmp_path.iterdir()] == ["model"]


def change_file(path: Path, change) -> None:
    """Apply ``change`` to the JSON record in ``path``."""
    record = read_json(path)
    change(record)
    path.write_text(json.dumps(record))


# ---- From a package to a result -------------------------------------------------------------------------


@pytest.mark.parametrize("problem", FILES)
def test_a_package_of_each_problem_runs_and_traces_back_to_its_input(tmp_path, problem):
    """The new folder's scripts run for real, and the result names the package; a direct run names none."""
    direct = prepared_run(tmp_path, problem=problem)
    package = packed(direct.sim, tmp_path / "input.tar.gz")
    plan = package.check().prepare_handoff(
        tmp_path / "jobs" / "job7",
        profile="direct-local",
        executable=str(tmp_path / "bin" / "palace"),
        resources={"processes": 1},
    )
    source = {
        "schema": SOURCE_INPUT_SCHEMA,
        "input_id": package.input_id,
        "scgsim_version": version("scgsim"),
    }
    assert read_json(plan.run_dir / SOURCE_INPUT_RECORD) == source
    assert not (plan.run_dir / RECORD).exists()
    run = run_of(direct, plan)
    assert run_script(run) == 0, run.log
    result = resolve_palace_result(plan.run_dir, expected_handoff_id=plan.handoff_id)
    assert result.source_input == source
    assert result.convergence.verdict.state == "converged"

    assert run_script(direct) == 0, direct.log
    own = resolve_palace_result(direct.root, expected_handoff_id=direct.handoff_id)
    assert own.source_input is None

    # The record is a sealed input: edited or removed, the run folder does not resolve.
    record = plan.run_dir / SOURCE_INPUT_RECORD
    record.write_text("{}")
    with pytest.raises(ValueError, match=r"source_input\.json .* is not the record"):
        resolve_palace_result(plan.run_dir, expected_handoff_id=plan.handoff_id)
    record.unlink()
    with pytest.raises(FileNotFoundError, match=r"missing: .*source_input\.json"):
        resolve_palace_result(plan.run_dir, expected_handoff_id=plan.handoff_id)


def test_the_job_of_one_package_does_not_solve_the_input_of_another(tmp_path):
    """Two packages of one model that ask for other modes, and the config of one in the job of the other."""
    direct = prepared_run(tmp_path, problem="Eigenmode")
    seen = tmp_path / "seen.txt"
    palace = watching(tmp_path / "bin" / "palace", seen)
    jobs = []
    for number, modes in enumerate((2, 3)):
        direct.sim.set_eigenmode(target=5e9, num_modes=modes)
        direct.sim.write_config()
        package = packed(direct.sim, tmp_path / f"input{number}.tar.gz")
        jobs.append(
            package.check().prepare_handoff(
                tmp_path / f"job{number}",
                profile="direct-local",
                executable=str(palace),
                resources={"processes": 1},
            )
        )
    first, second = jobs
    shutil.copyfile(second.run_dir / CONFIG, first.run_dir / CONFIG)
    done = subprocess.run(
        ["bash", str(first.script_path)], capture_output=True, text=True, check=False
    )
    assert done.returncode == 2
    assert done.stderr.startswith(f"{CONFIG} in this run folder: not the input")
    assert not seen.exists()


@pytest.mark.parametrize("profile", ["direct-local", "slurm-single-node"])
def test_the_script_of_another_job_does_not_run_in_this_one(tmp_path, profile):
    """Two jobs of one package: the first pins its Palace, and the script of the second starts another without a pin.

    Locally the script is copied into the first folder; Slurm runs a copy of any script it is given, and says in
    which folder it was submitted.  Neither the setup commands nor a Palace of either job is started.
    """
    direct = prepared_run(tmp_path, problem="Driven", profile=profile)
    package = packed(direct.sim, tmp_path / "input.tar.gz").check()
    settings = {
        "profile": profile,
        "resources": {"processes": 1}
        if profile == "direct-local"
        else {"nodes": 1, "ntasks": 1, "cpus_per_task": 1, "launcher": ("env",)},
    }
    seen, setup_ran = tmp_path / "seen.txt", tmp_path / "setup-ran"
    pinned = watching(tmp_path / "bin" / "palace", seen)
    first = package.prepare_handoff(
        tmp_path / "first",
        executable=str(pinned),
        expected_palace={"executable_sha256": "0" * 64, "binary_sha256": "0" * 64},
        **settings,
    )
    second = package.prepare_handoff(
        tmp_path / "second",
        executable=str(shutil.copy2(pinned, pinned.with_name("other-palace"))),
        setup_commands=(f"touch {setup_ran}",),
        **settings,
    )
    script = second.script_path
    if profile == "direct-local":
        script = shutil.copyfile(script, first.script_path)
    done = subprocess.run(
        ["bash", str(script)],
        env={**os.environ, "SLURM_SUBMIT_DIR": str(first.run_dir)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 2
    assert f"{script} is not the program this run was prepared with" in done.stderr
    assert not seen.exists()
    assert not setup_ran.exists()


def test_one_input_gives_one_handoff_id_for_the_same_settings(packages, tmp_path):
    """The order of the resources, the folder and the package's file name do not matter; a setting does."""
    original = packages["Electrostatic"]
    moved = Packed(
        shutil.copyfile(original.archive, tmp_path / "stored"), original.input_id
    )
    slurm = {"nodes": 1, "ntasks": 4, "cpus_per_task": 2, "mem": "8G"}
    ids = [
        package.check()
        .prepare_handoff(
            tmp_path / f"job{number}",
            profile="slurm-single-node",
            executable="palace",
            resources=resources,
        )
        .handoff_id
        for number, (package, resources) in enumerate(
            [
                (original, slurm),
                (moved, dict(reversed(slurm.items()))),
                (original, {**slurm, "ntasks": 8}),
            ]
        )
    ]
    assert ids[0] == ids[1] != ids[2]
    for number in range(3):
        source = read_json(tmp_path / f"job{number}" / SOURCE_INPUT_RECORD)
        assert source["input_id"] == original.input_id


def test_a_package_takes_the_settings_of_a_handoff_but_no_petsc_options(simulations):
    """PETSc options change what is solved, which is the package's to say."""
    of_package = inspect.signature(InputPackage.prepare_handoff).parameters
    of_sim = inspect.signature(simulations["Driven"].prepare_handoff).parameters
    assert set(of_sim) - set(of_package) == {"petsc_options"}
    assert set(of_package) - set(of_sim) == {"self", "output_dir"}


@pytest.mark.parametrize("profile", ["direct-local", "slurm-single-node"])
def test_the_script_of_a_package_gives_palace_no_petsc_option(
    tmp_path, monkeypatch, profile
):
    """Neither variable reaches Palace, whether the job has it or a setup command sets it.

    PETSc also reads a file in the home folder and two in the run folder; one of them stops the script before
    Palace starts, and before anything of an earlier run is removed.
    """
    direct = prepared_run(tmp_path, problem="Driven", profile=profile)
    package = packed(direct.sim, tmp_path / "input.tar.gz").check()
    seen = tmp_path / "seen.txt"
    settings = {
        "profile": profile,
        "executable": str(watching(tmp_path / "bin" / "palace", seen)),
        "resources": {"processes": 1}
        if profile == "direct-local"
        else {"nodes": 1, "ntasks": 1, "cpus_per_task": 1, "launcher": ("env",)},
        "setup_commands": ("export PETSC_OPTIONS_YAML='eps_tol: 1'",),
        "node_check": False,
    }
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PETSC_OPTIONS", "-eps_tol 1")
    plan = package.prepare_handoff(tmp_path / "job", **settings)
    run = run_of(direct, plan)
    assert run_script(run) == 0, run.log
    assert set(seen.read_text().split()) == {"options=unset", "yaml=unset"}

    receipt = plan.returned_receipt_path.read_bytes()
    seen.unlink()
    for options in (
        home / ".petscrc",
        *(plan.run_dir / n for n in (".petscrc", "petscrc")),
    ):
        options.write_text("-eps_tol 1\n")
        process = start_script(run)
        assert finish_script(run, process) == 2
        said = process.stdout.read().decode() if process.stdout else run.log
        assert f"{options} holds PETSc options" in said
        assert not seen.exists()
        assert plan.returned_receipt_path.read_bytes() == receipt
        options.unlink()

    # A simulation's own handoff is the person's who set it up, and keeps what the computer sets.
    own = direct.sim.prepare_handoff(**settings)
    assert "petscrc" not in own.script_path.read_text()
    run_script(run_of(direct, own))
    assert "options=-eps_tol" in seen.read_text()


def watching(palace: Path, seen: Path) -> Path:
    """The stand-in ``palace`` behind a script that writes down the PETSc options it is started with."""
    script = palace.with_name("watched-palace")
    script.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "options=${{PETSC_OPTIONS-unset}} yaml=${{PETSC_OPTIONS_YAML-unset}}" >> "{seen}"\n'
        f'exec "{palace}" "$@"\n'
    )
    script.chmod(0o755)
    return script


def test_the_check_and_the_handoff_need_only_the_base_dependencies(packages, tmp_path):
    """With every optional dependency hidden, both steps of the person who runs the package work."""
    script = """
import sys
hidden = ("gmsh", "gdsfactory", "kfactory", "klayout", "gdstk", "shapely", "pyvista", "meshio", "OCP", "ansys")
sys.modules.update({name: None for name in hidden})
from scgsim.palace import check_input_package
archive, input_id, output = sys.argv[1:]
package = check_input_package(archive, expected_input_id=input_id)
print(package)
plan = package.prepare_handoff(
    output, profile="slurm-multi-node", executable="palace",
    resources={"nodes": 2, "ntasks": 4, "cpus_per_task": 2, "mem": "8G"},
)
print(plan.handoff_id)
"""
    for problem, package in packages.items():
        output = tmp_path / problem
        done = subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(package.archive),
                package.input_id,
                str(output),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        handoff = read_json(output / HANDOFF_METADATA)
        assert done.stdout.splitlines()[-1] == handoff["handoff_id"]
