"""An input package: what it holds, the run folder prepared from it, and what a failure leaves behind: nothing.

The packages are written by the three simulations of ``palace_convergence_support``; what the check refuses is in
``test_palace_input_package_refusals``.  Where a script runs, it runs for real with a stand-in Palace; no native Palace runs here.
"""

from __future__ import annotations

import getpass
import hashlib
import inspect
import json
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
    tarred,
)
from palace_stop_support import prepared_run, run_of, run_script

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
from scgsim.palace import InputPackage, InputPackageError, resolve_palace_result
from scgsim.palace.input_package import run_folder
from scgsim.palace.input_package import write as write_module

SIDECAR = "geometry/semantic_geometry_route_b.sidecar.json"
ROUTE = "metadata/route_b_provenance.json"
COMMON = {
    CONFIG,
    INDEX_MAP,
    MATERIAL_RESOLUTION,
    MESH_MANIFEST,
    NUMERICAL_CONTROLS,
    ROUTE,
    "palace.msh",
}
FILES = {
    "Electrostatic": {*COMMON, SIDECAR, CONVERGENCE_PLAN},
    "Eigenmode": {*COMMON, SIDECAR, PORT_INFORMATION},
    "Driven": {*COMMON, PORT_INFORMATION},
}
SETTINGS = {
    "profile": "direct-local",
    "executable": "palace",
    "resources": {"processes": 2},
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
            "mesh_nodes": 4,
            "mesh_tetrahedra": 1,
            "finite_element_order": 2 if problem == "Driven" else 1,
            "max_refinement_passes": 3 if problem == "Electrostatic" else 0,
        },
        "convergence": {
            "minimum_converged_passes": 2,
            "criteria": [
                {
                    "quantity": "C diagonal",
                    "measure": "change_from_previous_pass",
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
    """Two folders give the same bytes, and none of them is a path, a user, a host or a time."""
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
        f"  mesh: {record['size']['mesh_bytes']} bytes, 4 nodes, 1 tetrahedra",
        "  finite-element order: 1",
        "  refinement passes at most: 3",
        "  convergence: ends when these hold at 2 passes in a row",
        "    C diagonal: changes by at most 1 %",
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
    with pytest.raises(InputPackageError, match="must be a plain word") as refusal:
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
    for change in (lambda: record.write_text("{}"), record.unlink):
        change()
        with pytest.raises(ValueError, match=r"source_input\.json .* is not the rec"):
            resolve_palace_result(plan.run_dir, expected_handoff_id=plan.handoff_id)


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


# ---- Nothing is left behind -----------------------------------------------------------------------------


def test_an_output_folder_that_is_not_free_is_refused(packages, tmp_path):
    """The same folder twice, a folder inside a run folder, and one whose archive would replace a file."""
    original = packages["Driven"]
    package = original.check()
    first = package.prepare_handoff(tmp_path / "job", **SETTINGS)
    before = {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*")}
    with pytest.raises(ValueError, match="must be a new or an empty folder"):
        package.prepare_handoff(tmp_path / "job", **SETTINGS)
    with pytest.raises(ValueError, match="lies inside the run folder"):
        package.prepare_handoff(first.run_dir / "results" / "again", **SETTINGS)
    assert {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*")} == before
    shutil.copyfile(original.archive, tmp_path / "submitted.tar.gz")
    with pytest.raises(ValueError, match="would write its archive over"):
        package.prepare_handoff(tmp_path / "submitted", **SETTINGS)
    assert sha256(tmp_path / "submitted.tar.gz") == sha256(original.archive)


def test_a_package_that_changed_after_the_check_is_refused(packages, tmp_path):
    """What is written is what was checked, not what the file holds now."""
    archive = tmp_path / "package.tar.gz"
    shutil.copyfile(packages["Driven"].archive, archive)
    package = Packed(archive, packages["Driven"].input_id).check()
    shutil.copyfile(packages["Eigenmode"].archive, archive)
    with pytest.raises(InputPackageError, match="changed since it was checked"):
        package.prepare_handoff(tmp_path / "new" / "job", **SETTINGS)
    # The record as it was, and another mesh.
    files = files_of(packages["Driven"])
    files["palace.msh"] += b"\n"
    tarred(archive, files)
    with pytest.raises(InputPackageError, match=r"palace\.msh"):
        package.prepare_handoff(tmp_path / "new" / "job", **SETTINGS)
    assert not (tmp_path / "new").exists()


def test_a_refused_setting_leaves_nothing_behind(packages, tmp_path):
    """The settings are checked by the same code as a simulation's, before anything is written."""
    package = packages["Driven"].check()
    for changed, message in (
        ({"profile": "cloud"}, "is not supported"),
        ({"executable": "palace\nrm"}, "executable"),
        ({"resources": {"processes": 0}}, "processes"),
        ({"setup_commands": ["one\ntwo"]}, "setup command"),
    ):
        with pytest.raises((TypeError, ValueError), match=message):
            package.prepare_handoff(tmp_path / "job", **{**SETTINGS, **changed})
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("step", ["_extract", "write_handoff", "archive"])
@pytest.mark.parametrize("existing", [False, True])
def test_a_handoff_that_fails_leaves_nothing_behind(
    packages, tmp_path, monkeypatch, step, existing
):
    """No folder, archive or temporary file, whichever step fails, and an empty folder stays empty."""
    package = packages["Driven"].check()
    target = tmp_path / "jobs" / "job"
    if existing:
        target.mkdir(parents=True)
    before = sorted(tmp_path.rglob("*"))
    if step == "archive":
        fail_to_move_archives(monkeypatch)
    else:
        original = getattr(run_folder, step)

        def fail_after(*arguments, **options):
            original(*arguments, **options)
            raise OSError("the disk is full")

        monkeypatch.setattr(run_folder, step, fail_after)
    with pytest.raises(OSError, match="the disk is full"):
        package.prepare_handoff(target, **SETTINGS)
    assert sorted(tmp_path.rglob("*")) == before


def fail_to_move_archives(monkeypatch) -> None:
    """Moving a finished ``.tar.gz`` to its name fails; moving a folder works."""
    replace = Path.replace

    def replace_folders_only(path, destination):
        if path.name.endswith(".tar.gz"):
            raise OSError("the disk is full")
        return replace(path, destination)

    monkeypatch.setattr(Path, "replace", replace_folders_only)


def test_a_file_that_appears_meanwhile_is_kept(
    packages, simulations, tmp_path, monkeypatch
):
    """Another process that takes the name while the work is done keeps its file, and the folder is taken back."""
    package = packages["Driven"].check()
    taken = tmp_path / "job.tar.gz"
    write_handoff = run_folder.write_handoff

    def and_someone_writes(*arguments, **options):
        plan = write_handoff(*arguments, **options)
        taken.write_text("someone's")
        return plan

    monkeypatch.setattr(run_folder, "write_handoff", and_someone_writes)
    with pytest.raises(FileExistsError):
        package.prepare_handoff(tmp_path / "job", **SETTINGS)
    assert taken.read_text() == "someone's"
    taken.unlink()

    write_archive = write_module.write_archive

    def then_someone_writes(*arguments):
        write_archive(*arguments)
        taken.write_text("someone's")

    monkeypatch.setattr(write_module, "write_archive", then_someone_writes)
    with pytest.raises(FileExistsError, match="is not replaced"):
        simulations["Driven"].write_input_package(taken)
    assert taken.read_text() == "someone's"
    assert list(tmp_path.iterdir()) == [taken]
