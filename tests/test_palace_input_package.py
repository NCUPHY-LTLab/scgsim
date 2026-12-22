"""An input package: what it holds, the run folder prepared from it, and what a failure leaves behind: nothing.

The packages are written by the three simulations of ``palace_convergence_support``; what the check refuses is in
``test_palace_input_package_refusals``.  Where a script runs, it runs for real with a stand-in Palace; no native Palace runs here.
"""

from __future__ import annotations

import errno
import getpass
import hashlib
import inspect
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
from contextlib import contextmanager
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
from scgsim.palace.input_package import run_folder
from scgsim.palace.input_package.publish import publish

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
            "mesh_nodes": 40,
            "mesh_tetrahedra": 16,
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
        f"  mesh: {record['size']['mesh_bytes']:,} bytes, 40 nodes, 16 tetrahedra",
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
    names = ", ".join(f"C[{one}][{other}]" for one, other in pairs)
    assert len(names) > 300
    assert str(package.check()).splitlines()[-2:] == [
        f"    C {names}: changes by at most 0.123456789 %",
        f"    C[{pad}][{plane}]: changes by at most 0.3333333333333333 %",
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


# ---- Nothing is left behind -----------------------------------------------------------------------------


def test_an_output_folder_that_is_not_free_is_refused(packages, tmp_path):
    """The same folder twice, a folder inside a run folder, and one whose archive would replace a file."""
    original = packages["Driven"]
    package = original.check()
    first = package.prepare_handoff(tmp_path / "job", **SETTINGS)
    before = {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*")}
    with pytest.raises(ValueError, match="exists already"):
        package.prepare_handoff(tmp_path / "job", **SETTINGS)
    (tmp_path / "submitted").mkdir()
    with pytest.raises(ValueError, match="exists already"):
        package.prepare_handoff(tmp_path / "submitted", **SETTINGS)
    (tmp_path / "submitted").rmdir()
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


FAILURES = {
    "_extract": "the disk is full",
    "write_handoff": "the disk is full",
    "identity of the file": "the disk is full",
    "identity of the copy": "the disk is full",
    "copy": "the disk is full",
    "copy that is gone": "the disk is full",
    "source of the copy": "No such file",
    "end of the source": "the disk is full",
}
"""The step of ``prepare_handoff`` that fails, and the error it fails with, which is the one the caller must see."""


@pytest.mark.parametrize(("step", "message"), FAILURES.items())
def test_a_handoff_that_fails_leaves_nothing_behind(
    packages, tmp_path, monkeypatch, step, message
):
    """No folder, archive or temporary file, whichever step fails, and a new try works."""
    package = packages["Driven"].check()
    target = tmp_path / "jobs" / "job"
    with monkeypatch.context() as patch:
        if step in ("_extract", "write_handoff"):
            original = getattr(run_folder, step)

            def fail_after(*arguments, **options):
                original(*arguments, **options)
                raise OSError("the disk is full")

            patch.setattr(run_folder, step, fail_after)
        else:
            fail_to_publish(patch, step, tmp_path / "jobs" / "job.tar.gz")
        with pytest.raises(OSError, match=message):
            package.prepare_handoff(target, **SETTINGS)
    assert list(tmp_path.iterdir()) == []
    assert package.prepare_handoff(target, **SETTINGS).archive_path.is_file()


@pytest.mark.parametrize(
    ("step", "message"),
    [item for item in FAILURES.items() if item[0] not in ("_extract", "write_handoff")],
)
def test_a_package_that_cannot_get_its_name_leaves_nothing_behind(  # noqa: PLR0913 -- as above
    simulations, packages, tmp_path, monkeypatch, step, message
):
    """As above, for the file ``write_input_package`` writes."""
    archive = tmp_path / "input.tar.gz"
    with monkeypatch.context() as patch:
        fail_to_publish(patch, step, archive)
        with pytest.raises(OSError, match=message):
            simulations["Driven"].write_input_package(archive)
    assert list(tmp_path.iterdir()) == []
    assert (
        packed(simulations["Driven"], archive).input_id == packages["Driven"].input_id
    )


def fail_to_publish(patch: pytest.MonkeyPatch, step: str, archive: Path) -> None:
    """The finished file cannot get the name ``archive``, or the copy that takes its place fails, at ``step``."""
    if step == "identity of the file":
        fail_to_identify(patch, archive)
    else:
        fail_to_copy(patch, step, archive)


def fail_to_identify(patch: pytest.MonkeyPatch, archive: Path) -> None:
    """The finished file cannot be asked what it is once it is checked and closed."""
    ask = Path.stat

    def ask_nothing(path, **options):
        caller = sys._getframe(1).f_globals["__name__"]  # noqa: SLF001 -- others may ask it before
        if path.name == archive.name and caller == publish.__module__:
            raise OSError("the disk is full")
        return ask(path, **options)

    patch.setattr(Path, "stat", ask_nothing)


def fail_to_copy(patch: pytest.MonkeyPatch, step: str, archive: Path) -> None:
    """The file system has no hard links, and the copy to ``archive`` that takes their place fails at ``step``."""
    identify = os.fstat

    def identify_nothing(file: int) -> os.stat_result:
        found = identify(file)
        if archive.exists() and os.path.samestat(found, archive.stat()):
            raise OSError("the disk is full")
        return found

    def link_nothing(source, target) -> None:
        if step == "source of the copy":
            os.unlink(source)
        no_hard_links(source, target)

    def write_some(_content, copy) -> None:
        copy.write(b"some")
        if step == "copy that is gone":
            os.unlink(copy.name)
        raise OSError("the disk is full")

    patch.setattr(os, "link", link_nothing)
    if step == "end of the source":
        fail_to_close(patch, archive.name)
    elif step == "identity of the copy":
        patch.setattr(os, "fstat", identify_nothing)
    else:
        patch.setattr(shutil, "copyfileobj", write_some)


def fail_to_close(patch: pytest.MonkeyPatch, name: str) -> None:
    """A finished file ``name`` that ``publish`` opened to read reports an error when it is closed."""
    open_file = Path.open

    @contextmanager
    def failing(path):
        with open_file(path, "rb") as content:
            yield content
        raise OSError("the disk is full")

    def open_failing(path, mode="r", *arguments, **options):
        caller = sys._getframe(1).f_globals["__name__"]  # noqa: SLF001 -- others may read it before
        if path.name == name and mode == "rb" and caller == publish.__module__:
            return failing(path)
        return open_file(path, mode, *arguments, **options)

    patch.setattr(Path, "open", open_failing)


def no_hard_links(_source, _target) -> None:
    """``os.link`` on a file system that has none, such as exFAT."""
    raise OSError(errno.EPERM, "no hard links here")


def test_what_has_its_name_is_not_failed_by_what_comes_after(
    packages, simulations, tmp_path, monkeypatch
):
    """A temporary folder the file system does not let go of: the package and the run folder are finished."""
    remove = os.rmdir

    def keep_temporary(path, **options) -> None:
        if Path(path).name.startswith("."):
            raise OSError(errno.EBUSY, "in use")
        remove(path, **options)

    monkeypatch.setattr(os, "rmdir", keep_temporary)
    package = packed(simulations["Driven"], tmp_path / "input.tar.gz").check()
    assert package.input_id == packages["Driven"].input_id
    plan = package.prepare_handoff(tmp_path / "job", **SETTINGS)
    assert plan.archive_path.is_file()
    assert plan.script_path.is_file()


@pytest.mark.parametrize("hard_links", [True, False])
def test_a_file_that_appears_at_the_last_moment_is_kept(
    packages, simulations, tmp_path, monkeypatch, hard_links
):
    """Another process takes the name right before the finished file gets it: its file stays, ours goes."""
    package = packages["Driven"].check()
    taken = tmp_path / "job.tar.gz"
    link = os.link if hard_links else no_hard_links

    def someone_writes_first(source, target) -> None:
        taken.write_text("someone's")
        link(source, target)

    monkeypatch.setattr(os, "link", someone_writes_first)
    with pytest.raises(FileExistsError, match="would write its archive over"):
        package.prepare_handoff(tmp_path / "job", **SETTINGS)
    assert taken.read_text() == "someone's"
    assert list(tmp_path.iterdir()) == [taken]
    taken.unlink()

    with pytest.raises(FileExistsError, match="is not replaced"):
        simulations["Driven"].write_input_package(taken)
    assert taken.read_text() == "someone's"
    assert list(tmp_path.iterdir()) == [taken]


@pytest.mark.parametrize("hard_links", [True, False])
def test_a_folder_that_appears_at_the_last_moment_is_kept(
    packages, tmp_path, monkeypatch, hard_links
):
    """Another process takes its name once the archive has its own, with an empty folder too: ours go."""
    folder = tmp_path / "job"
    if not hard_links:
        monkeypatch.setattr(os, "link", no_hard_links)

    def someone_is_first(staged, target):
        published = publish(staged, target)
        assert target.is_file()
        if someone == "a link":
            folder.symlink_to("nowhere")
        else:
            folder.mkdir()
            folder.chmod(0o700)
        return published

    monkeypatch.setattr(run_folder, "publish", someone_is_first)
    for someone in ("a folder", "a link"):
        with pytest.raises(FileExistsError, match="exists already"):
            packages["Driven"].check().prepare_handoff(folder, **SETTINGS)
        assert list(tmp_path.rglob("*")) == [folder]
        if someone == "a link":
            assert folder.readlink() == Path("nowhere")
        else:
            assert mode_of(folder) == 0o700
            folder.rmdir()


def test_a_file_that_appears_in_the_folder_is_kept(packages, tmp_path, monkeypatch):
    """Another process writes into the folder that holds the name for the finished one: its file stays, ours go."""
    folder = tmp_path / "job"
    replace = Path.replace

    def someone_writes_first(path, target):
        (folder / "notes.txt").write_text("someone's")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", someone_writes_first)
    with pytest.raises(OSError, match="not empty"):
        packages["Driven"].check().prepare_handoff(folder, **SETTINGS)
    assert sorted(tmp_path.rglob("*")) == [folder, folder / "notes.txt"]


def test_a_link_that_leads_nowhere_is_not_a_free_name(packages, simulations, tmp_path):
    """Neither writer follows it to make a file or a folder where it points."""
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="exists already"):
        packages["Driven"].check().prepare_handoff(link, **SETTINGS)
    with pytest.raises(FileExistsError, match="is not replaced"):
        simulations["Driven"].write_input_package(link)
    assert link.readlink() == tmp_path / "elsewhere"
    assert list(tmp_path.iterdir()) == [link]


@pytest.mark.parametrize("hard_links", [True, False])
def test_the_umask_decides_who_may_read_a_new_folder(
    packages, tmp_path, monkeypatch, hard_links
):
    """And its archive, as for any other file."""
    if not hard_links:
        monkeypatch.setattr(os, "link", no_hard_links)
    package = packages["Driven"].check()
    before = os.umask(0o027)
    try:
        plan = package.prepare_handoff(tmp_path / "job", **SETTINGS)
    finally:
        os.umask(before)
    assert mode_of(plan.run_dir) == 0o750
    assert mode_of(plan.archive_path) == 0o640


def mode_of(path: Path) -> int:
    """Who may do what with ``path``."""
    return stat.S_IMODE(path.stat().st_mode)


def test_a_file_system_without_hard_links_gets_the_same_files(
    simulations, packages, tmp_path, monkeypatch
):
    """The copy that takes their place is whole, for the package and for the archive of the run folder."""
    original = packages["Driven"]
    with_links = original.check().prepare_handoff(tmp_path / "one" / "job", **SETTINGS)
    monkeypatch.setattr(os, "link", no_hard_links)
    copied = packed(simulations["Driven"], tmp_path / "input.tar.gz")
    assert sha256(copied.archive) == sha256(original.archive)
    without = copied.check().prepare_handoff(tmp_path / "two" / "job", **SETTINGS)
    assert without.handoff_id == with_links.handoff_id
    with (
        tarfile.open(without.archive_path) as copy,
        tarfile.open(with_links.archive_path) as linked,
    ):
        assert copy.getnames() == linked.getnames()
    assert {path.name for path in tmp_path.iterdir()} == {"one", "two", "input.tar.gz"}
    assert {path.name for path in (tmp_path / "two").iterdir()} == {"job", "job.tar.gz"}
