"""A handoff package of another computer: what the check takes and refuses, and the run folder made from it.

The packages are real: two that released SCGSim versions prepared (``palace_handoff_package_support``), and
handoffs of the three problems this version prepares, whose run script runs for real with a stand-in Palace.
No native Palace runs here.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from palace_handoff_package_support import (
    PackedHandoff,
    altered,
    change_json,
    files_of,
    packed,
    released,
    write_archive,
)
from palace_stop_support import isolated_python, prepared_run, run_script

from scgsim.contracts.palace_run_folder import (
    ARCHIVE_MANIFEST,
    CONFIG,
    CONVERGENCE_PLAN,
    CONVERGENCE_RUNNER,
    HANDOFF_METADATA,
    INDEX_MAP,
    MESH_MANIFEST,
    RECORDER,
    RESOURCE_RECORD,
    RETURNED_RECEIPT,
    REUSED_MESH_RECORD,
    RUN_METADATA,
    SOURCE_HANDOFF_RECORD,
    read_json,
    sha256,
)
from scgsim.palace import check_handoff_package, resolve_palace_result
from scgsim.palace.handoff_package import run_folder

VERSIONS = ("4.1.0", "4.2.0")
SETTINGS = {
    "profile": "direct-local",
    "executable": "palace",
    "resources": {"processes": 2, "threads": 1, "command_style": "wrapper"},
}


def sealed(run_dir: Path) -> dict[str, str]:
    """The SHA-256 of each input the handoff in ``run_dir`` sealed, by path."""
    return {
        row["path"]: row["sha256"]
        for row in read_json(run_dir / HANDOFF_METADATA)["hashes"]
    }


def package_hashes(package: PackedHandoff) -> dict[str, str]:
    """The SHA-256 of each input the package's own handoff sealed, by path."""
    handoff = json.loads(files_of(package)[HANDOFF_METADATA])
    return {row["path"]: row["sha256"] for row in handoff["hashes"]}


# ---- What a package becomes -----------------------------------------------------------------------------


@pytest.mark.parametrize("version", VERSIONS)
def test_a_released_package_becomes_run_folders_with_its_own_inputs(tmp_path, version):
    """Two process counts give two handoffs of the same inputs, each with the package's identity in it."""
    original = released(version)
    package = original.check()
    plans = [
        package.prepare_handoff(
            tmp_path / f"p{count}",
            **{**SETTINGS, "resources": {"processes": count}},
        )
        for count in (2, 8)
    ]
    assert len({original.handoff_id, *(plan.handoff_id for plan in plans)}) == 3
    for plan in plans:
        inputs = sealed(plan.run_dir)
        source = plan.run_dir / SOURCE_HANDOFF_RECORD
        assert inputs.pop(SOURCE_HANDOFF_RECORD) == sha256(source)
        assert inputs == package_hashes(original)
        assert read_json(source) == {
            "schema": "scgsim.palace.source-handoff.v1",
            "handoff_id": original.handoff_id,
            "scgsim_version": version,
            "archive_sha256": sha256(original.archive),
            "resource_record_sha256": sha256(original.record),
        }
        assert read_json(plan.metadata_path)["handoff_id"] == plan.handoff_id
        # The new folder's own archive is a complete handoff: it extracts to a folder of the same name.
        with tarfile.open(plan.archive_path) as archive:
            assert {name.split("/")[0] for name in archive.getnames()} == {
                plan.run_dir.name
            }


def test_the_same_package_and_settings_give_the_same_handoff_id(tmp_path):
    """The id holds no time, host or folder, so the same two steps anywhere give it again."""
    first = released("4.2.0")
    moved = PackedHandoff(
        shutil.copyfile(first.archive, tmp_path / "stored-1"),
        shutil.copyfile(first.record, tmp_path / "stored-2"),
        first.handoff_id,
    )
    ids = {
        package.check()
        .prepare_handoff(tmp_path / f"job{number}", **SETTINGS)
        .handoff_id
        for number, package in enumerate((first, first, moved))
    }
    assert len(ids) == 1


def test_a_package_says_what_it_holds_and_asks_for():
    """The facts a person approves a package by, and the settings it was prepared with."""
    package = released("4.2.0").check()
    assert (package.problem, package.route) == ("Electrostatic", "B")
    assert package.scgsim_version == "4.2.0"
    assert (package.mesh_nodes, package.mesh_elements) == (358, 1773)
    assert (package.finite_element_order, package.passes_allowed) == (1, 4)
    assert [item.quantity for item in package.convergence.criteria] == [
        "capacitance",
        "error_indicator",
    ]
    assert released("4.1.0").check().convergence is None
    requested = package.requested
    assert (requested.profile, requested.executable) == ("direct-local", "palace")
    assert requested.resources["processes"] == 4
    assert requested.setup_commands == requested.petsc_options == ()
    assert requested.expected_palace is None
    assert RECORDER in package.files_not_carried
    text = str(package)
    for shown in (package.handoff_id, package.archive_sha256, "358 nodes", "4.2.0"):
        assert shown in text


@pytest.mark.parametrize("problem", ["Electrostatic", "Eigenmode", "Driven"])
def test_a_package_of_each_problem_runs_and_traces_back_to_its_handoff(
    tmp_path, problem
):
    """The new folder's script, runner and recorder run for real, and the result names the package."""
    original = prepared_run(tmp_path, problem=problem)
    package = packed(original.plan)
    checked = package.check()
    # Only scripts, handoff records and logs stay behind: every record of the mesh and config stages is carried.
    assert set(checked.files_not_carried) == {
        "run_palace.sh",
        RECORDER,
        CONVERGENCE_RUNNER,
        HANDOFF_METADATA,
        RUN_METADATA,
        ARCHIVE_MANIFEST,
    }
    plan = checked.prepare_handoff(
        tmp_path / "node" / "job7",
        profile="direct-local",
        executable=str(tmp_path / "bin" / "palace"),
        resources={"processes": 1},
    )
    run = SimpleNamespace(**{**vars(original), "root": plan.run_dir, "plan": plan})
    assert run_script(run) == 0, run.log
    result = resolve_palace_result(plan.run_dir, expected_handoff_id=plan.handoff_id)
    assert result.source_handoff == {
        "schema": "scgsim.palace.source-handoff.v1",
        "handoff_id": package.handoff_id,
        "scgsim_version": checked.scgsim_version,
        "archive_sha256": sha256(package.archive),
        "resource_record_sha256": sha256(package.record),
    }
    assert result.convergence.verdict.state == "converged"
    # The run the package was made from names none.
    assert run_script(original) == 0, original.log
    own = resolve_palace_result(original.root, expected_handoff_id=original.handoff_id)
    assert own.source_handoff is None


def test_a_changed_source_record_is_refused_in_a_returned_run(tmp_path):
    """The record is a sealed input: a run folder whose record was edited or removed does not resolve."""
    original = prepared_run(tmp_path, declare=False, values=[(100.0, 300.0)])
    plan = (
        packed(original.plan)
        .check()
        .prepare_handoff(
            tmp_path / "job",
            profile="direct-local",
            executable=str(tmp_path / "bin" / "palace"),
            resources={"processes": 1},
        )
    )
    run = SimpleNamespace(**{**vars(original), "root": plan.run_dir, "plan": plan})
    assert run_script(run) == 0, run.log
    record = plan.run_dir / SOURCE_HANDOFF_RECORD
    text = record.read_text()
    for change in (
        lambda: record.write_text(text.replace("4.", "5.")),
        record.unlink,
    ):
        change()
        with pytest.raises(ValueError, match=r"source_handoff\.json .* is not the rec"):
            resolve_palace_result(plan.run_dir, expected_handoff_id=plan.handoff_id)


# ---- Nothing of the package runs ------------------------------------------------------------------------


def test_no_code_of_the_package_is_carried_or_run(tmp_path):
    """Scripts that would leave a mark, sealed as the package's own, and a module Python would import with them."""
    mark = tmp_path / "mark"
    shell = f"#!/bin/sh\ntouch {mark}\n".encode()
    python = f"open({str(mark)!r}, 'w').close()\n".encode()

    def plant(files: dict[str, bytes]) -> None:
        files["run_palace.sh"] = shell
        for path in (RECORDER, CONVERGENCE_RUNNER, "metadata/json.py", "json.py"):
            files[path] = python
        files[".petscrc"] = b"-log_view\n"
        change_json(
            HANDOFF_METADATA,
            lambda record: record["setup_commands"].append(f"touch {mark}"),
        )(files)
        handoff = json.loads(files[HANDOFF_METADATA])
        handoff["execution_identity"]["setup_commands"] = handoff["setup_commands"]
        files[HANDOFF_METADATA] = json.dumps(handoff).encode()

    package = altered(released("4.2.0"), tmp_path, plant, reseal=True).check()
    assert package.requested.setup_commands == (f"touch {mark}",)
    planted = {"run_palace.sh", RECORDER, CONVERGENCE_RUNNER, "metadata/json.py"}
    assert planted | {"json.py", ".petscrc"} <= set(package.files_not_carried)

    palace = tmp_path / "palace"
    palace.write_text("#!/bin/sh\necho 'Palace version: 0.18.1'\nexit 1\n")
    palace.chmod(0o755)
    plan = package.prepare_handoff(
        tmp_path / "job",
        profile="direct-local",
        executable=str(palace),
        resources={"processes": 1},
    )
    clean = (
        released("4.2.0")
        .check()
        .prepare_handoff(
            tmp_path / "clean",
            profile="direct-local",
            executable=str(palace),
            resources={"processes": 1},
        )
    )
    for path in (plan.script_path.name, RECORDER, CONVERGENCE_RUNNER):
        assert sha256(plan.run_dir / path) == sha256(clean.run_dir / path), path
    assert not (plan.run_dir / ".petscrc").exists()
    python_only = isolated_python(tmp_path / "bin")
    done = subprocess.run(
        ["bash", str(plan.script_path)],
        env={**os.environ, "PATH": f"{python_only}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )
    # The stand-in refuses the dry run, so the script got as far as the recorder.
    assert done.returncode == 78, done.stdout + done.stderr
    assert (plan.run_dir / RETURNED_RECEIPT).is_file()
    assert not mark.exists()


def test_the_check_and_the_handoff_need_only_the_base_dependencies(tmp_path):
    """With every optional dependency hidden, both steps run on a released package."""
    original = released("4.2.0")
    script = """
import sys
hidden = ("gmsh", "gdsfactory", "kfactory", "klayout", "gdstk", "shapely", "pyvista", "meshio", "OCP", "ansys")
sys.modules.update({name: None for name in hidden})
from scgsim.palace import check_handoff_package
archive, record, handoff_id, output = sys.argv[1:]
package = check_handoff_package(archive, record, expected_handoff_id=handoff_id)
print(package)
plan = package.prepare_handoff(
    output, profile="slurm-multi-node", executable="palace",
    resources={"nodes": 2, "ntasks": 4, "cpus_per_task": 2, "mem": "8G"},
)
print(plan.handoff_id)
"""
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(original.archive),
            str(original.record),
            original.handoff_id,
            str(tmp_path / "job"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    handoff = read_json(tmp_path / "job" / HANDOFF_METADATA)
    assert done.stdout.splitlines()[-1] == handoff["handoff_id"]


# ---- What the check refuses -----------------------------------------------------------------------------


def drop(path: str):
    """The change that removes ``path``."""
    return lambda files: files.pop(path)


def add(path: str, data: bytes = b"{}"):
    """The change that adds or replaces ``path``."""
    return lambda files: files.update({path: data})


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (add("palace.msh", b"another mesh"), r"palace\.msh"),
        (add(CONFIG, b"{}"), r"config\.json"),
        (drop("palace.msh"), r"palace\.msh"),
        (drop(INDEX_MAP), "palace_index_map"),
        (drop("geometry/design.gds"), "do not match the archive manifest"),
        (add("notes.txt"), r"not listed: \['notes\.txt'\]"),
        (add(RETURNED_RECEIPT), "has already been run"),
        (add("results/palace/domain-E.csv"), "has already been run"),
        (add("logs/palace-manual.log"), "has already been run"),
        (
            change_json(RUN_METADATA, lambda run: run.update(status="completed")),
            "has already been run",
        ),
    ],
)
def test_a_changed_package_is_refused(tmp_path, change, message):
    """A file changed, missing or added after the handoff, with the resource record made to fit the archive."""
    package = altered(released("4.2.0"), tmp_path, change)
    with pytest.raises(ValueError, match=message) as refusal:
        package.check()
    assert "Nothing was written" in refusal.value.__notes__[0]


def test_a_package_that_is_not_the_expected_one_is_refused(tmp_path):
    """Another id, two valid packages with their records swapped, and a record of a run that was made."""
    first, second = map(released, VERSIONS)
    with pytest.raises(ValueError, match="does not match expected handoff_id"):
        check_handoff_package(
            first.archive, first.record, expected_handoff_id=second.handoff_id
        )
    with pytest.raises(ValueError, match="archive hash mismatch"):
        check_handoff_package(
            first.archive, second.record, expected_handoff_id=second.handoff_id
        )
    with pytest.raises(ValueError, match="must be the handoff_id"):
        check_handoff_package(first.archive, first.record, expected_handoff_id="")
    record = json.loads(first.record.read_text())
    record.update(status="completed", exit_code=0)
    ran = tmp_path / "record.json"
    ran.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="has already been run"):
        check_handoff_package(first.archive, ran, expected_handoff_id=first.handoff_id)


def test_a_returned_run_is_not_a_package(tmp_path):
    """After the run the resource record beside the unchanged archive says so."""
    run = prepared_run(tmp_path, declare=False, values=[(100.0, 300.0)])
    package = packed(run.plan)
    package.check()
    assert run_script(run) == 0, run.log
    with pytest.raises(ValueError, match="has already been run"):
        package.check()


def test_a_package_made_from_a_package_is_refused(tmp_path):
    """Its record would name the package in between, not the one that was approved."""
    plan = released("4.2.0").check().prepare_handoff(tmp_path / "job", **SETTINGS)
    with pytest.raises(ValueError, match="submit that original package instead"):
        packed(plan).check()


def member(name: str, kind: bytes = tarfile.REGTYPE, link: str = "") -> tarfile.TarInfo:
    """One archive member that SCGSim does not write."""
    info = tarfile.TarInfo(name)
    info.type = kind
    info.linkname = link
    return info


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (member("run/link", tarfile.SYMTYPE, "/etc/passwd"), "not a plain file"),
        (member("run/link", tarfile.LNKTYPE, "run/config.json"), "not a plain file"),
        (member("run/pipe", tarfile.FIFOTYPE), "not a plain file"),
        (member("run/device", tarfile.CHRTYPE), "not a plain file"),
        (member("/tmp/absolute"), "not a plain path"),
        (member("run/../../escaped"), "not a plain path"),
        (member("run/./config.json"), "not a plain path"),
        (member("run/metadata\\record.json"), "not a plain path"),
        (member("escaped"), "outside the run folder"),
        (member("other/file"), "one top-level folder"),
        (member("run/config.json"), "in the archive twice"),
        (member("run/config.json/inside"), "which the archive holds as a file"),
    ],
)
def test_an_archive_with_anything_but_the_run_folders_files_is_refused(
    tmp_path, extra, message
):
    """A link, a device, a path that leaves the folder or names a file twice; nothing is extracted to find out."""
    original = released("4.2.0")
    archive = tmp_path / "package.tar.gz"
    write_archive(archive, "run", files_of(original), (extra,))
    record = json.loads(original.record.read_text())
    record["archive"].update(path="../run.tar.gz", sha256=sha256(archive))
    (tmp_path / "record.json").write_text(json.dumps(record))
    before = sorted(tmp_path.rglob("*"))
    with pytest.raises(ValueError, match=message):
        check_handoff_package(
            archive, tmp_path / "record.json", expected_handoff_id=original.handoff_id
        )
    assert sorted(tmp_path.rglob("*")) == before


def test_bytes_that_are_no_archive_are_refused(tmp_path):
    """A cut-off archive and other bytes, with a record that names their SHA-256."""
    original = released("4.1.0")
    record = json.loads(original.record.read_text())
    for number, data in enumerate((original.archive.read_bytes()[:20000], b"text")):
        archive = tmp_path / f"{number}.tar.gz"
        archive.write_bytes(data)
        record["archive"]["sha256"] = sha256(archive)
        (tmp_path / "record.json").write_text(json.dumps(record))
        with pytest.raises(ValueError, match=r"cannot be read as a \.tar\.gz"):
            check_handoff_package(
                archive,
                tmp_path / "record.json",
                expected_handoff_id=original.handoff_id,
            )


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("Model", "Mesh", "/data/other.msh"),
        ("Model", "Mesh", "../palace.msh"),
        ("Model", "Partitioning", "/data/partitioning"),
        ("Problem", "Output", "/data/results"),
        ("Problem", "Output", "results/palace/../.."),
        ("Problem", "Output", None),
    ],
)
def test_a_config_that_names_a_file_outside_the_run_folder_is_refused(
    tmp_path, section, key, value
):
    """Every key of config schema 1-7-0 that names a file or folder, in a package resealed around the change."""

    def point_elsewhere(config: dict) -> None:
        if value is None:
            del config[section][key]
        else:
            config[section][key] = value

    package = altered(
        released("4.2.0"), tmp_path, change_json(CONFIG, point_elsewhere), reseal=True
    )
    with pytest.raises(ValueError, match=rf"{section}\.{key}"):
        package.check()


def test_a_config_key_given_twice_is_refused(tmp_path):
    """Two readers may take different ones, so the check could pass a value Palace does not use."""

    def twice(files: dict[str, bytes]) -> None:
        files[CONFIG] = b'{"Model": {"Mesh": "/data/other.msh"},' + files[CONFIG][1:]

    package = altered(released("4.2.0"), tmp_path, twice, reseal=True)
    with pytest.raises(ValueError, match="a key is given twice"):
        package.check()


@pytest.mark.parametrize(
    ("path", "change"),
    [
        (HANDOFF_METADATA, lambda r: r.update(schema_version=2)),
        (RUN_METADATA, lambda r: r.update(schema_version=True)),
        (ARCHIVE_MANIFEST, lambda r: r.update(schema_version=0)),
        (MESH_MANIFEST, lambda r: r.update(schema_version=1)),
        (MESH_MANIFEST, lambda r: r["source"].update(sidecar_schema="older")),
        (INDEX_MAP, lambda r: r.update(schema_version=5)),
        (CONVERGENCE_PLAN, lambda r: r.update(schema_version=1)),
        (HANDOFF_METADATA, lambda r: r["palace_identity"].update(config_schema="1-6")),
    ],
)
def test_a_record_of_another_version_says_what_to_prepare_it_again_with(
    tmp_path, monkeypatch, path, change
):
    """The refusal names the package's SCGSim and the one to use, whichever record is of another version."""
    monkeypatch.setattr(
        "scgsim.palace.handoff_package.check.version", lambda _name: "9.8.7"
    )
    package = altered(
        released("4.2.0"), tmp_path, change_json(path, change), reseal=True
    )
    with pytest.raises(
        ValueError,
        match=r"prepared with SCGSim 4\.2\.0\. Prepare it again with SCGSim 9\.8\.7",
    ):
        package.check()


def test_a_convergence_plan_the_handoff_did_not_seal_is_refused(tmp_path):
    """It would stop the new run early without being part of the id the package was approved by."""
    plan = files_of(released("4.2.0"))[CONVERGENCE_PLAN]
    package = altered(
        released("4.1.0"), tmp_path, add(CONVERGENCE_PLAN, plan), reseal=True
    )
    with pytest.raises(ValueError, match="the inputs the handoff id covers"):
        package.check()


def test_a_convergence_plan_that_reads_a_table_elsewhere_is_refused(tmp_path):
    """The runner opens the tables the plan names, so each must be a file of the pass folder."""

    def elsewhere(plan: dict) -> None:
        plan["criteria"][0]["values"][0]["table"] = "../../../data.csv"

    package = altered(
        released("4.2.0"),
        tmp_path,
        change_json(CONVERGENCE_PLAN, elsewhere),
        reseal=True,
    )
    with pytest.raises(ValueError, match="must be a file name inside a pass folder"):
        package.check()


def test_a_reused_mesh_with_a_name_of_its_own_is_refused(tmp_path):
    """The run script names the mesh input, so only the names Palace and SCGSim give a mesh are taken."""
    name = '"; touch mark; "'

    def rename(files: dict[str, bytes]) -> None:
        files[name] = files["palace.msh"]
        files[REUSED_MESH_RECORD] = json.dumps(
            {"schema": "scgsim.palace.reused-mesh.v1", "mesh": {"path": name}}
        ).encode()

    package = altered(released("4.2.0"), tmp_path, rename)
    with pytest.raises(ValueError, match="must name a mesh at the top of the run fold"):
        package.check()


# ---- What prepare_handoff refuses -----------------------------------------------------------------------


def with_petsc_options(tmp_path: Path, options: list[str]) -> PackedHandoff:
    """A package prepared with ``options``."""

    def give(handoff: dict) -> None:
        handoff["petsc_options"] = options
        handoff["execution_identity"]["petsc_options"] = options

    return altered(
        released("4.2.0"), tmp_path, change_json(HANDOFF_METADATA, give), reseal=True
    )


def test_petsc_options_are_given_exactly_as_the_package_has_them(tmp_path):
    """They change what is solved: left out, changed or added, they are refused; given the same, they are used."""
    package = with_petsc_options(tmp_path, ["-eps_tol 1e-8"]).check()
    assert package.requested.petsc_options == ("-eps_tol 1e-8",)
    for options in ((), ("-eps_tol 1e-2",), ("-eps_tol 1e-8", "-log_view")):
        with pytest.raises(ValueError, match="must be exactly those the package"):
            package.prepare_handoff(tmp_path / "job", petsc_options=options, **SETTINGS)
    with pytest.raises(ValueError, match="must be exactly those the package"):
        released("4.2.0").check().prepare_handoff(
            tmp_path / "job", petsc_options=("-log_view",), **SETTINGS
        )
    assert not (tmp_path / "job").exists()
    plan = package.prepare_handoff(
        tmp_path / "job", petsc_options=["-eps_tol 1e-8"], **SETTINGS
    )
    assert "-eps_tol 1e-8" in plan.script_path.read_text()


def test_an_output_folder_that_is_not_free_is_refused(tmp_path):
    """The same folder twice, a folder inside a run folder, and one whose archive would replace the package's."""
    original = released("4.2.0")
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


def test_an_archive_that_changed_after_the_check_is_refused(tmp_path):
    """What is extracted is what was checked, not what the file holds now."""
    original = released("4.2.0")
    archive = tmp_path / "package.tar.gz"
    shutil.copyfile(original.archive, archive)
    package = check_handoff_package(
        archive, original.record, expected_handoff_id=original.handoff_id
    )
    shutil.copyfile(released("4.1.0").archive, archive)
    with pytest.raises(ValueError, match="changed since it was checked"):
        package.prepare_handoff(tmp_path / "new" / "job", **SETTINGS)
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("step", ["_extract", "write_handoff", "_move_into_place"])
@pytest.mark.parametrize("existing", [False, True])
def test_a_call_that_fails_leaves_nothing_behind(tmp_path, monkeypatch, step, existing):
    """A failure while the folder is written: no folder, archive or temporary file, and an empty one stays empty."""
    package = released("4.2.0").check()
    target = tmp_path / "jobs" / "job"
    if existing:
        target.mkdir(parents=True)
    before = sorted(tmp_path.rglob("*"))
    original = getattr(run_folder, step)

    def fail_after(*arguments, **options):
        original(*arguments, **options)
        raise OSError("the disk is full")

    monkeypatch.setattr(run_folder, step, fail_after)
    if step == "_move_into_place":
        # The archive cannot be moved after the folder was: the folder is taken back.
        monkeypatch.setattr(run_folder, step, original)
        replace = Path.replace

        def replace_folders_only(path, destination):
            if path.name.endswith(".tar.gz"):
                raise OSError("the disk is full")
            return replace(path, destination)

        monkeypatch.setattr(Path, "replace", replace_folders_only)
    with pytest.raises(OSError, match="the disk is full"):
        package.prepare_handoff(target, **SETTINGS)
    assert sorted(tmp_path.rglob("*")) == before


def test_a_refused_setting_leaves_nothing_behind(tmp_path):
    """The settings are checked by the same code as a simulation's, before anything is written."""
    package = released("4.2.0").check()
    for changed, message in (
        ({"profile": "cloud"}, "is not supported"),
        ({"executable": "palace\nrm"}, "executable"),
        ({"resources": {"processes": 0}}, "processes"),
        ({"setup_commands": ["one\ntwo"]}, "setup command"),
    ):
        with pytest.raises((TypeError, ValueError), match=message):
            package.prepare_handoff(tmp_path / "job", **{**SETTINGS, **changed})
    assert list(tmp_path.iterdir()) == []


def test_the_fixture_record_is_the_one_a_handoff_writes(tmp_path):
    """The released packages stand for what users have: the files of a handoff, only renamed."""
    plan = prepared_run(tmp_path, declare=False, values=[(100.0, 300.0)]).plan
    ours = json.loads((plan.run_dir / RESOURCE_RECORD).read_text())
    theirs = json.loads(released("4.2.0").record.read_text())
    assert ours.keys() == theirs.keys()
