"""The receipt recorder a handoff copies into the run folder runs there without SCGSim.

The run script is executed for real with a stand-in ``palace`` executable and a ``python3`` that cannot import
SCGSim (``-I -S``: no site packages), so the copy must carry the run-folder contract it imports in the package.
A run carried to another computer is its archive extracted in another folder, with the resource record copied
beside it as the guide says, or left out.  No native Palace runs.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import tarfile
import types
from pathlib import Path

import pytest

from scgsim.contracts import palace_run_folder as layout
from scgsim.palace.run import convergence_runner, returned_receipt
from scgsim.palace.run.handoff import write_handoff
from scgsim.palace.run.settings import execution_settings
from scgsim.palace.run.standalone_copy import standalone_text

_FAKE_PALACE = """#!/usr/bin/env bash
# A stand-in for Palace: it reports the supported release, accepts the dry run and writes the tables of an
# Eigenmode config with no lumped ports and no Surface-EPR rows.  Each call is noted in $FAKE_PALACE_CALLS when set.
if [ -n "${FAKE_PALACE_CALLS:-}" ]; then echo "$*" >> "$FAKE_PALACE_CALLS"; fi
if [ "$1" = "--version" ]; then
  printf 'Palace version: v0.20.0\\nSchema version: 6-0-0\\n'
  exit 0
fi
if [ "$1" = "--dry-run" ]; then
  exit 0
fi
for family in eig domain-E error-indicators; do
  printf 'm,value\\n1,1\\n' > "results/palace/$family.csv"
done
echo '{"GitTag": "v0.20.0"}' > results/palace/palace.json
echo 'Completed 0 iterations of adaptive mesh refinement (AMR):'
"""


def _isolated_python(directory: Path) -> Path:
    """A ``python3`` on PATH that sees only the standard library."""
    directory.mkdir()
    wrapper = directory / "python3"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I -S "$@"\n')
    wrapper.chmod(0o755)
    return directory


def _run_script(script: Path, python: Path, **environment: str):
    """Run the generated ``script`` with ``python`` first on PATH and ``environment`` added."""
    return subprocess.run(
        ["bash", str(script)],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": f"{python}{os.pathsep}{os.environ['PATH']}",
            **environment,
        },
    )


def _extracted(plan, solver_host: Path) -> Path:
    """The run folder as the solver computer has it after extracting the handoff's archive alone."""
    solver_host.mkdir()
    with tarfile.open(plan.archive_path, "r:gz") as archive:
        archive.extractall(solver_host, filter="data")
    return solver_host / plan.run_dir.name


def _contents(root: Path) -> dict[Path, bytes]:
    """Every file under ``root`` with what it holds."""
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def _prepared_run(tmp_path: Path, setup_commands: tuple[str, ...] = ()):
    """A direct-local handoff of opaque mesh records; only the files the handoff reads are real."""
    run_dir = tmp_path / "prepared"
    (run_dir / layout.METADATA_DIR).mkdir(parents=True)
    mesh = run_dir / layout.MESH
    mesh.write_bytes(b"opaque file-only transport fixture\n")
    config = run_dir / layout.CONFIG
    config.write_text(
        json.dumps(
            {
                "Problem": {"Type": "Eigenmode"},
                "Model": {"Mesh": layout.MESH},
                "Boundaries": {},
            }
        )
    )
    manifest = run_dir / layout.MESH_MANIFEST
    manifest.write_text('{"route":"B"}\n')
    provenance = run_dir / layout.route_provenance("B")
    provenance.write_text('{"route":"B"}\n')
    (run_dir / layout.INDEX_MAP).write_text('{"schema_version":3,"entries":[]}\n')
    executable = tmp_path / "palace"
    executable.write_text(_FAKE_PALACE)
    executable.chmod(0o755)
    return write_handoff(
        run_dir,
        problem="Eigenmode",
        execution=execution_settings(
            profile="direct-local",
            executable=str(executable),
            resources={"processes": 1, "threads": 1},
            setup_commands=setup_commands,
        ),
    )


@pytest.mark.parametrize(
    ("module", "constant"),
    [
        (returned_receipt, f'RETURNED_RECEIPT = "{layout.RETURNED_RECEIPT}"'),
        (convergence_runner, f'CONVERGENCE_DECISION = "{layout.CONVERGENCE_DECISION}"'),
    ],
)
def test_the_copy_imports_only_the_standard_library(module, constant):
    """Each copy names no SCGSim module and holds the contracts' text in place of their imports, once each."""
    text = standalone_text(module)
    imported = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "the copy has no package to import from"
            imported.add((node.module or "").split(".")[0])
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}
    assert constant in text
    # Both copies carry the convergence contract after the run-folder contract it imports.
    run_folder = text.index("# ---- scgsim.contracts.palace_run_folder, embedded")
    convergence = text.index("# ---- scgsim.contracts.palace_convergence, embedded")
    assert run_folder < convergence
    assert text.count("def check_convergence(") == 1


def test_a_name_two_parts_of_a_copy_define_is_refused(tmp_path, monkeypatch):
    """A module defining a name a contract defines would silently replace it in the copy: refused."""
    module_path = tmp_path / "clashing.py"
    module_path.write_text(
        "from scgsim.contracts.palace_run_folder import CONFIG\n\n\ndef sha256():\n    return CONFIG\n",
        encoding="utf-8",
    )
    clashing = types.ModuleType("clashing")
    clashing.__file__ = str(module_path)
    with pytest.raises(
        RuntimeError, match="defines 'sha256' in scgsim.contracts.palace_run_folder"
    ):
        standalone_text(clashing)


@pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)
def test_the_run_script_and_the_copied_recorder_run_without_scgsim(tmp_path):
    """The script's preflight and receipt steps complete with the copy alone and record a completed run."""
    plan = _prepared_run(tmp_path)
    assert plan.returned_receipt_recorder_path.read_text() == standalone_text(
        returned_receipt
    )
    assert not (plan.run_dir / layout.CONVERGENCE_RUNNER).exists()
    completed = _run_script(plan.script_path, _isolated_python(tmp_path / "bin"))
    assert completed.returncode == 0, completed.stdout + completed.stderr
    receipt = json.loads(plan.returned_receipt_path.read_text())
    assert receipt["status"] == "completed"
    assert receipt["handoff_id"] == plan.handoff_id
    assert [record["path"] for record in receipt["output_files"]] == [
        layout.output_table("eig"),
        layout.output_table("domain-E"),
        layout.output_table("error-indicators"),
        layout.NATIVE_METADATA,
        "logs/palace-manual.log",
        layout.RUNTIME_COMPATIBILITY,
    ]


@pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)
def test_a_run_carried_as_its_archive_and_resource_record_completes(tmp_path):
    """The archive extracted elsewhere, with the record copied into its ``metadata/``, runs and records its status."""
    plan = _prepared_run(tmp_path)
    moved = _extracted(plan, tmp_path / "solver-host")
    assert not (moved / layout.RESOURCE_RECORD).exists()
    shutil.copy2(plan.resource_record_path, moved / layout.RESOURCE_RECORD)
    completed = _run_script(
        moved / plan.script_path.name, _isolated_python(tmp_path / "bin")
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    for record in (
        layout.RETURNED_RECEIPT,
        layout.RESOURCE_RECORD,
        layout.RUN_METADATA,
    ):
        assert json.loads((moved / record).read_text())["status"] == "completed"


@pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)
@pytest.mark.parametrize(
    ("record", "problem"),
    [
        (None, "is missing from this run folder"),
        ("another handoff's", f"is the record of handoff '{'0' * 64}'"),
    ],
    ids=["missing", "another-handoffs"],
)
def test_a_carried_run_without_its_resource_record_stops_before_palace_starts(
    tmp_path, record, problem
):
    """Missing or another handoff's: the script exits 2 after its setup commands and before Palace, writing no receipt.

    The message names the file, where it is on the computer that prepared the run and where it goes here.
    """
    setup_ran = tmp_path / "setup-ran"
    plan = _prepared_run(tmp_path, setup_commands=(f"touch {setup_ran}",))
    moved = _extracted(plan, tmp_path / "solver-host")
    if record is not None:
        another = json.loads(plan.resource_record_path.read_text())
        another["handoff_id"] = "0" * 64
        (moved / layout.RESOURCE_RECORD).write_text(json.dumps(another))
    palace_calls = tmp_path / "palace-calls"
    completed = _run_script(
        moved / plan.script_path.name,
        _isolated_python(tmp_path / "bin"),
        FAKE_PALACE_CALLS=str(palace_calls),
    )
    assert completed.returncode == 2, completed.stdout + completed.stderr
    message = completed.stderr
    assert f"{layout.RESOURCE_RECORD} {problem}" in message
    assert "Palace was not started" in message
    assert (
        f"{moved.name}/{layout.RESOURCE_RECORD} in the run folder beside the archive"
        in message
    )
    assert f"to {moved.resolve() / layout.RESOURCE_RECORD}," in message
    assert "Traceback" not in message
    assert setup_ran.exists()
    assert not palace_calls.exists()
    assert not (moved / layout.RETURNED_RECEIPT).exists()


@pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)
@pytest.mark.parametrize(
    ("program", "change"),
    [
        ("the script", "edited"),
        (layout.RECORDER, "edited"),
        (layout.RECORDER, "missing"),
    ],
)
def test_a_run_with_another_program_starts_nothing(tmp_path, program, change):
    """The script stops before its setup commands when it or a file it starts is not the one the handoff wrote."""
    setup_ran = tmp_path / "setup-ran"
    plan = _prepared_run(tmp_path, setup_commands=(f"touch {setup_ran}",))
    path = plan.script_path if program == "the script" else plan.run_dir / program
    if change == "edited":
        path.write_text(path.read_text() + "\n# edited\n")
    else:
        path.unlink()
    completed = _run_script(plan.script_path, _isolated_python(tmp_path / "bin"))
    assert completed.returncode == 2, completed.stdout + completed.stderr
    # One line, without what the shell says of a file it cannot open.
    (message,) = completed.stderr.splitlines()
    assert message.startswith(f"{path} is not the program this run was prepared with")
    assert not setup_ran.exists()


@pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)
def test_the_programs_are_compared_without_sha256sum(tmp_path):
    """macOS has had ``shasum`` in its place; without either nothing is started, and the message says why."""
    plan = _prepared_run(tmp_path)
    python = _isolated_python(tmp_path / "bin")
    (python / "sha256sum").write_text("#!/bin/sh\nexit 127\n")
    (python / "sha256sum").chmod(0o755)
    completed = _run_script(plan.script_path, python)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    # Only what the script calls before the comparison.
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "dirname").symlink_to(shutil.which("dirname"))
    completed = subprocess.run(
        [shutil.which("bash"), str(plan.script_path)],
        check=False,
        capture_output=True,
        text=True,
        env={"PATH": str(bare)},
    )
    assert completed.returncode == 2
    assert completed.stderr.startswith("sha256sum and shasum were not found on PATH")


@pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)
@pytest.mark.parametrize("step", ["check-resource-record", "check-run-folder"])
def test_a_script_from_before_the_comparison_does_not_start_palace(tmp_path, step):
    """The scripts of SCGSim 4.0.0 to 4.2.2 do not compare themselves; the step they call is not in the recorder.

    The second name was never released.
    """
    calls = tmp_path / "calls.txt"
    plan = _prepared_run(tmp_path)
    text = plan.script_path.read_text()
    start, end = text.index("HANDOFF_METADATA="), text.index("\ndone\n")
    assert text.count("check-record-and-inputs") == 1
    plan.script_path.write_text(
        (text[:start] + text[end + len("\ndone\n") :]).replace(
            "check-record-and-inputs", step
        )
    )
    completed = _run_script(
        plan.script_path,
        _isolated_python(tmp_path / "bin"),
        FAKE_PALACE_CALLS=str(calls),
    )
    assert completed.returncode == 2, completed.stdout + completed.stderr
    assert not calls.exists()


@pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)
def test_a_setup_command_does_not_change_which_run_is_solved(tmp_path):
    """It leaves the shell in another prepared run and sets the script's variables to that run's files."""
    python = _isolated_python(tmp_path / "bin")
    other = _prepared_run(tmp_path / "other")
    assert _run_script(other.script_path, python).returncode == 0
    before = _contents(other.run_dir)
    settings = tmp_path / "settings.sh"
    settings.write_text(
        f"RUN_DIR={other.run_dir}\n"
        f"PALACE_CONFIG={other.run_dir / layout.CONFIG}\n"
        f"PALACE_EXECUTABLE={tmp_path / 'no-palace'}\n"
        f"PALACE_LOG={other.run_dir / 'logs' / 'palace-manual.log'}\n"
    )
    plan = _prepared_run(
        tmp_path / "this",
        setup_commands=(f"cd {other.run_dir}", f". {settings}"),
    )
    calls = tmp_path / "calls.txt"
    completed = _run_script(plan.script_path, python, FAKE_PALACE_CALLS=str(calls))
    assert completed.returncode == 0, completed.stdout + completed.stderr
    receipt = json.loads((plan.run_dir / layout.RETURNED_RECEIPT).read_text())
    assert receipt["status"] == "completed"
    assert receipt["handoff_id"] == plan.handoff_id
    assert calls.read_text().splitlines()[-1] == layout.CONFIG
    assert _contents(other.run_dir) == before


@pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)
@pytest.mark.parametrize("sourced", [True, False])
def test_a_setup_command_cannot_give_the_script_another_run_folder(tmp_path, sourced):
    """The script needs the folder after the setup commands: a file that sets it ends the script, a command does nothing."""
    python = _isolated_python(tmp_path / "bin")
    other = _prepared_run(tmp_path / "other")
    before = _contents(other.run_dir)
    command = f"SCGSIM_RUN_DIR={other.run_dir}"
    if sourced:
        settings = tmp_path / "settings.sh"
        settings.write_text(f"{command}\n")
        command = f". {settings}"
    plan = _prepared_run(tmp_path / "this", setup_commands=(command,))
    calls = tmp_path / "calls.txt"
    completed = _run_script(plan.script_path, python, FAKE_PALACE_CALLS=str(calls))
    assert completed.returncode == (2 if sourced else 0), completed.stderr
    assert "SCGSIM_RUN_DIR: readonly variable" in completed.stderr
    assert calls.exists() is not sourced
    receipt = plan.run_dir / layout.RETURNED_RECEIPT
    assert sourced or json.loads(receipt.read_text())["handoff_id"] == plan.handoff_id
    assert receipt.exists() is not sourced
    assert _contents(other.run_dir) == before


@pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)
@pytest.mark.parametrize("change", ["another-config", "another-mesh", "no-index-map"])
def test_a_run_with_another_input_stops_before_palace_starts(tmp_path, change):
    """Each file the handoff sealed is compared before Palace starts, and before an earlier run's outputs go."""
    plan = _prepared_run(tmp_path)
    name = {
        "another-config": layout.CONFIG,
        "another-mesh": layout.MESH,
        "no-index-map": layout.INDEX_MAP,
    }[change]
    changed = plan.run_dir / name
    if change == "no-index-map":
        changed.write_text("")
    else:
        # As long as the one before, so only its SHA-256 tells.
        changed.write_bytes(changed.read_bytes().swapcase())
    earlier = plan.run_dir / layout.OUTPUT_DIR / "earlier.csv"
    earlier.parent.mkdir(parents=True, exist_ok=True)
    earlier.write_text("of an earlier run\n")
    palace_calls = tmp_path / "palace-calls"
    completed = _run_script(
        plan.script_path,
        _isolated_python(tmp_path / "bin"),
        FAKE_PALACE_CALLS=str(palace_calls),
    )
    assert completed.returncode == 2, completed.stdout + completed.stderr
    assert completed.stderr.startswith(f"{name} in this run folder: not the input")
    assert "Palace was not started" in completed.stderr
    assert not palace_calls.exists()
    assert earlier.exists()
    assert not (plan.run_dir / layout.RETURNED_RECEIPT).exists()


def _unusable_python(directory: Path) -> Path:
    """A ``python3`` on PATH that stands for a computer's system Python being too old: it always fails."""
    directory.mkdir()
    stub = directory / "python3"
    stub.write_text("#!/bin/sh\necho 'python3 is too old' >&2\nexit 1\n")
    stub.chmod(0o755)
    return directory


@pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)
def test_a_setup_command_can_put_a_usable_python_before_the_record_check(tmp_path):
    """The system ``python3`` is unusable and a setup command puts a usable one first: the run completes."""
    usable = _isolated_python(tmp_path / "usable")
    plan = _prepared_run(tmp_path, setup_commands=(f'export PATH="{usable}:$PATH"',))
    moved = _extracted(plan, tmp_path / "solver-host")
    shutil.copy2(plan.resource_record_path, moved / layout.RESOURCE_RECORD)
    completed = _run_script(
        moved / plan.script_path.name, _unusable_python(tmp_path / "old")
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "too old" not in completed.stderr
    assert (
        json.loads((moved / layout.RETURNED_RECEIPT).read_text())["status"]
        == "completed"
    )


@pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)
def test_a_missing_record_still_stops_before_palace_when_setup_changes_python(tmp_path):
    """Under the same setup, a run without its record exits 2 with the record's message, Palace not started."""
    usable = _isolated_python(tmp_path / "usable")
    plan = _prepared_run(tmp_path, setup_commands=(f'export PATH="{usable}:$PATH"',))
    moved = _extracted(plan, tmp_path / "solver-host")
    palace_calls = tmp_path / "palace-calls"
    completed = _run_script(
        moved / plan.script_path.name,
        _unusable_python(tmp_path / "old"),
        FAKE_PALACE_CALLS=str(palace_calls),
    )
    assert completed.returncode == 2, completed.stdout + completed.stderr
    assert "Palace was not started" in completed.stderr
    assert "too old" not in completed.stderr
    assert not palace_calls.exists()
    assert not (moved / layout.RETURNED_RECEIPT).exists()


@pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)
def test_a_refused_run_folder_keeps_its_earlier_outputs(tmp_path):
    """Record missing: the script exits 2 and the receipt, logs and results already in the folder stay."""
    plan = _prepared_run(tmp_path)
    moved = _extracted(plan, tmp_path / "solver-host")
    kept = {
        moved / layout.RETURNED_RECEIPT: "receipt",
        moved / layout.OUTPUT_DIR / "earlier.csv": "table",
        moved / layout.RUNTIME_COMPATIBILITY: "compatibility",
        moved / layout.LOGS_DIR / "palace-earlier.log": "log",
    }
    for path, text in kept.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    palace_calls = tmp_path / "palace-calls"
    completed = _run_script(
        moved / plan.script_path.name,
        _isolated_python(tmp_path / "bin"),
        FAKE_PALACE_CALLS=str(palace_calls),
    )
    assert completed.returncode == 2, completed.stdout + completed.stderr
    assert not palace_calls.exists()
    assert {path: path.read_text() for path in kept} == kept
