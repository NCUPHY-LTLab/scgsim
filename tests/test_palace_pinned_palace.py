"""``expected_palace``: a handoff that pins its Palace by SHA-256 runs no other.

The run script, the copied recorder and the runner run for real, with a stand-in Palace and a wrapper in front
of it that announces its binary as Palace's own ``palace`` script does.  Both write each call to a file, so a
Palace that was not to be started is seen not to have been.  No native Palace runs.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import timedelta
from enum import IntEnum
from pathlib import Path
from types import SimpleNamespace

import pytest
from palace_convergence_support import electrostatic
from palace_stop_support import prepared_run, rewrite_json, run_of, run_script

from scgsim.contracts.palace_run_folder import (
    HANDOFF_METADATA,
    RETURNED_RECEIPT,
    RUNTIME_COMPATIBILITY,
    read_json,
    sha256,
)
from scgsim.palace import resolve_palace_result
from scgsim.palace.results.inspection import failure_diagnosis
from scgsim.palace.run import returned_receipt

OTHER = "0" * 64
ANNOUNCES = 'echo ">> {binary} --version"'
ANNOUNCES_NOTHING = ":"


@pytest.fixture
def host(tmp_path):
    """A computer with a stand-in Palace: its binary, the ``palace`` wrapper in front of it, and their calls."""
    return palace_on(tmp_path)


def palace_on(tmp_path: Path, announcement: str = ANNOUNCES) -> SimpleNamespace:
    """A one-pass Electrostatic run and a Palace to run it with, whose wrapper prints ``announcement``."""
    original = prepared_run(tmp_path, declare=False, values=[(100.0, 300.0)])
    calls = tmp_path / "calls"
    binary = tmp_path / "bin" / "palace-x86_64.bin"
    # The stand-in finds its schedule beside itself, so the binary only passes its arguments on.
    binary.write_text(
        f'#!/bin/sh\necho "binary $*" >> "{calls}"\nexec "{tmp_path}/bin/palace" "$@"\n'
    )
    wrapper = tmp_path / "bin" / "palace-wrapper"
    wrapper.write_text(
        f'#!/bin/sh\necho "wrapper $*" >> "{calls}"\n'
        f'case " $* " in *" --version "*) {announcement.format(binary=binary)};; esac\n'
        f'exec "{binary}" "$@"\n'
    )
    for file in (binary, wrapper):
        file.chmod(0o755)
    return SimpleNamespace(
        run=original, binary=binary, wrapper=wrapper, calls=calls, folder=tmp_path
    )


def pin_of(host: SimpleNamespace, style: str, **changed: str) -> dict[str, str]:
    """The SHA-256 values of the host's Palace, as ``sha256sum`` gives them, with ``changed`` ones."""
    executable = host.wrapper if style == "wrapper" else host.binary
    return {
        "executable_sha256": sha256(executable),
        "binary_sha256": sha256(host.binary),
        **changed,
    }


def prepared(
    host: SimpleNamespace, name: str, style: str, pin, setup: tuple[str, ...] = ()
) -> SimpleNamespace:
    """The host's run prepared again in the folder ``name``, from its input package, with ``pin`` and ``setup``."""
    package = host.run.sim.write_input_package(host.folder / f"{name}.input.tar.gz")
    plan = package.prepare_handoff(
        host.folder / name,
        profile="direct-local",
        executable=str(host.wrapper if style == "wrapper" else host.binary),
        resources={"processes": 1, "command_style": style},
        setup_commands=setup,
        expected_palace=pin,
    )
    return run_of(host.run, plan)


@pytest.mark.parametrize("style", ["binary", "wrapper"])
def test_the_pinned_palace_runs_as_without_a_pin(host, style):
    """Same exit code and receipt; the pin adds only what was expected and found to the dry-run record."""
    pin = pin_of(host, style)
    free, pinned = (
        prepared(host, "free", style, None),
        prepared(host, "p", style, pin),
    )
    assert run_script(free) == 0, free.log
    calls = host.calls.read_text()
    host.calls.unlink()
    assert run_script(pinned) == 0, pinned.log
    assert host.calls.read_text() == calls

    receipts = [read_json(run.root / RETURNED_RECEIPT) for run in (free, pinned)]
    assert receipts[0].keys() == receipts[1].keys()
    for field in ("status", "ending", "execution_stage", "solver_invoked"):
        assert receipts[0][field] == receipts[1][field], field
    record = read_json(pinned.root / RUNTIME_COMPATIBILITY)
    assert record.pop("expected_palace") == {
        "expected": pin,
        "observed": pin,
        "matched": True,
        "problem": None,
    }
    assert record == read_json(free.root / RUNTIME_COMPATIBILITY)
    resolve_palace_result(pinned.root, expected_handoff_id=pinned.plan.handoff_id)


def refused_run(run: SimpleNamespace) -> dict:
    """Run the script to its refusal; return the dry-run record after checking the receipt and diagnosis."""
    assert run_script(run) == returned_receipt.OTHER_PALACE_EXIT_CODE == 4, run.log
    receipt = read_json(run.root / RETURNED_RECEIPT)
    assert (receipt["status"], receipt["exit_code"]) == ("failed", 4)
    assert receipt["execution_stage"] == "config_compatibility"
    assert receipt["solver_invoked"] is False
    assert not list((run.root / "results/palace").iterdir())
    diagnosis = failure_diagnosis(run.root, receipt, frozenset())
    assert diagnosis is not None
    assert diagnosis.category == "config_compatibility"
    assert "not the one the handoff pins" in diagnosis.summary
    assert "not the Palace the handoff expects" in run.log
    record = read_json(run.root / RUNTIME_COMPATIBILITY)
    assert record["compatibility"]["probe_exit_code"] is None
    assert record["compatibility"]["verified"] is False
    assert record["expected_palace"]["matched"] is False
    return record["expected_palace"]


@pytest.mark.parametrize("style", ["binary", "wrapper"])
def test_another_executable_is_never_started(host, style):
    """The executable is compared before it is asked for its version, so it leaves no trace of a call."""
    pin = pin_of(host, style, executable_sha256=OTHER)
    if style == "binary":
        pin = {"binary_sha256": OTHER}
    run = prepared(host, "job", style, pin)
    found = refused_run(run)
    assert not host.calls.exists()
    executable = host.wrapper if style == "wrapper" else host.binary
    assert found["expected"]["executable_sha256"] == OTHER
    assert found["observed"]["executable_sha256"] == sha256(executable)
    assert sha256(executable) in found["problem"]


@pytest.mark.parametrize("sourced", [True, False])
def test_the_shell_options_of_a_setup_command_end_with_it(host, sourced):
    """With ``set -e`` left on, the script would end at the refused Palace and write no receipt of it."""
    options = "set -efC; shopt -s failglob nullglob; IFS=/; RECEIPT_EXIT=7"
    if sourced:
        settings = host.folder / "settings.sh"
        settings.write_text(f"{options}\n")
        options = f". {settings}"
    pin = {"binary_sha256": OTHER}
    refused_run(prepared(host, "job", "binary", pin, setup=(options,)))
    # Of a solve, the settings change nothing either.
    pinned = prepared(host, "p", "binary", pin_of(host, "binary"), setup=(options,))
    assert run_script(pinned) == 0, pinned.log


def test_a_missing_executable_is_refused(host):
    """A pin cannot be met by a file that is not there."""
    run = prepared(host, "job", "binary", {"binary_sha256": sha256(host.binary)})
    host.binary.unlink()
    assert refused_run(run)["problem"] == "the executable was not found"


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every file")
@pytest.mark.parametrize("style", ["binary", "wrapper"])
def test_a_palace_that_cannot_be_read_is_refused_with_the_reason(host, style):
    """An executable or an announced binary nobody may read has no SHA-256 to compare: exit 4, not a crash."""
    # A compiled program, unlike a script, runs without being readable.
    shutil.copyfile(shutil.which("true"), host.binary)
    run = prepared(host, "job", style, pin_of(host, style))
    host.binary.chmod(0o311)
    found = refused_run(run)
    assert "could not be read" in found["problem"]
    assert "Permission denied" in found["problem"]
    assert found["observed"]["binary_sha256"] is None
    # Without a pin the same program is started, as before, and its identity is recorded as unknown.
    free = prepared(host, "free", style, None)
    assert run_script(free) == 3, free.log
    assert read_json(free.root / RETURNED_RECEIPT)["solver_invoked"] is True
    identity = read_json(free.root / RUNTIME_COMPATIBILITY)["observed_identity"]
    unknown = "announced_binary_sha256" if style == "wrapper" else "executable_sha256"
    assert identity[unknown] is None


def test_a_wrapper_that_announces_a_binary_elsewhere_solves_nothing(tmp_path):
    """Palace's wrapper starts the one binary in its own folder; one from elsewhere can change between two calls."""
    elsewhere = tmp_path / "elsewhere" / "palace.bin"
    host = palace_on(tmp_path, f'echo ">> {elsewhere} --version"')
    elsewhere.parent.mkdir()
    elsewhere.write_bytes(host.binary.read_bytes())
    elsewhere.chmod(0o755)
    run = prepared(host, "job", "wrapper", pin_of(host, "wrapper"))
    assert "folder" in refused_run(run)["problem"]


@pytest.mark.parametrize("profile", ["direct-local", "slurm-single-node"])
def test_shell_options_of_the_environment_do_not_hide_the_refusal(
    host, profile, monkeypatch
):
    """Bash takes options from ``SHELLOPTS`` and ``BASHOPTS``; with ``errexit`` it would end before the receipt."""
    package = host.run.sim.write_input_package(host.folder / "input.tar.gz")
    slurm = {"nodes": 1, "ntasks": 2, "cpus_per_task": 1}
    resources = {"processes": 1, "command_style": "binary"}
    runs = [
        run_of(
            host.run,
            package.prepare_handoff(
                host.folder / name,
                profile=profile,
                executable=str(host.binary),
                resources=resources if profile == "direct-local" else slurm,
                node_check=None if profile == "direct-local" else False,
                expected_palace={"binary_sha256": sha256(palace)},
            ),
        )
        for name, palace in (("other", host.wrapper), ("pinned", host.binary))
    ]
    (host.folder / "bin" / "srun").write_text(
        f'#!/bin/sh\nwhile [ "$1" != "{host.binary}" ]; do shift; done\nexec "$@"\n'
    )
    (host.folder / "bin" / "srun").chmod(0o755)
    monkeypatch.setenv("SHELLOPTS", "errexit:noclobber:noglob:pipefail")
    monkeypatch.setenv("BASHOPTS", "failglob:nullglob")
    refused_run(runs[0])
    assert run_script(runs[1]) == 0, runs[1].log


def test_a_launcher_starts_the_file_that_was_compared(host):
    """``srun`` may look a name up on another PATH than the script does, so a pinned file is started by its path.

    Without a pin the same launcher finds the other ``palace-pinned``, so this test would see one started.
    """
    bin_dir, other = host.folder / "bin", host.folder / "other" / "palace-pinned"
    pinned = bin_dir / "palace-pinned"
    pinned.write_bytes(host.binary.read_bytes())
    other.parent.mkdir()
    other.write_text(f'#!/bin/sh\necho "other $*" >> "{host.calls}"\nexit 9\n')
    # Its own options end at the executable.
    (bin_dir / "srun").write_text(
        "#!/bin/sh\n"
        'while [ "${1##*/}" != palace-pinned ]; do shift; done\n'
        f'PATH="{other.parent}:$PATH" exec "$@"\n'
    )
    for file in (pinned, other):
        file.chmod(0o755)
    package = host.run.sim.write_input_package(host.folder / "input.tar.gz")
    solves = {}
    for name, pin in (("free", None), ("job", {"binary_sha256": sha256(pinned)})):
        plan = package.prepare_handoff(
            host.folder / name,
            profile="slurm-single-node",
            executable="palace-pinned",
            resources={"nodes": 1, "ntasks": 2, "cpus_per_task": 1},
            node_check=False,
            expected_palace=pin,
        )
        code = run_script(run_of(host.run, plan))
        solves[name] = (code, host.calls.read_text().splitlines()[-1].split()[0])
    assert solves == {"free": (9, "other"), "job": (0, "binary")}


def test_a_wrapper_that_runs_another_binary_solves_nothing(host):
    """The wrapper is the pinned file, so it is asked for its version; the binary it announces is another one."""
    run = prepared(host, "job", "wrapper", pin_of(host, "wrapper", binary_sha256=OTHER))
    found = refused_run(run)
    assert found["observed"] == pin_of(host, "wrapper")
    assert host.calls.read_text().splitlines() == [
        "wrapper -serial --version",
        "binary -serial --version",
    ]


def test_a_wrapper_that_names_no_binary_solves_nothing(tmp_path):
    """Without an announcement nothing says which binary would solve, so the pin is not met."""
    host = palace_on(tmp_path, ANNOUNCES_NOTHING)
    run = prepared(host, "job", "wrapper", pin_of(host, "wrapper"))
    found = refused_run(run)
    assert found["observed"]["binary_sha256"] is None
    assert "did not name the one Palace binary" in found["problem"]
    assert "--dry-run" not in host.calls.read_text()


def test_a_completed_run_of_another_palace_does_not_resolve(host):
    """The identity the run recorded is compared with the pin again, whatever the recorded verdict says."""
    pin = pin_of(host, "wrapper")
    run = prepared(host, "job", "wrapper", pin)
    assert run_script(run) == 0, run.log

    def another(record: dict) -> None:
        record["observed_identity"]["announced_binary_sha256"] = OTHER

    path = run.root / RUNTIME_COMPATIBILITY
    rewrite_json(path, another)

    def name_the_changed_record(receipt: dict) -> None:
        another(receipt["runtime_compatibility"])
        for row in receipt["output_files"]:
            if row["path"] == RUNTIME_COMPATIBILITY:
                row.update(bytes=path.stat().st_size, sha256=sha256(path))

    rewrite_json(run.root / RETURNED_RECEIPT, name_the_changed_record)
    with pytest.raises(ValueError, match="not the one the handoff pins"):
        resolve_palace_result(run.root, expected_handoff_id=run.plan.handoff_id)


def test_the_pin_is_part_of_the_handoff_id(tmp_path):
    """Another pin is another handoff; a binary's one hash given once or twice is the same; no pin leaves no trace."""
    sim = electrostatic(tmp_path)
    sim.write_config()

    def handoff(pin, style="binary"):
        plan = sim.prepare_handoff(
            profile="direct-local",
            executable="palace",
            resources={"processes": 1, "command_style": style},
            **({} if pin is ... else {"expected_palace": pin}),
        )
        return (
            plan.handoff_id,
            read_json(plan.run_dir / HANDOFF_METADATA),
            plan.script_path.read_text(),
        )

    free, metadata, script = handoff(...)
    assert handoff(None)[0] == free
    assert "expected" not in script
    assert "expected_palace" not in json.dumps(metadata)
    first, second = "a" * 64, "b" * 64
    once, metadata, script = handoff({"binary_sha256": first})
    twice = handoff({"binary_sha256": first, "executable_sha256": first})[0]
    other = handoff({"binary_sha256": second})[0]
    assert once == twice
    assert len({free, once, other}) == 3
    recorded = {"executable_sha256": first, "binary_sha256": first}
    assert metadata["expected_palace"] == recorded
    assert metadata["execution_identity"]["expected_palace"] == recorded
    assert f"--expected-binary-sha256 {first}" in script
    wrapped = [
        handoff({"binary_sha256": first, "executable_sha256": value}, "wrapper")[0]
        for value in (first, second)
    ]
    assert len(set(wrapped)) == 2


SLURM = {"nodes": 1, "ntasks": 2, "cpus_per_task": 1}


@pytest.mark.parametrize(
    ("launcher", "words"),
    [
        (..., "srun"),
        ("mpirun", "mpirun"),
        (["srun", "--mpi=pmix"], "srun --mpi=pmix"),
        (["env", "A=1", "srun"], "env A=1 srun"),
        ("MPI=my mpi/srun", "'MPI=my mpi/srun'"),
        ("/opt/my mpi/mpirun", "'/opt/my mpi/mpirun'"),
        ("my mpi/bin/srun", "'my mpi/bin/srun'"),
        ("my -debug/bin/srun", "'my -debug/bin/srun'"),
        (["/opt/my mpi/mpirun"], "'/opt/my mpi/mpirun'"),
        ("-mpi/bin/srun", "./-mpi/bin/srun"),
    ],
)
def test_a_launcher_is_a_program_or_a_list_with_its_options(tmp_path, launcher, words):
    """Without one ``srun`` starts Palace; each word of a list is one word of the command."""
    sim = electrostatic(tmp_path)
    sim.write_config()
    plan = sim.prepare_handoff(
        profile="slurm-single-node",
        executable="palace",
        resources=SLURM if launcher is ... else {**SLURM, "launcher": launcher},
    )
    line = f'\ntimeout --foreground 0 {words} "$PALACE_EXECUTABLE" "$PALACE_CONFIG"\n'
    assert line in plan.script_path.read_text()


def launch_lines(folder: Path, launcher: object) -> tuple[str, str]:
    """What the node check's line and the solve's line of a script in ``folder`` print when Bash runs them.

    The launcher is a stand-in in ``folder``, also found on ``PATH``, that prints the words it got.  A setup command
    defines functions, one of them named ``exec``, and has Bash remember another path for two of the launchers, as
    a site's own setup file may.
    """
    functions = (
        "srun() { echo a function; }; mpirun() { echo a function; }; exec() { echo a function; }; "
        "hash -p /bin/false srun; hash -p /bin/false mpirun"
    )
    sim = electrostatic(folder)
    sim.write_config()
    plan = sim.prepare_handoff(
        profile="slurm-single-node",
        executable="palace",
        resources={**SLURM, "launcher": launcher},
        setup_commands=[functions],
        node_check=True,
    )
    program = folder / (launcher if isinstance(launcher, str) else launcher[0])
    program.parent.mkdir(parents=True, exist_ok=True)
    program.write_text('#!/bin/sh\necho "the launcher got $*"\n')
    program.chmod(0o755)
    environment = {
        **os.environ,
        "PATH": f"{folder}:{os.environ['PATH']}",
        "PALACE_EXECUTABLE": "echo",
        "PALACE_CONFIG": "c.json",
    }
    probe, solve = (
        subprocess.run(
            ["bash", "-c", f"{functions}\n{line}"],
            cwd=folder,
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for line in plan.script_path.read_text().splitlines()
        if "node_check.py probe" in line or line.endswith('"$PALACE_CONFIG"')
    )
    return probe, solve


def can_start_a_launcher() -> bool:
    """Whether this computer has Bash and a ``timeout`` with the option the solve needs."""
    timeout = shutil.which("timeout")
    if timeout is None or shutil.which("bash") is None:
        return False
    return subprocess.run([timeout, "--foreground", "0", "true"]).returncode == 0


@pytest.mark.skipif(
    not can_start_a_launcher(), reason="the script starts both with timeout, in Bash"
)
@pytest.mark.parametrize(
    ("launcher", "options"),
    [
        ("srun", ""),
        (["mpirun", "-np", "2"], "-np 2 "),
        ("mpi=pmix/bin/srun", ""),
        (["mpi=pmix/bin/srun"], ""),
        (["mpi=pmix/bin/srun", "--mpi=pmix"], "--mpi=pmix "),
        (["mpi=pmix/bin/srun", "mode=fast"], "mode=fast "),
        (["mpi=pmix/bin/srun", "run"], "run "),
        ("-mpi/bin/srun", ""),
        (["-mpi/bin/srun", "-n", "2"], "-n 2 "),
        ("-my mpi/bin/srun", ""),
        ("time", ""),
        (["time", "-f", "%e", "srun"], "-f %e srun "),
        (["exec", "srun"], "srun "),
        (["test", "srun"], "srun "),
    ],
)
def test_the_node_check_and_the_solve_start_the_same_launcher(
    tmp_path, launcher, options
):
    """The first word is a program for both; Bash alone would run a function, set a variable or read its own word.

    The launcher is a shell script, as many are: its shell reads a path with ``-`` in front as options.
    """
    probe, solve = launch_lines(tmp_path, launcher)
    assert probe.startswith(f"the launcher got {options}python3 metadata/node_check.py")
    assert solve == f"the launcher got {options}echo c.json\n"


@pytest.mark.parametrize(
    "refused",
    [
        {"partition": "debug\0"},
        {"open_mode": "append\0"},
        {"mem": None},
        {"comment": Path("/scratch/run")},
        {"comment": "/scratch/\udcff"},
        {"launcher": "./bin/\ud800\udc00/srun"},
        {"launcher": Path("/opt/mpi/mpirun")},
        {"time": timedelta(hours=1)},
        {"nice": float("inf")},
        {"open_mode": 10**5000},
        {"open_mode": IntEnum("Tag", {"PRIOR": 10**5000}).PRIOR},
        {"partition": ["debug", "long"]},
        {"launcher": ["srun", None]},
        {"par\0tition": "debug"},
        {"account": "a\nb"},
        {"threads": 0},
        {"processes": "two"},
        {"launcher": "srun --mpi=pmix"},
        {"chdir": "/scratch/run"},
    ],
)
def test_a_refused_resource_leaves_an_earlier_run_as_it_is(tmp_path, refused):
    """The files of the run before, its results and logs too, are removed only once every setting is accepted."""
    sim = electrostatic(tmp_path)
    sim.write_config()
    settings = {"profile": "slurm-single-node", "executable": "palace"}
    plan = sim.prepare_handoff(**settings, resources=SLURM)
    folder = plan.script_path.parent
    for name in ("results/palace/domain-E.csv", "logs/palace-7.log"):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text("of the run before")
    before = {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    with pytest.raises((TypeError, ValueError)):
        sim.prepare_handoff(**settings, resources={**SLURM, **refused})
    after = {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    assert after == before


def test_a_folder_for_the_job_is_refused_with_the_reason(tmp_path):
    """It would move the log alone, and a run without its log is not a completed one."""
    sim = electrostatic(tmp_path)
    sim.write_config()
    with pytest.raises(ValueError, match="resources.chdir: would move the log"):
        sim.prepare_handoff(
            profile="slurm-single-node",
            executable="palace",
            resources={**SLURM, "chdir": "/scratch/run"},
        )


def test_the_script_and_the_record_write_a_value_alike(tmp_path):
    """A whole number too large for a float has its digits in both, and a member of an enum its value."""
    sim = electrostatic(tmp_path)
    sim.write_config()
    plan = sim.prepare_handoff(
        profile="slurm-single-node",
        executable="palace",
        resources={
            **SLURM,
            "comment": 10**400,
            "nice": IntEnum("Nice", {"LOW": 100}).LOW,
        },
    )
    script = plan.script_path.read_text()
    record = (plan.script_path.parent / HANDOFF_METADATA).read_text()
    for name, digits in (("comment", 10**400), ("nice", 100)):
        assert f"#SBATCH --{name}={digits}\n" in script
        assert f'"{name}": {digits}' in record


@pytest.mark.parametrize(
    ("launcher", "message"),
    [
        ("srun --mpi=pmix", r'a list, such as \["srun", "--mpi=pmix"\]; found'),
        (["srun --mpi=pmix"], r'a list, such as \["srun", "--mpi=pmix"\]; found'),
        ("env MPI=1 srun", "a program with options as a list"),
        ("srun ", "a program with options as a list"),
        ("\tsrun", "a program with options as a list"),
        (["--mpi=pmix"], "a program with options as a list"),
        (["-n", "2"], "a program with options as a list"),
        ("MPI_MODE=pmix", r'with env, such as \["env", "NAME=value", "srun"\]; found'),
        (["MPI_MODE=pmix", "srun"], "set a variable for it with env"),
        ("srun\n--mpi=pmix", "must be non-empty single-line text"),
        ("/opt/mpi\n/srun", "must be non-empty single-line text"),
        (["srun", "--ntasks=1\0002"], "without a NUL character"),
        ("", "must be non-empty single-line text"),
        ([], "is empty: leave it out for srun"),
        (["srun", ""], "a word of resources.launcher"),
        ({"srun": "--mpi=pmix"}, "must be text or a number"),
        (4, "must be non-empty single-line text"),
    ],
)
def test_a_launcher_no_job_could_start_is_refused_before_anything_is_written(
    tmp_path, launcher, message
):
    """The script would look for a program called ``srun --mpi=pmix``, and only once the job has started."""
    sim = electrostatic(tmp_path)
    sim.write_config()
    before = sorted(tmp_path.rglob("*"))
    with pytest.raises((TypeError, ValueError), match=message):
        sim.prepare_handoff(
            profile="slurm-single-node",
            executable="palace",
            resources={**SLURM, "launcher": launcher},
        )
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize(
    ("style", "pin", "message"),
    [
        ("binary", {}, "must give binary_sha256"),
        ("binary", {"executable_sha256": "a" * 64}, "must give binary_sha256"),
        ("wrapper", {"binary_sha256": "a" * 64}, "must give executable_sha256 too"),
        (
            "binary",
            {"binary_sha256": "a" * 64, "executable_sha256": "b" * 64},
            "must equal binary_sha256",
        ),
        ("binary", {"binary_sha256": "A" * 64}, "64 lowercase hex digits"),
        ("binary", {"binary_sha256": "a" * 63}, "64 lowercase hex digits"),
        ("binary", {"binary_sha256": "a" * 64 + "\n"}, "64 lowercase hex digits"),
        ("binary", {"binary_sha256": None}, "64 lowercase hex digits"),
        ("binary", {"binary_sha256": "a" * 64, "version": "0.18.1"}, "unknown keys"),
        ("binary", "a" * 64, "must be a mapping"),
    ],
)
def test_a_pin_that_says_too_little_or_too_much_is_refused(
    tmp_path, style, pin, message
):
    """Each is refused when the handoff is prepared, not after the job started."""
    sim = electrostatic(tmp_path)
    sim.write_config()
    with pytest.raises((TypeError, ValueError), match=message):
        sim.prepare_handoff(
            profile="direct-local",
            executable="palace",
            resources={"processes": 1, "command_style": style},
            expected_palace=pin,
        )


def test_a_path_with_a_folder_is_not_looked_up_on_path(tmp_path, monkeypatch):
    """``./palace`` is the file the script starts, so its hash is recorded, not that of a ``palace`` on PATH."""
    here, on_path = tmp_path / "run", tmp_path / "bin"
    for folder, text in ((here, "here"), (on_path, "on PATH")):
        folder.mkdir()
        (folder / "palace").write_text(f"#!/bin/sh\necho '{text}'\n")
        (folder / "palace").chmod(0o755)
    (here / "config.json").write_text("{}")
    (here / "metadata").mkdir()
    monkeypatch.chdir(here)
    monkeypatch.setenv("PATH", str(on_path), prepend=":")
    for executable, file in (("./palace", here), ("palace", on_path)):
        returned_receipt._verify_config(  # noqa: SLF001 -- the recorder's verify-config call
            [
                executable,
                "binary",
                "metadata/found.json",
                "config.json",
                "--config-schema",
                "1-7-0",
            ]
        )
        found = read_json(here / "metadata/found.json")["observed_identity"]
        assert found["executable_sha256"] == sha256(file / "palace"), executable
