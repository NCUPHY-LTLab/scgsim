"""Run folders with a stand-in Palace, and the real run script run on them: for the convergence stop tests.

``prepared_run`` writes the config and handoff of a declared six-pass Electrostatic, Eigenmode or Driven run
whose ``palace`` is ``palace_stand_in_solver``; ``start_script`` and ``finish_script`` run the generated script as a person or a
scheduler would, with a ``python3`` that sees only the standard library, and leave none of its processes.

The declared run settles at pass 4 of the 6 its limit allows (``amr_max_passes=5``): every criterion holds at
passes 3 and 4, two in a row.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from palace_convergence_support import (
    driven,
    eigenmode,
    electrostatic,
    write_driven_pass,
    write_eigenmode_pass,
    write_electrostatic_pass,
)
from palace_stand_in_solver import (
    alive,
    end_left_over,
    runner_processes,
    write_stand_in,
)

from scgsim.contracts.palace_convergence import ConvergenceDecision
from scgsim.contracts.palace_run_folder import (
    CONVERGENCE_DECISION,
    INDEX_MAP,
    read_json,
    solver_log,
)
from scgsim.palace import (
    Capacitance,
    ErrorIndicator,
    ModeFrequency,
    SMatrix,
    SurfaceEpr,
)
from scgsim.palace.results.tables import count_index_entries
from scgsim.palace.run import convergence_runner, handoff
from scgsim.palace.run.standalone_copy import write_standalone

SETTLES_AT_4 = [
    (100.0, 300.0),
    (101.0, 300.06),
    (101.05, 300.07),
    (101.06, 300.07),
    (101.06, 300.07),
    (101.06, 300.07),
]
SETTLES_AT_5 = [
    (100.0, 300.0),
    (101.0, 300.06),
    (103.0, 300.5),
    (103.05, 300.51),
    (103.06, 300.51),
    (103.06, 300.51),
]
"""Every criterion holds at passes 4 and 5: converged at pass 5, the last before the run's final solve."""
S11_SETTLES_AT_4 = [
    (-10.0, 30.0),
    (-12.0, 35.0),
    (-12.01, 35.02),
    (-12.01, 35.02),
    (-12.01, 35.02),
    (-12.01, 35.02),
]
"""A Driven run's S11 in dB and degrees: it changes by about 0.07 at pass 2 and 0.0004 at pass 3, then not."""
NEVER_SETTLES = [(100.0 + 2 * k, 300.0 + k) for k in range(6)]
NORMS = [0.2, 0.04, 0.03, 0.02, 0.02, 0.02]
DECLARED = (
    Capacitance.diagonal().within(percent=0.1),
    SurfaceEpr.each("MA", "MS", margin_um=1.0).within(percent=2),
    ErrorIndicator().below(0.05),
)
LONG_S = 60.0
"""A pause no test waits out: the runner stops the stand-in during it, or the test ends it."""
STOPPED_AFTER_4 = [0.05, 0.05, 0.05, LONG_S, 0.05, 0.05]
"""The passes of a run SCGSim stops at convergence: it has converged at pass 4 and would refine for a minute."""


def isolated_python(directory: Path) -> Path:
    """A ``python3`` on PATH that sees only the standard library, as on a solver host."""
    directory.mkdir(parents=True, exist_ok=True)
    wrapper = directory / "python3"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I -S "$@"\n')
    wrapper.chmod(0o755)
    srun = directory / "srun"
    srun.write_text('#!/bin/sh\nexec "$@"\n')
    srun.chmod(0o755)
    return directory


def prepared_run(  # noqa: PLR0913 -- one run folder, each switch independent
    tmp_path: Path,
    *,
    problem: str = "Electrostatic",
    sim=None,
    values: list | None = None,
    refine_s: list[float] | None = None,
    solve_s: list[float] | None = None,
    declare: bool = True,
    profile: str = "direct-local",
    style: str = "binary",
    fail_after: int | None = None,
    ignore_sigterm: bool = False,
    behind_wrapper: bool = False,
    shutdown_s: float = 0.0,
    finish_s: float = 0.0,
    ends_itself_on_decision: bool = False,
    adaptive: bool = False,
    logs: list[str] | None = None,
    save_fields: int | str = 0,
    correction=None,
    node_check: bool | None = None,
    save_adapt_mesh: bool | None = None,
    save_adapt_iterations: bool | None = None,
) -> SimpleNamespace:
    """Write the config and handoff of a six-pass run with its stand-in Palace; nothing runs yet.

    ``sim`` is a meshed simulation of ``problem`` with the terminals, port or modes of ``palace_convergence_support``,
    in place of the one built there.  ``adaptive`` makes a Driven run's sweep adaptive, declared by the error indicator alone, since Maximum
    Delta S compares full solves.  ``logs`` is the text each pass prints as its solve starts.  ``save_fields``
    is an Electrostatic run's ``set_electrostatic(save_fields=...)`` and an Eigenmode run's
    ``set_eigenmode(save=...)``; an Eigenmode run has as many modes as each pass of ``values`` has frequencies.
    ``correction`` is an Electrostatic plan's sealed Surface-EPR correction record, or None.  ``node_check`` is
    ``prepare_handoff``'s, and ``save_adapt_mesh`` and ``save_adapt_iterations`` are ``set_numerical``'s.
    """
    if problem == "Electrostatic":
        sim = sim or electrostatic(tmp_path / "model", correction=correction)
        sim.set_electrostatic(save_fields=save_fields)
        values = values or SETTLES_AT_4
        criteria = DECLARED
        write = write_electrostatic_pass
    elif problem == "Driven":
        sim = sim or driven(tmp_path / "model", adaptive=adaptive)
        values = values or S11_SETTLES_AT_4
        criteria = (
            (ErrorIndicator().below(0.05),)
            if adaptive
            else (SMatrix().within(delta_s=0.02), ErrorIndicator().below(0.05))
        )
        write = write_driven_pass
    else:
        values = values or [(5.0,), (5.2,), (5.2001,), (5.2001,), (5.2001,), (5.2001,)]
        sim = sim or eigenmode(tmp_path / "model", num_modes=len(values[0]))
        sim.set_eigenmode(num_modes=len(values[0]), target=5e9, save=save_fields)
        criteria = (ModeFrequency().within(percent=0.1), ErrorIndicator().below(0.05))
        write = write_eigenmode_pass
    # An undeclared Eigenmode or Driven run states its own AMR tolerance; a declared one takes the declaration's.
    sim.set_numerical(
        amr_max_passes=len(values) - 1,
        save_adapt_mesh=save_adapt_mesh,
        save_adapt_iterations=save_adapt_iterations,
        **(
            {}
            if problem == "Electrostatic"
            else {
                "amr_update_fraction": 0.7,
                **({} if declare else {"amr_tolerance": 1e-3}),
            }
        ),
    )
    if declare:
        sim.set_convergence(*criteria, minimum_converged_passes=2)
    sim.write_config()
    counts = count_index_entries(read_json(sim.output_dir / INDEX_MAP))
    passes = []
    for number, value in enumerate(values, start=1):
        folder = tmp_path / "solve" / f"pass{number}"
        write(folder, number, counts, value, NORMS[number - 1])
        passes.append(
            {
                "tables": str(folder),
                "norm": NORMS[number - 1],
                "solve_s": (solve_s or [0.05] * len(values))[number - 1],
                "refine_s": (refine_s or [0.05] * len(values))[number - 1],
                "log": (logs or [""] * len(values))[number - 1],
            }
        )
    pids = tmp_path / "pids.json"
    palace = write_stand_in(
        tmp_path / "bin" / "palace",
        problem=problem,
        passes=passes,
        pids=pids,
        fail_after=fail_after,
        ignore_sigterm=ignore_sigterm,
        behind_wrapper=behind_wrapper,
        shutdown_s=shutdown_s,
        finish_s=finish_s,
        ends_itself_on_decision=ends_itself_on_decision,
    )
    resources = (
        {
            "processes": 1,
            "threads": 1,
            **({"command_style": style} if style != "binary" else {}),
        }
        if profile == "direct-local"
        else {"ntasks": 1, "cpus_per_task": 1, "nodes": 1}
    )
    plan = sim.prepare_handoff(
        profile=profile,
        executable=str(palace),
        resources=resources,
        node_check=node_check,
    )
    return SimpleNamespace(
        sim=sim,
        root=plan.run_dir,
        plan=plan,
        handoff_id=plan.handoff_id,
        pids_path=pids,
        python=isolated_python(tmp_path / "bin"),
        profile=profile,
    )


def run_of(run: SimpleNamespace, plan) -> SimpleNamespace:
    """The run of another handoff ``plan``, with the Palace and the Python of ``run``."""
    return SimpleNamespace(
        **{
            **vars(run),
            "root": plan.run_dir,
            "plan": plan,
            "handoff_id": plan.handoff_id,
            "profile": plan.profile,
        }
    )


def start_script(run: SimpleNamespace) -> subprocess.Popen:
    """Start the run script as a person or a scheduler would: in its own session, the log where it goes."""
    environment = {
        **os.environ,
        "PATH": f"{run.python}{os.pathsep}{os.environ['PATH']}",
    }
    if run.profile == "direct-local":
        output = subprocess.PIPE
    else:
        environment.update(
            {
                "SLURM_SUBMIT_DIR": str(run.root),
                "SLURM_JOB_ID": "4242",
                "SLURM_JOB_NAME": "stop",
            }
        )
        # Slurm writes the job's output to the log the script's directives name.
        output = (run.root / solver_log("4242")).open("ab")
    return subprocess.Popen(
        ["bash", str(run.plan.script_path)],
        stdout=output,
        stderr=subprocess.STDOUT,
        env=environment,
        start_new_session=True,
    )


def finish_script(
    run: SimpleNamespace, process: subprocess.Popen, timeout_s: float = 60.0
) -> int:
    """Wait for the run script; whatever the test saw, leave none of the run's processes behind."""
    try:
        process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired as error:
        pids = json.loads(run.pids_path.read_text()) if run.pids_path.is_file() else {}
        left = [name for name, pid in pids.items() if alive(pid)]
        log = run.root / log_name(run)
        text = (
            log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        )
        error.add_note(f"still running: {left}; the end of the log:\n{text[-600:]}")
        raise
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        if run.pids_path.is_file():
            end_left_over(json.loads(run.pids_path.read_text()))
    run.log = (run.root / log_name(run)).read_text(encoding="utf-8", errors="replace")
    return process.returncode


def log_name(run: SimpleNamespace) -> str:
    """The solver log of the run, as its profile names it."""
    return solver_log("manual" if run.profile == "direct-local" else "4242")


def shorten_the_stop_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prepare runs whose runner waits 1 s and not a minute for the solver to end; the rest of it is the real one."""
    change_the_runner(monkeypatch, "\nSTOP_WAIT_S = 60.0\n", "\nSTOP_WAIT_S = 1.0\n")


def change_the_runner(monkeypatch: pytest.MonkeyPatch, old: str, new: str) -> None:
    """Prepare runs whose runner has ``new`` in the place of ``old``."""
    change_a_program(monkeypatch, convergence_runner, old, new)


def change_a_program(
    monkeypatch: pytest.MonkeyPatch, program: ModuleType, old: str, new: str
) -> None:
    """Prepare runs whose copy of ``program`` has ``new`` in the place of ``old``.

    It is changed while the run is prepared, because the run script refuses a program changed afterwards.
    """

    def changed(module, path):
        write_standalone(module, path)
        text = path.read_text(encoding="utf-8")
        assert text.count(old) == (module is program)
        path.write_text(text.replace(old, new), encoding="utf-8")

    monkeypatch.setattr(handoff, "write_standalone", changed)


def run_script(run: SimpleNamespace) -> int:
    """Run the generated script to its end; return its exit code."""
    return finish_script(run, start_script(run))


def decision_of(run: SimpleNamespace) -> ConvergenceDecision:
    """The decision record the runner left in the run folder."""
    return ConvergenceDecision.from_payload(read_json(run.root / CONVERGENCE_DECISION))


def rewrite_json(path: Path, change) -> None:
    """Apply ``change`` to the JSON object in ``path`` and write it back."""
    payload = read_json(path)
    change(payload)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def runner_processes_left(run: SimpleNamespace, timeout_s: float = 10.0) -> list[int]:
    """The runner and guard processes of the run still there after ``timeout_s``."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and runner_processes(run.root):
        time.sleep(0.05)
    return runner_processes(run.root)


def wait_for(path: Path, timeout_s: float = 20.0) -> None:
    """Wait until ``path`` exists; fail the test after ``timeout_s``."""
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} did not appear"
        time.sleep(0.05)


def write_failing_tee(
    folder: Path, *, call: int, code: int, loses: str | None = None
) -> None:
    """A ``tee`` that copies as the real one and ends its ``call``-th use, 1 the dry run and 2 the solve, with ``code``.

    ``loses`` is the start of the lines that use does not write, as on a disk that is full by then.
    """
    calls = folder / "tee.calls"
    tee = folder / "tee"
    real = shutil.which("tee")
    copies = f'{real} "$@"' if loses is None else f"grep -v '^{loses}' | {real} \"$@\""
    tee.write_text(
        f'#!/bin/sh\necho >> "{calls}"\ncall=$(wc -l < "{calls}")\n'
        f'if [ "$call" -ne {call} ]; then exec {real} "$@"; fi\n{copies}\nexit {code}\n',
        encoding="utf-8",
    )
    tee.chmod(0o755)
