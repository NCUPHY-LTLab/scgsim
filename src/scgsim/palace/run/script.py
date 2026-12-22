"""Render the run script of a handoff, direct-local or Slurm, from checked settings.

A Slurm script runs in one of two ways.  ``sbatch run_palace.sbatch`` makes a job of it: Slurm takes the resources
from its ``#SBATCH`` lines, runs its own copy of it, and writes what it prints to the log.
``bash <run folder>/run_palace.sbatch`` runs the file itself in a job that is already running, whose script or
shell started it: nothing of that has been done, so the script does it (``_started_directly_lines``).  After that
both ways are the same lines.
"""

from __future__ import annotations

import shlex
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    CONVERGENCE_DECISION,
    CONVERGENCE_RUNNER,
    HANDOFF_METADATA,
    INDEX_MAP,
    LOGS_DIR,
    MESH_MANIFEST,
    METADATA_DIR,
    NODE_CHECK_PROBES,
    NODE_CHECK_RECORD,
    NODE_CHECK_SCRIPT,
    OUTPUT_DIR,
    RECORDER,
    RETURNED_RECEIPT,
    RUN_METADATA,
    RUNTIME_COMPATIBILITY,
    SLURM_SCRIPT,
    PalacePin,
    solver_log,
)
from scgsim.refusal import Declared, found_text

from .node_check import FAILED_EXIT_CODE, LAUNCH_TIMEOUT_S, START_DELAY_S
from .returned_receipt import JOB_ALLOCATION_EXIT_CODE
from .settings import (
    WHERE_HANDOFF_CALL,
    ExecutionSettings,
    positive_int,
    single_line,
)


def render_script(
    execution: ExecutionSettings,
    *,
    config_schema: str,
    convergence_declared: bool,
    from_input_package: bool,
    mesh: str,
) -> str:
    """Render a dependency-free script for a manual Palace handoff whose config has ``config_schema``.

    ``mesh`` is the run folder's mesh input (``palace.msh``, or the mesh a reused-mesh run copied), which the
    script requires beside the config before anything else.

    With ``convergence_declared`` the script starts the solver command through the convergence runner, which
    stops the solver once the declared criteria have converged, and exits with the receipt's verdict, since a
    stopped solver's non-zero exit code is kept in a completed run.  Without it the script is the one it has
    always been.  With the node check on, the script checks the job's nodes after the cleanup and before the
    dry run (``scgsim.palace.run.node_check``).

    ``from_input_package`` is whether the run folder was prepared from an input package: its script gives Palace
    no PETSc option of this computer (``_NO_PETSC_OPTIONS``).
    """
    # The thread and process counts are refused before any line is rendered.
    execution.threads()
    execution.processes()
    directives = _slurm_directives(execution)
    command = _solver_command(execution)
    if convergence_declared:
        command = f'python3 {CONVERGENCE_RUNNER} "$(pwd)" -- {command}'
    config_schema = single_line(str(config_schema), "palace_identity.config_schema")
    lines = _script_start_lines(
        execution,
        directives,
        _run_folder_lines(execution),
        convergence_declared=convergence_declared,
        mesh=single_line(mesh, "mesh input"),
    )
    lines.extend(_petsc_lines(execution.petsc_options))
    lines.extend(_setup_lines(execution.setup_commands))
    if from_input_package:
        lines.extend(_NO_PETSC_OPTIONS)
    # After the setup commands, which may put a newer ``python3`` on ``PATH``; still before Palace starts.
    lines.append(_RESOURCE_RECORD_CHECK)
    lines.extend(_pinned_executable_lines(execution.expected_palace))
    lines.extend(
        _cleanup_lines(
            execution.profile,
            convergence_declared=convergence_declared,
            node_check=execution.node_check["enabled"],
        )
    )
    if execution.profile != "direct-local":
        lines.extend(
            _job_check_lines(
                execution,
                receipt_command=_receipt_command(
                    f"--execution-stage job_allocation --preflight-exit-code {JOB_ALLOCATION_EXIT_CODE} "
                ),
            )
        )
    if execution.node_check["enabled"]:
        lines.extend(
            _node_check_lines(
                execution,
                receipt_command=_receipt_command(
                    "--execution-stage node_check "
                    '--preflight-exit-code "$NODE_CHECK_EXIT" '
                ),
            )
        )
    lines.extend(
        _compatibility_lines(
            profile=execution.profile,
            probe=_compatibility_probe(config_schema, execution),
            receipt_command=_receipt_command(
                "--execution-stage config_compatibility "
                '--preflight-exit-code "$COMPATIBILITY_VERIFY_EXIT" '
            ),
        )
    )
    lines.extend(
        _solver_lines(
            profile=execution.profile,
            command=command,
            receipt_command=_receipt_command(
                "--execution-stage solver --preflight-exit-code 0 "
                '--solver-exit-code "$PALACE_EXIT_CODE" '
            ),
            exit_with_receipt=convergence_declared,
        )
    )
    return "\n".join(lines)


_NOT_SBATCH_DIRECTIVES = {
    "launcher",
    "command_style",
    "threads",
    "processes",
    "output",
    "error",
    "open_mode",
}
"""Resource keys the script uses itself, or binds to the solver log, rather than passing to ``sbatch``."""


def _slurm_directives(execution: ExecutionSettings) -> list[str]:
    """The ``#SBATCH`` lines of a Slurm profile, none for ``direct-local``."""
    if execution.profile == "direct-local":
        return []
    directives: list[str] = []
    for key, value in execution.resources.items():
        if key in _NOT_SBATCH_DIRECTIVES:
            continue
        single_line(str(value), f"resource {key}")
        directives.append(f"#SBATCH --{key.replace('_', '-')}={value}")
    # Slurm defaults to slurm-%j.out in the submit directory. Palace stdout
    # already belongs in logs/palace-%j.log, so bind both streams there and
    # do not tee (tee would duplicate every line into the same file).  A script
    # started directly has no such binding and does tee (``_LOGGED_BY_TEE``).
    directives.extend(
        [
            f"#SBATCH --output={solver_log('%j')}",
            f"#SBATCH --error={solver_log('%j')}",
            "#SBATCH --open-mode=append",
        ]
    )
    return directives


def _solver_command(execution: ExecutionSettings) -> str:
    """The command line that starts Palace: the Slurm launcher, then the executable and the config."""
    arguments = ['"$PALACE_EXECUTABLE"']
    if execution.command_style == "wrapper":
        arguments.extend(["-np", '"$PALACE_PROCESSES"', "-nt", '"$PALACE_THREADS"'])
    arguments.append('"$PALACE_CONFIG"')
    return " ".join([*_launcher(execution), *arguments])


def _launcher(execution: ExecutionSettings) -> list[str]:
    """The quoted launcher tokens that start one process per rank: none for ``direct-local``, ``srun`` by default.

    ``srun`` is followed by ``$STEP_LAYOUT``, empty under ``sbatch``; options of the caller's own come after it, so
    they win over it as they win over the job's settings.
    """
    if execution.profile == "direct-local":
        return []
    launcher = launcher_tokens(execution.resources.get("launcher", ("srun",)))
    if not launcher:
        raise ValueError(
            Declared("Slurm profile launcher", WHERE_HANDOFF_CALL).refusal(
                f"must be non-empty: profile {execution.profile!r} got resources.launcher={execution.resources.get('launcher')!r}; pass a launcher such as ('srun',) or leave it out"
            )
        )
    layout = ["$STEP_LAYOUT"] if _launches_with_srun(execution) else []
    return [shlex.quote(launcher[0]), *layout, *map(shlex.quote, launcher[1:])]


def _launches_with_srun(execution: ExecutionSettings) -> bool:
    """Whether the launcher is ``srun``, which takes the nodes, processes and CPUs as its own options."""
    launcher = launcher_tokens(execution.resources.get("launcher", ("srun",)))
    return Path(launcher[0]).name == "srun"


def _receipt_command(stage_arguments: str) -> str:
    """The recorder call that writes the returned receipt after one execution stage, keeping its exit code."""
    return (
        f'python3 {RECORDER} "$(pwd)" '
        '"$PIPELINE_EXIT_CODE" --log-path "$PALACE_LOG" '
        '--tee-exit-code "$TEE_EXIT_CODE" '
        '--job-id "${SLURM_JOB_ID:-manual}" '
        '--job-name "${SLURM_JOB_NAME:-manual}" '
        + stage_arguments
        + " || RECEIPT_EXIT=$?"
    )


def _run_folder_lines(execution: ExecutionSettings) -> list[str]:
    """Set ``RUN_DIR`` to the run folder: the script's own folder, or under ``sbatch`` the folder it was submitted from.

    A Slurm script reads which way it was started from where the file is that bash is running.  ``sbatch`` hands
    the text of the script to Slurm, and Slurm runs it from a file of its own (``_IS_SBATCH_COPY``) in a folder that
    holds nothing of the run.  A script started directly is the file in the run folder, with the handoff's metadata
    beside it.  No environment variable tells them apart: a script started directly inherits
    those of the job it is in, ``SLURM_SUBMIT_DIR`` too, which may be another run's folder.  A file that is neither,
    such as a copy a person made, stops the script.
    """
    if execution.profile == "direct-local":
        return [
            'SCRIPT_SOURCE="${BASH_SOURCE[0]}"',
            'RUN_DIR="$(CDPATH= cd -- "$(dirname -- "$SCRIPT_SOURCE")" && pwd -P)" || exit 2',
        ]
    return [
        "# sbatch runs a copy of this script outside the run folder; bash runs the file in it.",
        'SCRIPT_SOURCE="$(readlink -f -- "${BASH_SOURCE[0]:-}")"',
        'STARTED_DIRECTLY=""',
        'STEP_LAYOUT=""',
        "TEE_EXIT_CODE=0",
        'logged() { "$@"; }',
        f'if [[ -f "${{SCRIPT_SOURCE%/*}}/{HANDOFF_METADATA}" ]]; then',
        *(f"  {line}" for line in _started_directly_lines(execution)),
        f"elif [[ {_IS_SBATCH_COPY} ]]; then",
        '  [[ -n "${SLURM_SUBMIT_DIR:-}" ]] || { echo "missing SLURM_SUBMIT_DIR" >&2; exit 2; }',
        '  RUN_DIR="$(CDPATH= cd -- "$SLURM_SUBMIT_DIR" && pwd -P)" || exit 2',
        "else",
        f'  echo "this script is not in its run folder (no {HANDOFF_METADATA} beside ${{SCRIPT_SOURCE:-it}}), so '
        f"it does not know which run it is: submit {SLURM_SCRIPT} with sbatch from inside the run folder, or run "
        f'bash <run folder>/{SLURM_SCRIPT} in a Slurm job" >&2',
        "  exit 2",
        "fi",
    ]


_IS_SBATCH_COPY = (
    '"${SCRIPT_SOURCE##*/}" == "slurm_script" '
    '|| "$SCRIPT_SOURCE" == "/tmp/slurm/startup"'
)
"""Whether bash is running the file Slurm wrote for ``sbatch``: ``slurm_script`` in the job's folder of the node's
daemon, or for ``sbatch --container`` that file mounted at one path in the container.  The manual names neither;
Slurm's source has had both since the option exists (``src/slurmd/slurmstepd/mgr.c``, ``container.c``, 21.08 to
25.05).  A Slurm that names it otherwise gets a refusal, not another folder."""

_INTERACTIVE_STEP_ID = 4294967290
"""The step id of the shell ``salloc`` opens on a node of the job.  That step holds no resources, so an ``srun`` in
it finds the job's free (``slurm.conf(5)``, ``InteractiveStepOptions``)."""

_LAUNCH_VARIABLES = (
    # How many processes, and with how many CPUs.
    "SRUN_CPUS_PER_TASK",
    "SLURM_CPUS_PER_GPU",
    "SLURM_TRES_PER_TASK",
    "SLURM_NTASKS_PER_NODE",
    "SLURM_NTASKS_PER_SOCKET",
    "SLURM_NTASKS_PER_GPU",
    "SLURM_NTASKS_PER_TRES",
    "SLURM_OVERCOMMIT",
    # Whether the CPUs are shared with the job's other steps.
    "SLURM_EXACT",
    "SLURM_EXCLUSIVE",
    "SLURM_OVERLAP",
    # On which nodes and CPUs.
    "SLURM_DISTRIBUTION",
    "SLURM_DIST_PLANESIZE",
    "SLURM_HOSTFILE",
    "SLURM_CPU_BIND",
    "SLURM_CPU_BIND_LIST",
    "SLURM_CPU_BIND_TYPE",
    "SLURM_CPU_BIND_VERBOSE",
    "SLURM_MEM_BIND",
    "SLURM_MEM_BIND_LIST",
    "SLURM_MEM_BIND_PREFER",
    "SLURM_MEM_BIND_SORT",
    "SLURM_MEM_BIND_TYPE",
    "SLURM_MEM_BIND_VERBOSE",
    # With which environment, in which folder, and where their output goes.
    "SLURM_EXPORT_ENV",
    "SRUN_EXPORT_ENV",
    "SLURM_REMOTE_CWD",
    "SLURM_WORKING_DIR",
    "SRUN_INPUT",
    "SRUN_OUTPUT",
    "SRUN_ERROR",
    "SLURM_STDINMODE",
    "SLURM_STDOUTMODE",
    "SLURM_STDERRMODE",
)
"""The variables that ``srun`` reads as options (``srun(1)``, input environment variables) and that decide how the
run's processes start.  Slurm sets many of them from the options of the job, or of the ``srun`` or ``salloc`` shell
the job was submitted from.  Left in place, ``SLURM_CPU_BIND`` would put every process on the CPUs of another
step's, and ``SLURM_OVERCOMMIT`` let them share CPUs, both without a word.  ``SLURM_TRES_PER_TASK`` repeats the
job's ``--cpus-per-task``, and an ``srun`` that takes the number from the environment stops when the two differ.

``SLURM_THREADS_PER_CORE``, ``SLURM_NTASKS_PER_CORE`` and ``SLURM_HINT`` are not among them: they say which hardware
threads of its cores the job uses, and without them two processes could share a core of a job that was given one
core for each.  Neither is what the site needs to start any step, such as ``SLURM_MPI_TYPE``."""

_LAYOUT_RESOURCES = (
    "ntasks_per_node",
    "ntasks_per_socket",
    "ntasks_per_core",
    "threads_per_core",
    "hint",
    "distribution",
    "mem_bind",
)
"""The resources that ``sbatch`` passes on to the job's ``srun`` in a variable of the same name, ``SLURM_<NAME>``
(``sbatch(1)``, output environment variables; ``SLURM_HINT`` and ``SLURM_MEM_BIND`` it sets without listing them)."""

_LOGGED_BY_TEE = (
    "logged() {",
    # A signal that ends the job's processes must not end the log before the convergence runner and Palace,
    # which still write to it.
    '  "$@" 2>&1 | (trap "" HUP INT TERM; exec tee -a "$PALACE_LOG")',
    '  local codes=("${PIPESTATUS[@]}")',
    "  TEE_EXIT_CODE=${codes[1]}",
    "  return ${codes[0]}",
    "}",
)
"""Run a command with its output in the log and in the job's own output, and exit with the command's code.

It returns when ``tee`` has written everything, so the log is complete when the receipt takes its hash."""


def _started_directly_lines(execution: ExecutionSettings) -> list[str]:
    """What ``sbatch`` does for the script, done by the script when it was started directly in a running job.

    The run gets the processes, CPUs and nodes of the handoff's ``resources``: the variables that would start it
    otherwise are taken away, the ones ``sbatch`` would set are set, and ``srun`` gets the three numbers on its
    command line, where they hold in a larger job and for every version of Slurm.  ``--mem=0`` is all the memory
    the job has on each node.  All this precedes the setup commands, which may set such a variable for the run.
    Another launcher starts the processes the job was submitted for, so those two numbers are kept for the job
    check.

    A script started by ``srun`` is refused: the step it is in holds the CPUs that its own ``srun`` would wait for,
    and with several tasks it would run several times in one folder.  So is a job whose own output file is the
    run's log, which would get every line twice.
    """
    resources = execution.resources
    nodes, tasks, cpus_per_task = (
        positive_int(resources.get(key), f"resources.{key}")
        for key in ("nodes", "ntasks", "cpus_per_task")
    )
    layout = {
        "SLURM_NTASKS": tasks,
        "SLURM_NPROCS": tasks,
        "SLURM_CPUS_PER_TASK": cpus_per_task,
        **{
            f"SLURM_{key.upper()}": shlex.quote(str(resources[key]))
            for key in _LAYOUT_RESOURCES
            if key in resources
        },
    }
    return [
        '[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "this is not a Slurm job (SLURM_JOB_ID is not set): start the '
        "script in a job that has the run's resources, or submit it with sbatch from inside the run folder\" "
        ">&2; exit 2; }",
        f'[[ "${{SLURM_STEP_ID:-{_INTERACTIVE_STEP_ID}}}" == {_INTERACTIVE_STEP_ID} ]] || {{ echo "this script was '
        "started by srun or in a shell srun opened, which holds the CPUs the script's own srun needs: start it "
        "from the job's batch script or from the shell salloc opens, without srun. If srun has no part in it, "
        'SLURM_STEP_ID is left over from where the job was submitted: unset it first" >&2; exit 2; }',
        "STARTED_DIRECTLY=1",
        'RUN_DIR="${SCRIPT_SOURCE%/*}"',
        f'[[ ! /dev/stdout -ef "$RUN_DIR/{solver_log("$SLURM_JOB_ID")}" ]] || {{ echo "the output of this job goes '
        f"to {solver_log('$SLURM_JOB_ID')}, which is the run's own log: give the job another --output\" "
        ">&2; exit 2; }",
        "exec </dev/null",
        *(
            []
            if _launches_with_srun(execution)
            else [
                'JOB_TASKS="${SLURM_NTASKS:-}"',
                'JOB_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-1}"',
            ]
        ),
        f"unset {' '.join(_LAUNCH_VARIABLES)}",
        "export " + " ".join(f"{name}={value}" for name, value in layout.items()),
        f'STEP_LAYOUT="--nodes={nodes} --ntasks={tasks} --cpus-per-task={cpus_per_task} --mem=0"',
        *_LOGGED_BY_TEE,
    ]


def _petsc_lines(petsc_options: Sequence[str]) -> list[str]:
    """Append the caller's PETSc options to any the environment already sets."""
    if not petsc_options:
        return []
    petsc = " ".join(petsc_options)
    return [
        f"PALACE_PETSC_OPTIONS={shlex.quote(petsc)}",
        'export PETSC_OPTIONS="${PETSC_OPTIONS:-} ${PALACE_PETSC_OPTIONS}"',
    ]


_NO_PETSC_OPTIONS = (
    "unset PETSC_OPTIONS PETSC_OPTIONS_YAML || exit 2",
    'for PETSC_FILE in "${HOME:-}/.petscrc" "$PWD/.petscrc" "$PWD/petscrc"; do',
    '  [[ ! -e "$PETSC_FILE" ]] || { echo "$PETSC_FILE holds PETSc options, which would change what the input '
    'package solves: move the file away while this run solves" >&2; exit 2; }',
    "done",
)
"""Keep PETSc options out of the solve of an input package, whose approval does not show any.

They follow the setup commands, which may set the two variables.  PETSc reads the three files by itself when
Palace starts it, so the script stops when one of them is there.
"""


def _pinned_executable_lines(pin: PalacePin | None) -> list[str]:
    """With ``pin``, replace the executable's name by the one file the check compares and the solve starts.

    The solve's launcher may have another ``PATH`` than the check, so a name could give it another Palace.
    """
    if pin is None:
        return []
    return [
        f'PALACE_EXECUTABLE="$(python3 {RECORDER} find-executable "$PALACE_EXECUTABLE")" || exit 2'
    ]


def _compatibility_probe(config_schema: str, execution: ExecutionSettings) -> str:
    """The recorder call that dry-runs Palace on the sealed config before the solve.

    For a pinned handoff it first compares the Palace it finds with the pin and starts none that differs; the
    record keeps the executable's name as the handoff gives it.
    """
    pin = execution.expected_palace
    pinned = (
        ""
        if pin is None
        else f" --executable-name {shlex.quote(Path(execution.executable).name)}"
        f" --expected-executable-sha256 {pin['executable_sha256']}"
        f" --expected-binary-sha256 {pin['binary_sha256']}"
    )
    return (
        f"python3 {RECORDER} verify-config "
        '"$PALACE_EXECUTABLE" "$PALACE_COMMAND_STYLE" '
        '"$PALACE_RUNTIME_COMPATIBILITY" "$PALACE_CONFIG" '
        f"--config-schema {shlex.quote(config_schema)}{pinned}"
    )


_RESOURCE_RECORD_CHECK = f'python3 {RECORDER} check-resource-record "$(pwd)" || exit 2'
"""The first recorder call: it runs after the setup commands and before anything is removed or Palace starts."""


def _script_start_lines(
    execution: ExecutionSettings,
    directives: Sequence[str],
    run_directory_lines: Sequence[str],
    *,
    convergence_declared: bool,
    mesh: str,
) -> list[str]:
    """Check the run folder, then set run-directory, cleanup, and solver variables in the generated script."""
    return [
        "#!/usr/bin/env bash",
        *directives,
        "",
        "set -u",
        *run_directory_lines,
        *(
            _require_file_line(f"$RUN_DIR/{name}", f"$RUN_DIR/{name}")
            for name in (CONFIG, mesh)
        ),
        _require_file_line(
            f"$RUN_DIR/{HANDOFF_METADATA}", "canonical handoff metadata"
        ),
        _require_file_line(f"$RUN_DIR/{RUN_METADATA}", "canonical run metadata"),
        _require_file_line(f"$RUN_DIR/{MESH_MANIFEST}", "canonical mesh manifest"),
        _require_file_line(f"$RUN_DIR/{INDEX_MAP}", "canonical index map"),
        'cd "$RUN_DIR" || exit 2',
        f"mkdir -p {LOGS_DIR} {OUTPUT_DIR} {METADATA_DIR}",
        f'PALACE_CONFIG="{CONFIG}"',
        f'PALACE_MESH="{mesh}"',
        f"PALACE_EXECUTABLE={shlex.quote(execution.executable)}",
        f"PALACE_PROCESSES={execution.processes()}",
        f"PALACE_THREADS={execution.threads()}",
        f"PALACE_COMMAND_STYLE={shlex.quote(execution.command_style)}",
        'export OMP_NUM_THREADS="$PALACE_THREADS"',
        f'PALACE_LOG="{solver_log("${SLURM_JOB_ID:-manual}")}"',
        f'PALACE_RUNTIME_COMPATIBILITY="{RUNTIME_COMPATIBILITY}"',
        '[[ -f "$PALACE_CONFIG" ]] || { echo "missing $PALACE_CONFIG" >&2; exit 2; }',
        '[[ -f "$PALACE_MESH" ]] || { echo "missing $PALACE_MESH" >&2; exit 2; }',
    ]


def _cleanup_lines(
    profile: str, *, convergence_declared: bool, node_check: bool
) -> list[str]:
    """Remove the earlier run's outputs; they come after the record check, so a refused folder keeps them."""
    return [
        f"rm -f {RETURNED_RECEIPT}",
        *([f"rm -f {CONVERGENCE_DECISION}"] if convergence_declared else []),
        *(
            [f"rm -f {NODE_CHECK_RECORD}", f"rm -rf {NODE_CHECK_PROBES}"]
            if node_check
            else []
        ),
        f"rm -f {RUNTIME_COMPATIBILITY}",
        *([f"rm -f {solver_log('*')}"] if profile == "direct-local" else []),
        f"rm -rf {OUTPUT_DIR}",
        f"mkdir -p {OUTPUT_DIR}",
    ]


def _require_file_line(path: str, missing: str) -> str:
    """The script line that exits with status 2 unless ``path`` is a file, printing ``missing <missing>``."""
    return f'[[ -f "{path}" ]] || {{ echo "missing {missing}" >&2; exit 2; }}'


def _setup_lines(setup: Sequence[str]) -> list[str]:
    """Render environment initialization and caller-provided setup commands."""
    lines: list[str] = []
    if any(command.lstrip().startswith("module ") for command in setup):
        lines.extend(
            [
                "if ! type module >/dev/null 2>&1; then",
                '  [[ -r /etc/profile.d/modules.sh ]] || { echo "missing Environment Modules initialization" >&2; exit 2; }',
                "  set +u",
                "  source /etc/profile.d/modules.sh || { echo 'Environment Modules initialization failed' >&2; exit 2; }",
                "  set -u",
                "fi",
            ]
        )
    for setup_command in setup:
        lines.extend(
            [
                "set +u",
                f"{{ {setup_command}; }} || {{ echo 'setup command failed' >&2; exit 2; }}",
                "set -u",
            ]
        )
    return lines


def _job_check_lines(
    execution: ExecutionSettings, *, receipt_command: str
) -> list[str]:
    """Check that the job a script was started in can hold the run; if not, record it and exit before the solve.

    The recorder compares the job with the handoff's resources and then starts the run's processes once, with a
    command that does nothing (``check-job``).

    Its output is the first of the run's log, which starts empty: a second run in the same job has the same job ID,
    so the same log, and what is read of a log (the adaptive sweep, an out-of-memory message) must be of the run
    the receipt is of.  Under ``sbatch`` a second run is another job with a log of its own.
    """
    launch = " ".join([f"timeout {LAUNCH_TIMEOUT_S}", *_launcher(execution), "true"])
    submitted_as = (
        ""
        if _launches_with_srun(execution)
        else '--submitted-as "$JOB_TASKS" "$JOB_CPUS_PER_TASK" '
    )
    return [
        'if [[ -n "$STARTED_DIRECTLY" ]]; then',
        '  rm -f "$PALACE_LOG"',
        f'  logged python3 {RECORDER} check-job "$(pwd)" {submitted_as}-- {launch} || {{',
        f"    PIPELINE_EXIT_CODE={JOB_ALLOCATION_EXIT_CODE}",
        f"    {receipt_command}",
        f"    exit {JOB_ALLOCATION_EXIT_CODE}",
        "  }",
        "fi",
    ]


def _node_check_lines(
    execution: ExecutionSettings, *, receipt_command: str
) -> list[str]:
    """Check every rank's node under the solver's launcher; on a failure, record it and exit before the dry run.

    The ranks expected are the job's ``ntasks``, each with at least its ``cpus_per_task`` CPUs: what Slurm
    allocates and the launcher starts, also when ``threads`` sets another count of OpenMP threads.  The launcher's exit code is the judge's to record, not the script's to act on: a rank
    it did not start is a missing rank.
    """
    resources = execution.resources
    setting = execution.node_check
    probe = " ".join(
        [
            f"logged timeout {LAUNCH_TIMEOUT_S}",
            *_launcher(execution),
            f"python3 {NODE_CHECK_SCRIPT} probe {NODE_CHECK_PROBES}",
            '"$NODE_CHECK_START"',
        ]
    )
    judge = (
        f'logged python3 {NODE_CHECK_SCRIPT} judge "$(pwd)" '
        f"--ranks {positive_int(resources.get('ntasks'), 'resources.ntasks')} "
        f"--cores-per-rank {positive_int(resources.get('cpus_per_task'), 'resources.cpus_per_task')} "
        f"--slowdown-limit {setting['slowdown_limit']!r} "
        '--launch-exit-code "$NODE_CHECK_LAUNCH_EXIT"'
    )
    return [
        f"mkdir -p {NODE_CHECK_PROBES}",
        f"NODE_CHECK_START=$(( $(date +%s) + {START_DELAY_S} ))",
        probe,
        "NODE_CHECK_LAUNCH_EXIT=$?",
        judge,
        "NODE_CHECK_EXIT=$?",
        'if [ "$NODE_CHECK_EXIT" -ne 0 ]; then',
        f"  PIPELINE_EXIT_CODE={FAILED_EXIT_CODE}",
        f"  {receipt_command}",
        f"  exit {FAILED_EXIT_CODE}",
        "fi",
    ]


def _compatibility_lines(
    *, profile: str, probe: str, receipt_command: str
) -> list[str]:
    """Require the native dry-run before the generated solver command."""
    lines: list[str] = []
    if profile == "direct-local":
        lines.extend(
            [
                "set -o pipefail",
                f'{probe} 2>&1 | tee -a "$PALACE_LOG"',
                'COMPATIBILITY_PIPE_STATUS=("${PIPESTATUS[@]}")',
                "COMPATIBILITY_VERIFY_EXIT=${COMPATIBILITY_PIPE_STATUS[0]:-1}",
                "COMPATIBILITY_TEE_EXIT=${COMPATIBILITY_PIPE_STATUS[1]:-1}",
            ]
        )
    else:
        lines.extend(
            [
                f"logged {probe}",
                "COMPATIBILITY_VERIFY_EXIT=$?",
                "COMPATIBILITY_TEE_EXIT=$TEE_EXIT_CODE",
            ]
        )
    lines.extend(
        [
            'if [ "$COMPATIBILITY_VERIFY_EXIT" -ne 0 ] || [ "$COMPATIBILITY_TEE_EXIT" -ne 0 ]; then',
            "  TEE_EXIT_CODE=$COMPATIBILITY_TEE_EXIT",
            "  PIPELINE_EXIT_CODE=$COMPATIBILITY_VERIFY_EXIT",
            '  if [ "$PIPELINE_EXIT_CODE" -eq 0 ]; then PIPELINE_EXIT_CODE=$TEE_EXIT_CODE; fi',
            f"  {receipt_command}",
            "  RECEIPT_EXIT=${RECEIPT_EXIT:-0}",
            '  if [ "$PIPELINE_EXIT_CODE" -ne 0 ]; then exit "$PIPELINE_EXIT_CODE"; fi',
            '  exit "$RECEIPT_EXIT"',
            "fi",
        ]
    )
    return lines


def _solver_lines(
    *, profile: str, command: str, receipt_command: str, exit_with_receipt: bool
) -> list[str]:
    """Run Palace, preserve its status, and record the completed attempt.

    ``exit_with_receipt``: the script's exit status is the recorder's (0 for a completed receipt), not the
    solver's, because a solver stopped at convergence ends with a non-zero code in a completed run.
    """
    execution_lines = (
        [
            "set -o pipefail",
            f'{command} 2>&1 | tee -a "$PALACE_LOG"',
            'PALACE_PIPE_STATUS=("${PIPESTATUS[@]}")',
            "PALACE_EXIT_CODE=${PALACE_PIPE_STATUS[0]:-1}",
            "TEE_EXIT_CODE=${PALACE_PIPE_STATUS[1]:-1}",
            "PIPELINE_EXIT_CODE=$PALACE_EXIT_CODE",
        ]
        if profile == "direct-local"
        else [
            f"logged {command}",
            "PALACE_EXIT_CODE=$?",
            "PIPELINE_EXIT_CODE=$PALACE_EXIT_CODE",
        ]
    )
    exits = (
        ['exit "$RECEIPT_EXIT"']
        if exit_with_receipt
        else [
            'if [ "$PIPELINE_EXIT_CODE" -ne 0 ]; then exit "$PIPELINE_EXIT_CODE"; fi',
            'if [ "$RECEIPT_EXIT" -ne 0 ]; then exit "$RECEIPT_EXIT"; fi',
            'exit "$PIPELINE_EXIT_CODE"',
        ]
    )
    return [
        *execution_lines,
        'if [ "$PIPELINE_EXIT_CODE" -eq 0 ] && [ "$TEE_EXIT_CODE" -ne 0 ]; then PIPELINE_EXIT_CODE=$TEE_EXIT_CODE; fi',
        receipt_command,
        "RECEIPT_EXIT=${RECEIPT_EXIT:-0}",
        *exits,
    ]


def launcher_tokens(value: Any) -> list[str]:
    """Treat a launcher string as one executable token, never as characters."""
    if isinstance(value, str):
        return [single_line(value, "launcher")]
    if not isinstance(value, Sequence):
        raise TypeError(
            Declared(
                "resources.launcher must be a single string or a sequence of strings",
                WHERE_HANDOFF_CALL,
            ).refusal(found_text(type(value).__name__))
        )
    tokens = [single_line(item, "launcher token") for item in value]
    if not tokens:
        raise ValueError(
            Declared(
                "resources.launcher must be non-empty", WHERE_HANDOFF_CALL
            ).refusal(found_text(list(value)))
        )
    return tokens
