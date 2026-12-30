"""Render the run script of a handoff, direct-local or Slurm, from checked settings."""

from __future__ import annotations

import shlex
from collections.abc import Sequence
from pathlib import Path

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    CONFIG_SCHEMA,
    CONVERGENCE_DECISION,
    CONVERGENCE_RUNNER,
    FIELD_MANIFEST,
    HANDOFF_METADATA,
    INDEX_MAP,
    LOGS_DIR,
    MESH_MANIFEST,
    NODE_CHECK_PROBES,
    NODE_CHECK_RECORD,
    NODE_CHECK_SCRIPT,
    OUTPUT_DIR,
    RECORDER,
    RETURNED_RECEIPT,
    RUN_LOCK,
    RUN_METADATA,
    RUN_START_LINE,
    RUNTIME_COMPATIBILITY,
    PalacePin,
    solver_log,
)

from .node_check import FAILED_EXIT_CODE, LAUNCH_TIMEOUT_S, START_DELAY_S
from .settings import (
    ExecutionSettings,
    positive_int,
    single_line,
)


def render_script(
    execution: ExecutionSettings,
    *,
    convergence_declared: bool,
    from_input_package: bool,
    asks_for_parmetis: bool,
    mesh: str,
) -> str:
    """Render a dependency-free script for a manual Palace handoff whose config has ``CONFIG_SCHEMA``.

    ``mesh`` is the run folder's mesh input (``palace.msh``, or the mesh a reused-mesh run copied), which the
    script requires beside the config before anything else.

    With ``convergence_declared`` the script starts the solver command through the convergence runner, which
    stops the solver once the declared criteria have converged, and exits with the receipt's verdict, since a
    stopped solver's non-zero exit code is kept in a completed run.  Without it the script is the one it has
    always been.  With the node check on, the script checks the job's nodes after the cleanup and before the
    dry run (``scgsim.palace.run.node_check``).

    ``from_input_package`` is whether the run folder was prepared from an input package: its script gives Palace
    no PETSc option of this computer (``_NO_PETSC_OPTIONS``).

    ``asks_for_parmetis`` is whether the config names that column ordering, which a Palace can lack.  Only the Palace
    that solves can tell, so under Slurm the recorder then asks it through the launcher.
    """
    directives = _slurm_directives(execution)
    command = _solver_command(execution)
    if convergence_declared:
        command = f'python3 {CONVERGENCE_RUNNER} "$(pwd)" -- {command}'
    elif execution.launcher():
        # timeout looks the launcher up, as it does for the node check, here with no limit (0).  Bash would first take
        # a function or a hashed path of a setup command, a word of its own such as time, or a path with = as a
        # variable.  --foreground leaves the solve in the script's process group, where Ctrl-C reaches it.
        command = f"timeout --foreground 0 {command}"
    mesh = single_line(mesh, "mesh input")
    lines = _script_start_lines(
        directives,
        _run_folder_lines(execution.profile),
        programs=[
            RECORDER,
            *([CONVERGENCE_RUNNER] if convergence_declared else []),
            *([NODE_CHECK_SCRIPT] if execution.node_check["enabled"] else []),
        ],
        mesh=mesh,
    )
    if execution.profile != "direct-local":
        lines.append(_JOB_OUTPUT_CHECK)
    # Before the setup commands, which may set another number.
    lines.append(f"export OMP_NUM_THREADS={execution.threads()}")
    lines.extend(_petsc_lines(execution.petsc_options))
    lines.extend(_setup_lines(execution.setup_commands))
    if execution.setup_commands and execution.profile != "direct-local":
        lines.append(_JOB_OUTPUT_PUT_BACK)
    lines.extend(_run_lines(execution, mesh=mesh))
    if from_input_package:
        lines.extend(_NO_PETSC_OPTIONS)
    lines.extend(_OPEN_RUN_LOCK)
    # After the setup commands, which may put a newer ``python3`` on ``PATH``; still before Palace starts.
    lines.append(_RUN_FOLDER_CHECK)
    lines.extend(_pinned_executable_lines(execution.expected_palace))
    lines.extend(
        _cleanup_lines(
            execution.profile,
            convergence_declared=convergence_declared,
            node_check=execution.node_check["enabled"],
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
            probe=_compatibility_probe(
                execution, ask_through_launcher=asks_for_parmetis
            ),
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
                + (
                    ""
                    if execution.profile == "direct-local"
                    else '--job-told-to-end "$JOB_TOLD_TO_END" '
                )
            ),
            exit_with_receipt=convergence_declared,
        )
    )
    return "\n".join(lines)


def _slurm_directives(execution: ExecutionSettings) -> list[str]:
    """The ``#SBATCH`` lines of a Slurm profile, none for ``direct-local``."""
    if execution.profile == "direct-local":
        return []
    directives = [
        f"#SBATCH --{key.replace('_', '-')}={value}"
        for key, value in execution.sbatch_options().items()
    ]
    # Slurm defaults to slurm-%j.out in the submit directory. Palace stdout
    # already belongs in logs/palace-%j.log, so bind both streams there and
    # do not tee (tee would duplicate every line into the same file).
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
    """The quoted words that start one process per rank: none for ``direct-local``, ``srun`` by default."""
    return [shlex.quote(word) for word in execution.launcher()]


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


def _run_folder_lines(profile: str) -> list[str]:
    """Set ``SCGSIM_RUN_DIR`` to the run folder: the script's own folder locally, the submit folder under Slurm.

    The name is one that a setup command does not use for something else: the script needs it after them.
    ``SCRIPT_SOURCE`` is the file that runs, which under Slurm is the copy ``sbatch`` took of the script.
    """
    source = 'SCRIPT_SOURCE="${BASH_SOURCE[0]:-}"'
    if profile == "direct-local":
        return [
            source,
            'SCGSIM_RUN_DIR="$(CDPATH= cd -- "$(dirname -- "$SCRIPT_SOURCE")" && pwd -P)" || exit 2',
        ]
    return [
        source,
        '[[ -n "${SLURM_SUBMIT_DIR:-}" ]] || { echo "missing SLURM_SUBMIT_DIR" >&2; exit 2; }',
        'SCGSIM_RUN_DIR="$(CDPATH= cd -- "$SLURM_SUBMIT_DIR" && pwd -P)" || exit 2',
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


_KILL_AFTER_S = 10
"""How long a launcher that was told to end at its limit, when it asks Palace for its version, may take before it is killed."""


def _compatibility_probe(
    execution: ExecutionSettings, *, ask_through_launcher: bool
) -> str:
    """The recorder call that dry-runs Palace on the sealed config before the solve.

    For a pinned handoff it first compares the Palace it finds with the pin and starts none that differs; the
    record keeps the executable's name as the handoff gives it.  With ``ask_through_launcher`` it also gets the
    launcher, if there is one, with the limit of the node check: each of its words is an option of its own.
    """
    launcher = execution.launcher() if ask_through_launcher else []
    limit = ["timeout", f"--kill-after={_KILL_AFTER_S}", str(LAUNCH_TIMEOUT_S)]
    launched = "".join(
        " " + shlex.quote(f"--launcher={word}")
        for word in ([*limit, *launcher] if launcher else [])
    )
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
        f"--config-schema {shlex.quote(CONFIG_SCHEMA)}{pinned}{launched}"
    )


_JOB_LOG = solver_log("${SLURM_JOB_ID:-manual}")
"""The solver log as the script names it."""


_JOB_OUTPUT_CHECK = (
    f'[[ /dev/stdout -ef "{_JOB_LOG}" && /dev/stderr -ef "{_JOB_LOG}" ]] || {{ echo "the output and the errors of '
    f"this job do not both go into {_JOB_LOG} in $SCGSIM_RUN_DIR, so Palace was not started: submit the script in that "
    'folder with sbatch, without --output or --error, and without --chdir to another folder" >&2; exit 2; }'
)
"""Stop a Slurm job whose output goes elsewhere, by an option of the user's own, before its solve costs anything.

Only its log says that a run has completed, which Palace writes to the output, and why Slurm ended it, which Slurm
writes to the errors.  A file of that name is not enough: it can be of an earlier job.
"""

_JOB_OUTPUT_PUT_BACK = f'exec >>"{_JOB_LOG}" 2>&1 || exit 2'
"""Send the output and the errors of a Slurm job into its log again, after setup commands that may have sent them
elsewhere for good, as ``exec >setup.log`` does."""


_OPEN_RUN_LOCK = (
    "RUN_LOCK_DESCRIPTOR=-",
    "if ( exec {RUN_LOCK_DESCRIPTOR}</dev/null ) 2>/dev/null; then",
    f"  exec {{RUN_LOCK_DESCRIPTOR}}>>{RUN_LOCK}",
    "else",
    f"  : >>{RUN_LOCK}",
    f'fi || {{ echo "cannot write {RUN_LOCK} in $SCGSIM_RUN_DIR, so Palace was not started" >&2; exit 2; }}',
)
"""Open the file on which the next step takes the lock of the run folder, and keep it open until the script ends.

It comes after the setup commands, so that nothing they leave running holds the lock.  Bash chooses the number of the
descriptor, because a setup command may have one open itself.  A Bash that cannot, such as the one that comes with
macOS (3.2), is asked in a shell of its own, which it ends: it only makes the file, and the next step gets no input
(``<&-``).  A file that cannot be written ends the script: the receipt goes into the same folder.
"""


_RUN_FOLDER_CHECK = (
    f'python3 {RECORDER} check-record-and-inputs "$(pwd)" <&"$RUN_LOCK_DESCRIPTOR" '
    "|| exit 2"
)
"""The first recorder call, which also takes the lock of the run folder: it runs after the setup commands and before
anything is changed or Palace starts.

The scripts of SCGSim 4.0.0 to 4.2.2 do not compare themselves with their handoff.  They call this step
``check-resource-record``, which the recorder no longer has, so one of them stops here in the run folder of a newer
handoff.
"""


def _script_start_lines(
    directives: Sequence[str],
    run_directory_lines: Sequence[str],
    *,
    programs: Sequence[str],
    mesh: str,
) -> list[str]:
    """Check the files of the run folder and go there, where the setup commands start.

    ``programs`` are the files of the run folder the script starts beside Palace.  Bash can take options from its
    environment (``SHELLOPTS``, ``BASHOPTS``), so the ones that would end the script at a failure it records or
    reports, or change its redirections and file patterns, are turned off first.
    """
    return [
        "#!/usr/bin/env bash",
        *directives,
        "",
        "set +efC +o posix -u",
        "shopt -u failglob nullglob",
        *run_directory_lines,
        *(
            _require_file_line(f"$SCGSIM_RUN_DIR/{name}", f"$SCGSIM_RUN_DIR/{name}")
            for name in (CONFIG, mesh)
        ),
        _require_file_line(
            f"$SCGSIM_RUN_DIR/{HANDOFF_METADATA}", "canonical handoff metadata"
        ),
        _require_file_line(f"$SCGSIM_RUN_DIR/{RUN_METADATA}", "canonical run metadata"),
        _require_file_line(
            f"$SCGSIM_RUN_DIR/{MESH_MANIFEST}", "canonical mesh manifest"
        ),
        _require_file_line(f"$SCGSIM_RUN_DIR/{INDEX_MAP}", "canonical index map"),
        *_own_programs_lines(programs),
        'cd "$SCGSIM_RUN_DIR" || exit 2',
    ]


def _run_lines(execution: ExecutionSettings, *, mesh: str) -> list[str]:
    """Set the variables of the run, after the setup commands: a file they read may set one of the same name."""
    return [
        f'PALACE_CONFIG="{CONFIG}"',
        f'PALACE_MESH="{mesh}"',
        f"PALACE_EXECUTABLE={shlex.quote(execution.executable)}",
        f"PALACE_PROCESSES={execution.processes()}",
        f"PALACE_THREADS={execution.threads()}",
        f"PALACE_COMMAND_STYLE={shlex.quote(execution.command_style)}",
        f'PALACE_LOG="{_JOB_LOG}"',
        f'PALACE_RUNTIME_COMPATIBILITY="{RUNTIME_COMPATIBILITY}"',
        '[[ -f "$PALACE_CONFIG" ]] || { echo "missing $PALACE_CONFIG" >&2; exit 2; }',
        '[[ -f "$PALACE_MESH" ]] || { echo "missing $PALACE_MESH" >&2; exit 2; }',
    ]


def _own_programs_lines(programs: Sequence[str]) -> list[str]:
    """Stop unless the script that runs and the ``programs`` it starts are the ones this handoff wrote.

    The script of another handoff has settings of its own, such as the Palace it starts, and would run here with
    them.  The handoff metadata holds the SHA-256 of each file, so it is enough that it names the one found.  This
    comes before the setup commands, which are settings too, and so cannot need the ``python3`` they may provide.
    """
    no_tool = (
        "sha256sum and shasum were not found on PATH, so this run could not be checked and nothing was started. Start "
        "the script with one of them on PATH; a setup command comes too late."
    )
    files = ['"$SCRIPT_SOURCE"', *(f'"$SCGSIM_RUN_DIR/{name}"' for name in programs)]
    return [
        f'HANDOFF_METADATA="$(<"$SCGSIM_RUN_DIR/{HANDOFF_METADATA}")"',
        "command -v sha256sum >/dev/null || command -v shasum >/dev/null || "
        f'{{ echo "{no_tool}" >&2; exit 2; }}',
        f"for PROGRAM in {' '.join(files)}; do",
        '  PROGRAM_SHA256="$({ sha256sum || shasum -a 256; } 2>/dev/null <"$PROGRAM")"',
        '  [[ -n "$PROGRAM_SHA256" && "$HANDOFF_METADATA" == *"\\"${PROGRAM_SHA256%% *}\\""* ]] || {',
        '    echo "$PROGRAM is not the program this run was prepared with, so nothing was started. Take the run '
        "folder from its archive again and start the script in it, or prepare another run with the settings you "
        'want." >&2',
        "    exit 2",
        "  }",
        "done",
    ]


def _cleanup_lines(
    profile: str, *, convergence_declared: bool, node_check: bool
) -> list[str]:
    """Remove the earlier run's outputs, or in a job's log, which Slurm goes on writing, mark where this run starts.

    They come after the check of the run folder, so a refused folder keeps its files.
    An output that stays could be read as this run's, such as an earlier job's measurements by the node check, so the
    script stops when a file cannot be removed.
    """
    files = [
        RETURNED_RECEIPT,
        *([CONVERGENCE_DECISION] if convergence_declared else []),
        *([NODE_CHECK_RECORD] if node_check else []),
        RUNTIME_COMPATIBILITY,
        FIELD_MANIFEST,
        *([solver_log("*")] if profile == "direct-local" else []),
    ]
    folders = [*([NODE_CHECK_PROBES] if node_check else []), OUTPUT_DIR]
    return [
        f"{{ rm -f {' '.join(files)} && rm -rf {' '.join(folders)} && "
        f"mkdir -p {LOGS_DIR} {' '.join(folders)}; }} || {{ echo "
        '"the files of an earlier run in $SCGSIM_RUN_DIR could not be removed, so Palace was not started" >&2; '
        "exit 2; }",
        # On a line of its own, whatever an earlier run of the job was writing when it was killed.
        *(
            []
            if profile == "direct-local"
            else [f"printf '\\n%s\\n' {shlex.quote(RUN_START_LINE)}"]
        ),
    ]


def _require_file_line(path: str, missing: str) -> str:
    """The script line that exits with status 2 unless ``path`` is a file, printing ``missing <missing>``."""
    return f'[[ -f "{path}" ]] || {{ echo "missing {missing}" >&2; exit 2; }}'


def _setup_lines(setup: Sequence[str]) -> list[str]:
    """Render environment initialization and caller-provided setup commands.

    They run in the shell of the script, so that what they export reaches Palace.  A command that changes the folder
    or a shell option, such as ``set -e``, would change what is solved or whether a failure is recorded, so both are
    put back after the last one.  The two variables that takes cannot be set again: a file that does ends the script.
    """
    if not setup:
        return []
    lines = [
        "readonly SCGSIM_RUN_DIR",
        'readonly SCGSIM_SHELL_OPTIONS="$(set +o; shopt -p)"',
    ]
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
    return [
        *lines,
        'eval "$SCGSIM_SHELL_OPTIONS"',
        'cd "$SCGSIM_RUN_DIR" || exit 2',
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
            f"timeout {LAUNCH_TIMEOUT_S}",
            *_launcher(execution),
            f"python3 {NODE_CHECK_SCRIPT} probe {NODE_CHECK_PROBES}",
            '"$NODE_CHECK_START"',
        ]
    )
    judge = (
        f'python3 {NODE_CHECK_SCRIPT} judge "$(pwd)" '
        f"--ranks {positive_int(resources.get('ntasks'), 'resources.ntasks')} "
        f"--cores-per-rank {positive_int(resources.get('cpus_per_task'), 'resources.cpus_per_task')} "
        f"--slowdown-limit {setting['slowdown_limit']!r} "
        '--launch-exit-code "$NODE_CHECK_LAUNCH_EXIT"'
    )
    return [
        f"NODE_CHECK_START=$(( $(date +%s) + {START_DELAY_S} ))",
        probe,
        "NODE_CHECK_LAUNCH_EXIT=$?",
        judge,
        "NODE_CHECK_EXIT=$?",
        'if [ "$NODE_CHECK_EXIT" -ne 0 ]; then',
        "  TEE_EXIT_CODE=0",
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
                probe,
                "COMPATIBILITY_VERIFY_EXIT=$?",
                "COMPATIBILITY_TEE_EXIT=0",
            ]
        )
    lines.extend(
        [
            'if [ "$COMPATIBILITY_VERIFY_EXIT" -ne 0 ] || [ "$COMPATIBILITY_TEE_EXIT" -ne 0 ]; then',
            "  TEE_EXIT_CODE=$COMPATIBILITY_TEE_EXIT",
            "  PIPELINE_EXIT_CODE=$COMPATIBILITY_VERIFY_EXIT",
            '  if [ "$PIPELINE_EXIT_CODE" -eq 0 ]; then PIPELINE_EXIT_CODE=$TEE_EXIT_CODE; fi',
            "  RECEIPT_EXIT=0",
            f"  {receipt_command}",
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

    At a job's time limit, and for ``scancel``, Slurm sends SIGTERM to the solver and to the script, and SIGKILL half
    a minute later (``KillWait``).  The script notes the first and goes on, so that it still writes the receipt when
    the solver has ended.  The recorder ignores it, as a command does whose shell has.  Without Slurm the script keeps
    Bash's own way: a person who ends the script alone would otherwise wait for the solver.
    """
    execution_lines = (
        [
            "set -o pipefail",
            f'{command} 2>&1 | tee -a "$PALACE_LOG"',
            'PALACE_PIPE_STATUS=("${PIPESTATUS[@]}")',
            "PALACE_EXIT_CODE=${PALACE_PIPE_STATUS[0]:-1}",
            "TEE_EXIT_CODE=${PALACE_PIPE_STATUS[1]:-1}",
            "PIPELINE_EXIT_CODE=$PALACE_EXIT_CODE",
            'if [ "$PIPELINE_EXIT_CODE" -eq 0 ] && [ "$TEE_EXIT_CODE" -ne 0 ]; then PIPELINE_EXIT_CODE=$TEE_EXIT_CODE; fi',
        ]
        if profile == "direct-local"
        else [
            "JOB_TOLD_TO_END=no",
            "trap JOB_TOLD_TO_END=yes TERM",
            command,
            "PALACE_EXIT_CODE=$?",
            "trap '' TERM",
            "TEE_EXIT_CODE=0",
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
        "RECEIPT_EXIT=0",
        receipt_command,
        *exits,
    ]
