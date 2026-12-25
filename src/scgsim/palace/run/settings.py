"""How the run script starts Palace: the caller's settings of a handoff, each checked before a file is written.

``execution_settings`` checks what ``prepare_handoff`` was called with and returns the ``ExecutionSettings`` the
script, the records and the handoff id are made from.  A simulation and an input package take the same settings
through it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, get_args

from scgsim.contracts.palace_run_folder import NodeCheckSetting, PalacePin
from scgsim.refusal import Declared, found_text

from .node_check import SLOWDOWN_LIMIT, is_slowdown_limit

WHERE_HANDOFF_CALL = "the call to prepare_handoff"
"""Where a refused setting is set right."""

HandoffProfile = Literal["direct-local", "slurm-single-node", "slurm-multi-node"]
_NODE_CHECKED_PROFILES = {"slurm-single-node", "slurm-multi-node"}
"""The profiles whose script checks the nodes unless the caller says otherwise: every job of a cluster, where a
bad node, or a bad half of the job's one node, is paid for until the job's time limit."""

_NOT_SBATCH_OPTIONS = {
    "launcher",
    "command_style",
    "threads",
    "processes",
    "output",
    "error",
    "open_mode",
}
"""Resource keys the script uses itself, or binds to the solver log, rather than passing to ``sbatch``."""


@dataclass(frozen=True)
class ExecutionSettings:
    """How the run script starts Palace: the caller's profile, executable, resources and commands, checked.

    The script and the handoff's execution identity are rendered from it.  ``node_check`` says whether the
    script checks the nodes before the solve, and ``expected_palace`` which Palace it may start, None for any.
    """

    profile: HandoffProfile
    executable: str
    resources: Mapping[str, Any]
    setup_commands: tuple[str, ...]
    petsc_options: tuple[str, ...]
    node_check: NodeCheckSetting
    expected_palace: PalacePin | None = None

    @property
    def command_style(self) -> str:
        """``binary`` (Palace's own executable) or ``wrapper`` (the ``palace`` launcher script)."""
        return _command_style(self.resources)

    def threads(self) -> int:
        """The OpenMP threads per process: ``threads``, else Slurm's ``cpus_per_task``, else 1."""
        resources = self.resources
        return positive_int(
            resources.get("threads", resources.get("cpus_per_task", 1)), "threads"
        )

    def launcher(self) -> list[str]:
        """The words that start Palace once per rank: none for ``direct-local``, else ``launcher`` or ``srun``."""
        if self.profile == "direct-local":
            return []
        return _launcher_words(self.resources.get("launcher", "srun"))

    def sbatch_options(self) -> dict[str, str]:
        """The resources that are options of ``sbatch``: none for ``direct-local``."""
        if self.profile == "direct-local":
            return {}
        return {
            key: single_line(str(value), f"resource {key}")
            for key, value in self.resources.items()
            if key not in _NOT_SBATCH_OPTIONS
        }

    def processes(self) -> int:
        """The MPI processes: ``processes``, else Slurm's ``ntasks``, else 1."""
        resources = self.resources
        return positive_int(
            resources.get("processes", resources.get("ntasks", 1)), "processes"
        )


def execution_settings(  # noqa: PLR0913 -- the settings of the established public handoff API
    *,
    profile: str,
    executable: str,
    resources: Mapping[str, Any] | None = None,
    setup_commands: Sequence[str] = (),
    petsc_options: Sequence[str] = (),
    node_check: bool | None = None,
    node_check_slowdown_limit: float = SLOWDOWN_LIMIT,
    expected_palace: Mapping[str, str] | None = None,
) -> ExecutionSettings:
    """Check the settings ``prepare_handoff`` was called with, before it removes an earlier run's files.

    Raises:
        ValueError: a setting is missing, unknown or out of range, or does not fit the profile.
        TypeError: a setting is not of the kind it must be.
    """
    checked_profile = _profile(profile)
    checked_executable = single_line(executable, "executable")
    checked_resources = _resources(checked_profile, resources)
    settings = ExecutionSettings(
        profile=checked_profile,
        executable=checked_executable,
        resources=checked_resources,
        setup_commands=tuple(
            single_line(command, "setup command") for command in setup_commands
        ),
        petsc_options=tuple(
            single_line(option, "PETSc option") for option in petsc_options
        ),
        node_check=_node_check_setting(
            checked_profile, node_check, node_check_slowdown_limit
        ),
        expected_palace=_palace_pin(_command_style(checked_resources), expected_palace),
    )
    # What the script takes from the resources is refused here too.
    settings.threads()
    settings.processes()
    settings.launcher()
    settings.sbatch_options()
    return settings


def _profile(profile: str) -> HandoffProfile:
    """``profile`` as one of the profiles SCGSim writes a script for."""
    for name in get_args(HandoffProfile):
        if name == profile:
            return name
    raise ValueError(
        Declared(f"handoff profile {profile!r}", WHERE_HANDOFF_CALL).refusal(
            f"is not supported: use one of {list(get_args(HandoffProfile))}"
        )
    )


def _command_style(resources: Mapping[str, Any]) -> str:
    """The checked resources' ``command_style``, ``binary`` when they give none."""
    return str(resources.get("command_style", "binary"))


def _resources(profile: str, resources: Mapping[str, Any] | None) -> dict[str, Any]:
    """The resources of ``profile`` as text and numbers, with every count the profile needs, sorted by name.

    The Slurm directives are written in this order, so equal resources give the same script and handoff id.
    """
    if not isinstance(resources, Mapping) or not resources:
        raise ValueError(
            Declared(
                "handoff requires caller-supplied resources", WHERE_HANDOFF_CALL
            ).refusal(found_text(resources))
        )
    result = {
        single_line(key, "a name in resources"): [
            _text_or_number(word, "a word of resources.launcher") for word in value
        ]
        if key == "launcher" and isinstance(value, list | tuple)
        else _text_or_number(value, f"resources.{key}")
        for key, value in sorted(resources.items(), key=lambda item: str(item[0]))
    }
    if profile == "direct-local":
        positive_int(result.get("threads", 1), "resources.threads")
        positive_int(result.get("processes", 1), "resources.processes")
    else:
        positive_int(result.get("ntasks"), "resources.ntasks")
        positive_int(result.get("cpus_per_task"), "resources.cpus_per_task")
        nodes = positive_int(result.get("nodes"), "resources.nodes")
        if profile == "slurm-single-node" and nodes != 1:
            raise ValueError(
                Declared(
                    "slurm-single-node is a single-node profile and requires resources.nodes=1",
                    WHERE_HANDOFF_CALL,
                ).refusal(found_text(nodes))
            )
        if profile == "slurm-multi-node":
            if nodes < 2:
                raise ValueError(
                    Declared(
                        "slurm-multi-node is a multi-node profile and requires resources.nodes >= 2",
                        WHERE_HANDOFF_CALL,
                    ).refusal(found_text(nodes))
                )
            if not any(key in result for key in ("mem", "mem_per_cpu")):
                raise ValueError(
                    Declared(
                        "slurm-multi-node requires caller-supplied high-memory resource (mem or mem_per_cpu)",
                        WHERE_HANDOFF_CALL,
                    ).refusal(found_text(sorted(result)))
                )
        _check_early_signal(result.get("signal"))
        if "chdir" in result:
            raise ValueError(
                Declared("resources.chdir", WHERE_HANDOFF_CALL).refusal(
                    "would move the log of the run out of its folder, where the script looks for it. Leave it out: "
                    "the script works in the folder that you submit it from; "
                    + found_text(result["chdir"])
                )
            )
    style = result.get("command_style", "binary")
    if style not in {"binary", "wrapper"}:
        raise ValueError(
            Declared(
                "resources.command_style must be 'binary' or 'wrapper'",
                WHERE_HANDOFF_CALL,
            ).refusal(found_text(style))
        )
    if profile != "direct-local" and style == "wrapper":
        raise ValueError(
            Declared("resources.command_style='wrapper'", WHERE_HANDOFF_CALL).refusal(
                f"is supported only for direct-local; profile {profile!r} requires 'binary'"
            )
        )
    return result


def _check_early_signal(signal: object) -> None:
    """Refuse an ``sbatch --signal`` with ``B:``, which goes to the run script and not to Palace.

    The script takes a SIGTERM for the end of its job, and Slurm 23.11 writes the same line into the log for both, so
    a failure of Palace after such a signal would be recorded as a cancelled job.  Any other signal ends the script.
    """
    flags, colon, _ = str(signal).strip("'\" ").partition(":")
    if colon and "B" in flags.upper():
        raise ValueError(
            Declared("resources.signal", WHERE_HANDOFF_CALL).refusal(
                "must not have B:, which sends the signal to the run script alone, and the script takes it for the "
                "end of the job. Leave signal out: the script writes the receipt when Slurm ends the job. To end "
                f"Palace earlier, leave out B:, as in 'TERM@120'; {found_text(signal)}"
            )
        )


def _text_or_number(value: Any, field: str) -> str | int | float:
    """``value`` as the handoff's JSON records hold it, for the script as well: an enum member is its value there."""
    declared = Declared(field, WHERE_HANDOFF_CALL)
    if not isinstance(value, str | int | float):
        raise TypeError(
            declared.refusal(f"must be text or a number, {found_text(value)}")
        )
    if isinstance(value, str):
        # Before JSON, which would make one character of two surrogates, and with it another path.
        single_line(value, field)
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except ValueError as error:
        raise ValueError(
            declared.refusal(f"cannot be written into the run's records: {error}")
        ) from error


def _launcher_words(launcher: str | list[str]) -> list[str]:
    """The program that starts the ranks and its options, one word each; a string is the program alone.

    The program is a name or, with a ``/``, a path.  A path is taken as it is.  One that begins with ``-`` is written
    ``./-``, the same file: a launcher that is a script is started as ``/bin/sh <path>``, and the shell would read
    the path as its options.  A name has no space, no ``=`` and no ``-`` in front:
    such a word is a command with its options, or a variable, and the script would look for a program of that whole
    name only once the job has started.  Whether a program starts one process per rank cannot be read from its
    words (``env`` or ``nohup`` starts one); the node check counts the processes that it did start.
    """
    declared = Declared("resources.launcher", WHERE_HANDOFF_CALL)
    if not isinstance(launcher, list):
        launcher = [launcher]
    if not launcher:
        raise ValueError(
            declared.refusal(f"is empty: leave it out for srun; {found_text(launcher)}")
        )
    program, *options = (
        single_line(word, "a word of resources.launcher") for word in launcher
    )
    if "/" in program:
        return [f"./{program}" if program.startswith("-") else program, *options]
    if program.startswith("-") or re.search(r"\s", program):
        raise ValueError(
            declared.refusal(
                "must begin with one program: give a program with options as a list, such as "
                f'["srun", "--mpi=pmix"]; {found_text(program)}'
            )
        )
    if "=" in program:
        raise ValueError(
            declared.refusal(
                "must begin with one program: set a variable for it with env, such as "
                f'["env", "NAME=value", "srun"]; {found_text(program)}'
            )
        )
    return [program, *options]


def _node_check_setting(
    profile: str, requested: Any, slowdown_limit: Any
) -> NodeCheckSetting:
    """Whether the script checks the nodes, who decided it, and the limit; a check that cannot run is refused.

    The limit is a ratio to the time the fastest quarter of the ranks stay within, so at 1 or less healthy ranks
    fail for the small differences between them: it must be more than 1.
    """
    if requested is not None and not isinstance(requested, bool):
        raise TypeError(
            Declared("node_check", WHERE_HANDOFF_CALL).refusal(
                f"must be True, False or None (the profile's default), {found_text(requested)}"
            )
        )
    if not is_slowdown_limit(slowdown_limit):
        raise ValueError(
            Declared("node_check_slowdown_limit", WHERE_HANDOFF_CALL).refusal(
                "must be a number more than 1: a rank fails when it is that many times slower than the fastest "
                f"quarter of the ranks, so at 1 or less healthy ranks fail too, {found_text(slowdown_limit)}"
            )
        )
    if requested and profile == "direct-local":
        raise ValueError(
            Declared("node_check=True", WHERE_HANDOFF_CALL).refusal(
                "needs a Slurm profile: direct-local starts Palace with no launcher to start one check per "
                "rank; pass profile='slurm-single-node' or 'slurm-multi-node', or leave node_check out"
            )
        )
    enabled = profile in _NODE_CHECKED_PROFILES if requested is None else requested
    return {
        "enabled": enabled,
        "decided_by": "profile" if requested is None else "caller",
        "slowdown_limit": float(slowdown_limit) if enabled else None,
    }


_PIN_KEYS = ("executable_sha256", "binary_sha256")
"""The keys of ``expected_palace``, as ``PalacePin`` records them."""


def _palace_pin(
    command_style: str, expected_palace: Mapping[str, str] | None
) -> PalacePin | None:
    """The Palace the script may start, by SHA-256; None when the caller pins none.

    ``binary_sha256`` is always needed.  A wrapper is a file of its own, so it needs ``executable_sha256`` too;
    without one the executable is the binary, and both fields record its one value, so that giving it once or
    twice makes the same handoff id.
    """
    if expected_palace is None:
        return None
    declared = Declared("expected_palace", WHERE_HANDOFF_CALL)
    if not isinstance(expected_palace, Mapping):
        raise TypeError(
            declared.refusal(
                f"must be a mapping of {_PIN_KEYS}, {found_text(expected_palace)}"
            )
        )
    if unknown := sorted(set(map(str, expected_palace)) - set(_PIN_KEYS)):
        raise ValueError(
            declared.refusal(f"has unknown keys {unknown}; it takes {_PIN_KEYS}")
        )
    for key, value in expected_palace.items():
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(
                declared.refusal(
                    f"{key} must be a SHA-256 as sha256sum prints it, 64 lowercase hex digits; {found_text(value)}"
                )
            )
    binary = expected_palace.get("binary_sha256")
    if binary is None:
        raise ValueError(
            declared.refusal(
                "must give binary_sha256, the SHA-256 of the Palace binary that solves"
            )
        )
    executable = expected_palace.get("executable_sha256")
    if command_style == "wrapper" and executable is None:
        raise ValueError(
            declared.refusal(
                "must give executable_sha256 too: with command_style='wrapper' the executable is the palace "
                "script, not the binary it starts"
            )
        )
    if command_style == "binary" and executable not in {None, binary}:
        raise ValueError(
            declared.refusal(
                "executable_sha256 must equal binary_sha256 or be left out: with command_style='binary' the "
                f"executable is the binary; {found_text(executable, binary)}"
            )
        )
    return {"executable_sha256": executable or binary, "binary_sha256": binary}


def positive_int(value: Any, field: str) -> int:
    """Require a positive integer value for a named resource field."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(
            Declared(f"{field}", WHERE_HANDOFF_CALL).refusal(
                "must be a positive integer"
            )
        )
    return value


def single_line(value: str, field: str) -> str:
    """Require non-empty single-line text for a shell or resource field.

    A shell leaves a NUL out, and the script, which is UTF-8, cannot hold a surrogate: Python's stand-in for a byte
    of a file name that is no text.
    """
    if (
        not isinstance(value, str)
        or not value.strip()
        or re.search("[\n\r\0\ud800-\udfff]", value)
    ):
        raise ValueError(
            Declared(f"{field}", WHERE_HANDOFF_CALL).refusal(
                "must be non-empty single-line text without a NUL character or a byte that is no text"
            )
        )
    return value
