# long-file: the layout, the record schemas and the problems of a run folder travel to the solver host as one text in each standalone script.
"""The Palace run folder: where each file lives, the schema of each record, and what each problem writes.

Every Palace stage that writes or reads a run folder takes a file's path, a record's schema and a problem's
outputs from here.  A path is relative to the run folder, in POSIX form::

    config.json                         CONFIG           (config)
    palace.msh                          MESH             (mesh)
    palace.meshgz | palace.mesh         the mesh input of a run that reuses a returned run's mesh (reuse_mesh)
    geometry/design.gds, .stack.json    SOURCE_GDS, SOURCE_STACK (mesh)
    geometry/semantic_geometry_route_<a|b>.sidecar.json  geometry_sidecar(route) (mesh)
    mesh/                               MESH_DIR: the meshing module's records (mesh)
    metadata/mesh_manifest.json         MESH_MANIFEST    (mesh)
    metadata/route_<a|b>_provenance.json  route_provenance(route) (mesh)
    metadata/reused_mesh.json           REUSED_MESH_RECORD (reuse_mesh), only for a run that reuses a returned mesh
    metadata/source_input.json          SOURCE_INPUT_RECORD (input_package), only for a run prepared from an
                                        input package
    metadata/palace_index_map.json      INDEX_MAP        (config), with the problem's other metadata files
    metadata/palace_convergence_plan.json  CONVERGENCE_PLAN (config), only when convergence is declared
    metadata/surface_epr_correction.json  SURFACE_EPR_CORRECTION (config), only for an Electrostatic plan with one
    run_palace.sh | run_palace.sbatch   script_name(profile) (run)
    metadata/palace_handoff_*.json ...  HANDOFF_METADATA, RUN_METADATA, RESOURCE_RECORD, ARCHIVE_MANIFEST (run)
    metadata/record_palace_return.py    RECORDER: the receipt recorder (run)
    metadata/run_palace_until_converged.py  CONVERGENCE_RUNNER (run), only when convergence is declared
    metadata/node_check.py              NODE_CHECK_SCRIPT (run), only when the node check is on
    logs/palace-<job>.log               solver_log(job): the solver log the run script writes
    metadata/node_check.json            NODE_CHECK_RECORD, written by the node check before the solve
    results/palace/                     OUTPUT_DIR: what Palace writes, see ``PalaceProblem``
    metadata/palace_convergence_decision.json  CONVERGENCE_DECISION, written by the runner during the solve
    metadata/palace_returned_run_receipt.json  RETURNED_RECEIPT, written by the recorder after the solve
    metadata/palace_run.lock            RUN_LOCK, the empty file the run script locks while it runs
    metadata/palace_field_manifest.json  FIELD_MANIFEST, written by the recorder when the config saves fields

The receipt recorder (``scgsim.palace.run.returned_receipt``), the convergence runner
(``scgsim.palace.run.convergence_runner``) and the node check (``scgsim.palace.run.node_check``) run in the run
folder with only a Python interpreter.  When ``prepare_handoff`` copies them there, the text of this module
takes the place of their import of it
(``scgsim.palace.run.standalone_copy``), so each copy carries the same layout, problems and helpers, and
nothing in the run folder imports SCGSim.  For that reason this module imports only the
standard library (``.importlinter``: ``contracts-import-nothing-else``) and has no ``__future__`` import,
and it words its refusals with its own ``refused``, the sentence ``scgsim.refusal`` words for every other
stage.
"""

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypedDict

# ---- Paths, relative to the run folder ----------------------------------------------------------------

CONFIG = "config.json"
MESH = "palace.msh"

GEOMETRY_DIR = "geometry"
SOURCE_GDS = "geometry/design.gds"
SOURCE_STACK = "geometry/design.stack.json"
MESH_DIR = "mesh"
LOGS_DIR = "logs"
METADATA_DIR = "metadata"

MESH_MANIFEST = "metadata/mesh_manifest.json"
REUSED_MESH_RECORD = "metadata/reused_mesh.json"
"""Where the mesh input of a run that reuses a returned run's mesh comes from (schema ``REUSED_MESH_SCHEMA``):
the returned run, its pass, the mesh's SHA-256 and the lumped values that changed.  ``EigenmodeSim.reuse_mesh``
writes it in place of a mesh; a run folder without it meshed its own ``palace.msh``."""
SOURCE_INPUT_RECORD = "metadata/source_input.json"
"""The input package a run folder was prepared from (schema ``SOURCE_INPUT_SCHEMA``, ``SourceInput``).
``InputPackage.prepare_handoff`` writes it; a run folder without it was meshed and configured where it is."""
INDEX_MAP = "metadata/palace_index_map.json"
MATERIAL_RESOLUTION = "metadata/palace_material_resolution.json"
PORT_INFORMATION = "metadata/port_information.json"
NUMERICAL_CONTROLS = "metadata/palace_numerical_controls.json"
CONVERGENCE_PLAN = "metadata/palace_convergence_plan.json"
"""The convergence plan (``scgsim.contracts.palace_convergence``), written only when convergence is declared."""
SURFACE_EPR_CORRECTION = "metadata/surface_epr_correction.json"
"""The plan's Surface-EPR correction record sealed with its conductors' facts (schema
``scgsim.sealed-surface-epr-correction.v1``), written only by an Electrostatic config whose plan sets one; a run
folder without it has none."""

HANDOFF_METADATA = "metadata/palace_handoff_metadata.json"
RUN_METADATA = "metadata/palace_run_metadata.json"
RESOURCE_RECORD = "metadata/palace_resource_record.json"
"""The handoff's resource record.  It holds the archive's SHA-256, so it is written after the archive and left out
of it: a run carried as its archive needs the record copied beside it, and the run script checks for it first."""
ARCHIVE_MANIFEST = "metadata/palace_handoff_archive_manifest.json"
RECORDER = "metadata/record_palace_return.py"
CONVERGENCE_RUNNER = "metadata/run_palace_until_converged.py"
"""The convergence runner the run script starts the solver through; copied only when convergence is declared."""
CONVERGENCE_DECISION = "metadata/palace_convergence_decision.json"
"""The runner's record of the passes it read, its verdict and how the solver ended."""
NODE_CHECK_SCRIPT = "metadata/node_check.py"
"""The node check the run script runs on every rank before the solve; copied only when the check is on."""
NODE_CHECK_RECORD = "metadata/node_check.json"
"""The node check's record (schema ``NODE_CHECK_SCHEMA``, ``NodeCheckRecord``): each rank's host, cores and
times, the medians, the limit, and each rank's verdict and the check's."""
NODE_CHECK_PROBES = "metadata/node_check_probes"
"""The folder each rank writes its measurement in during the node check; the check removes it once it has read
it, so only ``NODE_CHECK_RECORD`` stays."""
RETURNED_RECEIPT = "metadata/palace_returned_run_receipt.json"
RUN_LOCK = "metadata/palace_run.lock"
"""The empty file the run script holds a lock on while it runs, so that a second run of the folder is refused.  The
file stays after the run; the lock does not."""
RUN_START_LINE = "SCGSim: a run of this folder starts here"
"""The line a Slurm profile's script writes to the job's log before it starts anything.  Slurm goes on in the same log
when it starts a job again, so the log of the run the receipt is of begins after the last such line."""
_WRITTEN_PASS = re.compile(
    r"^Adaptive mesh refinement \(AMR\) iteration (\d+):", re.MULTILINE
)
_MESH_ELEMENTS = re.compile(r"^ elements +\d+ +\d+ +\d+ +(\d+)$", re.MULTILINE)
"""How many elements the mesh of a solve has, the last number being of all ranks together: Palace prints it before each
solve, in the table ``Parallel Mesh Stats``."""
_CLOSING_LINE = r"Completed \d+ iterations? of adaptive mesh refinement \(AMR\):"
_PALACE_CLOSING_LINE = re.compile(_CLOSING_LINE)
_PALACE_LAST_LINES = re.compile(
    rf"{_CLOSING_LINE}(?s:.*?)\nPeak Memory .*\n(?:.+\n)*?Total .*\n\n"
)
_PALACE_LINE_STARTS = re.compile(
    rf"Adaptive mesh refinement \(AMR\) iteration \d+:|Proceeding with solve/estimate iteration \d+|{_CLOSING_LINE}"
    r"|Elapsed Time Report \(s\)|Peak Memory "
)
"""Lines that Palace prints from the first column on, some of which are in the log of every run that solved a pass."""
_SLURM_MESSAGE = r"(?:srun|slurmstepd)[^\s:]*: "
_FORWARDED_SIGNAL = r"(?:PRTE|mpirun|mpiexec|orterun): Forwarding signal \d+ to job"
_JOB_MESSAGE = re.compile(f"{_SLURM_MESSAGE}|{_FORWARDED_SIGNAL}")
"""How a line begins that Slurm writes into a job's log, or Open MPI when it passes Slurm's signal on: at any moment, and
so also between two of Palace's that belong together.  Another message of Open MPI brings an empty line with it, which
must not be taken for Palace's last."""
FIELD_MANIFEST = "metadata/palace_field_manifest.json"
"""The recorder's record of the ParaView field files Palace saved (``scgsim.contracts.palace_field_manifest``)."""
RUNTIME_COMPATIBILITY = "metadata/palace_runtime_compatibility.json"

DIRECT_LOCAL_SCRIPT = "run_palace.sh"
SLURM_SCRIPT = "run_palace.sbatch"

OUTPUT_DIR = "results/palace"
NATIVE_METADATA_NAME = "palace.json"
"""The record Palace writes beside its tables, in ``OUTPUT_DIR`` and in each ``iteration<N>`` folder."""
NATIVE_METADATA = f"{OUTPUT_DIR}/{NATIVE_METADATA_NAME}"
ITERATION_PREFIX = "iteration"
"""Palace names the output folder of adaptive pass ``N`` ``iteration<N>`` (``iteration_number`` reads it)."""

ADAPTED_MESH_SUFFIXES = (".meshgz", ".mesh")
"""The suffixes of the adapted mesh Palace saves: the ``Model.Mesh`` stem plus ``.meshgz`` when it was built
with zlib, ``.mesh`` otherwise."""

SEALED_WHEN_PRESENT = (
    CONVERGENCE_PLAN,
    SURFACE_EPR_CORRECTION,
    REUSED_MESH_RECORD,
    SOURCE_INPUT_RECORD,
)
"""The inputs the handoff hashes after ``sealed_inputs`` when the run folder has them; a reader refuses one
that is present but not hashed."""


def sealed_inputs(mesh: str) -> tuple[str, ...]:
    """The inputs the handoff hashes, in the order it records them; the receipt and ``resolve`` check each.

    ``mesh`` is the run folder's mesh input, ``mesh_input`` of its reused-mesh record.
    """
    return (mesh, CONFIG, MESH_MANIFEST, INDEX_MAP)


MESH_INPUTS = (
    MESH,
    *(f"{Path(MESH).stem}{suffix}" for suffix in ADAPTED_MESH_SUFFIXES),
)
"""The names a mesh input can have: the mesh this run folder built, or an adapted mesh Palace saved."""


def mesh_input(reused_mesh: Mapping[str, Any] | None) -> str:
    """The mesh input of a run folder: ``MESH``, or the file its reused-mesh record names.

    ``reused_mesh`` is the folder's ``REUSED_MESH_RECORD``, None when it has none.  The run script names the mesh,
    so a record that names anything but one of ``MESH_INPUTS`` is refused.
    """
    if reused_mesh is None:
        return MESH
    mesh = reused_mesh.get("mesh")
    name = mesh.get("path") if isinstance(mesh, Mapping) else None
    if not isinstance(name, str) or name not in MESH_INPUTS:
        raise ValueError(
            refused(
                f"{REUSED_MESH_RECORD} mesh.path {name!r}",
                f"must name a mesh at the top of the run folder, one of {MESH_INPUTS}",
                WHERE_RUN_FOLDER,
            )
        )
    return name


def node_check_outputs(handoff_metadata: Any) -> tuple[str, ...]:
    """The node check's record among a run's outputs: ``NODE_CHECK_RECORD`` when the handoff's check is on.

    ``handoff_metadata`` is the run's handoff metadata.  The recorder lists the record with the other outputs and
    result reading requires it, so the record is bound by the size and SHA-256 every output has.  A handoff with
    the check off, or from before it, has none.
    """
    setting = (
        handoff_metadata.get("node_check")
        if isinstance(handoff_metadata, Mapping)
        else None
    )
    enabled = isinstance(setting, Mapping) and setting.get("enabled") is True
    return (NODE_CHECK_RECORD,) if enabled else ()


def route_provenance(route: str) -> str:
    """The provenance record of the mesh built on Surface-EPR representation ``route`` (``"A"`` or ``"B"``)."""
    return f"metadata/route_{route.lower()}_provenance.json"


def geometry_sidecar(route: str) -> str:
    """The geometry sidecar of representation ``route``, whose SHA-256 the mesh manifest records."""
    return f"{GEOMETRY_DIR}/semantic_geometry_route_{route.lower()}.sidecar.json"


def solver_log(job: str) -> str:
    """The solver log the run script writes for Slurm job ``job`` (``manual`` outside Slurm).

    The run script passes a shell or Slurm pattern as ``job`` (``*``, ``%j``, ``${SLURM_JOB_ID:-manual}``).
    """
    return f"{LOGS_DIR}/palace-{job}.log"


def script_name(profile: str) -> str:
    """The run script of handoff ``profile``: a shell script for ``direct-local``, a batch script for Slurm."""
    return DIRECT_LOCAL_SCRIPT if profile == "direct-local" else SLURM_SCRIPT


def table_name(family: str) -> str:
    """The file name of the CSV table Palace writes for output ``family``."""
    return f"{family}.csv"


def output_table(family: str, directory: str = OUTPUT_DIR) -> str:
    """The CSV table Palace writes for output ``family`` in ``directory``."""
    return f"{directory}/{table_name(family)}"


def iteration_number(directory_name: str) -> int | None:
    """The pass number of an ``iteration<N>`` output folder name, None for any other name."""
    number = directory_name.removeprefix(ITERATION_PREFIX)
    if directory_name.startswith(ITERATION_PREFIX) and number.isdigit():
        return int(number)
    return None


# ---- Schemas ------------------------------------------------------------------------------------------

CONFIG_SCHEMA = "6-0-0"
"""The Palace config schema ``config.json`` is written for, the one Palace 0.20.0 ships, recorded as
``palace_identity.config_schema``."""
_ADAPTED_MESH_SCHEMAS = ("1-7-0", CONFIG_SCHEMA)
"""The schemas whose ``SaveAdaptMesh`` SCGSim reads: that of Palace 0.18.1, for the runs SCGSim 5 prepared, and this."""
MANIFEST_SCHEMA_VERSION = 2
INDEX_MAP_SCHEMA_VERSION = 6
"""The ``schema_version`` of ``palace_index_map.json``.  6: the SA bands beside every lumped sheet, a port's or an
R, L and C's, are measured from the sheet's edges too, so a band row beside a port covers other faces than in 5,
with no change of field (#361).  5: the SA bands beside a junction are measured from the edges of its sheet too,
so a band row covers other faces than in 4, with no change of field (#359).  4: each
Surface-EPR row records ``sidewall_edge``, and a conductor's metal-air side walls are a row on a gap edge and a
row on none (#336)."""
RUN_RECORD_SCHEMA_VERSION = 1
"""The ``schema_version`` of the handoff metadata, run metadata, resource record and archive manifest."""
EPR_SELECTION_SCHEMA = "scgsim.palace.epr-selection.v1"
SURFACE_FILM_SCHEMA = "scgsim.palace.surface-film.v2"
RETURNED_RECEIPT_SCHEMA_VERSION = 2
RETURNED_RECEIPT_SCHEMA = (
    f"palace-returned-run-receipt.v{RETURNED_RECEIPT_SCHEMA_VERSION}"
)
"""The receipt the recorder writes; a receipt of an earlier version is refused, never read."""
RUNTIME_COMPATIBILITY_SCHEMA = "palace-runtime-compatibility.v1"
BUILD_INPUT_SCHEMA = "scgsim.palace.build-input.v1"
"""The schema of the mesh manifest's ``build_input``: the route, and the SHA-256 of the prepared stack and of the
Surface-EPR specs the geometry was built from.  A manifest written before SCGSim recorded it has none."""
REUSED_MESH_SCHEMA = "scgsim.palace.reused-mesh.v1"
"""The schema of ``REUSED_MESH_RECORD``."""
NODE_CHECK_SCHEMA = "scgsim.palace.node-check.v1"
"""The schema of ``NODE_CHECK_RECORD``."""
SOURCE_INPUT_SCHEMA = "scgsim.palace.source-input.v1"
"""The schema of ``SOURCE_INPUT_RECORD``."""


class SourceInput(TypedDict):
    """The input package a run folder was prepared from, as ``SOURCE_INPUT_RECORD`` holds it.

    ``input_id`` is the package's id and ``scgsim_version`` the SCGSim that wrote it.  The record names no time,
    computer or folder: it is hashed into the handoff id, and the same package prepared again with the same
    settings has the same id.
    """

    schema: str
    input_id: str
    scgsim_version: str


def collects_adapted_meshes(palace_identity: Any) -> bool:
    """Whether a run's outputs include the adapted meshes Palace saves, read from its handoff's identity.

    ``palace_identity`` is the ``palace_identity`` the handoff recorded; its ``config_schema`` names the
    config schema the run was written for.  The recorder lists adapted meshes and ``resolve`` requires
    them only for a run written for one of ``_ADAPTED_MESH_SCHEMAS``.
    """
    return (
        isinstance(palace_identity, dict)
        and palace_identity.get("config_schema") in _ADAPTED_MESH_SCHEMAS
    )


# ---- Refusals -----------------------------------------------------------------------------------------

WHERE_RUN_FOLDER = (
    "the run folder: write it again with mesh(), write_config() and prepare_handoff(), "
    "or fetch the returned run again"
)
"""Where a refused file of a run folder is set right: every file in it is written by one of those steps."""


def refused(subject: str, problem: str, where: str) -> str:
    """The refusal of ``problem`` on ``subject``, which is changed in ``where``.

    The sentence of ``scgsim.refusal.refused``, written again here because a run folder has no SCGSim.
    """
    return f"{subject}: {problem}. Change it in {where}."


# ---- The records the recorder writes -----------------------------------------------------------------

ReceiptStatus = Literal["completed", "failed", "diagnostic_unverified"]
"""``completed`` when the sealed inputs match, every required output is present and the solver ended in one
of the two ways a run completes (``COMPLETED_ENDINGS``); ``diagnostic_unverified`` for a receipt written after
the fact, which ``resolve`` never accepts."""

ExecutionStage = Literal["node_check", "config_compatibility", "solver"]
"""The stage of the run script a receipt is written after.  ``node_check`` and ``config_compatibility`` are the
checks before the solve, the node check (on a Slurm profile with the check on) and Palace's dry run of the
config; the script writes a receipt after one only when it failed, and the solver is not started.  ``solver`` is
the solve."""

RunEnding = Literal[
    "not_started",
    "solver_ended",
    "job_terminated",
    "stopped_at_convergence",
    "stop_escalated",
    "runner_terminated",
    "not_recorded",
]
"""How the solver of a run ended, as the receipt states it.

``not_started``: the run stopped before the solve (the node check or the config's dry run).  ``solver_ended``: the solver ended
without a stop from SCGSim, by itself or ended by something else; its exit code says which, and only exit
code 0 completes the run.  ``job_terminated``: Slurm told the whole job to end, at its time limit or because it
was cancelled, while the solver ran.  ``stopped_at_convergence``: the convergence runner stopped it with SIGTERM after a
pass at which the declared criteria had converged, and it ended within the runner's wait; this completes the
run whatever exit code the stop gave.  ``stop_escalated``: it did not end on that SIGTERM and the runner killed it.
``runner_terminated``: the runner itself was told to end (by the script, the scheduler or a person) and ended
the solver first, with SIGKILL when SIGTERM did not.  ``not_recorded``: a declared run whose runner left no
readable decision record.
"""
COMPLETED_ENDINGS: tuple[RunEnding, ...] = ("solver_ended", "stopped_at_convergence")
"""The endings a completed receipt can state."""
TOLD_TO_END: tuple[RunEnding, ...] = ("job_terminated", "runner_terminated")
"""The endings of a run that was told to end while the solver ran.  They do not say by what."""
NO_SLURM_JOB = "manual"
"""The job id in the receipt of a run outside a Slurm job."""


class FileRecord(TypedDict):
    """One run-folder file in a record: its path, and its size and SHA-256 when it is present."""

    path: str
    bytes: int | None
    sha256: str | None
    present: bool


class JobIdentity(TypedDict):
    """The Slurm job the run ran as; the run script passes ``manual`` outside Slurm."""

    job_id: str | None
    job_name: str | None


class _ReceiptFields(TypedDict):
    """The fields every returned-run receipt has, in the order the receipt writes them."""

    schema: str
    schema_version: int
    handoff_id: str
    route: str
    problem: str
    status: ReceiptStatus
    exit_code: int
    execution_stage: ExecutionStage
    solver_invoked: bool
    preflight_exit_code: int
    solver_exit_code: int | None
    tee_exit_code: int | None
    ending: RunEnding
    identity_verified: bool
    timestamp_utc: str
    job_identity: JobIdentity
    input_hashes: list[dict[str, Any]]
    changed_inputs: list[str]
    output_files: list[FileRecord]
    log: FileRecord
    convergence_decision: FileRecord | None
    solver_identity: dict[str, Any]


NodeCheckDecider = Literal["profile", "caller"]
"""Who turned the node check on or off: ``profile`` when ``prepare_handoff`` was given no ``node_check`` and the
profile's default holds, ``caller`` when it was given one."""


class NodeCheckSetting(TypedDict):
    """Whether the run script checks the nodes before the solve, who decided it, and the slowdown limit.

    The handoff metadata and its execution identity record it as ``node_check``.  ``slowdown_limit`` is None
    when the check is off.
    """

    enabled: bool
    decided_by: NodeCheckDecider
    slowdown_limit: float | None


EXPECTED_PALACE = "expected_palace"
"""The field that holds a ``PalacePin`` in the handoff metadata and its execution identity, and a
``PalacePinCheck`` in the runtime-compatibility record; absent when the handoff pins no Palace."""


class PalacePin(TypedDict):
    """The Palace a handoff may run, by content: the SHA-256 of the executable it names and of Palace's binary.

    The two are the same file, and the same value, for ``command_style`` ``binary``.
    """

    executable_sha256: str
    binary_sha256: str


class PalacePinCheck(TypedDict):
    """What the dry-run step found when the handoff pins its Palace, in ``RUNTIME_COMPATIBILITY``.

    An observed value is None when it could not be found, or was not looked for because the executable already
    differed.  ``problem`` says why the check refused the Palace, None when it matched.
    """

    expected: PalacePin
    observed: dict[str, str | None]
    matched: bool
    problem: str | None


class NodeCheckSummary(NodeCheckSetting):
    """The receipt's ``node_check``: the handoff's setting and, when the check is on, what it found.

    ``passed`` is whether ``NODE_CHECK_RECORD`` records a check that passed, and ``failing_hosts`` the hosts of
    the ranks it failed; ``record`` is that record's path.  The receipt binds the record among its
    ``output_files`` (``node_check_outputs``), as it binds every output, so a reader takes the check's findings
    from the verified record, not from this summary.  When the check is off, ``passed`` and ``record`` are None
    and ``failing_hosts`` is empty.
    """

    passed: bool | None
    failing_hosts: list[str]
    record: str | None


class ReturnedReceipt(_ReceiptFields, total=False):
    """The returned-run receipt; the fields at its end are written only when the handoff has them."""

    runtime_compatibility: dict[str, Any]
    route_a_thin_film: Any
    node_check: NodeCheckSummary


NodeCheckVerdict = Literal["passed", "failed"]


class NodeCheckRank(TypedDict):
    """One rank in the node-check record: where it ran, what it measured, and its verdict.

    ``rank`` is None when the launcher set no rank variable.  ``cores`` are the logical CPUs the rank may run on.
    ``cpu_s`` is the time of the single-core loop and ``memory_s`` of the memory copies; ``late_s`` is how long
    after the common start time the rank began.  ``reference_cpu_s`` and ``reference_memory_s`` are the times the
    rank was held against: it failed when it took more than ``slowdown_limit`` times one of them.  The records of
    SCGSim 4.2.0 and 4.2.1 do not have these two, and held every rank against the medians.  ``reasons`` say why a
    failed rank failed.
    """

    rank: int | None
    host: str
    cores: list[int]
    cpu_s: float
    memory_s: float
    reference_cpu_s: float
    reference_memory_s: float
    late_s: float
    verdict: NodeCheckVerdict
    reasons: list[str]


class NodeCheckRecord(TypedDict):
    """The node-check record ``NODE_CHECK_RECORD``: the check's settings, the medians, every rank and the verdict.

    ``work`` is what each rank measured (the loop's iterations, the copied MiB and the copies, the seconds of
    each phase's slot).  ``problems`` are the reasons the check failed that belong to no one rank (a rank that
    did not report).  ``failing_hosts`` are the hosts of the ranks that failed.
    """

    schema: str
    verdict: NodeCheckVerdict
    expected_ranks: int
    cores_per_rank: int
    slowdown_limit: float
    launch_exit_code: int
    work: dict[str, int | float]
    median_cpu_s: float | None
    median_memory_s: float | None
    problems: list[str]
    failing_hosts: list[str]
    ranks: list[NodeCheckRank]
    timestamp_utc: str


class ObservedIdentity(TypedDict):
    """The Palace the dry run met, as ``verify-config`` records it: observed, never required.

    ``runtime_binary_*`` is the configured executable when it is Palace's binary (``command_style``
    ``binary``).  ``executable_sha256`` is the SHA-256 of the executable as given, binary or wrapper.  For a
    wrapper, ``announced_binary_*`` is the binary it announced it ran for ``--version``: Palace's wrapper prints
    ``>> <binary> --version`` before it runs it, so the binary is the wrapper's own statement, not observed from
    a process; a wrapper that announces no single existing binary leaves both null.  The three are absent from a
    record written before SCGSim recorded them, and a reader takes an absent one as null.
    """

    native_git_tag: str | None
    supported_upstream_release: str | None
    native_schema_version: str | None
    version_probe_exit_code: int | None
    runtime_binary_identity: str | None
    runtime_binary_sha256: str | None
    executable_sha256: str | None
    announced_binary_identity: str | None
    announced_binary_sha256: str | None


# ---- Problems -----------------------------------------------------------------------------------------


ProblemName = Literal["Electrostatic", "Eigenmode", "Driven"]
"""The ``Problem.Type`` of each Palace problem SCGSim writes, the names of ``PROBLEMS``."""


@dataclass(frozen=True)
class PortTable:
    """A table Palace writes from a run's lumped ports, and which ports have a column in it.

    Palace decides each port table by the ports' circuits, not by whether ports exist
    (``palace/models/postoperatorcsv.cpp``: ``InitializePortVI``, ``InitializeEigPortEPR``,
    ``InitializeEigPortQ``): every lumped port has a column in ``port-I`` and ``port-V``, only a port with a
    nonzero ``L`` in ``port-EPR`` (its inductive participation), and only one with a nonzero ``R`` in
    ``port-Q`` (its coupling Q).  A table is written when at least one port has a column, and each column is
    headed by the port's ``Index``.  So a run whose ports are all 50 ohm loads has a ``port-Q`` and no
    ``port-EPR``.  ``circuit_key`` is that key, or None for a table every port is in.  SCGSim writes a
    circuit as ``R``, ``L`` and ``C``; a key a row does not give, Palace reads as zero.
    """

    family: str
    circuit_key: Literal["R", "L"] | None = None

    def has_column(self, port: Mapping[str, Any]) -> bool:
        """Whether lumped port ``port`` (a ``Boundaries.LumpedPort`` row) has a column in this table."""
        if self.circuit_key is None:
            return True
        value = port.get(self.circuit_key, 0.0)
        # Palace's test, abs(value) > 0, which a NaN fails as it does there.
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and abs(value) > 0
        )


@dataclass(frozen=True)
class PalaceProblem:
    """What differs between the Palace problems SCGSim writes: one record per problem, read by every stage.

    ``name`` is the problem's ``Problem.Type`` and the key of its ``Solver`` block in ``config.json``.
    ``output_families`` are the tables Palace can write for it, in the order the recorder lists them;
    ``port_tables`` say which tables the lumped ports decide (``PortTable``). The config writes ``surface-Q``
    when it has Surface-EPR rows. ``excitation`` names the ``Boundaries`` block whose rows drive the problem
    and ``excitation_section`` names its index-map section. ``series`` describes one row of a table: a mode,
    a terminal excitation or a frequency. ``series_index`` is the first column of those tables.
    ``primary_table`` holds the problem's physics, ``snapshot_tables`` the files that make one result
    snapshot complete, and ``fem_space`` the finite-element space of its unknowns.  ``optional_families`` are
    tables a Palace build may write beyond those, which no release does yet: the receipt records each only
    when the file is there, and result reading reads it only when the receipt records it.
    """

    name: ProblemName
    output_families: tuple[str, ...]
    port_tables: tuple[PortTable, ...]
    excitation: str
    excitation_section: str
    series: Literal["mode", "excitation", "frequency"]
    series_index: Literal["m", "i", "f (GHz)"]
    primary_table: str
    snapshot_tables: tuple[str, ...]
    fem_space: Literal["ND", "H1"]
    optional_families: tuple[str, ...] = ()

    @property
    def solves_modes(self) -> bool:
        """Whether each table row is a mode (Eigenmode) rather than an excitation (Electrostatic).

        Only the readers of Electrostatic and Eigenmode runs ask it; they refuse a Driven run first.
        """
        return self.series == "mode"

    def port_columns(
        self, family: str, lumped_ports: Sequence[Mapping[str, Any]]
    ) -> tuple[int, ...]:
        """The ``Index`` of each of ``lumped_ports`` with a column in port table ``family``, in Palace's order."""
        (table,) = (table for table in self.port_tables if table.family == family)
        return tuple(
            sorted(port["Index"] for port in lumped_ports if table.has_column(port))
        )

    def written_families(
        self, *, lumped_ports: Sequence[Mapping[str, Any]], surfaces: bool
    ) -> tuple[str, ...]:
        """The output families Palace writes for a config with these ``LumpedPort`` rows, with or without Surface-EPR rows."""
        unwritten = {
            table.family
            for table in self.port_tables
            if not any(table.has_column(port) for port in lumped_ports)
        }
        return tuple(
            family
            for family in self.output_families
            if family not in unwritten and (surfaces or family != "surface-Q")
        )


ELECTROSTATIC = PalaceProblem(
    name="Electrostatic",
    output_families=(
        "terminal-C",
        "terminal-Cm",
        "terminal-Cinv",
        "terminal-V",
        "domain-E",
        "surface-Q",
        "error-indicators",
    ),
    port_tables=(),
    excitation="Terminal",
    excitation_section="Boundaries.Terminal",
    series="excitation",
    series_index="i",
    primary_table="terminal-C",
    snapshot_tables=("terminal-C", "surface-Q", "error-indicators"),
    fem_space="H1",
    # The participation-weighted capacitance matrices of the domain energy and Surface-EPR rows, which a Palace
    # with upstream pull request 1123 writes when those rows are configured; Palace up to 0.20.0 writes neither.
    optional_families=("domain-Cp", "surface-Cp"),
)
EIGENMODE = PalaceProblem(
    name="Eigenmode",
    output_families=(
        "eig",
        "port-EPR",
        "port-Q",
        "port-I",
        "port-V",
        "domain-E",
        "surface-Q",
        "error-indicators",
    ),
    port_tables=(
        PortTable("port-EPR", "L"),
        PortTable("port-Q", "R"),
        PortTable("port-I"),
        PortTable("port-V"),
    ),
    excitation="LumpedPort",
    excitation_section="Boundaries.LumpedPort",
    series="mode",
    series_index="m",
    primary_table="eig",
    snapshot_tables=("eig", "port-EPR", "port-Q", "surface-Q", "error-indicators"),
    fem_space="ND",
)
PORT_S_MAGNITUDE_COLUMN = "|S[{o}][{e}]| (dB)"
"""Palace Driven port-S column template for the magnitude of output o under excitation e."""
PORT_S_PHASE_COLUMN = "arg(S[{o}][{e}]) (deg.)"
"""Palace Driven port-S column template for the phase of output o under excitation e."""
PORT_S_ZERO_MAGNITUDE = "-inf"
"""How Palace prints |S| in dB of an amplitude of exactly zero, an output the excitation does not reach.

It writes 20 log10 |S| (``Measurement::Magnitude``) with fmt's ``{:+.12e}`` (``Column::format_row``), which
prints negative infinity as ``-inf``.  No other text is that value: a magnitude of ``-Inf`` or ``-infinity``
is not Palace's.
"""

# Driven solves the field at each frequency of the sweep with one lumped port excited at a time; ``port-S``
# holds the S-matrix, one column pair per (port, excitation).
DRIVEN = PalaceProblem(
    name="Driven",
    output_families=(
        "port-S",
        "port-I",
        "port-V",
        "domain-E",
        "surface-Q",
        "error-indicators",
    ),
    port_tables=(PortTable("port-S"), PortTable("port-I"), PortTable("port-V")),
    excitation="LumpedPort",
    excitation_section="Boundaries.LumpedPort",
    series="frequency",
    series_index="f (GHz)",
    primary_table="port-S",
    snapshot_tables=("port-S", "surface-Q", "error-indicators"),
    fem_space="ND",
)
PROBLEMS = {problem.name: problem for problem in (ELECTROSTATIC, EIGENMODE, DRIVEN)}


def palace_problem(name: Any) -> PalaceProblem:
    """The problem record of ``name``; a name SCGSim does not write is refused with the names it does."""
    problem = PROBLEMS.get(name) if isinstance(name, str) else None
    if problem is None:
        raise ValueError(
            refused(
                f"Palace problem {name!r}",
                f"is not one SCGSim writes; expected one of {tuple(PROBLEMS)}",
                "the problem passed to prepare_handoff, or the run folder's handoff metadata",
            )
        )
    return problem


# ---- The handoff id -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class HandoffIdentity:
    """The identities a handoff id is the hash of; the handoff writes the id and ``resolve`` checks it.

    ``hashes`` are the sealed inputs' path, size and SHA-256 records; ``route_a_thin_film`` is None on
    Route B and then left out of the hashed record.
    """

    profile: str
    route: str
    problem: str
    source_revisions: Any
    palace_identity: Any
    hashes: list[Any]
    execution_identity: Any
    route_a_thin_film: Any = None

    def digest(self) -> str:
        """The handoff id: the canonical SHA-256 of these identities."""
        return canonical_sha256(
            {
                "route": self.route,
                "problem": self.problem,
                "profile": self.profile,
                "source_revisions": self.source_revisions,
                "palace_identity": self.palace_identity,
                "hashes": self.hashes,
                "execution_identity": self.execution_identity,
                **(
                    {"route_a_thin_film": self.route_a_thin_film}
                    if self.route_a_thin_film is not None
                    else {}
                ),
            }
        )


def canonical_json(payload: Any) -> bytes:
    """``payload`` as compact JSON with sorted keys, in ASCII."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")


def canonical_sha256(payload: Any) -> str:
    """The SHA-256 of ``payload`` as compact JSON with sorted keys."""
    return hashlib.sha256(canonical_json(payload)).hexdigest()


# ---- Reading and writing run-folder files ------------------------------------------------------------


def sha256(path: Path) -> str:
    """The SHA-256 of the bytes of the file at ``path``, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record_for_path(root: Path, relative_path: str) -> FileRecord:
    """The record of run-folder file ``relative_path``: its size and SHA-256, or that it is not present.

    Both are of one reading, because a Palace whose launcher has ended may still write or move the file.
    """
    path = confined_path(root, relative_path)
    digest, size = hashlib.sha256(), 0
    try:
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
                size += len(chunk)
    except FileNotFoundError:
        return {"path": relative_path, "bytes": None, "sha256": None, "present": False}
    return {
        "path": relative_path,
        "bytes": size,
        "sha256": digest.hexdigest(),
        "present": True,
    }


def log_of_the_run(content: bytes) -> str:
    """The part of a solver log the last run of the folder wrote: what follows its start line (``RUN_START_LINE``).

    A job that Slurm starts again goes on in the log of its earlier run, which has passes and an end of its own.  A log
    without the line is returned whole: a ``direct-local`` run starts a new log, and SCGSim 4.5 or earlier wrote none.
    A run can be killed in the middle of a character, which is then replaced.
    """
    text = content.decode("utf-8", errors="replace")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    _before, _line, last = f"\n{text}".rpartition(f"\n{RUN_START_LINE}\n")
    return last


def palace_output(text: str) -> str:
    """What Palace printed in the ``text`` of a log (``log_of_the_run``).

    The messages about the job are left out, and so is what a launcher puts before each line of a rank, as
    ``srun --label`` does: whatever stands before the lines that Palace starts in the first column.  What ended the job
    is looked for in the log itself, never here.
    """
    before = {
        text[text.rfind("\n", 0, line.start()) + 1 : line.start()]
        for line in _PALACE_LINE_STARTS.finditer(text)
    }
    labels = {start for start in before if not _JOB_MESSAGE.search(start)}
    label = "|".join(re.escape(item) for item in sorted(labels, key=len, reverse=True))
    # Slurm writes a message and its line break in one piece.  Should the break be missing, the message ends where a
    # line of Palace's begins.
    palace_line = rf"(?:{label})?(?:{_PALACE_LINE_STARTS.pattern}|Total |\n)"
    message = (
        rf"{_SLURM_MESSAGE}(?:error: \*\*\* .*?\*\*\*\n?|.*?(?:\n|(?={palace_line})))"
        rf"|{_FORWARDED_SIGNAL}\n?"
    )
    printed: list[str] = []
    end = 0
    for found in re.finditer(message, text):
        kept = text[end : found.start()]
        start = kept[kept.rfind("\n") + 1 :]
        printed.append(
            kept.removesuffix(start) if _begins_a_label(start, labels) else kept
        )
        end = found.end()
    printed.append(text[end:])
    return re.sub(f"^(?:{label})", "", "".join(printed), flags=re.MULTILINE)


def _begins_a_label(start: str, labels: set[str]) -> bool:
    """Whether what stands before a message on its line is there because a launcher puts ``labels`` before Palace's lines.

    Palace prints from one rank, and slurmstepd can write through another, on each node of the job: the number differs
    then, which ``srun`` pads with spaces, and so does the stream, which Open MPI names.  When one launcher starts
    another and both put something before a line, a message of the inner one, or of Slurm about it, has only the first
    part: Palace is the innermost.
    """
    return any(_of_any_rank(label).startswith(_of_any_rank(start)) for label in labels)


def _of_any_rank(label: str) -> str:
    return re.sub(r" *\d+", "0", label).replace("stderr", "stdout")


def palace_finished(log: bytes) -> bool:
    """Whether the ``log`` of a run says that its Palace solved every pass it was going to solve.

    Palace writes this line once, after its last solve and that solve's files, for every problem and also
    without refinement.  An exit code of 0 does not say it: a launcher can exit with 0 when it is told to end.  Nor do
    the tables: with ``SaveAdaptIterations`` false each solve writes over those of the one before.
    """
    return _PALACE_CLOSING_LINE.search(palace_output(log_of_the_run(log))) is not None


def palace_wrote_everything(log: bytes) -> bool:
    """Whether the ``log`` of a run says that its Palace has written its last file.

    After its closing line (``palace_finished``) Palace prints what the run took, writes that into the last
    solve's ``palace.json``, and then prints the empty line that follows the table of the peak memory
    (``palace/driver.cpp``).  A run that was told to end can end between the two.
    """
    return _has_last_lines(log_of_the_run(log))


def _has_last_lines(text: str) -> bool:
    return _PALACE_LAST_LINES.search(palace_output(text)) is not None


class WrittenPass(NamedTuple):
    """A pass that Palace had written whole: its number, and how many elements its mesh has, None when it is not said."""

    number: int
    mesh_elements: int | None


def last_written_pass(log: bytes) -> WrittenPass | None:
    """The last pass that the ``log`` of a run says Palace had written before it refined the mesh again.

    Palace writes the tables of a pass and then what it took into ``palace.json``.  Then it prints this line, and only
    after that it begins to move the pass into ``iteration<k>/`` (``SolveEstimateMarkRefine`` in
    ``palace/drivers/basesolver.cpp``).  So the line is there for a pass only when ``palace.json`` has its own costs.
    The number of the pass is in ``palace.json`` before the line up to 0.18.1, and from 0.20.0 only once it was moved.
    """
    printed = palace_output(log_of_the_run(log))
    written = [*_WRITTEN_PASS.finditer(printed)]
    if not written:
        return None
    # The mesh of the next pass is printed after this line, so that of this pass is the last one before it.
    elements = _MESH_ELEMENTS.findall(printed, 0, written[-1].start())
    return WrittenPass(int(written[-1][1]), int(elements[-1]) if elements else None)


# What slurmstepd writes to a job's log about the job, as Slurm 18.08 to 25.05 word it (``slurmstepd/req.c`` and
# ``step_terminate_monitor.c``).  Of one start of a job it says once why it ends it, before it signals it; after that it
# can only say that the processes of the job did not end in time.  Each sentence ends its line.
_AT = r"AT \d{4}-\d\d-\d\dT\d\d:\d\d:\d\d"
_NAMES_A_JOB = re.compile(r"\*\*\* JOB (?=\d)")
_JOB_ENDED = re.compile(r"\*\*\* JOB (?P<job>\d+) ON [^\s*]+ CANCELLED AT ")
_SENTENCE = re.compile(
    r"\*\*\* JOB (?P<job>\d+) (?:"
    rf"ON [^\s*]+ CANCELLED {_AT}(?:"
    r"(?P<time_limit> DUE TO TIME LIMIT)|(?P<cancelled>"
    r"| DUE to SIGNAL (?:Terminated|Killed)| DUE TO (?:PREEMPTION|JOB REQUEUE"
    r"|NODE FAILURE, SEE SLURMCTLD LOG FOR DETAILS))| DUE TO TASK FAILURE)"
    r"|ON [^\s*]+ FAILED \(non-zero exit code or other failure mode\)"
    rf"|ON [^\s*]+ UNCORRECTABLE MEMORY ERROR {_AT}"
    rf"|(?P<not_why>STEPD TERMINATED ON [^\s*]+ {_AT}"
    r" DUE TO JOB NOT (?:ENDING WITH SIGNALS|RUNNING))) \*\*\*$",
    re.MULTILINE,
)
"""One of these sentences, whole.  Slurm before 25.05 gives no reason for a job that is cancelled."""


def slurm_ended_job(log: bytes, job_id: object) -> bool:
    """Whether the ``log`` of a run says that Slurm ended its job ``job_id``.

    What it says of another job, which a launcher can bring into the log, does not count, nor of a step.
    """
    return _end_of_job(log_of_the_run(log), job_id) is not None


def slurm_ended_solve(log: bytes, job_id: object) -> bool:
    """Whether the ``log`` of a run says that Slurm ended its job before Palace had written its last file.

    A job can also reach its time limit after that, while the end of its run is recorded.
    """
    text = log_of_the_run(log)
    end = _end_of_job(text, job_id)
    return end is not None and not _has_last_lines(text[: end.start()])


def _end_of_job(text: str, job_id: object) -> re.Match[str] | None:
    """The first message in ``text`` that Slurm ended the job, also when its reason was cut off; None without one."""
    ends = _JOB_ENDED.finditer(text)
    return next((found for found in ends if found["job"] == job_id), None)


def why_slurm_ended_job(
    log: bytes, job_id: object
) -> Literal["time_limit", "cancelled"] | None:
    """What the ``log`` of a run says that Slurm ended its job ``job_id`` for; None when it does not say so.

    The last message about the job counts: the log of a run of SCGSim 4.5 or earlier does not say where a job was
    started again.  A message that names a job and is not one of Slurm's sentences was cut off or joined with the next,
    so it can be about any job.  After it no earlier reason is given.
    """
    text = log_of_the_run(log)
    last: re.Match[str] | None = None
    for message in _NAMES_A_JOB.finditer(text):
        sentence = _SENTENCE.match(text, message.start())
        if sentence is None or (sentence["job"] == job_id and not sentence["not_why"]):
            last = sentence
    if last is None:
        return None
    if last["time_limit"]:
        return "time_limit"
    return None if last["cancelled"] is None else "cancelled"


def read_json(path: Path) -> dict[str, Any]:
    """The JSON object in the file at ``path``; a file holding any other JSON value is refused."""
    parsed = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise TypeError(
            refused(str(path), "must contain a JSON object", WHERE_RUN_FOLDER)
        )
    return parsed


def json_text(payload: Any) -> str:
    """The text of a run-folder JSON record: two-space indentation and a final newline."""
    return json.dumps(payload, indent=2) + "\n"


def write_json(path: Path, payload: Any) -> None:
    """Write ``payload`` as a run-folder JSON record at ``path``, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json_text(payload), encoding="utf-8")


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write a run-folder JSON record through a temporary file beside it, so a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(json_text(payload))
        temporary = Path(handle.name)
    os.replace(temporary, path)


def utc_timestamp() -> str:
    """The time now in UTC as the run folder's records write it, ``2026-11-14T08:00:00.123456Z``."""
    return datetime.now(tz=timezone.utc).isoformat().replace("+00:00", "Z")


def confined_path(root: Path, relative: str) -> Path:
    """Resolve ``relative`` beneath run folder ``root``; an absolute path or one that escapes it is refused."""
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError(
            refused(
                f"run-folder path {relative!r}",
                f"must be a non-empty path relative to the run folder {root}",
                WHERE_RUN_FOLDER,
            )
        )
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root.resolve()):
        raise ValueError(
            refused(
                f"run-folder path {relative!r}",
                f"escapes the run folder {root}",
                WHERE_RUN_FOLDER,
            )
        )
    return candidate
