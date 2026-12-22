"""Write the input package of a meshed and configured run folder, and check it as its reader will."""

from __future__ import annotations

import tempfile
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    CONFIG_SCHEMA,
    CONVERGENCE_PLAN,
    MESH_MANIFEST,
    REUSED_MESH_RECORD,
    ProblemName,
    canonical_json,
    mesh_input,
    read_json,
    sha256,
)
from scgsim.refusal import Declared

from .archive import write_archive
from .check import checked_package
from .contents import (
    PACKAGE_SCHEMA,
    PackagedFile,
    PackageRecord,
    optional_files,
    package_id,
    required_files,
)
from .mesh_file import mesh_contents
from .package import InputPackage
from .problems import InputPackageError, Problems
from .publish import is_taken, publish
from .summary import convergence_summary, declared_convergence, package_size


def write_input_package(
    run_dir: Path, archive: str | Path, *, problem: ProblemName
) -> InputPackage:
    """Write the input package of the run folder ``run_dir`` of ``problem`` to the new file ``archive``.

    The finished package passes the check its reader makes before it gets its name, so a file that is there is
    one ``check_input_package`` takes.  Getting its name is the last step that can fail.

    Raises:
        FileExistsError: ``archive`` is there already.
        InputPackageError: the simulation has something a package cannot carry; nothing is written.
        FileNotFoundError: a file of the run folder is gone, or the folder ``archive`` goes in is not there.
    """
    given = Path(archive).expanduser()
    if is_taken(given):
        raise FileExistsError(_in_the_way(given))
    target = given.resolve()
    try:
        with tempfile.TemporaryDirectory(
            prefix=f".{target.name}.", dir=target.parent, ignore_cleanup_errors=True
        ) as temporary:
            staged = Path(temporary) / target.name
            record, files = _package_files(run_dir, problem)
            write_archive(staged, canonical_json(record), files)
            package = checked_package(staged, package_id(record), Problems())
            publish(staged, target)
    except InputPackageError as error:
        error.add_note(
            "sim.write_input_package() wrote nothing: an input package cannot carry what this simulation "
            "wrote. sim.prepare_handoff() does not have this limit."
        )
        raise
    except FileExistsError as error:
        raise FileExistsError(_in_the_way(target)) from error
    return replace(package, archive=target)


def _in_the_way(target: Path) -> str:
    return Declared(
        f"input package {target}", "the call to write_input_package"
    ).refusal("a file is there already and is not replaced")


def _package_files(
    run_dir: Path, problem: ProblemName
) -> tuple[PackageRecord, dict[str, Path]]:
    """The record of the package, and where each file it lists is in the run folder.

    Raises:
        InputPackageError: the mesh or the declared convergence cannot be summarized.
    """
    problems = Problems()
    route = read_json(run_dir / MESH_MANIFEST)["route"]
    optional = {path for path in optional_files(problem) if (run_dir / path).is_file()}
    read = {CONFIG, *(optional & {CONVERGENCE_PLAN, REUSED_MESH_RECORD})}
    records = {path: read_json(run_dir / path) for path in read}
    mesh = mesh_input(records.get(REUSED_MESH_RECORD))
    with (run_dir / mesh).open("rb") as handle:
        try:
            contents = mesh_contents(mesh, iter(lambda: handle.read(1 << 20), b""))
        except ValueError as error:
            problems.stop(mesh, "not_a_mesh", str(error))
    convergence = None
    with problems.noted(CONVERGENCE_PLAN):
        convergence = convergence_summary(declared_convergence(records))
    problems.refuse_any()
    files = {
        path: run_dir / path
        for path in sorted({mesh, *required_files(problem, route), *optional})
    }
    record = PackageRecord(
        schema=PACKAGE_SCHEMA,
        problem=problem,
        route=route,
        scgsim_version=version("scgsim"),
        config_schema=CONFIG_SCHEMA,
        size=asdict(
            package_size(records[CONFIG], files[mesh].stat().st_size, contents)
        ),
        convergence=convergence,
        files=[
            PackagedFile(path=name, bytes=path.stat().st_size, sha256=sha256(path))
            for name, path in files.items()
        ],
    )
    return record, files


__all__ = ["write_input_package"]
