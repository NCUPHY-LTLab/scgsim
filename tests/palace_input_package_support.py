"""Input packages for the package tests: written by a simulation, and altered as someone who sends one could.

``repacked`` writes changed files as a package whose record lists them as they are, so that only a check of the
content can refuse it; ``tarred`` writes any archive entries at all.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import resource
import tarfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pytest
from palace_convergence_support import driven, eigenmode, electrostatic

from scgsim.contracts.palace_run_folder import CONFIG, MESH_INPUTS, canonical_json
from scgsim.palace import (
    Capacitance,
    InputPackage,
    InputPackageError,
    check_input_package,
)
from scgsim.palace.input_package.archive import GZIP_HEADER
from scgsim.palace.input_package.mesh_file import mesh_contents
from scgsim.palace.input_package.summary import (
    convergence_summary,
    declared_convergence,
    package_size,
)

RECORD = "input_package.json"
PROBLEMS = ("Electrostatic", "Eigenmode", "Driven")
SETTINGS: dict[str, Any] = {
    "profile": "direct-local",
    "executable": "palace",
    "resources": {"processes": 2},
}
"""The settings of a handoff on this computer."""
Files = dict[str, bytes]


@dataclass(frozen=True)
class Packed:
    """A package's file and the input id it was given with."""

    archive: Path
    input_id: str

    def check(self, **options: Any) -> InputPackage:
        """The package, checked against its id."""
        return check_input_package(
            self.archive, expected_input_id=self.input_id, **options
        )

    def refusal(self, **options: Any) -> InputPackageError:
        """The error the check refuses the package with."""
        with pytest.raises(InputPackageError) as refusal:
            self.check(**options)
        return refusal.value

    def problems(self) -> list[tuple[str, str]]:
        """The path and code of each problem the check finds."""
        return [(item["path"], item["code"]) for item in self.refusal().problems]


@contextmanager
def little_memory() -> Iterator[None]:
    """2 GiB more than now: code that lists a count some file only states fails here, and does not fill the computer."""
    pages = int(Path("/proc/self/statm").read_text().split()[0])
    now = pages * resource.getpagesize()
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (now + (2 << 30), hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_AS, (soft, hard))


def simulation(problem: str, directory: Path):
    """A small simulation of ``problem`` with its config; the Electrostatic one declares a convergence."""
    if problem == "Electrostatic":
        sim = electrostatic(directory)
        sim.set_numerical(amr_max_passes=3)
        sim.set_convergence(
            Capacitance.diagonal().within(percent=1), minimum_converged_passes=2
        )
    else:
        sim = (eigenmode if problem == "Eigenmode" else driven)(directory)
        sim.set_numerical(amr_max_passes=0)
    sim.write_config()
    return sim


def packed(sim, archive: Path) -> Packed:
    """The package ``sim`` writes to ``archive``."""
    return Packed(archive, sim.write_input_package(archive).input_id)


def files_of(package: Packed) -> Files:
    """The files of the package, its record first."""
    with tarfile.open(package.archive, "r:gz") as archive:
        return {member.name: archive.extractfile(member).read() for member in archive}


def repacked(
    package: Packed, directory: Path, change: Callable[[Files], object]
) -> Packed:
    """``package`` with its files changed by ``change`` and a record that lists them as they are now.

    When ``change`` changes the record itself, the record stays as ``change`` left it.
    """
    files = files_of(package)
    before = files[RECORD]
    change(files)
    if files.get(RECORD) == before:
        record = json.loads(before)
        record["files"] = listed(files)
        files[RECORD] = canonical_json(record)
    archive = directory / "changed.tar.gz"
    tarred(archive, files)
    return Packed(archive, input_id_of(files))


def state_contents(files: Files) -> None:
    """Write the record of ``files`` that is correct for them: the list, and the summary of the calculation."""
    records = {
        path: json.loads(data) for path, data in files.items() if path.endswith(".json")
    }
    (mesh,) = files.keys() & set(MESH_INPUTS)
    contents = mesh_contents(mesh, iter([files[mesh]]))
    size = package_size(records[CONFIG], len(files[mesh]), contents)
    files[RECORD] = canonical_json(
        {
            **records[RECORD],
            "files": listed(files),
            "size": asdict(size),
            "convergence": convergence_summary(declared_convergence(records)),
        }
    )


def listed(files: Mapping[str, bytes]) -> list[dict[str, Any]]:
    """The list of ``files`` a record of them holds."""
    return [
        {
            "path": path,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        for path, data in sorted(files.items())
        if path != RECORD
    ]


def input_id_of(files: Mapping[str, bytes]) -> str:
    """The input id of ``files``: the SHA-256 of their record's bytes."""
    return hashlib.sha256(files[RECORD]).hexdigest()


def tarred(
    archive: Path, files: Mapping[str, bytes], extra: Iterable[tarfile.TarInfo] = ()
) -> None:
    """Write ``files``, as SCGSim writes them, the record first, and then the ``extra`` entries."""
    entries = []
    for path, data in sorted(files.items(), key=lambda file: (file[0] != RECORD, file)):
        entry = tarfile.TarInfo(path)
        entry.size = len(data)
        entries.append((entry, data))
    entries += [(entry, bytes(entry.size)) for entry in extra]
    text = io.BytesIO()
    with tarfile.open(fileobj=text, mode="w", format=tarfile.GNU_FORMAT) as target:
        for entry, data in entries:
            target.addfile(entry, io.BytesIO(data))
        end = target.offset
    # Two empty blocks end the archive; tarfile writes more of them.
    archive.write_bytes(gzipped(text.getvalue()[:end] + bytes(1024)))


def gzipped(content: bytes) -> bytes:
    """``content`` as a gzip file with the header SCGSim writes, so that only the content can be refused."""
    return GZIP_HEADER + gzip.compress(content, mtime=0)[len(GZIP_HEADER) :]


def change_json(path: str, change: Callable[[Any], object]) -> Callable[[Files], None]:
    """The ``change`` of ``repacked`` that applies ``change`` to the JSON record at ``path``."""

    def changed(files: Files) -> None:
        record = json.loads(files[path])
        change(record)
        files[path] = canonical_json(record)

    return changed


def drop(path: str):
    """The change that removes ``path``."""
    return lambda files: files.pop(path)


def put(path: str, data: bytes = b"{}"):
    """The change that adds or replaces ``path``."""
    return lambda files: files.update({path: data})
