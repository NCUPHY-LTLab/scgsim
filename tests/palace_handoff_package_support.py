"""Handoff packages for the package tests: two that released SCGSim versions prepared, and altered copies of one.

``fixtures/palace_handoff_packages/<version>/`` holds the archive and the resource record that the released
SCGSim ``4.1.0`` and ``4.2.0`` wrote for a small two-pad Electrostatic model (Route B, a real Gmsh mesh of 358
nodes), 4.2.0's with a declared convergence.  Both files were renamed, as a platform that stores them may.

``altered`` writes a copy of a package with files changed; with ``reseal`` every hash, the handoff id, the
archive manifest and the resource record are computed again, as someone who builds a package by hand could, so
that only a check of the content itself can refuse it.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_run_folder import (
    ARCHIVE_MANIFEST,
    HANDOFF_METADATA,
    RESOURCE_RECORD,
    RUN_METADATA,
    HandoffIdentity,
)
from scgsim.palace import HandoffPackage, check_handoff_package

_FIXTURES = Path(__file__).parent / "fixtures" / "palace_handoff_packages"


@dataclass(frozen=True)
class PackedHandoff:
    """The two files of a handoff package and its handoff id."""

    archive: Path
    record: Path
    handoff_id: str

    def check(self) -> HandoffPackage:
        """The package, checked against its own handoff id."""
        return check_handoff_package(
            self.archive, self.record, expected_handoff_id=self.handoff_id
        )


def released(version: str) -> PackedHandoff:
    """The package the released SCGSim ``version`` prepared."""
    folder = _FIXTURES / version
    record = folder / "resource_record.json"
    return PackedHandoff(
        folder / "package.tar.gz", record, json.loads(record.read_text())["handoff_id"]
    )


def packed(plan) -> PackedHandoff:
    """The package of a handoff this test prepared."""
    return PackedHandoff(plan.archive_path, plan.resource_record_path, plan.handoff_id)


def files_of(package: PackedHandoff) -> dict[str, bytes]:
    """The files of the package's archive by run-folder path."""
    with tarfile.open(package.archive, "r:gz") as archive:
        return {
            member.name.split("/", 1)[1]: archive.extractfile(member).read()
            for member in archive
            if member.isfile()
        }


def altered(
    package: PackedHandoff,
    directory: Path,
    change: Callable[[dict[str, bytes]], None],
    *,
    reseal: bool = False,
) -> PackedHandoff:
    """A copy of ``package`` in ``directory`` whose files ``change`` changed.

    The resource record always names the new archive's SHA-256.  With ``reseal`` the handoff metadata, the run
    metadata and the archive manifest describe the changed files too, and the handoff id is the hash of them.
    """
    files = files_of(package)
    record = json.loads(package.record.read_text())
    change(files)
    if reseal:
        record.update(_resealed(files))
    archive = directory / "altered.tar.gz"
    write_archive(archive, _folder(record), files)
    record["archive"]["sha256"] = _sha256(archive.read_bytes())
    record_path = directory / "altered.json"
    record_path.write_text(json.dumps(record))
    return PackedHandoff(archive, record_path, record["handoff_id"])


def change_json(path: str, change: Callable[[dict[str, Any]], object]):
    """The ``change`` of ``altered`` that applies ``change`` to the JSON record at ``path``."""

    def changed(files: dict[str, bytes]) -> None:
        record = json.loads(files[path])
        change(record)
        files[path] = json.dumps(record).encode()

    return changed


def write_archive(
    archive: Path,
    folder: str,
    files: Mapping[str, bytes],
    extra: tuple[tarfile.TarInfo, ...] = (),
) -> None:
    """Write ``files`` and their folders below ``folder`` into ``archive``, and the ``extra`` members after them."""
    with tarfile.open(archive, "w:gz") as target:
        for path in sorted({*files, *_folders(files)}):
            member = tarfile.TarInfo(f"{folder}/{path}")
            if path in files:
                member.size = len(files[path])
                target.addfile(member, io.BytesIO(files[path]))
            else:
                member.type = tarfile.DIRTYPE
                target.addfile(member)
        for member in extra:
            target.addfile(member, io.BytesIO(bytes(member.size)))


def _folders(files: Mapping[str, bytes]) -> set[str]:
    """The folders of the package: those that hold a file, and the empty output folder."""
    parents = {
        str(parent)
        for path in files
        for parent in Path(path).parents
        if str(parent) != "."
    }
    return parents | {"results", "results/palace"}


def _resealed(files: dict[str, bytes]) -> dict[str, Any]:
    """Compute every hash and the handoff id of ``files`` again; return the resource record's changed fields."""
    handoff = json.loads(files[HANDOFF_METADATA])
    for row in handoff["hashes"]:
        row.update(_measured(files, row["path"]))
    execution = handoff["execution_identity"]
    for part in ("script", "recorder", "runner", "node_check_script"):
        if part in execution:
            execution[part]["sha256"] = _sha256(files[execution[part]["path"]])
    handoff["handoff_id"] = HandoffIdentity(
        profile=handoff["profile"],
        route=handoff["route"],
        problem=handoff["problem"],
        source_revisions=handoff["source_revisions"],
        palace_identity=handoff["palace_identity"],
        hashes=handoff["hashes"],
        execution_identity=execution,
        route_a_thin_film=handoff.get("route_a_thin_film"),
    ).digest()
    shared = {
        key: handoff[key]
        for key in (
            "handoff_id",
            "source_revisions",
            "palace_identity",
            "execution_identity",
        )
    }
    run = json.loads(files[RUN_METADATA])
    run.update(shared, hashes=handoff["hashes"])
    files[HANDOFF_METADATA] = json.dumps(handoff).encode()
    files[RUN_METADATA] = json.dumps(run).encode()
    manifest = json.loads(files[ARCHIVE_MANIFEST])
    manifest["input_hashes"] = handoff["hashes"]
    manifest["members"] = [
        {"path": f"{path}/", "type": "directory"} for path in sorted(_folders(files))
    ] + [
        {"type": "file", **_measured(files, path)}
        for path in sorted(files)
        if path not in {ARCHIVE_MANIFEST, RESOURCE_RECORD}
    ]
    files[ARCHIVE_MANIFEST] = json.dumps(manifest).encode()
    return {**shared, "requested_resources": handoff["requested_resources"]}


def _measured(files: Mapping[str, bytes], path: str) -> dict[str, str | int]:
    """The path, size and SHA-256 of one file, as the records hold them."""
    return {"path": path, "bytes": len(files[path]), "sha256": _sha256(files[path])}


def _folder(record: dict[str, Any]) -> str:
    """The run folder's name, which the archive's top-level folder has."""
    return Path(record["archive"]["path"]).name.removesuffix(".tar.gz")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
