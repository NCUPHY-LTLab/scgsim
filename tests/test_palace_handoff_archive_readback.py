"""The handoff reads its archive back: every recorded file, ``palace.msh`` first, is in it as recorded."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest
from palace_convergence_support import electrostatic

from scgsim.contracts.palace_run_folder import sha256
from scgsim.palace.run.archive import read_back_archive


@pytest.fixture
def handoff(tmp_path):
    """A real handoff of a configured run folder: its plan and the resource record it wrote."""
    sim = electrostatic(tmp_path)
    sim.write_config()
    plan = sim.prepare_handoff(
        profile="direct-local", executable="palace", resources={"processes": 1}
    )
    record = json.loads(plan.resource_record_path.read_text(encoding="utf-8"))
    return plan, record


def recorded_hashes(plan) -> dict[str, str]:
    """The run-folder path and SHA-256 of each file of the archive manifest, as the handoff recorded them."""
    manifest = json.loads(plan.manifest_path.read_text(encoding="utf-8"))
    return {m["path"]: m["sha256"] for m in manifest["members"] if m["type"] == "file"}


def archive_with(plan, destination: Path, *, mesh: bytes | None) -> Path:
    """A copy of the handoff's archive with ``palace.msh`` replaced by ``mesh``, or dropped when ``mesh`` is None."""
    name = f"{plan.run_dir.name}/palace.msh"
    with (
        tarfile.open(plan.archive_path, "r:gz") as source,
        tarfile.open(destination, "w:gz") as target,
    ):
        for member in source:
            if member.name == name:
                if mesh is None:
                    continue
                member.size = len(mesh)
                target.addfile(member, io.BytesIO(mesh))
            else:
                target.addfile(
                    member, source.extractfile(member) if member.isfile() else None
                )
    return destination


def test_the_handoff_record_says_what_the_read_back_found(handoff):
    """The resource record carries the read-back result with the mesh's hash and the number of files checked."""
    plan, record = handoff
    readback = record["archive"]["readback"]
    assert readback["status"] == "matched"
    assert readback["mesh"] == {
        "path": "palace.msh",
        "sha256": sha256(plan.run_dir / "palace.msh"),
    }
    assert readback["files_checked"] >= len(recorded_hashes(plan))


def test_an_archive_that_holds_the_recorded_files_reads_back(handoff):
    """The archive the handoff wrote holds every file its manifest lists, as recorded."""
    plan, _ = handoff
    recorded = recorded_hashes(plan)
    assert read_back_archive(plan.archive_path, plan.run_dir.name, recorded) == len(
        recorded
    )


def test_an_archive_whose_mesh_differs_from_the_recorded_hash_is_refused(
    handoff, tmp_path
):
    """A real archive in which another mesh stands in for ``palace.msh`` does not read back."""
    plan, _ = handoff
    other = archive_with(plan, tmp_path / "other.tar.gz", mesh=b"another mesh\n")
    with pytest.raises(ValueError, match="palace.msh with other bytes"):
        read_back_archive(other, plan.run_dir.name, recorded_hashes(plan))


def test_an_archive_without_the_mesh_is_refused(handoff, tmp_path):
    """A real archive that lost ``palace.msh`` does not read back."""
    plan, _ = handoff
    other = archive_with(plan, tmp_path / "other.tar.gz", mesh=None)
    with pytest.raises(ValueError, match="does not hold palace.msh"):
        read_back_archive(other, plan.run_dir.name, recorded_hashes(plan))
