"""Preflight control tests using synthetic subprocess output, never native Palace."""

import hashlib
import json
import subprocess

import pytest

from scgsim.palace.mesh.build import MeshBuildResult
from scgsim.palace.results.runtime_contract import (
    validate_palace_identity,
    validate_runtime_compatibility,
)
from scgsim.palace.run import returned_receipt
from scgsim.palace.run.handoff import prepare_handoff

OFFICIAL_COMMIT = "0dc74cdf8c36c58b69b21c4a06e816048ec0b83f"


def _preflight(  # noqa: PLR0913 -- controls cover independent native probe outcomes
    monkeypatch,
    tmp_path,
    *,
    tag="0.18.1",
    version_rc=0,
    dry_run_rc=0,
    mutate_config=False,
    config_present=True,
    executable="palace",
    style="wrapper",
    announced="",
):
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "config.json"
    if config_present:
        config.write_text('{"Problem":{"Type":"Eigenmode"}}\n')
    commands = []
    probe = [executable, *(["-serial"] if style == "wrapper" else [])]

    def synthetic_subprocess(command, **kwargs):
        commands.append(command)
        assert kwargs == {
            "check": False,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
        }
        if command == [*probe, "--version"]:
            return subprocess.CompletedProcess(
                command,
                version_rc,
                f"{announced}Palace version: {tag}\nSchema version: 1-7-0\n",
            )
        assert command == [*probe, "--dry-run", "config.json"]
        if mutate_config:
            config.write_text('{"changed":true}\n')
        return subprocess.CompletedProcess(
            command, dry_run_rc, "synthetic dry-run output"
        )

    monkeypatch.setattr(returned_receipt.subprocess, "run", synthetic_subprocess)
    rc = returned_receipt._verify_config(  # noqa: SLF001 -- probe native dry-run CLI directly
        [
            executable,
            style,
            "metadata/compatibility.json",
            "config.json",
            "--config-schema",
            "1-7-0",
        ]
    )
    payload = json.loads((tmp_path / "metadata/compatibility.json").read_text())
    assert commands == [
        [*probe, "--version"],
        [*probe, "--dry-run", "config.json"],
    ]
    return rc, payload


@pytest.mark.parametrize(
    "tag", ("0.18.1", "v0.18.1", OFFICIAL_COMMIT[:7], OFFICIAL_COMMIT)
)
def test_supported_upstream_identity_requires_and_records_native_dry_run(
    monkeypatch, tmp_path, tag
):
    """Record recognized release identities only after an accepted dry-run."""
    rc, payload = _preflight(monkeypatch, tmp_path, tag=tag)
    assert rc == 0
    assert payload["compatibility"] == {
        "method": "native_dry_run",
        "probe_exit_code": 0,
        "verified": True,
    }
    identity = payload["observed_identity"]
    assert identity["native_git_tag"] == tag
    assert identity["supported_upstream_release"] == "0.18.1"
    assert identity["version_probe_exit_code"] == 0
    assert payload["config"]["sha256"]


@pytest.mark.parametrize(
    "tag",
    (
        "0.16.0",
        "0.18.1-dirty",
        "0dc74cd-dirty",
        "0dc74cd-1-gabcdef0",
        "abcdef0",
        OFFICIAL_COMMIT[:6],
        OFFICIAL_COMMIT + "0",
    ),
)
def test_explicit_native_binary_is_checked_by_exact_config_not_upstream_stamp(
    monkeypatch, tmp_path, tag
):
    """Accept exact-config compatibility while preserving an unsupported stamp."""
    rc, payload = _preflight(monkeypatch, tmp_path, tag=tag)
    assert rc == 0
    assert payload["compatibility"]["verified"] is True
    assert payload["observed_identity"]["native_git_tag"] == tag
    assert payload["observed_identity"]["supported_upstream_release"] is None


@pytest.mark.parametrize(
    "failure",
    (
        {"dry_run_rc": 1},
        {"mutate_config": True},
        {"config_present": False},
    ),
)
def test_supported_label_cannot_bypass_probe_dry_run_or_config_identity(
    monkeypatch, tmp_path, failure
):
    """Reject failed probes and any config file that changes during the probe."""
    rc, payload = _preflight(monkeypatch, tmp_path, **failure)
    assert rc == 78
    assert payload["compatibility"]["verified"] is False


def test_new_handoff_uses_explicit_native_compatibility_and_records_identity(tmp_path):
    """Prepare portable files with explicit preflight identity and no solve claim."""
    # Opaque files test the real file-only producer; no mesh or native result is claimed.
    run_dir = tmp_path / "prepared"
    metadata = run_dir / "metadata"
    metadata.mkdir(parents=True)
    mesh = run_dir / "palace.msh"
    mesh.write_bytes(b"opaque file-only transport fixture\n")
    config = run_dir / "config.json"
    config.write_text('{"Problem":{"Type":"Eigenmode"}}\n')
    manifest = metadata / "mesh_manifest.json"
    manifest.write_text('{"route":"B"}\n')
    provenance = metadata / "provenance.json"
    provenance.write_text('{"route":"B"}\n')
    (metadata / "palace_index_map.json").write_text(
        '{"schema_version":1,"entries":[]}\n'
    )
    mesh_result = MeshBuildResult(
        output_dir=run_dir,
        mesh_path=mesh,
        groups={},
        mesh_manifest_path=manifest,
        provenance_path=provenance,
        stack_path=metadata / "stack.json",
        xao_path=run_dir / "geometry.xao",
        sidecar_path=metadata / "sidecar.json",
        quality_report_path=run_dir / "mesh" / "quality.json",
    )
    plan = prepare_handoff(
        profile="direct-local",
        mesh_result=mesh_result,
        config_path=config,
        executable="palace",
        resources={"processes": 1, "threads": 1},
        problem="Eigenmode",
    )
    handoff = json.loads(plan.metadata_path.read_text())
    run = json.loads(plan.run_metadata_path.read_text())
    identity = handoff["palace_identity"]
    assert "requested_release" not in identity
    assert "release_selection_semantics" not in identity
    assert identity["runtime_identity_semantics"] == "observed_provenance_only"
    assert identity["config_compatibility_probe"] == "native_dry_run"
    assert run["palace_identity"] == identity
    assert run["status"] == "not_run"
    assert handoff["schema_version"] == run["schema_version"] == 1
    assert not plan.returned_receipt_path.exists()
    assert "verify-config" in plan.script_path.read_text()
    assert (
        returned_receipt._compatibility_schema(  # noqa: SLF001 -- verify persisted probe semantics
            handoff
        )
        == identity["config_schema"]
    )
    validate_palace_identity(identity)
    historical = {
        key: value
        for key, value in identity.items()
        if key
        not in {
            "requested_release",
            "release_selection_semantics",
        }
    }
    validate_palace_identity(historical)
    assert (
        returned_receipt._compatibility_schema(  # noqa: SLF001 -- verify historical metadata compatibility
            {"palace_identity": historical}
        )
        == identity["config_schema"]
    )


def test_version_probe_failure_stays_observed_and_dry_run_required(
    monkeypatch, tmp_path
):
    """Keep version failure observational while requiring dry-run success."""
    rc, payload = _preflight(monkeypatch, tmp_path, version_rc=1)
    assert rc == 0
    assert payload["observed_identity"]["version_probe_exit_code"] == 1
    assert payload["compatibility"]["method"] == "native_dry_run"
    assert payload["compatibility"]["verified"] is True
    rc, payload = _preflight(monkeypatch, tmp_path, version_rc=1, dry_run_rc=1)
    assert rc == 78
    assert payload["compatibility"]["verified"] is False


# ---- The executable and the binary it runs ---------------------------------------------------------------


def _file(path, text):
    """An opaque file standing for an executable: only its name and bytes are recorded."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


_IDENTITY = {
    "config_schema": "1-7-0",
    "config_compatibility_probe": "native_dry_run",
    "config_compatibility_semantics": "required_before_solve",
    "runtime_identity_semantics": "observed_provenance_only",
}


def test_a_wrapper_records_itself_and_the_binary_it_announces(monkeypatch, tmp_path):
    """The wrapper's SHA-256, and the basename and SHA-256 of the binary its ``>> ... --version`` line names."""
    wrapper, wrapper_sha = _file(tmp_path / "bin/palace", "#!/bin/sh\n")
    binary, binary_sha = _file(tmp_path / "build/palace-x86_64.bin", "binary\n")
    rc, payload = _preflight(
        monkeypatch,
        tmp_path,
        executable=str(wrapper),
        announced=f">> {binary} --version\n",
    )
    assert rc == 0
    observed = payload["observed_identity"]
    assert observed["executable_sha256"] == wrapper_sha
    assert observed["announced_binary_identity"] == "palace-x86_64.bin"
    assert observed["announced_binary_sha256"] == binary_sha
    assert observed["runtime_binary_identity"] is None
    assert observed["runtime_binary_sha256"] is None
    validate_runtime_compatibility(payload, _IDENTITY, root=tmp_path)


@pytest.mark.parametrize(
    "announced",
    [
        "",
        ">> {binary} --version\n>> {binary} --version\n",
        ">> {missing} --version\n",
        ">> palace-x86_64.bin --version\n",
        ">> {binary} --dry-run config.json\n",
    ],
)
def test_a_wrapper_that_announces_no_single_existing_binary_records_none(
    monkeypatch, tmp_path, announced
):
    """No announcement, two, a binary that is not there or a relative name: no binary is guessed."""
    wrapper, wrapper_sha = _file(tmp_path / "bin/palace", "#!/bin/sh\n")
    binary, _ = _file(tmp_path / "build/palace-x86_64.bin", "binary\n")
    rc, payload = _preflight(
        monkeypatch,
        tmp_path,
        executable=str(wrapper),
        announced=announced.format(binary=binary, missing=tmp_path / "gone.bin"),
    )
    assert rc == 0
    observed = payload["observed_identity"]
    assert observed["executable_sha256"] == wrapper_sha
    assert observed["announced_binary_identity"] is None
    assert observed["announced_binary_sha256"] is None


def test_a_binary_is_the_runtime_binary_and_announces_nothing(monkeypatch, tmp_path):
    """For ``command_style`` binary the executable is the binary, recorded once as each."""
    binary, binary_sha = _file(tmp_path / "build/palace-x86_64.bin", "binary\n")
    rc, payload = _preflight(
        monkeypatch,
        tmp_path,
        executable=str(binary),
        style="binary",
        announced=f">> {binary} --version\n",
    )
    assert rc == 0
    observed = payload["observed_identity"]
    assert observed["executable_sha256"] == binary_sha
    assert observed["runtime_binary_identity"] == "palace-x86_64.bin"
    assert observed["runtime_binary_sha256"] == binary_sha
    assert observed["announced_binary_identity"] is None
    validate_runtime_compatibility(payload, _IDENTITY, root=tmp_path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"executable_sha256": "abc"}, "executable SHA-256"),
        ({"announced_binary_identity": "palace-x86_64.bin"}, "complete or absent"),
        (
            {
                "announced_binary_identity": "build/palace-x86_64.bin",
                "announced_binary_sha256": "0" * 64,
            },
            "announced_binary identity must be a basename",
        ),
        (
            {
                "runtime_binary_identity": "palace",
                "runtime_binary_sha256": "0" * 64,
            },
            "only the configured binary",
        ),
    ],
)
def test_a_malformed_executable_record_is_refused(
    monkeypatch, tmp_path, change, message
):
    """A digest that is not one, half a binary identity, a path, or a binary the style does not run."""
    wrapper, _ = _file(tmp_path / "bin/palace", "#!/bin/sh\n")
    _, payload = _preflight(monkeypatch, tmp_path, executable=str(wrapper))
    payload["observed_identity"].update(change)
    with pytest.raises(ValueError, match=message):
        validate_runtime_compatibility(payload, _IDENTITY, root=tmp_path)


def test_an_announced_binary_is_refused_for_a_binary_style(monkeypatch, tmp_path):
    """Only a wrapper announces a binary; a binary-style record naming one is refused."""
    binary, _ = _file(tmp_path / "build/palace-x86_64.bin", "binary\n")
    _, payload = _preflight(
        monkeypatch, tmp_path, executable=str(binary), style="binary"
    )
    payload["observed_identity"].update(
        {"announced_binary_identity": "other.bin", "announced_binary_sha256": "0" * 64}
    )
    with pytest.raises(ValueError, match="only a wrapper's binary"):
        validate_runtime_compatibility(payload, _IDENTITY, root=tmp_path)


def test_a_record_from_before_the_executable_fields_reads_them_as_null(
    monkeypatch, tmp_path
):
    """A record without ``executable_sha256`` and ``announced_binary_*``, as older recorders wrote, is valid."""
    _, payload = _preflight(monkeypatch, tmp_path)
    for key in (
        "executable_sha256",
        "announced_binary_identity",
        "announced_binary_sha256",
    ):
        del payload["observed_identity"][key]
    validate_runtime_compatibility(payload, _IDENTITY, root=tmp_path)
