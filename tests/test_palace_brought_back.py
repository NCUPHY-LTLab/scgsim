"""The smallest set of files to bring back from another computer, as the guide *Run a prepared model* lists it.

On the computer that prepared a run, its folder and its ``.tar.gz`` stay as they were; ``metadata/``, ``logs/`` and
``results/`` without the saved fields come back over them.  With those, a run of each problem reads as it does where
it ran; without one of them, the refusal names the file.  The scripts run for real with a stand-in Palace.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from palace_brought_back_support import (
    BROUGHT_BACK,
    brought_back,
    from_archive,
    set_aside,
)
from palace_result_summary_support import read_summary
from palace_stop_support import prepared_run, run_script
from test_palace_input_package_results import solved_run
from test_palace_reuse_mesh import parent  # noqa: F401 -- the fixture

from scgsim.contracts.palace_run_folder import (
    CONVERGENCE_DECISION,
    NATIVE_METADATA,
    RESOURCE_RECORD,
    RETURNED_RECEIPT,
    RUN_METADATA,
    output_table,
    sha256,
)
from scgsim.palace import (
    resolve_palace_result,
    write_result_summary,
)

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)

LOG = "logs/palace-manual.log"


def files_of(folder: Path) -> dict[str, str]:
    """Every file of ``folder`` with its content's SHA-256."""
    return {
        path.relative_to(folder).as_posix(): sha256(path)
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


@pytest.fixture(scope="module", params=["Electrostatic", "Eigenmode", "Driven"])
def ran(request, tmp_path_factory) -> SimpleNamespace:
    """A run of each problem, the first two with saved fields, and the prepared folder set aside before it."""
    root = tmp_path_factory.mktemp(request.param)
    with pytest.MonkeyPatch.context() as monkeypatch:
        run = solved_run(request.param, root, monkeypatch)
    prepared = set_aside(run.root, root / "prepared")
    assert run_script(run) == 0, run.log
    return SimpleNamespace(
        problem=request.param, run=run, root=run.root, prepared=prepared
    )


def test_a_run_changes_only_the_three_folders(ran):
    """The mesh, the config and the scripts stay the prepared ones, so only the three folders come back."""
    before, after = files_of(ran.prepared), files_of(ran.root)
    changed = {name for name in after if after[name] != before.get(name)}
    assert {Path(name).parts[0] for name in changed} == set(BROUGHT_BACK)
    assert set(before) <= set(after)


def test_the_files_the_guide_lists_give_the_whole_result(ran, tmp_path):
    """The result, its summary and its reports are those of the full folder; no field file came back."""
    folder = brought_back(ran.root, ran.prepared, tmp_path / "here")
    fields = {name for name in files_of(ran.root) if "/paraview/" in name}
    assert bool(fields) == (ran.problem != "Driven")
    assert set(files_of(ran.root)) - set(files_of(folder)) == fields
    summaries = []
    for name, root in (("there", ran.root), ("here", folder)):
        result = resolve_palace_result(root, expected_handoff_id=ran.run.handoff_id)
        result.write_summary(tmp_path / f"{name}.json")
        summaries.append(read_summary(tmp_path / f"{name}.json", root))
    assert summaries[0] == summaries[1]
    assert summaries[1]["physics"]


def test_without_the_field_files_only_reading_fields_is_refused(ran, tmp_path):
    """The result opens, and the first read of a field names a field file that is not there."""
    folder = brought_back(ran.root, ran.prepared, tmp_path / "here")
    result = resolve_palace_result(folder, expected_handoff_id=ran.run.handoff_id)
    if ran.problem == "Electrostatic":
        with pytest.raises((FileNotFoundError, ValueError), match="paraview"):
            result.electrostatic_field_basis().gram_f()
    elif ran.problem == "Eigenmode":
        with pytest.raises((FileNotFoundError, ValueError), match="paraview"):
            result.eigenmode_fields().field(1).energy_j()


@pytest.mark.parametrize(
    "missing",
    [RETURNED_RECEIPT, RUN_METADATA, RESOURCE_RECORD, LOG, NATIVE_METADATA, "table"],
)
def test_a_file_left_behind_is_named(ran, tmp_path, missing):
    """Each kind of file the set needs: without it the run is refused, and the refusal names the file."""
    if missing == "table":
        family = {
            "Electrostatic": "terminal-C",
            "Eigenmode": "eig",
            "Driven": "port-S",
        }[ran.problem]
        missing = output_table(family)
    folder = brought_back(
        ran.root, ran.prepared, tmp_path / "here", left_behind={missing}
    )
    with pytest.raises(FileNotFoundError) as refusal:
        resolve_palace_result(folder, expected_handoff_id=ran.run.handoff_id)
    assert missing in str(refusal.value)


@pytest.mark.parametrize("problem", ["Electrostatic", "Eigenmode"])
def test_the_files_of_a_declared_convergence_are_needed_too(tmp_path, problem):
    """A run that declared one is checked against its decision record and the tables of every pass."""
    run = prepared_run(tmp_path, problem=problem)
    prepared = set_aside(run.root, tmp_path / "prepared")
    assert run_script(run) == 0, run.log
    table = {"Electrostatic": "terminal-C.csv", "Eigenmode": "eig.csv"}[problem]
    for number, missing in enumerate(
        (CONVERGENCE_DECISION, f"results/palace/iteration2/{table}")
    ):
        folder = brought_back(
            run.root, prepared, tmp_path / f"here{number}", left_behind={missing}
        )
        with pytest.raises(FileNotFoundError) as refusal:
            resolve_palace_result(folder, expected_handoff_id=run.handoff_id)
        assert missing in str(refusal.value)


def test_a_saved_adapted_mesh_comes_back_with_the_results(parent, tmp_path):  # noqa: F811
    """With ``save_adapt_mesh=True`` the meshes in ``results/`` are part of the set, and one left behind is named."""
    root, handoff_id = parent.handoff.run_dir, parent.handoff.handoff_id
    prepared = from_archive(root, tmp_path / "prepared")
    folder = brought_back(root, prepared, tmp_path / "here")
    meshes = {name for name in files_of(folder) if Path(name).suffix == ".meshgz"}
    assert meshes == {
        "results/palace/iteration2/palace.meshgz",
        "results/palace/palace.meshgz",
    }
    result = resolve_palace_result(folder, expected_handoff_id=handoff_id)
    assert result.epr_result().rows == parent.result.epr_result().rows
    for number, missing in enumerate(sorted(meshes)):
        partial = brought_back(
            root, prepared, tmp_path / f"partial{number}", left_behind={missing}
        )
        with pytest.raises(FileNotFoundError) as refusal:
            resolve_palace_result(partial, expected_handoff_id=handoff_id)
        assert missing in str(refusal.value)


@pytest.mark.parametrize("returned", [RUN_METADATA, RESOURCE_RECORD])
def test_a_receipt_left_behind_with_one_of_the_records_is_named(
    ran, tmp_path, returned
):
    """The one record that came back says the run ended, so the folder is not taken for a run without an end."""
    other = {RUN_METADATA: RESOURCE_RECORD, RESOURCE_RECORD: RUN_METADATA}[returned]
    folder = brought_back(
        ran.root,
        ran.prepared,
        tmp_path / "here",
        left_behind={RETURNED_RECEIPT, other},
    )
    with pytest.raises(FileNotFoundError) as refusal:
        write_result_summary(
            folder, tmp_path / "s.json", expected_handoff_id=ran.run.handoff_id
        )
    assert RETURNED_RECEIPT in str(refusal.value)


def test_a_failed_run_brought_back_has_a_summary(tmp_path):
    """The same set serves a failed run: its summary is written from it, and a file left behind is named."""
    run = prepared_run(tmp_path, fail_after=2)
    prepared = set_aside(run.root, tmp_path / "prepared")
    assert run_script(run) == 2
    folder = brought_back(run.root, prepared, tmp_path / "here")
    path = write_result_summary(
        folder, tmp_path / "s.json", expected_handoff_id=run.handoff_id
    )
    assert read_summary(path, tmp_path)["run"]["status"] == "failed"
    for number, missing in enumerate(
        (RUN_METADATA, RESOURCE_RECORD, LOG, CONVERGENCE_DECISION)
    ):
        partial = brought_back(
            run.root, prepared, tmp_path / f"partial{number}", left_behind={missing}
        )
        with pytest.raises(FileNotFoundError) as refusal:
            write_result_summary(
                partial, tmp_path / "none.json", expected_handoff_id=run.handoff_id
            )
        assert missing in str(refusal.value)
