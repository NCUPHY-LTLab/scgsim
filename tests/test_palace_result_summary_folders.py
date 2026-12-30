"""A run folder that is not as its run left it is refused with the file named, and no summary is written.

The folders are of runs of SCGSim's own script with a stand-in for Palace; each test changes, removes or replaces
something in one.  How a run ended is in ``test_palace_result_summary_endings``.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import sys
from pathlib import Path

import pytest
from palace_result_summary_support import summary_of
from palace_stop_support import (
    LONG_S,
    finish_script,
    prepared_run,
    rewrite_json,
    run_script,
    start_script,
    wait_for,
)

from scgsim.contracts.palace_run_folder import (
    CONVERGENCE_DECISION,
    HANDOFF_METADATA,
    NATIVE_METADATA,
    OUTPUT_DIR,
    RETURNED_RECEIPT,
    RUN_METADATA,
    RUNTIME_COMPATIBILITY,
    output_table,
    read_json,
    sha256,
)
from scgsim.palace import resolve_palace_result, write_result_summary

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the runner's stop is checked through /proc",
)

NO_RECEIPT_WHY = (
    f"{RETURNED_RECEIPT}: is missing.* bring it back too.* killed before its script"
)
"""The refusal of a folder without a receipt whose records say that a run has ended: both causes."""

# ---- Damaged folders are refused -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def completed(tmp_path_factory):
    """A completed run's folder, which each test changes one file of and puts back."""
    root = tmp_path_factory.mktemp("completed")
    run = prepared_run(root)
    assert run_script(run) == 0, run.log
    return run


@pytest.fixture(scope="module")
def failed(tmp_path_factory):
    """A failed run's folder, likewise."""
    root = tmp_path_factory.mktemp("failed")
    run = prepared_run(root, fail_after=2)
    assert run_script(run) == 2
    return run


@pytest.mark.parametrize(
    "changed",
    [
        output_table("terminal-C"),
        NATIVE_METADATA,
        "config.json",
        "logs/palace-manual.log",
    ],
)
def test_a_changed_file_is_refused_as_the_result_refuses_it(
    completed, tmp_path, changed
):
    """The refusal of ``resolve_palace_result``, word for word, and no file is written."""
    path = completed.root / changed
    original = path.read_bytes()
    path.write_bytes(b"\n" + original)
    try:
        with pytest.raises(ValueError) as expected:
            resolve_palace_result(
                completed.root, expected_handoff_id=completed.handoff_id
            )
        with pytest.raises(ValueError) as refusal:
            write_result_summary(
                completed.root,
                tmp_path / "s.json",
                expected_handoff_id=completed.handoff_id,
            )
    finally:
        path.write_bytes(original)
    assert str(refusal.value) == str(expected.value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "changed",
    [NATIVE_METADATA, "config.json", "logs/palace-manual.log", HANDOFF_METADATA],
)
def test_a_changed_file_of_a_failed_run_is_refused_too(failed, tmp_path, changed):
    """A failed run's folder is held to its records: a changed file is named, and nothing is written."""
    path = failed.root / changed
    original = path.read_bytes()
    path.write_bytes(original.replace(b"1", b"2"))
    try:
        with pytest.raises(ValueError):
            write_result_summary(
                failed.root, tmp_path / "s.json", expected_handoff_id=failed.handoff_id
            )
    finally:
        path.write_bytes(original)
    assert list(tmp_path.iterdir()) == []


def test_a_changed_decision_of_a_failed_run_is_refused(failed, tmp_path):
    """The receipt records the runner's decision apart from the outputs; it is held to its hash all the same."""
    path = failed.root / CONVERGENCE_DECISION
    original = path.read_bytes()
    path.write_bytes(original + b"\n")
    try:
        with pytest.raises(ValueError, match="palace_convergence_decision.json"):
            write_result_summary(
                failed.root, tmp_path / "s.json", expected_handoff_id=failed.handoff_id
            )
    finally:
        path.write_bytes(original)
    assert list(tmp_path.iterdir()) == []


def test_a_digest_that_is_no_sha256_is_refused(failed, tmp_path):
    """The receipt and the record agree, and the summary would not be of its own schema."""
    receipt, probe = failed.root / RETURNED_RECEIPT, failed.root / RUNTIME_COMPATIBILITY
    originals = {path: path.read_bytes() for path in (receipt, probe)}

    def spoil(record: dict) -> None:
        record["observed_identity"]["executable_sha256"] = "bad-digest"

    def record_again(payload: dict) -> None:
        spoil(payload["runtime_compatibility"])
        (entry,) = (
            entry
            for entry in payload["output_files"]
            if entry["path"] == RUNTIME_COMPATIBILITY
        )
        entry.update(sha256=sha256(probe), bytes=probe.stat().st_size)

    rewrite_json(probe, spoil)
    rewrite_json(receipt, record_again)
    try:
        with pytest.raises(ValueError, match="executable_sha256 .* is not 64 hex"):
            write_result_summary(
                failed.root, tmp_path / "s.json", expected_handoff_id=failed.handoff_id
            )
    finally:
        for path, content in originals.items():
            path.write_bytes(content)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("field", "contradiction", "record"),
    [
        ("ending", "runner_terminated", CONVERGENCE_DECISION),
        ("runtime_compatibility", {"observed_identity": {}}, RUNTIME_COMPATIBILITY),
        ("runtime_compatibility", {}, RUNTIME_COMPATIBILITY),
    ],
)
def test_a_receipt_that_contradicts_a_record_beside_it_is_refused(
    failed, tmp_path, field, contradiction, record
):
    """The receipt repeats how the solver ended and which Palace was found; the summary would state either."""
    path = failed.root / RETURNED_RECEIPT
    original = path.read_bytes()
    rewrite_json(path, lambda receipt: receipt.update({field: contradiction}))
    try:
        with pytest.raises(ValueError, match=Path(record).name):
            write_result_summary(
                failed.root, tmp_path / "s.json", expected_handoff_id=failed.handoff_id
            )
    finally:
        path.write_bytes(original)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("relative", "same", "declare", "refused"),
    [
        (output_table("terminal-C"), "same", False, True),
        (output_table("terminal-C"), "iteration5/terminal-C.csv", False, True),
        (NATIVE_METADATA, "same", False, False),
        (
            f"{OUTPUT_DIR}/iteration5/terminal-C.csv",
            "../iteration4/terminal-C.csv",
            False,
            False,
        ),
        (
            f"{OUTPUT_DIR}/iteration5/terminal-C.csv",
            "../iteration4/terminal-C.csv",
            True,
            True,
        ),
    ],
)
def test_a_file_replaced_by_a_link_never_hides_a_pass(
    tmp_path, relative, same, declare, refused
):
    """A tool that saves space makes such links; Palace has links of its own, so the run is refused or the same."""
    run = prepared_run(tmp_path, declare=declare)
    assert run_script(run) == 0, run.log
    result = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    before = result.write_summary(tmp_path / "before.json").read_bytes()
    file, after = run.root / relative, tmp_path / "after.json"
    if same == "same":
        shutil.copyfile(file, file.with_name(same))
    assert (file.parent / same).read_bytes() == file.read_bytes()
    file.unlink()
    file.symlink_to(same)
    if refused:
        with pytest.raises(ValueError, match="results/palace"):
            result.write_summary(after)
        assert not after.exists()
    else:
        assert result.write_summary(after).read_bytes() == before


@pytest.mark.parametrize("numbers_first", [False, True])
def test_a_link_never_hides_the_last_pass_of_a_failed_run(tmp_path, numbers_first):
    """Passes 5 and 6 have the same matrix.  Palace leaves such links during a solve, but said that it had written pass 6
    and failed before it moved it, so the run finished that one too.

    Palace 0.18.1 had numbered pass 6, so the runner recorded it, and the folder shows another one now.
    """
    run = prepared_run(tmp_path, fail_after=6)
    rewrite_json(
        tmp_path / "bin" / "palace.json",
        lambda schedule: schedule.update(numbers_first=numbers_first),
    )
    assert run_script(run) == 2
    passes = summary_of(run, tmp_path)["convergence"]["passes"]
    assert len(passes) == 6
    table = run.root / output_table("terminal-C")
    same = table.parent / "iteration5" / table.name
    assert table.read_bytes() == same.read_bytes()
    table.unlink()
    table.symlink_to(same.relative_to(table.parent))
    (tmp_path / "summary.json").unlink()
    if numbers_first:
        with pytest.raises(ValueError, match="recorded .*pass 6, read .*pass 5"):
            summary_of(run, tmp_path)
        assert not (tmp_path / "summary.json").exists()
    else:
        assert summary_of(run, tmp_path)["convergence"]["passes"] == passes


def test_a_table_added_to_a_returned_pass_is_not_read(tmp_path):
    """Pass 1 returned no error indicator; one brought in from another run would let a criterion hold."""
    run = prepared_run(tmp_path, fail_after=2)
    table = "error-indicators.csv"
    (tmp_path / "solve" / "pass1" / table).rename(tmp_path / table)
    assert run_script(run) == 2
    before = summary_of(run, tmp_path)
    shutil.copyfile(tmp_path / table, run.root / OUTPUT_DIR / "iteration1" / table)
    (tmp_path / "summary.json").unlink()
    assert summary_of(run, tmp_path) == before
    indicator = before["convergence"]["passes"][0]["tracked"][-1]
    assert indicator["holds"] is False
    assert indicator["values"][0]["value"] is None


def test_a_table_of_the_user_s_own_leaves_the_passes_as_they_are(completed, tmp_path):
    """The receipt does not have it.  One with only a header is how a solve under way looks, which is refused."""
    result = resolve_palace_result(
        completed.root, expected_handoff_id=completed.handoff_id
    )
    result.write_summary(tmp_path / "before.json")
    own = completed.root / OUTPUT_DIR / "unrelated.csv"
    own.write_text("my notes\n1\n", encoding="utf-8")
    try:
        result.write_summary(tmp_path / "after.json")
    finally:
        own.unlink()
    assert (tmp_path / "after.json").read_bytes() == (
        tmp_path / "before.json"
    ).read_bytes()
    passes = json.loads((tmp_path / "after.json").read_text())["convergence"]["passes"]
    assert [item["number"] for item in passes] == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize(
    ("relative", "named"),
    [
        (f"{OUTPUT_DIR}/iteration2/palace.json", "iteration2/palace.json"),
        ("logs/palace-manual.log", "palace-manual.log"),
        (RETURNED_RECEIPT, "receipt"),
    ],
)
@pytest.mark.parametrize("change", ["changed", "removed"])
def test_a_file_that_changed_after_the_run_was_read_is_refused(
    completed, tmp_path, relative, named, change
):
    """The result was read before the change; its summary reads the folder again and does not mix the two."""
    result = resolve_palace_result(
        completed.root, expected_handoff_id=completed.handoff_id
    )
    path = completed.root / relative
    original = path.read_bytes()
    old, new = b"1", b"2"
    if relative == RETURNED_RECEIPT:
        old, new = completed.handoff_id.encode(), b"0" * len(completed.handoff_id)
    assert old in original
    if change == "removed":
        path.unlink()
    else:
        path.write_bytes(original.replace(old, new))
    try:
        with pytest.raises((FileNotFoundError, ValueError), match=named):
            result.write_summary(tmp_path / "s.json")
    finally:
        path.write_bytes(original)
    assert list(tmp_path.iterdir()) == []
    result.write_summary(tmp_path / "s.json")


def test_the_result_of_a_run_that_was_repeated_in_its_folder_is_refused(tmp_path):
    """The handoff is the same one and the folder is whole, but its numbers are of the second run."""
    run = prepared_run(tmp_path, declare=False)
    assert run_script(run) == 0, run.log
    first = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    assert run_script(run) == 0, run.log
    second = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    with pytest.raises(ValueError, match="another run than the one"):
        first.write_summary(tmp_path / "s.json")
    second.write_summary(tmp_path / "s.json")


def test_another_handoff_s_folder_is_refused(failed, tmp_path):
    """The id is the caller's note, not the folder's own word."""
    with pytest.raises(ValueError, match="handoff"):
        write_result_summary(
            failed.root, tmp_path / "s.json", expected_handoff_id="0" * 64
        )


def test_a_pass_the_receipt_does_not_record_is_not_listed(failed, tmp_path):
    """A pass folder put into the results of a failed run is not one of its passes."""
    results = failed.root / OUTPUT_DIR
    added = results / "iteration3"
    added.mkdir()
    payload = json.loads((results / "iteration1" / "palace.json").read_text())
    payload["Problem"]["Iteration"] = 3
    (added / "palace.json").write_text(json.dumps(payload), encoding="utf-8")
    try:
        passes = summary_of(failed, tmp_path)["convergence"]["passes"]
    finally:
        (added / "palace.json").unlink()
        added.rmdir()
    assert [item["number"] for item in passes] == [1, 2]


def test_a_folder_that_lost_its_receipt_is_not_taken_for_one_that_never_ended(
    completed, tmp_path
):
    """The run record says the run completed: the missing receipt is named instead of ``not_recorded``."""
    receipt = completed.root / RETURNED_RECEIPT
    kept = receipt.rename(tmp_path / "receipt.json")
    try:
        assert (
            json.loads((completed.root / RUN_METADATA).read_text())["status"]
            == "completed"
        )
        with pytest.raises(FileNotFoundError, match=NO_RECEIPT_WHY):
            write_result_summary(
                completed.root,
                tmp_path / "s.json",
                expected_handoff_id=completed.handoff_id,
            )
    finally:
        kept.rename(receipt)


def test_a_run_started_again_and_killed_is_not_told_from_a_lost_receipt(tmp_path):
    """The records of the first run stay until the second one ends, so the folder is refused and both are named."""
    run = prepared_run(tmp_path, declare=False)
    assert run_script(run) == 0, run.log
    rewrite_json(
        tmp_path / "bin" / "palace.json",
        lambda schedule: schedule["passes"][0].update(refine_s=LONG_S),
    )
    # The first run's results are not to be taken for a sign that the second one has begun.
    shutil.rmtree(run.root / OUTPUT_DIR)
    process = start_script(run)
    wait_for(run.root / OUTPUT_DIR / "iteration1")
    os.killpg(process.pid, signal.SIGKILL)
    finish_script(run, process)
    with pytest.raises(FileNotFoundError, match=NO_RECEIPT_WHY):
        summary_of(run, tmp_path)


KILLED_BEFORE_THE_RECEIPT = """\
import os, runpy, signal, sys

replace = os.replace


def replace_or_die(source, target):
    if str(target).endswith("palace_returned_run_receipt.json"):
        os.kill(os.getpid(), signal.SIGKILL)
    replace(source, target)


os.replace = replace_or_die
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
"""Runs the recorder it is given, and is killed where the recorder puts the receipt in its place."""


def test_a_run_killed_as_its_end_is_recorded_is_not_told_from_a_lost_receipt(tmp_path):
    """The recorder writes the receipt last, so a first run killed just before leaves what a lost receipt leaves."""
    run = prepared_run(tmp_path, declare=False)
    python = tmp_path / "bin" / "python3"
    killed = tmp_path / "bin" / "killed.py"
    killed.write_text(KILLED_BEFORE_THE_RECEIPT, encoding="utf-8")
    shebang, started = python.read_text(encoding="utf-8").split("\n", 1)
    recording = started.replace('"$@"', f'"{killed}" "$@"').strip()
    python.write_text(
        f'{shebang}\ncase "$*" in *--tee-exit-code*) {recording};; esac\n{started}',
        encoding="utf-8",
    )
    assert run_script(run) != 0
    assert not (run.root / RETURNED_RECEIPT).exists()
    assert read_json(run.root / RUN_METADATA)["status"] == "completed"
    with pytest.raises(FileNotFoundError, match=NO_RECEIPT_WHY):
        summary_of(run, tmp_path)


@pytest.mark.parametrize("ending", ["stopped_at_convergence", "not_started", "other"])
def test_an_ending_a_failed_run_cannot_have_is_refused(tmp_path, ending):
    """No convergence was declared and Palace had started, so nothing but Palace ended the solve."""
    run = prepared_run(tmp_path, declare=False, fail_after=2)
    assert run_script(run) == 2
    rewrite_json(
        run.root / RETURNED_RECEIPT, lambda receipt: receipt.update(ending=ending)
    )
    with pytest.raises(ValueError, match=f"is '{ending}'.* give 'solver_ended'"):
        summary_of(run, tmp_path)


@pytest.mark.parametrize(
    ("relative", "problem"),
    [
        (NATIVE_METADATA, f"hash mismatch for {NATIVE_METADATA}"),
        (RETURNED_RECEIPT, f"{RETURNED_RECEIPT}: is not the JSON record"),
        (RUN_METADATA, f"{RUN_METADATA}: is not the JSON record"),
    ],
)
def test_a_record_that_was_cut_short_is_named(completed, tmp_path, relative, problem):
    """A copy that broke off leaves half a JSON file, which the summary and the result refuse alike."""
    path = completed.root / relative
    whole = path.read_bytes()
    path.write_bytes(whole[: len(whole) // 2])
    try:
        with pytest.raises(ValueError, match=problem):
            summary_of(completed, tmp_path)
        with pytest.raises(ValueError, match=problem):
            resolve_palace_result(
                completed.root, expected_handoff_id=completed.handoff_id
            )
    finally:
        path.write_bytes(whole)
