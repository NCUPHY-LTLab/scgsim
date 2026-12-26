"""What Palace writes last: what a pass took, after its number, and what the whole run took, after its closing line."""

from __future__ import annotations

import gc
import json
import os
import shutil
import signal
import sys
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
from palace_moved_pass_support import (
    run_that_archives_pass_3,
    say_that_pass_3_is_written,
    started_until_pass_3_is_whole,
)
from palace_result_summary_support import summary_of
from palace_stop_support import (
    LONG_S,
    SETTLES_AT_4,
    finish_script,
    log_name,
    prepared_run,
    rewrite_json,
    run_of,
    run_script,
    start_script,
)
from test_palace_unfinished_run import (
    CANCELLED,
    TIME_LIMIT,
    ended_in_solve_3,
    read,
    sampling_log,
    slurm_ends,
    slurm_run,
)

from scgsim.contracts.palace_run_folder import (
    OUTPUT_DIR,
    RETURNED_RECEIPT,
    RUN_START_LINE,
    read_json,
)
from scgsim.palace import inspect_run_trustworthiness, resolve_palace_result
from scgsim.palace.results import finished_passes
from scgsim.palace.results.snapshots import SnapshotReader
from scgsim.palace.results.tables import read_csv_table
from scgsim.palace.run import returned_receipt

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="the stand-in solver reads /proc"
)
COSTS = ("ElapsedTime", "PeakMemoryMegabytes", "PeakNodeMemoryMegabytes")
"""What Palace writes into ``palace.json`` after the number of a pass, one after the other."""
STEP_ABORTED = (
    "srun: Job step aborted: Waiting up to 32 seconds for job step to finish."
)
"""What ``srun`` prints when Slurm ends its job."""
_STEP_ENDED = TIME_LIMIT.partition("error: ")[2].replace("JOB 4242", "STEP 4242.0")
"""What slurmstepd says of the step on each node, through the launcher and so with the label of a rank of that node."""


def _seconds(run: SimpleNamespace) -> float:
    """The time the trust report gives for the pass it selects."""
    report = inspect_run_trustworthiness(run.root).show_simulation_benchmark()
    return report.data["selected_snapshot"]["durations"]["Total"]


@pytest.mark.parametrize("declare", [False, True])
@pytest.mark.parametrize(
    ("written", "said"), [(0, False), (1, False), (2, False), (3, False), (3, True)]
)
@pytest.mark.parametrize("left_over", [None, "nothing", "palace.json", "everything"])
def test_a_pass_is_given_only_with_what_it_took_itself(  # noqa: PLR0913 -- each switch independent
    tmp_path, declare, written, said, left_over
):
    """The run ends when ``palace.json`` has the number of pass 3 and still some costs of pass 2, or all of its own.

    Palace says in its log that it refines again after the last of them, so only then are they known to be its own.  The
    folder of the pass does not say it: it can be ``left_over`` from an earlier run of the handoff, with nothing in it,
    with the same ``palace.json`` beside other tables, or with the same of everything.
    """
    run = run_that_archives_pass_3(tmp_path, declare=declare)
    process = started_until_pass_3_is_whole(run)
    results = run.root / OUTPUT_DIR
    before = read_json(results / "iteration2/palace.json")
    rewrite_json(
        results / "palace.json",
        lambda metadata: metadata.update(
            {name: before[name] for name in COSTS[written:]}
        ),
    )
    if said:
        say_that_pass_3_is_written(run)
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    if left_over is not None:
        _leave_iteration_3(results, left_over)
    last = 3 if said else 2
    assert read(run).finished_passes == (1, 2, 3)[:last]
    summary = summary_of(run, tmp_path)
    assert summary["last_finished_pass"]["number"] == last
    assert len(summary["convergence"]["passes"]) == last
    assert _seconds(run) == 2.0 * last


def _leave_iteration_3(results: Path, what: str) -> None:
    """Leave the folder of pass 3 as an earlier run of the same handoff can have; ``what`` in it is as in this run."""
    folder = results / "iteration3"
    folder.mkdir()
    if what == "nothing":
        return
    shutil.copy(results / "palace.json", folder)
    for table in results.glob("*.csv"):
        content = table.read_bytes()
        same = what == "everything"
        (folder / table.name).write_bytes(content if same else content + content)


def test_the_folder_that_an_earlier_run_left_for_a_pass_does_not_tell_that_it_was_finished(
    tmp_path,
):
    """The run came back over the folder of an earlier one, whose tables of pass 3 are the same and whose time is not."""
    run = run_that_archives_pass_3(tmp_path)
    process = started_until_pass_3_is_whole(run)
    results = run.root / OUTPUT_DIR
    rewrite_json(
        results / "palace.json",
        lambda metadata: metadata["ElapsedTime"]["Durations"].update(Total=4.0),
    )
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    shutil.copytree(tmp_path / "solve/pass3", results / "iteration3")
    assert read(run).finished_passes == (1, 2)
    assert _seconds(run) == 4.0


def test_a_run_that_keeps_no_earlier_pass_has_none_moved_after_the_receipt(tmp_path):
    """Solve 3 has begun, and ``palace.json`` still has the number of pass 2, which the log says was written.  The same
    files are in an ``iteration2/`` that the run did not make.
    """
    run = slurm_run(tmp_path, refine_s=None, save_adapt_iterations=False)
    ended_in_solve_3(run, tmp_path, alone=False)
    results = run.root / OUTPUT_DIR
    assert read_json(results / "palace.json")["Problem"]["Iteration"] == 2
    assert "(AMR) iteration 2:" in (run.root / log_name(run)).read_text()
    (results / "iteration2").mkdir()
    for path in [*results.glob("*.csv"), results / "palace.json"]:
        shutil.copy(path, results / "iteration2")
    assert read(run).finished_passes == ()
    assert summary_of(run, tmp_path)["last_finished_pass"] is None
    assert inspect_run_trustworthiness(run.root).selection.selected_pass_index is None


@pytest.mark.parametrize(
    ("solve_3_wrote", "receipt_first"),
    [((), False), (("mesh",), False), (("mesh", "tables"), False), (("mesh",), True)],
)
def test_a_pass_is_there_until_the_next_solve_writes_over_it(
    tmp_path, solve_3_wrote, receipt_first
):
    """The run keeps no earlier pass, and is ended after pass 2 while Palace refines the mesh.

    The first that the next solve writes are the counts of its mesh, in ``palace.json``, which still has the number of
    pass 2.  It can do so before the receipt, when the log has not got further yet, or after it.
    """
    run = slurm_run(tmp_path, save_adapt_iterations=False)
    process = start_script(run)
    _wait_for_line(run, "(AMR) iteration 2:")
    results, solve_3 = run.root / OUTPUT_DIR, tmp_path / "solve/pass3"

    def write() -> None:
        if "mesh" in solve_3_wrote:
            counts = read_json(solve_3 / "palace.json")["Problem"]
            counts.pop("Iteration", None)
            rewrite_json(
                results / "palace.json", lambda now: now["Problem"].update(counts)
            )
        if "tables" in solve_3_wrote:
            for table in solve_3.glob("*.csv"):
                shutil.copy(table, results)

    if not receipt_first:
        write()
    with (run.root / log_name(run)).open("a", encoding="utf-8") as log:
        log.write(f"{TIME_LIMIT}\n")
    os.killpg(process.pid, signal.SIGTERM)
    assert finish_script(run, process) != 0
    if receipt_first:
        write()
    unfinished = read(run)
    assert read_json(results / "palace.json")["Problem"]["Iteration"] == 2
    assert unfinished.stopped_by == "time_limit"
    summary = summary_of(run, tmp_path)
    selected = inspect_run_trustworthiness(run.root).selection.selected_pass_index
    if solve_3_wrote:
        assert unfinished.finished_passes == ()
        assert summary["last_finished_pass"] is None
        assert selected is None
        return
    assert unfinished.finished_passes == (2,)
    matrix = unfinished.electrostatic_result(palace_iteration=2).capacitance
    assert matrix["pad", "pad"] == pytest.approx(SETTLES_AT_4[1][0] * 1e-15)
    assert summary["last_finished_pass"]["number"] == 2
    assert (selected, _seconds(run)) == (1, 4.0)


@pytest.mark.parametrize("wrote_everything", [False, True])
def test_the_last_solve_is_given_once_palace_has_written_what_the_run_took(
    tmp_path, wrote_everything
):
    """The job ends after Palace's closing line: before the last writes, or after them while the launcher still runs."""
    run = slurm_run(tmp_path, refine_s=None, finish_s=LONG_S)

    def change(schedule: dict) -> None:
        schedule["passes"][-1]["last_writes_s"] = 0 if wrote_everything else LONG_S

    rewrite_json(tmp_path / "bin" / "palace.json", change)
    process = start_script(run)
    _wait_for_line(run, "Peak Memory" if wrote_everything else "Completed 5 iterations")
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    unfinished = read(run)
    last = 6 if wrote_everything else 5
    assert unfinished.finished_passes == tuple(range(1, last + 1))
    assert unfinished.stopped_by == "time_limit"
    assert summary_of(run, tmp_path)["last_finished_pass"]["number"] == last
    assert _seconds(run) == 2.0 * last


@pytest.mark.parametrize("now", [100, -1, None])
@pytest.mark.parametrize("recorded", [0, 50])
def test_a_half_copied_record_shows_that_palace_was_moving_the_pass(
    tmp_path, recorded, now
):
    """The receipt has the first part of the ``palace.json`` in the folder of pass 3, and the log not yet Palace's line.

    Palace ended when it had copied more of it, all but the line break at its end, or all.
    """
    run = run_that_archives_pass_3(tmp_path)
    process = started_until_pass_3_is_whole(run)
    results = run.root / OUTPUT_DIR
    whole = (results / "palace.json").read_bytes() + b"\n"
    (results / "palace.json").write_bytes(whole)
    (results / "iteration3").mkdir()
    (results / "iteration3/palace.json").write_bytes(whole[:recorded])
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    (results / "iteration3/palace.json").write_bytes(whole[:now])
    assert read(run).finished_passes == (1, 2, 3)
    assert summary_of(run, tmp_path)["last_finished_pass"]["number"] == 3
    assert _seconds(run) == 6.0


def _wait_for_line(run: SimpleNamespace, line: str) -> None:
    deadline = time.monotonic() + 20.0
    log = run.root / log_name(run)
    while not log.is_file() or line not in log.read_text():
        assert time.monotonic() < deadline, f"Palace did not print {line!r}"
        time.sleep(0.05)


# ---- What the recorder reads ---------------------------------------------------------------------------------


def _finished_run(tmp_path: Path) -> SimpleNamespace:
    """A run of a Slurm job whose Palace solved every pass, and its log."""
    run = prepared_run(
        tmp_path, declare=False, profile="slurm-single-node", node_check=False
    )
    assert run_script(run) == 0, run.log
    return run


def _record_again(
    run: SimpleNamespace, *, solver_exit_code: int = 0, told_to_end: bool = False
) -> dict:
    """The receipt that the recorder writes for how the launcher ended, called in this process."""
    call = f"{run.root} {solver_exit_code} --log-path {log_name(run)} --tee-exit-code 0 --job-id 4242 --job-name stop --execution-stage solver "
    call += f"--preflight-exit-code 0 --solver-exit-code {solver_exit_code} "
    call += f"--job-told-to-end {'yes' if told_to_end else 'no'}"
    returned_receipt._record_return(returned_receipt._return_request(call.split()))  # noqa: SLF001 -- the recorder's own call, in this process
    return read_json(run.root / RETURNED_RECEIPT)


@pytest.mark.parametrize("end", ["\n", ""])
@pytest.mark.parametrize("message", ["", f"\n{STEP_ABORTED}"])
@pytest.mark.parametrize(
    "before", ["Completed 5", "\nPeak Memory", "Peak Memory", "Total", "\n\n", None]
)
def test_a_run_is_complete_only_when_palace_had_ended_before_slurm_ended_the_job(
    tmp_path, before, message, end
):
    """The line that Slurm writes is in the log before Palace's end, or after it while the recorder still works.

    The launcher ended with 0 and the script was told nothing.  What Palace prints next can be on the same line.
    """
    run = _finished_run(tmp_path)
    log = run.root / log_name(run)
    text = log.read_text()
    at = len(text) if before is None else text.rindex(before)
    if before == "\n\n":
        assert text[:at].splitlines()[-1].startswith("Total")
        at += 1
    log.write_text(f"{text[:at]}{TIME_LIMIT}{message}{end}{text[at:]}")
    receipt = _record_again(run)
    if before is None:
        assert (receipt["status"], receipt["ending"]) == ("completed", "solver_ended")
        resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
        return
    assert (receipt["status"], receipt["ending"]) == ("failed", "job_terminated")
    # The line break right after Slurm's message is its own, so then the empty line at Palace's end is not there.
    last = 5 if (before, end) == ("\n\n", "") else 6
    assert read(run).finished_passes == tuple(range(1, last + 1))
    joined = not f"{message}{end}{text[at:]}".startswith("\n")
    assert read(run).stopped_by == ("unknown" if joined else "time_limit")
    stop_reason = summary_of(run, tmp_path)["convergence"]["stop_reason"]
    assert stop_reason == ("reason_not_recorded" if joined else "time_limit")


@pytest.mark.parametrize("line", [TIME_LIMIT[:-9], f"{CANCELLED} "])
@pytest.mark.parametrize("exit_code", [0, 143])
def test_a_line_without_its_reason_still_says_that_slurm_ended_the_job(
    tmp_path, line, exit_code
):
    """Slurm's line was cut off, or another follows on it: the job was ended all the same, before Palace had ended."""
    run = _finished_run(tmp_path)
    log = run.root / log_name(run)
    head, closing, rest = log.read_text().rpartition("Completed 5")
    log.write_text(f"{head}{line}\n{closing}{rest}")
    receipt = _record_again(run, solver_exit_code=exit_code)
    assert (receipt["status"], receipt["ending"]) == ("failed", "job_terminated")
    assert read(run).stopped_by == "unknown"
    assert read(run).finished_passes == (1, 2, 3, 4, 5, 6)


@pytest.mark.parametrize("label", ["", "0: ", "[1,0]<stdout>:"])
@pytest.mark.parametrize("end", ["\n", ""])
def test_a_message_before_the_only_closing_line_is_no_label(tmp_path, label, end):
    """A run of one pass prints no line about a refinement, so its closing line alone would tell a rank's label."""
    run = prepared_run(
        tmp_path,
        declare=False,
        profile="slurm-single-node",
        node_check=False,
        values=SETTLES_AT_4[:1],
    )
    assert run_script(run) == 0, run.log
    log = run.root / log_name(run)
    before, start, text = log.read_text().partition(f"{RUN_START_LINE}\n")
    labelled = "".join(f"{label}{line}" for line in text.splitlines(keepends=True))
    head, closing, rest = labelled.partition(f"{label}Completed 0 iterations")
    assert closing
    log.write_text(
        f"{before}{start}{head}{TIME_LIMIT}\n{STEP_ABORTED}{end}{closing}{rest}"
    )
    receipt = _record_again(run, solver_exit_code=143, told_to_end=True)
    assert (receipt["status"], receipt["ending"]) == ("failed", "job_terminated")
    assert read(run).finished_passes == (1,)
    assert read(run).stopped_by == "time_limit"
    assert summary_of(run, tmp_path)["last_finished_pass"]["number"] == 1


@pytest.mark.parametrize(
    ("label", "message"),
    [
        ("", STEP_ABORTED),
        ("0: ", "srun: error: node1: task 0: Terminated"),
        ("", "PRTE: Forwarding signal 18 to job"),
        ("[1,0]<stdout>:", "mpirun: Forwarding signal 18 to job"),
        ("0: ", f"1: slurmstepd-node2: error: {_STEP_ENDED}"),
        (" 0: ", f"12: slurmstepd: error: {_STEP_ENDED}"),
        ("[1,0]<stdout>:", f"[1,8]<stderr>:slurmstepd: error: {_STEP_ENDED}"),
        ("0: [1,0]<stdout>:", f"0: slurmstepd: error: {_STEP_ENDED}"),
        (" 0: [1,0]<stdout>:", "12: mpirun: Forwarding signal 18 to job"),
        ("[1,0]<stdout>:0: ", "[1,2]<stderr>:srun: error: node2: task 1: Killed"),
    ],
)
@pytest.mark.parametrize("written", [False, True])
@pytest.mark.parametrize("joined", [False, True])
def test_slurm_can_write_between_the_last_table_and_the_end_of_palace(
    tmp_path, label, message, written, joined
):
    """Slurm ends the job after the row ``Total`` of the last table, and Palace had ``written`` its last file or not.

    The launcher then has a ``message`` of its own, or passes one on that Slurm wrote on another node, and puts ``label``
    before each line of the rank that Palace prints from.  Of two launchers, the message can have the label of the outer
    one only.  That line can be ``joined`` with the message.
    """
    run = _finished_run(tmp_path)
    log = run.root / log_name(run)
    before, start, text = log.read_text().partition(f"{RUN_START_LINE}\n")
    head, peak, table = text.partition("\nPeak Memory")
    rows, end, _after = table.partition("\n\n")
    lines = f"{head}{peak}{rows}\n".splitlines()
    step = TIME_LIMIT.replace("JOB 4242", "STEP 4242.0")
    log.write_text(
        f"{before}{start}"
        + "".join(f"{label}{line}\n" for line in lines)
        + f"{TIME_LIMIT}\n{label}{step}\n{message}"
        + ("" if joined else "\n")
        + (f"{label}\n" if written else "")
    )
    assert end, "the stand-in prints an empty line after its last table"
    receipt = _record_again(run, solver_exit_code=143, told_to_end=True)
    assert (receipt["status"], receipt["ending"]) == ("failed", "job_terminated")
    # Without a label, the line break right after the message is its own.
    last = 6 if written and (label or not joined) else 5
    assert read(run).finished_passes == tuple(range(1, last + 1))
    summary = summary_of(run, tmp_path)
    assert summary["last_finished_pass"]["number"] == last
    assert summary["convergence"]["stop_reason"] == "time_limit"


def test_everything_the_receipt_says_of_a_file_is_of_the_same_bytes(
    tmp_path, monkeypatch
):
    """Slurm or a launcher writes into the log at every reading, and Palace its last ``palace.json`` at the first."""
    run = _finished_run(tmp_path)
    log, metadata = run.root / log_name(run), run.root / OUTPUT_DIR / "palace.json"
    record, whole = returned_receipt.record_for_path, metadata.read_text()

    def others_write(root: Path, path: str):
        with log.open("a") as handle:
            handle.write("srun: a message of the launcher\n")
        if metadata.read_text() == whole:
            last = json.loads(whole)
            last["PeakMemoryMegabytes"]["Max"] = 11
            metadata.write_text(json.dumps(last))
        return record(root, path)

    monkeypatch.setattr(returned_receipt, "record_for_path", others_write)
    receipt = _record_again(run)
    assert receipt["status"] == "completed"
    assert receipt["log"] in receipt["output_files"]
    assert receipt["log"]["bytes"] < log.stat().st_size
    assert receipt["solver_identity"]["PeakMemoryMegabytes"]["Max"] == 11
    resolved = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    assert resolved.cost.peak_memory_megabytes["Max"] == 11


@pytest.mark.parametrize("label", ["0: ", " 0: ", "[1,0]<stdout>:"])
def test_a_launcher_can_put_the_rank_before_each_line(tmp_path, label):
    """``srun --label`` and ``mpirun --tag-output`` do, on the empty line at Palace's end too.

    Slurm ends the job when Palace has written everything and the launcher has not returned yet.
    """
    run = _finished_run(tmp_path)
    log = run.root / log_name(run)
    before, start, text = log.read_text().partition(f"{RUN_START_LINE}\n")
    lines = "".join(f"{label}{line}\n" for line in text.splitlines())
    log.write_text(f"{before}{start}{lines}{TIME_LIMIT}\n")
    receipt = _record_again(run, solver_exit_code=143, told_to_end=True)
    assert (receipt["status"], receipt["ending"]) == ("failed", "job_terminated")
    assert read(run).finished_passes == (1, 2, 3, 4, 5, 6)
    summary = summary_of(run, tmp_path)
    assert summary["last_finished_pass"]["number"] == 6
    assert summary["convergence"]["stop_reason"] == "time_limit"


def test_a_pass_that_was_written_is_known_by_a_line_with_the_rank_before_it(tmp_path):
    """As above, for the line that Palace prints before it moves the pass into its folder."""
    run = run_that_archives_pass_3(tmp_path)
    process = started_until_pass_3_is_whole(run)
    say_that_pass_3_is_written(run, label="0: ")
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    assert read(run).finished_passes == (1, 2, 3)


def test_the_provenance_names_the_part_of_the_log_that_the_sampling_was_read_from(
    tmp_path,
):
    """SCGSim 4.x recorded the log twice, and a launcher could write into it in between: both records are right."""
    logs = [sampling_log("converged with")] * 6
    run = slurm_run(tmp_path, problem="Driven", adaptive=True, logs=logs, refine_s=None)
    assert run_script(run) == 0, run.log
    log = run.root / log_name(run)
    with log.open("a") as handle:
        handle.write("srun: a message of the launcher\n")
    longer = returned_receipt.record_for_path(run.root, log_name(run))

    def as_4x_wrote_it(receipt: dict) -> None:
        files = receipt["output_files"]
        files[files.index(receipt["log"])] = longer

    rewrite_json(run.root / RETURNED_RECEIPT, as_4x_wrote_it)
    first = read_json(run.root / RETURNED_RECEIPT)["log"]["sha256"]
    assert first != longer["sha256"]
    resolved = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    result = resolved.driven_result()
    assert result.adaptive_sampling
    named = {item["path"]: item["sha256"] for item in result.provenance["source_files"]}
    assert named[log_name(run)] == first


# ---- The passes that are held --------------------------------------------------------------------------------


def test_the_tables_of_one_pass_at_a_time_are_held(tmp_path, monkeypatch):
    """A Driven pass has a row for each frequency, and a run can have many passes."""
    run = slurm_run(tmp_path, refine_s=None, finish_s=LONG_S)
    process = start_script(run)
    _wait_for_line(run, "Peak Memory")
    assert slurm_ends(run, process, TIME_LIMIT) != 0
    held: list[weakref.ref] = []
    most = []
    read_folder = finished_passes.read_result_folder

    def counted(*args):
        gc.collect()
        most.append(sum(item() is not None for item in held))
        result = read_folder(*args)
        held.append(weakref.ref(result))
        return result

    def of_every_pass(*_args):
        raise AssertionError("what the tables of every pass hold is collected")

    monkeypatch.setattr(SnapshotReader, "load_optional", of_every_pass)
    monkeypatch.setattr(finished_passes, "read_result_folder", counted)
    unfinished = read(run)
    assert unfinished.finished_passes == (1, 2, 3, 4, 5, 6)
    assert most == [0] * 6
    passes = summary_of(run, tmp_path)["convergence"]["passes"]
    assert [item["mesh_elements"] for item in passes] == [
        500 * number for number in range(1, 7)
    ]

    # So a pass is compared with the receipt again when it is asked for.
    table = run.root / OUTPUT_DIR / "iteration2/terminal-C.csv"
    table.write_bytes(table.read_bytes().replace(b"1", b"2", 1))
    assert unfinished.electrostatic_result(palace_iteration=1).capacitance
    with pytest.raises(ValueError, match="iteration2.* changed after"):
        unfinished.electrostatic_result(palace_iteration=2)


def test_a_table_of_a_completed_run_is_read_line_by_line(tmp_path, monkeypatch):
    """A Driven sweep can be long, and only a caller that compared the bytes with the receipt has them already."""
    path = tmp_path / "port-S.csv"
    path.write_bytes(b"f (GHz), |S[1][1]| (dB)\r\n4.0, -1.5\r\n\r\n5.0, -2.5\r\n")
    of_bytes = read_csv_table(path, path.read_bytes())

    def whole(*_args, **_options):
        raise AssertionError("the whole file is held as one text")

    monkeypatch.setattr(Path, "read_bytes", whole)
    monkeypatch.setattr(Path, "read_text", whole)
    assert read_csv_table(path) == of_bytes
    assert [row["f (GHz)"] for row in of_bytes.rows] == [4.0, 5.0]


# ---- The output of a Slurm job -------------------------------------------------------------------------------


def test_a_setup_command_does_not_send_the_output_of_palace_elsewhere(tmp_path):
    """``exec >file`` in a setup command, or in a file that it reads, holds for the rest of the script."""
    run = prepared_run(tmp_path, declare=False)
    elsewhere, settings = tmp_path / "setup.log", tmp_path / "settings.sh"
    settings.write_text(f'exec >"{elsewhere}" 2>&1\necho "of the setup"\n')
    plan = run.sim.prepare_handoff(
        profile="slurm-single-node",
        executable=str(tmp_path / "bin" / "palace"),
        resources={"nodes": 1, "ntasks": 1, "cpus_per_task": 1},
        setup_commands=[f". {settings}"],
        node_check=False,
    )
    run = run_of(run, plan)
    assert run_script(run) == 0, run.log
    assert elsewhere.read_text() == "of the setup\n"
    assert "Completed 5 iterations" in run.log
    resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
