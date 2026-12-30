"""A stand-in Palace that waits between solving pass 3 and moving it into a folder of its own, and what moves it."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

from palace_stand_in_solver import read_pids
from palace_stop_support import LONG_S, log_name, rewrite_json, start_script, wait_for
from test_palace_unfinished_run import slurm_run

from scgsim.contracts.palace_run_folder import OUTPUT_DIR, RETURNED_RECEIPT, read_json

PASS_3_IS_MOVED = """cd results/palace && mkdir -p iteration3 && cp palace.json iteration3/
for table in *.csv; do [ -L "$table" ] || { mv "$table" iteration3/ && ln -s "iteration3/$table" .; }; done
for folder in iteration3 .; do sed -i 's/"Iteration": 2/"Iteration": 3/' $folder/palace.json; done"""
"""Palace moves pass 3 into a folder of its own, writes its number there and then at the top level, and refines again."""
PASS_3_IS_BEING_MOVED = """cd results/palace && mkdir iteration3 && cp palace.json iteration3/
mv {table} iteration3/ && ln -s iteration3/{table} ."""
"""Palace has moved the first ``table`` of pass 3, in the order in which the folder gives them.  Its number is not there
yet; Palace 0.18.1 had written it before (``numbers_first`` of the stand-in)."""


def wait_for_pass_3(log: Path) -> None:
    """Wait until the third pass is solved, which its line in the ``log`` says."""
    deadline = time.monotonic() + 20.0
    while log.read_text().count("Indicator norm") < 3:
        assert time.monotonic() < deadline, "pass 3 was not solved"
        time.sleep(0.05)


def record_in_receipt(run: SimpleNamespace, name: str, content: bytes | None) -> None:
    """Let the receipt have ``content`` for the output file ``name``, or no record of it."""

    def change(receipt: dict) -> None:
        path = f"{OUTPUT_DIR}/{name}"
        entry = next(item for item in receipt["output_files"] if item["path"] == path)
        if content is None:
            receipt["output_files"].remove(entry)
        else:
            digest = hashlib.sha256(content).hexdigest()
            entry.update(bytes=len(content), sha256=digest)

    rewrite_json(run.root / RETURNED_RECEIPT, change)


def say_that_pass_3_is_written(run: SimpleNamespace, *, label: str = "") -> None:
    """The line that Palace prints when it has written all of pass 3, right before it makes a folder for it.

    The launcher puts ``label`` before each line.
    """
    with (run.root / log_name(run)).open("a", encoding="utf-8") as log:
        log.write(f"{label}\n{label}Adaptive mesh refinement (AMR) iteration 3:\n")


def begin_to_move_pass_3(run: SimpleNamespace, table: str) -> None:
    """Move the first ``table`` of pass 3 into its own folder, as Palace does."""
    commands = PASS_3_IS_BEING_MOVED.format(table=table)
    subprocess.run(["bash", "-c", commands], cwd=run.root, check=True)


def run_that_archives_pass_3(
    tmp_path: Path, *, declare: bool = True, numbers_first: bool = False, **options
) -> SimpleNamespace:
    """A run whose Palace waits between the solve of pass 3 and moving it into a folder of its own.

    With ``numbers_first`` it numbers a pass before it moves it, as Palace 0.18.1; ``options`` are ``slurm_run``'s.
    """
    run = slurm_run(tmp_path, declare=declare, refine_s=None, **options)

    def change(schedule: dict) -> None:
        schedule["passes"][2]["archive_s"] = LONG_S
        schedule["numbers_first"] = numbers_first

    rewrite_json(tmp_path / "bin" / "palace.json", change)
    return run


def number_pass_3(run: SimpleNamespace) -> None:
    """Write its number where Palace does once it has moved all of pass 3, before the next solve."""
    for folder in ("iteration3", "."):
        metadata = run.root / OUTPUT_DIR / folder / "palace.json"
        before = metadata.read_text(encoding="utf-8")
        metadata.write_text(
            before.replace('"Iteration": 2', '"Iteration": 3'), encoding="utf-8"
        )


def run_that_converges_at_pass_3(
    tmp_path: Path, *, declare: bool = True, numbers_first: bool = False
) -> SimpleNamespace:
    """That run with the matrix of pass 1 in passes 2 and 3, so that the criteria hold twice in a row at pass 3."""
    run = run_that_archives_pass_3(
        tmp_path, declare=declare, numbers_first=numbers_first
    )
    passes = read_json(tmp_path / "bin" / "palace.json")["passes"]
    for later in passes[1:3]:
        shutil.copy(Path(passes[0]["tables"]) / "terminal-C.csv", later["tables"])
    return run


def started_until_pass_3_is_whole(run: SimpleNamespace) -> subprocess.Popen[bytes]:
    """The process of the started run script, whose Palace has written pass 3."""
    process = start_script(run)
    read_pids(run.pids_path)
    wait_for(run.root / OUTPUT_DIR / "iteration2/palace.json")
    wait_for_pass_3(run.root / log_name(run))
    return process
