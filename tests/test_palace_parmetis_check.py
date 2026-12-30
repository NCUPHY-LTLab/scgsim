"""What SCGSim says when Palace says that it uses METIS in place of the ParMETIS ordering.

A Palace built without ParMETIS, possible from 0.20, prints a warning as it reads a config that asks for it, goes on with
METIS and exits with 0.  In the dry run that stops the run; in the log of the solve it goes into the receipt.  Without
the warning SCGSim says nothing.  The run script, the recorder and the runner are the real ones; Palace and ``srun`` are
stand-ins.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from palace_result_summary_support import summary_of
from palace_stop_support import prepared_run, run_of, run_script

from scgsim.contracts.palace_run_folder import (
    RETURNED_RECEIPT,
    RUNTIME_COMPATIBILITY,
    read_json,
)
from scgsim.palace import resolve_palace_result

needs_proc = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the runner's stop is checked through /proc",
)
REFUSED = "This Palace was built without ParMETIS and would use METIS instead, so nothing was solved"
REPLACED = "Palace said that it uses the METIS column ordering in place of ParMETIS"
MESSAGE = "ParMETIS column ordering requested but Palace was not built with ParMETIS support, using METIS instead!"
CUT_MESSAGE = MESSAGE.removesuffix("ParMETIS support, using METIS instead!")
QUOTED_MESSAGE = f'looked for "{MESSAGE}" and did not find it'
REPORTED_MESSAGE = (
    f"nothing found\n--> Warning! (expected heading, no match)\n{MESSAGE}"
)
QUOTED_WARNINGS = {
    start: f"Expected output:\n{start}--> Warning!\n{start}{MESSAGE}"
    for start in (
        "expected: ",
        "    ",
        "[1] ",
        "> ",
        "1: ",
        "0: 1: ",
        "0: 0: ",
        "[1,2]<stdout>:",
        "[1,0]<stdout>:0: ",
    )
}
NOT_THE_WARNING = [
    pytest.param("ParMETIS", None, id="no warning"),
    pytest.param("ParMETIS", CUT_MESSAGE, id="cut"),
    pytest.param("ParMETIS", QUOTED_MESSAGE, id="quoted"),
    pytest.param("ParMETIS", REPORTED_MESSAGE, id="below another heading"),
    *(
        pytest.param("ParMETIS", warning, id=f"both lines quoted behind {start!r}")
        for start, warning in QUOTED_WARNINGS.items()
    ),
    pytest.param("METIS", MESSAGE, id="METIS asked for"),
]
"""The ordering the config asks for and what Palace warns of, where Palace does not replace ParMETIS as far as it says."""
IN_THE_RECEIPT = {"requested": "ParMETIS", "used": "METIS"}


def warn_with(palace: Path, message: str | None) -> None:
    """Make the stand-in ``palace`` warn with ``message``, whatever the config asks for; without one it says nothing."""
    if message is None:
        return
    schedule = palace.with_suffix(".json")
    entries = json.loads(schedule.read_text())
    entries.update(version="0.20.0", warning=message)
    schedule.write_text(json.dumps(entries))


@needs_proc
@pytest.mark.parametrize("style", ["binary", "wrapper"])
def test_a_dry_run_that_says_metis_is_used_instead_stops_the_run(tmp_path, style):
    """Palace exits with 0; the run script ends before the solve, and says why and what to do."""
    run = prepared_run(
        tmp_path, problem="Eigenmode", style=style, column_ordering="ParMETIS"
    )
    warn_with(tmp_path / "bin" / "palace", MESSAGE)

    assert run_script(run) == 78, run.log
    assert not run.pids_path.exists()
    assert REFUSED in run.log
    receipt = read_json(run.root / RETURNED_RECEIPT)
    assert receipt["execution_stage"] == "config_compatibility"
    assert receipt["solver_invoked"] is False
    assert "column_ordering" not in receipt
    record = read_json(run.root / RUNTIME_COMPATIBILITY)
    assert record["compatibility"]["verified"] is False


@needs_proc
@pytest.mark.parametrize(("ordering", "message"), NOT_THE_WARNING)
def test_a_dry_run_without_the_whole_warning_goes_on_to_the_solve(
    tmp_path, ordering, message
):
    """What Palace does not say in full about this config stops nothing."""
    run = prepared_run(tmp_path, problem="Eigenmode", column_ordering=ordering)
    warn_with(tmp_path / "bin" / "palace", message)

    assert run_script(run) == 0, run.log
    assert REFUSED not in run.log
    record = read_json(run.root / RUNTIME_COMPATIBILITY)
    assert record["compatibility"]["verified"] is True


# ---- A launcher that starts another Palace --------------------------------------------------------------------


@pytest.fixture
def launched(tmp_path):
    """Prepare a Slurm job whose ``srun`` starts another Palace than the run script finds.

    The other one warns with ``message``; its output goes through the shell command ``through``.
    """

    def prepare(
        *, message=MESSAGE, ordering="ParMETIS", declare=False, through="cat"
    ) -> SimpleNamespace:
        run = prepared_run(
            tmp_path, problem="Eigenmode", column_ordering=ordering, declare=declare
        )
        found = tmp_path / "bin" / "palace"
        other = tmp_path / "inside" / "palace"
        other.parent.mkdir()
        for file in (found, found.with_suffix(".json")):
            shutil.copy(file, other.parent)
        warn_with(other, message)
        srun = tmp_path / "bin" / "srun"
        srun.write_text(f'#!/bin/sh\nshift\nexec "{other}" "$@" 2>&1 | {through}\n')
        srun.chmod(0o755)
        plan = run.sim.prepare_handoff(
            profile="slurm-single-node",
            executable="palace",
            resources={"nodes": 1, "ntasks": 1, "cpus_per_task": 1},
            node_check=False,
        )
        return run_of(run, plan)

    return prepare


@needs_proc
@pytest.mark.parametrize("declare", [True, False])
def test_the_receipt_says_that_the_solve_used_metis(launched, tmp_path, declare):
    """The dry run met a Palace with ParMETIS, the solve one without.  The result is right, so the run is completed."""
    job = launched(declare=declare)
    assert run_script(job) == 0, job.log
    receipt = read_json(job.root / RETURNED_RECEIPT)
    assert receipt["column_ordering"] == IN_THE_RECEIPT
    assert REPLACED in job.log
    result = resolve_palace_result(job.root, expected_handoff_id=job.handoff_id)
    assert result.status == "completed"
    assert summary_of(job, tmp_path)["run"]["status"] == "completed"


@needs_proc
@pytest.mark.parametrize(
    "through",
    [
        "sed 's/^/0: /'",
        "sed 's/^/ 0: /'",
        "sed 's/^/[1,0]<stdout>:/'",
        "sed 's/^/[1,0]<stdout>: /'",
        "sed 's/^/0: [1,0]<stdout>: /'",
        "sed 's/^/0: /' | sed -n '1,/using METIS instead/p'",
    ],
    ids=[
        "srun",
        "srun with more than ten tasks",
        "mpirun of Open MPI 4",
        "mpirun of Open MPI 5",
        "mpirun below srun",
        "the log ends with the warning",
    ],
)
def test_the_warning_is_found_behind_the_label_of_a_launcher(launched, through):
    """``srun --label`` and ``mpirun --tag-output`` put one before each line; what Palace prints later is not needed."""
    job = launched(through=through)
    run_script(job)
    receipt = read_json(job.root / RETURNED_RECEIPT)
    assert receipt["column_ordering"] == IN_THE_RECEIPT


@needs_proc
@pytest.mark.parametrize(
    ("ordering", "message", "through"),
    [
        *(pytest.param(*case.values, "cat", id=case.id) for case in NOT_THE_WARNING),
        pytest.param(
            "ParMETIS",
            MESSAGE,
            "sed '1,/using METIS instead/d'",
            id="the start of the log is missing",
        ),
    ],
)
def test_without_the_whole_warning_the_receipt_says_nothing(
    launched, ordering, message, through
):
    """What Palace does not say in full about this config is not concluded: no field, whatever it used."""
    job = launched(ordering=ordering, message=message, through=through)
    assert run_script(job) == 0, job.log
    assert "column_ordering" not in read_json(job.root / RETURNED_RECEIPT)
    assert REPLACED not in job.log


EDIT_THE_CONFIG = """{ cat; python3 -c '
import json, pathlib
config = pathlib.Path("config.json")
record = json.loads(config.read_text())
record["Solver"]["Linear"] = None
config.write_text(json.dumps(record))
'; }"""


@needs_proc
def test_a_config_edited_during_the_solve_gives_a_failed_receipt_without_the_field(
    launched,
):
    """The config that Palace read is gone, so nothing is said of what it asked for; the receipt names the edit."""
    job = launched(through=EDIT_THE_CONFIG)
    assert run_script(job) != 0, job.log
    receipt = read_json(job.root / RETURNED_RECEIPT)
    assert receipt["status"] == "failed"
    assert receipt["changed_inputs"] == ["config.json"]
    assert "column_ordering" not in receipt
