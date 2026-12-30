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
REPLACED = "Palace solved with the METIS column ordering, not with ParMETIS"


def build_without_parmetis(palace: Path) -> None:
    """Make the stand-in ``palace`` one built without ParMETIS, in the schedule beside it."""
    schedule = palace.with_suffix(".json")
    entries = json.loads(schedule.read_text())
    entries.update(version="0.20.0", without_parmetis=True)
    schedule.write_text(json.dumps(entries))


@needs_proc
@pytest.mark.parametrize("style", ["binary", "wrapper"])
@pytest.mark.parametrize(
    ("ordering", "without_parmetis", "exit_code"),
    [("ParMETIS", True, 78), ("ParMETIS", False, 0), ("METIS", True, 0)],
)
def test_a_dry_run_that_says_metis_is_used_instead_stops_the_run(
    tmp_path, style, ordering, without_parmetis, exit_code
):
    """Palace exits with 0; the run script ends before the solve, and says why and what to do."""
    run = prepared_run(
        tmp_path, problem="Eigenmode", style=style, column_ordering=ordering
    )
    if without_parmetis:
        build_without_parmetis(tmp_path / "bin" / "palace")

    assert run_script(run) == exit_code, run.log
    refused = exit_code != 0
    assert run.pids_path.exists() is not refused
    assert (REFUSED in run.log) is refused
    receipt = read_json(run.root / RETURNED_RECEIPT)
    stage = "config_compatibility" if refused else "solver"
    assert receipt["execution_stage"] == stage
    assert receipt["solver_invoked"] is not refused
    assert "column_ordering" not in receipt
    record = read_json(run.root / RUNTIME_COMPATIBILITY)
    assert record["compatibility"]["verified"] is not refused


# ---- A launcher that starts another Palace --------------------------------------------------------------------


@pytest.fixture
def launched(tmp_path):
    """Prepare a Slurm job that asks for ParMETIS, whose ``srun`` starts another Palace than the run script finds.

    The other one is built without ParMETIS when told so; its output goes through the shell command ``through``.
    """

    def prepare(*, without_parmetis, declare=False, through="cat") -> SimpleNamespace:
        run = prepared_run(
            tmp_path, problem="Eigenmode", column_ordering="ParMETIS", declare=declare
        )
        found = tmp_path / "bin" / "palace"
        other = tmp_path / "inside" / "palace"
        other.parent.mkdir()
        for file in (found, found.with_suffix(".json")):
            shutil.copy(file, other.parent)
        if without_parmetis:
            build_without_parmetis(other)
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
    job = launched(without_parmetis=True, declare=declare)
    assert run_script(job) == 0, job.log
    receipt = read_json(job.root / RETURNED_RECEIPT)
    assert receipt["column_ordering"] == {"requested": "ParMETIS", "used": "METIS"}
    assert REPLACED in job.log
    result = resolve_palace_result(job.root, expected_handoff_id=job.handoff_id)
    assert result.status == "completed"
    assert summary_of(job, tmp_path)["run"]["status"] == "completed"


@needs_proc
@pytest.mark.parametrize(
    ("without_parmetis", "through"),
    [(False, "cat"), (True, "sed '1,/using METIS instead/d'")],
    ids=["with ParMETIS", "without, and the start of the log is missing"],
)
def test_without_the_message_the_receipt_says_nothing(
    launched, without_parmetis, through
):
    """What the log does not say is not concluded: no field, whatever Palace used."""
    job = launched(without_parmetis=without_parmetis, through=through)
    assert run_script(job) == 0, job.log
    assert "column_ordering" not in read_json(job.root / RETURNED_RECEIPT)
    assert REPLACED not in job.log
