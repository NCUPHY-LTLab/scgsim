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
IN_THE_RECEIPT = {"requested": "ParMETIS", "used": "METIS"}


def build_without_parmetis(palace: Path, message: str = MESSAGE) -> None:
    """Make the stand-in ``palace`` warn with ``message``, whatever the config asks for, as one without ParMETIS."""
    schedule = palace.with_suffix(".json")
    entries = json.loads(schedule.read_text())
    entries.update(version="0.20.0", warning=message)
    schedule.write_text(json.dumps(entries))


@needs_proc
@pytest.mark.parametrize("style", ["binary", "wrapper"])
@pytest.mark.parametrize(
    ("ordering", "message", "exit_code"),
    [
        ("ParMETIS", MESSAGE, 78),
        ("ParMETIS", CUT_MESSAGE, 0),
        ("ParMETIS", QUOTED_MESSAGE, 0),
        ("ParMETIS", None, 0),
        ("METIS", MESSAGE, 0),
    ],
    ids=["whole", "cut", "quoted", "no warning", "METIS asked for"],
)
def test_a_dry_run_that_says_metis_is_used_instead_stops_the_run(
    tmp_path, style, ordering, message, exit_code
):
    """Palace exits with 0; the run script ends before the solve, and says why and what to do."""
    run = prepared_run(
        tmp_path, problem="Eigenmode", style=style, column_ordering=ordering
    )
    if message is not None:
        build_without_parmetis(tmp_path / "bin" / "palace", message)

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
    """Prepare a Slurm job whose ``srun`` starts another Palace than the run script finds.

    The other one is built without ParMETIS when told so; its output goes through the shell command ``through``.
    """

    def prepare(
        *, without_parmetis, ordering="ParMETIS", declare=False, through="cat"
    ) -> SimpleNamespace:
        run = prepared_run(
            tmp_path, problem="Eigenmode", column_ordering=ordering, declare=declare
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
        "sed 's/^/0: /' | sed -n '1,/using METIS instead/p'",
    ],
    ids=["whole log", "the log ends with the warning"],
)
def test_the_warning_is_found_behind_the_label_of_a_launcher(launched, through):
    """``srun --label`` numbers every line; the warning is found by itself, also when Palace printed nothing after it."""
    job = launched(without_parmetis=True, through=through)
    run_script(job)
    receipt = read_json(job.root / RETURNED_RECEIPT)
    assert receipt["column_ordering"] == IN_THE_RECEIPT


@needs_proc
@pytest.mark.parametrize(
    ("ordering", "without_parmetis", "through"),
    [
        ("ParMETIS", False, "cat"),
        ("ParMETIS", True, "sed '1,/using METIS instead/d'"),
        ("ParMETIS", True, f"sed 's/{MESSAGE}/{CUT_MESSAGE}/'"),
        ("ParMETIS", False, f"cat; echo 'launcher: {QUOTED_MESSAGE}'"),
        ("METIS", True, "cat"),
    ],
    ids=["no warning", "start missing", "cut", "quoted", "METIS asked for"],
)
def test_without_the_whole_warning_the_receipt_says_nothing(
    launched, ordering, without_parmetis, through
):
    """What Palace does not say in full about this config is not concluded: no field, whatever it used."""
    job = launched(
        ordering=ordering, without_parmetis=without_parmetis, through=through
    )
    assert run_script(job) == 0, job.log
    assert "column_ordering" not in read_json(job.root / RETURNED_RECEIPT)
    assert REPLACED not in job.log
