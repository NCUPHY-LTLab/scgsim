"""A run whose ``config.json`` somebody changed while Palace was solving leaves a failed receipt that names it.

The run script, the recorder and the runner are the real ones; Palace and ``srun`` are stand-ins.
"""

from __future__ import annotations

import json
import shutil
import sys

import pytest
from palace_stop_support import prepared_run, run_of, run_script

from scgsim.contracts.palace_run_folder import RETURNED_RECEIPT, read_json
from scgsim.palace import inspect_run_trustworthiness

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the runner's stop is checked through /proc",
)
EDITS = {
    "another order": lambda record: record["Solver"].update(Order=9),
    "no Boundaries": lambda record: record.update(Boundaries=None),
    "no Model": lambda record: record.update(Model=None),
    "cut": None,
    "removed": None,
}


@pytest.fixture
def edited_run(tmp_path):
    """A finished Slurm job whose ``config.json`` was changed after the solve and before the receipt was written."""

    def finish(edit: str, *, declare: bool):
        run = prepared_run(tmp_path, problem="Eigenmode", declare=declare)
        found = tmp_path / "bin" / "palace"
        inside = tmp_path / "inside"
        inside.mkdir()
        for file in (found, found.with_suffix(".json")):
            shutil.copy(file, inside)
        plan = run.sim.prepare_handoff(
            profile="slurm-single-node",
            executable="palace",
            resources={"nodes": 1, "ntasks": 1, "cpus_per_task": 1},
            node_check=False,
        )
        job = run_of(run, plan)
        config = job.root / "config.json"
        after = tmp_path / "after.json"
        if EDITS[edit] is not None:
            record = json.loads(config.read_text())
            EDITS[edit](record)
            after.write_text(json.dumps(record))
        elif edit == "cut":
            after.write_text(config.read_text()[:200])
        change = f'cp "{after}" config.json' if after.exists() else "rm config.json"
        srun = tmp_path / "bin" / "srun"
        srun.write_text(
            f'#!/bin/sh\nshift\n"{inside}/palace" "$@"\ncode=$?\n{change}\nexit $code\n'
        )
        srun.chmod(0o755)
        return job, run_script(job)

    return finish


@pytest.mark.parametrize("declare", [False, True], ids=["passes", "convergence"])
@pytest.mark.parametrize("edit", EDITS)
def test_a_config_changed_during_the_solve_leaves_a_failed_receipt(
    edited_run, edit, declare
):
    """The receipt is there whatever the config has become, and what reads the run says which file it was."""
    job, code = edited_run(edit, declare=declare)
    assert code == 3, job.log
    receipt = read_json(job.root / RETURNED_RECEIPT)
    assert receipt["status"] == "failed"
    assert receipt["changed_inputs"] == ["config.json"]

    with pytest.raises((OSError, ValueError), match=r"config\.json"):
        inspect_run_trustworthiness(job.root)
