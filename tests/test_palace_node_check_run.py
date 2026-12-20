"""A declared run with the node check on, from ``prepare_handoff`` to the result: the check is part of the run.

The run folder is the one ``write_config()`` and ``prepare_handoff()`` write for a real Route B SGB build
(``palace_stop_support``), on ``slurm-single-node`` with ``node_check=True``.  Its script runs for real with a
``python3`` that sees only the standard library; ``srun`` is the stand-in of ``palace_node_check_support``,
which reports the ranks' measurements and then starts the stand-in Palace of ``palace_stand_in_solver``.  No
solver runs.
"""

from __future__ import annotations

import json
import re
import sys

import pytest
from palace_node_check_support import healthy, rank, write_srun
from palace_stop_support import LONG_S, prepared_run, run_script

from scgsim.contracts.palace_run_folder import (
    NODE_CHECK_RECORD,
    NODE_CHECK_SCRIPT,
    RETURNED_RECEIPT,
    read_json,
    sha256,
)
from scgsim.palace import inspect_run_trustworthiness, resolve_palace_result

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the runner's stop is checked through /proc",
)


def test_a_checked_run_resolves_and_its_check_is_part_of_its_execution(tmp_path):
    """The check passes, the run stops at convergence and resolves; a changed copy of the check is refused."""
    run = prepared_run(
        tmp_path,
        profile="slurm-single-node",
        node_check=True,
        refine_s=[0.05, 0.05, 0.05, LONG_S, 0.05, 0.05],
    )
    write_srun(run.python, healthy(1, 1))
    assert run_script(run) == 0, run.log
    assert "node check passed: 1 rank on 1 host" in run.log
    result = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    assert result.solver_end.stopped_after == 4
    receipt = read_json(run.root / RETURNED_RECEIPT)
    assert receipt["node_check"]["passed"] is True
    assert receipt["node_check"]["record"] == NODE_CHECK_RECORD
    (bound,) = (
        entry for entry in receipt["output_files"] if entry["path"] == NODE_CHECK_RECORD
    )
    assert bound["sha256"] == sha256(run.root / NODE_CHECK_RECORD)
    copy = run.root / NODE_CHECK_SCRIPT
    copy.write_text(copy.read_text() + "# changed after the handoff\n")
    with pytest.raises(ValueError, match="node_check_script hash is inconsistent"):
        resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)


@pytest.mark.parametrize("loss", ["deleted", "changed"])
def test_a_checked_run_whose_record_was_lost_or_changed_is_refused(tmp_path, loss):
    """The record is one of the run's outputs: without it as the receipt bound it, neither reader accepts the run."""
    run = prepared_run(
        tmp_path,
        profile="slurm-single-node",
        node_check=True,
        refine_s=[0.05, 0.05, 0.05, LONG_S, 0.05, 0.05],
    )
    write_srun(run.python, healthy(1, 1))
    assert run_script(run) == 0, run.log
    record = run.root / NODE_CHECK_RECORD
    if loss == "deleted":
        record.unlink()
    else:
        payload = read_json(record)
        payload["failing_hosts"] = ["node9"]
        record.write_text(json.dumps(payload, indent=2) + "\n")
    with pytest.raises(
        (ValueError, FileNotFoundError), match=re.escape(NODE_CHECK_RECORD)
    ):
        resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    with pytest.raises(
        (ValueError, FileNotFoundError), match=re.escape(NODE_CHECK_RECORD)
    ):
        inspect_run_trustworthiness(run.root)


def test_a_receipt_of_a_checked_run_that_does_not_list_the_record_is_refused(tmp_path):
    """Result reading requires the record of a run whose handoff checked its nodes, as it requires its tables."""
    run = prepared_run(
        tmp_path,
        profile="slurm-single-node",
        node_check=True,
        refine_s=[0.05, 0.05, 0.05, LONG_S, 0.05, 0.05],
    )
    write_srun(run.python, healthy(1, 1))
    assert run_script(run) == 0, run.log
    receipt_path = run.root / RETURNED_RECEIPT
    receipt = read_json(receipt_path)
    receipt["output_files"] = [
        entry for entry in receipt["output_files"] if entry["path"] != NODE_CHECK_RECORD
    ]
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    with pytest.raises(
        ValueError,
        match=f"misses required output entry: {re.escape(NODE_CHECK_RECORD)}",
    ):
        resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)


def test_the_trust_report_of_a_failed_check_names_the_check(tmp_path):
    """The job's one rank reported as rank 5: the run stops before Palace, and the report says why."""
    run = prepared_run(tmp_path, profile="slurm-single-node", node_check=True)
    write_srun(run.python, [rank(5, "node0", [0])])
    assert run_script(run) == 3, run.log
    report = inspect_run_trustworthiness(run.root)
    assert report.completeness != "complete"
    assert report.failure is not None
    assert report.failure.category == "node_check"
    assert report.failure.solver_invoked is False
    assert report.failure.evidence[-1]["source"] == "hash_verified_node_check"
    assert report.failure.evidence[-1]["failing_hosts"] == ["node0"]
