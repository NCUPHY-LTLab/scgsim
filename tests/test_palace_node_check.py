"""The node check before a Slurm job's solve: its verdict, its setting, and the run script that runs it.

The verdict tests give the judge (``scgsim.palace.run.node_check``) the ranks' measurements directly.  The
handoff tests prepare real run-folder files with ``write_handoff`` on opaque mesh and config bytes, as
``test_palace_current_release`` does: no mesh, solver or native result is claimed.  The script tests run the
generated script for real with a ``python3`` that sees only the standard library, an ``srun`` stand-in that
records its arguments and reports the ranks' measurements (``palace_node_check_support``), and a ``palace``
stand-in that records each call and refuses the dry run, so a script that went past the node check ends at
the dry run and none reaches a solve.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest
from palace_node_check_support import healthy, rank, srun_calls, write_srun

from scgsim.contracts.palace_run_folder import (
    HANDOFF_METADATA,
    NODE_CHECK_PROBES,
    NODE_CHECK_RECORD,
    NODE_CHECK_SCRIPT,
    RETURNED_RECEIPT,
    read_json,
    sha256,
    solver_log,
)
from scgsim.palace.results.inspection import failure_diagnosis
from scgsim.palace.run import node_check
from scgsim.palace.run.handoff import write_handoff
from scgsim.palace.run.node_check import (
    FAILED_EXIT_CODE,
    LAUNCH_TIMEOUT_S,
    START_DELAY_S,
    node_check_record,
    verdict_lines,
)
from scgsim.palace.run.settings import execution_settings

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the run script runs under bash on Linux",
)

MULTI_NODE = {"nodes": 2, "ntasks": 4, "cpus_per_task": 2, "mem": "8G"}


def judged(probes, *, ranks=4, cores=2, limit=3.0):
    """The record the judge writes for ``probes`` of a job of ``ranks`` ranks with ``cores`` cores each."""
    return node_check_record(
        probes,
        expected_ranks=ranks,
        cores_per_rank=cores,
        slowdown_limit=limit,
        launch_exit_code=0,
    )


def reasons_of(record, number):
    """The reasons rank ``number`` failed, empty when it passed."""
    (entry,) = (entry for entry in record["ranks"] if entry["rank"] == number)
    return entry["reasons"]


# ---- The verdict ---------------------------------------------------------------------------------------


def test_ranks_on_their_own_cores_at_one_speed_pass():
    """Four ranks on two hosts, each on two cores of its own, within 3 % of one another: the check passes."""
    record = judged(healthy(4, 2, hosts=2))
    assert record["verdict"] == "passed"
    assert record["problems"] == [] and record["failing_hosts"] == []
    assert [entry["rank"] for entry in record["ranks"]] == [0, 1, 2, 3]
    assert record["median_cpu_s"] == pytest.approx(1.015)
    assert record["median_memory_s"] == pytest.approx(0.515)
    assert verdict_lines(record) == [
        "node check passed: 4 ranks on 2 hosts, median single-core loop 1.015 s and memory copy "
        "0.515 s, limit 3"
    ]


def test_a_rank_that_did_not_report_fails_the_check():
    """Rank 2 of 4 hung past the timeout: no host is known for it, so the check, not a rank, fails."""
    probes = [probe for probe in healthy(4, 2) if probe["rank"] != 2]
    record = judged(probes)
    assert record["verdict"] == "failed"
    assert record["problems"] == [
        "3 of the job's 4 ranks reported",
        "no measurement from rank 2",
    ]
    assert record["failing_hosts"] == []
    lines = verdict_lines(record)
    assert any("each rank needs a little more than 1 GiB" in line for line in lines)
    assert lines[-1] == (
        "node check failed (no host named): Palace was not started; see metadata/node_check.json"
    )


def test_a_rank_number_reported_twice_or_not_at_all_fails_those_ranks():
    """A launcher that gave two processes rank 0 and one none: the count is right, the ranks are not."""
    probes = healthy(3, 2)
    probes[1]["rank"] = 0
    probes.append(rank(9, "node0", [6, 7]))
    probes[3]["rank"] = None
    record = judged(probes)
    assert record["verdict"] == "failed"
    assert record["problems"] == ["no measurement from rank 1,3"]
    by_pid = {entry["cores"][0]: entry["reasons"] for entry in record["ranks"]}
    assert by_pid[0] == ["rank 0 was reported by 2 processes"]
    assert by_pid[2] == ["rank 0 was reported by 2 processes"]
    assert by_pid[6][0].startswith("the launcher gave it no rank number")


def test_a_rank_out_of_the_jobs_range_fails():
    """Rank 4 in a job of ranks 0 to 3 is no rank of this job."""
    probes = healthy(4, 2)
    probes[3]["rank"] = 4
    record = judged(probes)
    assert reasons_of(record, 4) == ["rank 4 is not one of the job's ranks 0 to 3"]


def test_a_rank_with_fewer_cpus_than_allocated_fails():
    """Each rank asked for 2 CPUs and rank 1 may run on 1: it is short; the others, on their own 2, are not."""
    probes = healthy(4, 2)
    probes[1]["cores"] = [2]
    record = judged(probes)
    assert reasons_of(record, 1) == ["it may run on 1 CPU (2), fewer than its 2"]
    assert [reasons_of(record, number) for number in (0, 2, 3)] == [[], [], []]
    assert record["failing_hosts"] == ["node0"]


def test_a_rank_on_both_hardware_threads_of_its_core_passes():
    """``cpus_per_task=1`` bound to whole cores of a two-thread node: each rank may run on a core's two threads.

    Rank 0 on CPUs 0 and 32 and rank 1 on 1 and 33 have more CPUs than they asked for and share none: the
    allocation is healthy, so the check passes.
    """
    probes = [rank(0, "a", [0, 32]), rank(1, "a", [1, 33])]
    assert judged(probes, ranks=2, cores=1)["verdict"] == "passed"


def test_ranks_overlapping_on_a_cpu_fail_however_many_cpus_they_have():
    """More CPUs than asked are no failure, but CPU 32 in two ranks' sets is, as is a rank on the whole node."""
    probes = [rank(0, "a", [0, 32]), rank(1, "a", [32, 64])]
    record = judged(probes, ranks=2, cores=1)
    assert reasons_of(record, 0) == ["it shares CPUs 32 with rank 1"]
    assert reasons_of(record, 1) == ["it shares CPUs 32 with rank 0"]
    unbound = healthy(4, 2)
    unbound[3]["cores"] = list(range(16))
    assert reasons_of(judged(unbound), 3) == [
        "it shares CPUs 0-1 with rank 0",
        "it shares CPUs 2-3 with rank 1",
        "it shares CPUs 4-5 with rank 2",
    ]


def test_two_ranks_on_one_host_sharing_a_core_fail_and_on_two_hosts_do_not():
    """Ranks 0 and 1 on one host both may run on CPU 1; ranks on different hosts may use the same numbers."""
    probes = [rank(0, "a", [0, 1]), rank(1, "a", [1, 2]), rank(2, "b", [0, 1])]
    record = judged(probes, ranks=3)
    assert reasons_of(record, 0) == ["it shares CPUs 1 with rank 1"]
    assert reasons_of(record, 1) == ["it shares CPUs 1 with rank 0"]
    assert reasons_of(record, 2) == []
    assert record["failing_hosts"] == ["a"]


def test_a_rank_slower_than_the_limit_times_the_reference_fails():
    """Rank 3's copies took 3.5 times those of the others: it fails at limit 3 and passes at a limit of 4."""
    probes = healthy(4, 2, hosts=2)
    for probe in probes:
        probe["memory_s"] = 1.0
    probes[3]["memory_s"] = 3.5
    record = judged(probes)
    assert record["median_memory_s"] == 1.0
    assert {entry["reference_memory_s"] for entry in record["ranks"]} == {1.0}
    assert reasons_of(record, 3) == [
        "its memory copy took 3.500 s, 3.5 times the reference 1.000 s (limit 3)"
    ]
    assert record["failing_hosts"] == ["node1"]
    assert judged(probes, limit=4.0)["verdict"] == "passed"


def job_of_nodes(*nodes: tuple[int, float]) -> list[dict]:
    """A job whose node ``k`` has the given number of ranks, each taking that many times a healthy rank's time.

    Healthy ranks differ by up to 2 %.
    """
    probes = []
    for node, (ranks, slowness) in enumerate(nodes):
        for core in range(ranks):
            time = slowness * (1.0 + 0.02 * core / ranks)
            number = len(probes)
            probes.append(
                rank(number, f"node{node}", [core], cpu_s=time, memory_s=time)
            )
    return probes


@pytest.mark.parametrize("slowness", [4, 10, 26, 1000])
@pytest.mark.parametrize(
    ("healthy_nodes", "slow_nodes"),
    [(1, 1), (2, 1), (1, 2), (2, 2), (3, 1), (9, 1), (3, 7)],
)
def test_slow_nodes_are_found_until_they_are_most_of_the_job(
    healthy_nodes, slow_nodes, slowness
):
    """One slow node of two is half the ranks and moves the median, however slow it is; the reference stays."""
    probes = job_of_nodes(*[(8, 1)] * healthy_nodes, *[(8, slowness)] * slow_nodes)
    record = judged(probes, ranks=len(probes), cores=1)
    slow = [f"node{healthy_nodes + number}" for number in range(slow_nodes)]
    assert record["verdict"] == "failed"
    assert record["failing_hosts"] == sorted(slow)
    assert all(
        bool(entry["reasons"]) == (entry["host"] in slow) for entry in record["ranks"]
    )


def test_the_slow_half_of_one_node_is_found():
    """A job on one node whose second processor is slow: its 8 ranks fail, the first 8 do not."""
    probes = job_of_nodes((16, 1))
    for probe in probes[8:]:
        probe["memory_s"] *= 26
    record = judged(probes, ranks=16, cores=1)
    failed = [entry["rank"] for entry in record["ranks"] if entry["reasons"]]
    assert failed == list(range(8, 16))


@pytest.mark.parametrize(
    "nodes",
    [((1, 1),), ((2, 1),), ((1, 1), (1, 1)), ((3, 1), (2, 1)), ((64, 1), (1, 1))],
    ids=str,
)
def test_a_healthy_job_of_any_size_passes(nodes):
    """One rank, few ranks and nodes with different numbers of ranks: healthy ranks pass."""
    probes = job_of_nodes(*nodes)
    assert judged(probes, ranks=len(probes), cores=1)["verdict"] == "passed"


def test_the_reference_is_what_a_quarter_of_the_ranks_stay_within_and_not_the_fastest_rank():
    """One rank of five is faster than a quarter of the job: the second sets the reference, 1 s, and 2 s passes."""
    probes = job_of_nodes((5, 1))
    for probe, copies_s in zip(probes, (0.5, 1.0, 1.0, 2.0, 2.0), strict=True):
        probe["memory_s"] = copies_s
    record = judged(probes, ranks=5, cores=1)
    assert {entry["reference_memory_s"] for entry in record["ranks"]} == {1.0}
    assert record["verdict"] == "passed"


def full_and_empty_node(full: float, empty: float) -> list[dict]:
    """48 ranks on one node and 16 on another; each copy takes ``full`` or ``empty`` seconds."""
    probes = job_of_nodes((48, 1), (16, 1))
    for probe in probes:
        probe["memory_s"] = full if probe["host"] == "node0" else empty
    return probes


@pytest.mark.parametrize(
    ("full", "empty", "references", "failing"),
    [
        # healthy: 48 ranks share the memory that 16 share elsewhere, or it is fast enough for all
        (4.0, 1.0, (3.0, 1.0), []),
        (1.0, 1.0, (1.0, 1.0), []),
        # the full node is slow: 1 s elsewhere counts as 3 s here
        (8.9, 1.0, (3.0, 1.0), []),
        (9.1, 1.0, (3.0, 1.0), ["node0"]),
        # the emptier node is slow: it is held against the full one
        (4.0, 10.0, (4.0, 4.0), []),
        (4.0, 12.1, (4.0, 4.0), ["node1"]),
        (1.0, 3.1, (1.0, 1.0), ["node1"]),
    ],
)
def test_ranks_that_share_a_node_with_more_ranks_may_copy_more_slowly(
    full, empty, references, failing
):
    """At the default limit a full node passes for being full, and either node fails for being slow.

    The record has what each rank was held against: for the copies by its node, for the loop the same for all.
    """
    probes = full_and_empty_node(full, empty)
    for probe in probes:
        probe["cpu_s"] = 0.5
    record = judged(probes, ranks=64, cores=1)
    assert record["failing_hosts"] == failing
    assert {
        (entry["host"], entry["reference_memory_s"], entry["reference_cpu_s"])
        for entry in record["ranks"]
    } == {("node0", references[0], 0.5), ("node1", references[1], 0.5)}


def test_with_few_healthy_ranks_a_slow_one_can_be_the_reference_and_hide_others():
    """One healthy node of five: the nodes at 10 times set the reference and pass; the one at 100 times fails."""
    record = judged(
        job_of_nodes((8, 1), (8, 10), (8, 10), (8, 10), (8, 100)), ranks=40, cores=1
    )
    assert record["failing_hosts"] == ["node4"]


def test_a_full_node_gets_no_allowance_for_the_loop():
    """The loop does not use the node's memory: 48 ranks at 4 times the others' loop fail."""
    probes = full_and_empty_node(1.0, 1.0)
    for probe in probes[:48]:
        probe["cpu_s"] = 4.0
    assert judged(probes, ranks=64, cores=1)["failing_hosts"] == ["node0"]


def test_a_job_that_is_slow_as_a_whole_passes_and_its_medians_show_it():
    """No rank is fast, so none stands out: the check cannot fail, and the medians are what a reader compares."""
    record = judged(job_of_nodes((8, 10)), ranks=8, cores=1)
    assert record["verdict"] == "passed"
    assert record["median_memory_s"] == pytest.approx(10, rel=0.02)


def test_a_slow_single_core_loop_fails_like_a_slow_copy():
    """The loop is judged on its own reference: rank 0 at 10 times it fails, whatever its copy did."""
    probes = healthy(4, 2)
    probes[0]["cpu_s"] = 10.0
    record = judged(probes)
    assert reasons_of(record, 0)[0].startswith("its single-core loop took 10.000 s")


JOB_PROBES = f"{NODE_CHECK_PROBES}/4242"


def write_probes(folder, probes):
    """Write each measurement into ``folder``, named as a rank names its own."""
    folder.mkdir(parents=True)
    for probe in probes:
        (folder / f"{probe['host']}-{probe['pid']}.json").write_text(json.dumps(probe))


def judge(run_dir, **changed):
    """The exit code of the judge the run script calls, for 2 ranks of 2 cores at the default limit."""
    options = {
        "probes": JOB_PROBES,
        "ranks": 2,
        "cores_per_rank": 2,
        "slowdown_limit": 3.0,
        "launch_exit_code": 0,
        **changed,
    }
    arguments = [
        f"--{name.replace('_', '-')}={value}" for name, value in options.items()
    ]
    return node_check._judge([str(run_dir), *arguments])  # noqa: SLF001 -- the judge the run script calls


@pytest.mark.parametrize(
    ("option", "value"),
    [("slowdown_limit", value) for value in ("nan", "inf", "1", "0", "-3")]
    + [("ranks", "0"), ("cores_per_rank", "0")],
)
def test_the_judge_refuses_a_setting_that_would_switch_a_condition_off(
    tmp_path, capsys, option, value
):
    """Nothing is more than NaN times slower: with such a limit, given by hand, any rank would pass."""
    with pytest.raises(SystemExit, match="2"):
        judge(tmp_path, **{option: value})
    assert f"--{option.replace('_', '-')}" in capsys.readouterr().err
    assert not (tmp_path / NODE_CHECK_RECORD).exists()


def test_the_judge_writes_the_record_removes_the_measurements_and_exits_3(tmp_path):
    """A measurement that is not one fails the check; the record stays and the measurements go."""
    folder = tmp_path / JOB_PROBES
    write_probes(folder, healthy(2, 2))
    (folder / "node0-9.json").write_text('{"rank": 1')
    assert judge(tmp_path) == FAILED_EXIT_CODE == 3
    assert not (tmp_path / NODE_CHECK_PROBES).exists()
    record = read_json(tmp_path / NODE_CHECK_RECORD)
    assert record["schema"] == "scgsim.palace.node-check.v1"
    assert record["problems"] == ["measurement node0-9.json could not be read"]
    assert [entry["verdict"] for entry in record["ranks"]] == ["passed", "passed"]


def test_a_job_does_not_count_the_ranks_of_another_in_the_same_folder(tmp_path):
    """Two jobs of one run folder, each with one of its two ranks: together they would look like a whole job."""
    first, second = healthy(2, 2)
    write_probes(tmp_path / JOB_PROBES, [first])
    write_probes(tmp_path / NODE_CHECK_PROBES / "4243", [second])
    assert judge(tmp_path) == FAILED_EXIT_CODE
    assert read_json(tmp_path / NODE_CHECK_RECORD)["problems"] == [
        "1 of the job's 2 ranks reported",
        "no measurement from rank 1",
    ]


@pytest.mark.parametrize("field", ["cpu_s", "memory_s"])
@pytest.mark.parametrize(
    "time",
    [
        *(0, -1.0, math.nan, math.inf, True, "1", None),
        *(LAUNCH_TIMEOUT_S + 1, 1e308, pytest.param(10**309, id="huge")),
    ],
)
def test_a_time_no_rank_can_take_is_no_measurement(tmp_path, field, time):
    """A zero would be the reference and a NaN compares with nothing: either would pass the slow rank 3."""
    probes = healthy(4, 2)
    probes[0][field] = time
    probes[3][field] = 10.0
    for probe in probes:
        (tmp_path / f"{probe['pid']}.json").write_text(json.dumps(probe))
    found, unreadable = node_check._read_probes(tmp_path)  # noqa: SLF001 -- the reader the judge calls
    assert unreadable == ["1000.json"]
    assert [probe["rank"] for probe in found] == [1, 2, 3]


def test_impossible_times_of_most_ranks_do_not_hide_a_slow_node(tmp_path):
    """Seven ranks at 1e308 s, doubled for a node with two ranks, made its reference infinite and passed it."""
    probes = job_of_nodes((2, 100), *[(1, 1e308)] * 7)
    write_probes(tmp_path / JOB_PROBES, probes)
    assert judge(tmp_path, ranks=9, cores_per_rank=1) == FAILED_EXIT_CODE
    text = (tmp_path / NODE_CHECK_RECORD).read_text()
    assert not re.search("Infinity|NaN", text)
    unread = [
        line for line in json.loads(text)["problems"] if "could not be read" in line
    ]
    assert len(unread) == 7


# ---- The setting ---------------------------------------------------------------------------------------


def opaque_run(tmp_path: Path) -> Path:
    """A run folder of opaque bytes with every file the handoff reads; nothing in it was meshed or solved."""
    run_dir = tmp_path / "prepared"
    metadata = run_dir / "metadata"
    metadata.mkdir(parents=True)
    (run_dir / "palace.msh").write_bytes(b"opaque file-only transport fixture\n")
    (run_dir / "config.json").write_text(
        '{"Problem":{"Type":"Eigenmode"},"Boundaries":{}}\n'
    )
    (metadata / "mesh_manifest.json").write_text('{"route":"B"}\n')
    (metadata / "route_b_provenance.json").write_text('{"route":"B"}\n')
    (metadata / "palace_index_map.json").write_text(
        '{"schema_version":1,"entries":[]}\n'
    )
    return run_dir


def handoff(tmp_path, profile="slurm-multi-node", resources=None, **options):
    """``write_handoff`` of the opaque run folder for ``profile``, with a ``palace`` stand-in as executable."""
    return write_handoff(
        opaque_run(tmp_path),
        problem="Eigenmode",
        execution=execution_settings(
            profile=profile,
            executable=str(write_palace(tmp_path / "bin")),
            resources=resources or MULTI_NODE,
            **options,
        ),
    )


@pytest.mark.parametrize(
    ("profile", "resources", "requested", "expected"),
    [
        ("direct-local", {"processes": 1}, None, (False, "profile", None)),
        (
            "slurm-single-node",
            {"nodes": 1, "ntasks": 4, "cpus_per_task": 2},
            None,
            (True, "profile", 3.0),
        ),
        ("slurm-multi-node", MULTI_NODE, None, (True, "profile", 3.0)),
        (
            "slurm-single-node",
            {"nodes": 1, "ntasks": 4, "cpus_per_task": 2},
            True,
            (True, "caller", 3.0),
        ),
        (
            "slurm-single-node",
            {"nodes": 1, "ntasks": 4, "cpus_per_task": 2},
            False,
            (False, "caller", None),
        ),
        ("slurm-multi-node", MULTI_NODE, False, (False, "caller", None)),
    ],
)
def test_the_profile_decides_unless_the_caller_does(
    tmp_path, profile, resources, requested, expected
):
    """On by default under Slurm, on one node as on several; either way the handoff records the setting and who chose it."""
    plan = handoff(tmp_path, profile, resources, node_check=requested)
    enabled, decided_by, limit = expected
    setting = {"enabled": enabled, "decided_by": decided_by, "slowdown_limit": limit}
    metadata = read_json(plan.metadata_path)
    assert metadata["node_check"] == setting
    assert metadata["execution_identity"]["node_check"] == setting
    copy = plan.run_dir / NODE_CHECK_SCRIPT
    script = plan.script_path.read_text()
    with tarfile.open(plan.archive_path) as archive:
        archived = {member.name.split("/", 1)[-1] for member in archive.getmembers()}
    if enabled:
        assert metadata["node_check_script"] == NODE_CHECK_SCRIPT
        assert metadata["execution_identity"]["node_check_script"] == {
            "path": NODE_CHECK_SCRIPT,
            "sha256": sha256(copy),
        }
        assert copy.is_file() and os.access(copy, os.X_OK)
        # The copy imports no SCGSim: the contracts' text stands in for their imports.
        assert not any(
            line.startswith(("from scgsim", "import scgsim"))
            for line in copy.read_text().splitlines()
        )
        assert NODE_CHECK_SCRIPT in archived
        assert f"{NODE_CHECK_SCRIPT} judge" in script
    else:
        assert "node_check_script" not in metadata
        assert "node_check_script" not in metadata["execution_identity"]
        assert not copy.exists() and NODE_CHECK_SCRIPT not in archived
        assert "node_check" not in script


def test_the_limit_is_the_callers_and_the_script_checks_the_jobs_allocation(tmp_path):
    """A limit of 5 reaches the judge; the ranks and cores it expects are ``ntasks`` and ``cpus_per_task``."""
    plan = handoff(
        tmp_path,
        resources={**MULTI_NODE, "threads": 1},
        node_check_slowdown_limit=5,
    )
    assert read_json(plan.metadata_path)["node_check"]["slowdown_limit"] == 5.0
    (judge,) = (
        line for line in plan.script_path.read_text().splitlines() if " judge " in line
    )
    assert "--ranks 4 --cores-per-rank 2 --slowdown-limit 5.0 " in judge


@pytest.mark.parametrize(
    "limit", [1, 1.0, 0.5, 0, -2, math.nan, math.inf, True, "3", None]
)
def test_a_limit_that_is_not_a_number_above_1_is_refused(tmp_path, limit):
    """At 1 or below healthy ranks fail for the small differences between them."""
    with pytest.raises(
        ValueError, match="node_check_slowdown_limit: must be a number more than 1"
    ):
        handoff(tmp_path, node_check_slowdown_limit=limit)


@pytest.mark.parametrize("requested", ["yes", 1, 0])
def test_node_check_takes_true_false_or_none(tmp_path, requested):
    """``node_check=1`` is not read as on: the setting is a boolean or the profile's default."""
    with pytest.raises(TypeError, match="node_check: must be True, False or None"):
        handoff(tmp_path, node_check=requested)


def test_a_check_on_direct_local_is_refused(tmp_path):
    """direct-local has no launcher to start one probe per rank."""
    with pytest.raises(ValueError, match="node_check=True: needs a Slurm profile"):
        handoff(tmp_path, "direct-local", {"processes": 1}, node_check=True)


# ---- The run script ------------------------------------------------------------------------------------


def write_palace(directory: Path) -> Path:
    """A ``palace`` stand-in that records each call in ``palace-calls.jsonl`` and fails it, the dry run too."""
    directory.mkdir(parents=True, exist_ok=True)
    palace = directory / "palace-x86_64.bin"
    palace.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"with open({str(directory / 'palace-calls.jsonl')!r}, 'a') as handle:\n"
        "    handle.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "raise SystemExit(1)\n"
    )
    palace.chmod(0o755)
    return palace


def palace_calls(tmp_path: Path) -> list[list[str]]:
    """The calls the ``palace`` stand-in was given."""
    path = tmp_path / "bin" / "palace-calls.jsonl"
    return (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.is_file()
        else []
    )


def bound_record(receipt):
    """The receipt's ``output_files`` entry of the node check's record."""
    (entry,) = (
        entry for entry in receipt["output_files"] if entry["path"] == NODE_CHECK_RECORD
    )
    return entry


def run_script(tmp_path, plan, ranks, *, launch_exit_code=0):
    """Run the plan's script as Slurm would, with the stand-ins first on ``PATH``; its exit code and log."""
    bin_dir = tmp_path / "bin"
    calls = write_srun(bin_dir, ranks, exit_code=launch_exit_code)
    python = bin_dir / "python3"
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I -S "$@"\n')
    python.chmod(0o755)
    log = plan.run_dir / solver_log("4242")
    with log.open("ab") as output:
        exit_code = subprocess.run(
            ["bash", str(plan.script_path)],
            stdout=output,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
                "SLURM_SUBMIT_DIR": str(plan.run_dir),
                "SLURM_JOB_ID": "4242",
                "SLURM_JOB_NAME": "node-check",
            },
            check=False,
            timeout=120,
        ).returncode
    return exit_code, srun_calls(calls), log.read_text()


def test_a_passed_check_goes_on_to_the_dry_run(tmp_path):
    """``srun`` is given the probe and a start ``START_DELAY_S`` ahead; the check passes and the dry run runs."""
    plan = handoff(tmp_path)
    launched = time.time()
    exit_code, calls, log = run_script(tmp_path, plan, healthy(4, 2, hosts=2))
    (probe,) = calls
    # The folder of this job, 4242 as ``run_script`` sets it.
    assert probe[:4] == ["python3", NODE_CHECK_SCRIPT, "probe", JOB_PROBES]
    assert launched + START_DELAY_S - 2 <= int(probe[4]) <= time.time() + START_DELAY_S
    assert "node check passed: 4 ranks on 2 hosts" in log
    assert not (plan.run_dir / NODE_CHECK_PROBES).exists()
    assert read_json(plan.run_dir / NODE_CHECK_RECORD)["verdict"] == "passed"
    # The stand-in refuses the dry run: the script went on to it, and stopped there.
    assert [call[-1] for call in palace_calls(tmp_path)] == ["--version", "config.json"]
    assert exit_code == 78
    receipt = read_json(plan.run_dir / RETURNED_RECEIPT)
    assert receipt["execution_stage"] == "config_compatibility"
    summary = receipt["node_check"]
    assert summary["passed"] is True and summary["failing_hosts"] == []
    assert summary["record"] == NODE_CHECK_RECORD
    assert bound_record(receipt) == {
        "path": NODE_CHECK_RECORD,
        "bytes": (plan.run_dir / NODE_CHECK_RECORD).stat().st_size,
        "sha256": sha256(plan.run_dir / NODE_CHECK_RECORD),
        "present": True,
    }


def test_a_failed_check_exits_3_with_a_receipt_and_no_solver(tmp_path):
    """Rank 3's copy is 20 times slower: exit 3, Palace never called, the receipt names the stage and the host."""
    plan = handoff(tmp_path)
    ranks = healthy(4, 2, hosts=2)
    ranks[3]["memory_s"] = 10.0
    exit_code, _, log = run_script(tmp_path, plan, ranks)
    assert exit_code == 3
    assert palace_calls(tmp_path) == []
    assert "node check: rank 3 on node1: its memory copy took 10.000 s" in log
    assert "node check failed (node1): Palace was not started" in log
    receipt = read_json(plan.run_dir / RETURNED_RECEIPT)
    assert {
        key: receipt[key]
        for key in (
            "status",
            "exit_code",
            "execution_stage",
            "solver_invoked",
            "preflight_exit_code",
            "solver_exit_code",
            "ending",
        )
    } == {
        "status": "failed",
        "exit_code": 3,
        "execution_stage": "node_check",
        "solver_invoked": False,
        "preflight_exit_code": 3,
        "solver_exit_code": None,
        "ending": "not_started",
    }
    assert receipt["node_check"]["passed"] is False
    assert receipt["node_check"]["failing_hosts"] == ["node1"]
    for record in (plan.resource_record_path, plan.run_metadata_path):
        assert read_json(record)["status"] == "failed"
    assert bound_record(receipt)["sha256"] == sha256(plan.run_dir / NODE_CHECK_RECORD)
    # The diagnosis reads the record only when the receipt's outputs were checked against the folder.
    verified = failure_diagnosis(plan.run_dir, receipt, frozenset({NODE_CHECK_RECORD}))
    assert verified is not None
    assert (verified.category, verified.execution_stage) == ("node_check", "node_check")
    assert verified.evidence[-1]["source"] == "hash_verified_node_check"
    assert verified.evidence[-1]["failing_hosts"] == ["node1"]
    unverified = failure_diagnosis(plan.run_dir, receipt, frozenset())
    assert unverified is not None and unverified.category == "node_check"
    assert [item["source"] for item in unverified.evidence] == ["returned_receipt"]


def test_a_launcher_that_starts_no_rank_fails_the_check(tmp_path):
    """The launcher failed (here it exits 1 and starts nothing): every rank is missing, and its code recorded."""
    plan = handoff(tmp_path)
    exit_code, _, log = run_script(tmp_path, plan, [], launch_exit_code=1)
    assert exit_code == 3
    record = read_json(plan.run_dir / NODE_CHECK_RECORD)
    assert record["launch_exit_code"] == 1
    assert record["problems"] == [
        "0 of the job's 4 ranks reported",
        "no measurement from rank 0-3",
    ]
    assert "the launcher exited 1" in log
    assert read_json(plan.run_dir / RETURNED_RECEIPT)["execution_stage"] == "node_check"


def test_the_probe_runs_under_the_solvers_launcher(tmp_path):
    """A launcher with options starts the probe with the same tokens it starts Palace with."""
    plan = handoff(
        tmp_path, resources={**MULTI_NODE, "launcher": ["srun", "--mpi=pmix"]}
    )
    _, calls, _ = run_script(tmp_path, plan, healthy(4, 2))
    assert calls[0][:3] == ["--mpi=pmix", "python3", NODE_CHECK_SCRIPT]
    script = plan.script_path.read_text()
    assert "timeout 120 srun --mpi=pmix python3 metadata/node_check.py probe" in script


def test_a_handoff_prepared_again_without_the_check_keeps_nothing_of_it(tmp_path):
    """A folder whose check ran and failed, prepared again with the check off: no copy, record or measurement."""
    plan = handoff(tmp_path)
    ranks = healthy(4, 2)
    ranks[0]["cores"] = [0]
    run_script(tmp_path, plan, ranks)
    (plan.run_dir / NODE_CHECK_PROBES).mkdir()
    assert (plan.run_dir / NODE_CHECK_RECORD).is_file()
    again = write_handoff(
        plan.run_dir,
        problem="Eigenmode",
        execution=execution_settings(
            profile="slurm-multi-node",
            executable=str(tmp_path / "bin" / "palace-x86_64.bin"),
            resources=MULTI_NODE,
            node_check=False,
        ),
    )
    for name in (NODE_CHECK_SCRIPT, NODE_CHECK_RECORD, NODE_CHECK_PROBES):
        assert not (again.run_dir / name).exists(), name
    with tarfile.open(again.archive_path) as archive:
        assert not any("node_check" in member.name for member in archive.getmembers())


def test_a_check_switched_off_is_recorded_in_the_receipt(tmp_path):
    """``node_check=False`` on several nodes: no probe is launched, and the receipt says the check was off."""
    plan = handoff(tmp_path, node_check=False)
    exit_code, calls, _ = run_script(tmp_path, plan, healthy(4, 2))
    assert exit_code == 78 and calls == []
    assert not (plan.run_dir / NODE_CHECK_RECORD).exists()
    assert read_json(plan.run_dir / RETURNED_RECEIPT)["node_check"] == {
        "enabled": False,
        "decided_by": "caller",
        "slowdown_limit": None,
        "passed": None,
        "failing_hosts": [],
        "record": None,
    }
    assert read_json(plan.run_dir / HANDOFF_METADATA)["node_check"]["enabled"] is False
    receipt = read_json(plan.run_dir / RETURNED_RECEIPT)
    assert NODE_CHECK_RECORD not in {entry["path"] for entry in receipt["output_files"]}
