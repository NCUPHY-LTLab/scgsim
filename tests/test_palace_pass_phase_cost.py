"""Where each AMR pass's time and memory went, by phase, read from the ``palace.json`` Palace writes for every pass.

``tests/fixtures/palace_pass_phases`` keeps, from a real Electrostatic run with adaptive mesh refinement, the
``palace.json`` and ``terminal-C.csv`` of each of its six passes at their run-folder paths (``iteration1`` to
``iteration5`` and the top level of ``results/palace``), unchanged.  The layout is public and synthetic: two 10 µm
strips.  Palace (commit 1736ad5) ran on 8 MPI ranks and refined five times.  Nothing else of the run folder is
kept, so the passes are read with ``collect_amr_passes`` and the trust report is built around them.

The expected numbers are those Palace's log printed after each pass, in its "Elapsed Time Report" (the Avg.
column, the mean over the ranks) and "Peak Memory" (the Per-Node column) tables: an independent record of the
same timers.  ``palace.json`` records rank 0's times, which agree with the mean to a few milliseconds per group.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from scgsim.contracts.palace_convergence import ConvergenceCheck
from scgsim.palace import PalaceResultSelection, PalaceTrustReport, PassCostRecord
from scgsim.palace.results.inspection_records import AmrPassSnapshot, pass_number
from scgsim.palace.results.phase_cost import (
    OTHER,
    PHASE_GROUPS,
    RUN_START,
    pass_phase_costs,
    recorded_phase_timers,
)
from scgsim.palace.results.snapshots import collect_amr_passes

FIXTURE = Path(__file__).parent / "fixtures" / "palace_pass_phases"

GROUPS = [
    "initialization",
    "operator_construction",
    "linear_solve",
    "eigenvalue_solve",
    "error_estimation",
    "mesh_adaptation",
    "postprocessing",
    "field_output",
    "other",
]

# Each pass's seconds by group, as the log's Avg. column gives them (this report minus the one before).
LOG_SECONDS = {
    1: {
        "initialization": 0.409,
        "operator_construction": 0.051,
        "linear_solve": 1.028,
        "error_estimation": 2.046,
        "postprocessing": 0.202,
    },
    2: {
        "operator_construction": 0.064,
        "linear_solve": 1.787,
        "error_estimation": 4.095,
        "mesh_adaptation": 0.612,
        "postprocessing": 0.079,
    },
    6: {
        "operator_construction": 0.748,
        "linear_solve": 13.772,
        "error_estimation": 46.476,
        "mesh_adaptation": 7.759,
        "postprocessing": 0.731,
    },
}

# Each group's rise of the node's peak memory so far, in MB, as the log's Per-Node column prints it (one decimal).
LOG_MEMORY_MB = {
    1: {
        "initialization": 8.0 + 54.8,
        "operator_construction": 212.7,
        "linear_solve": 1.0 + 271.2 + 0.5 + 9.0,
        "error_estimation": 113.0 + 152.0 + 115.0,
        "postprocessing": 258.5 + 30.2,
    },
    2: {
        "initialization": 8.0 + 54.8,
        "operator_construction": 212.7,
        "linear_solve": 1.0 + 271.2 + 0.5 + 9.5,
        "error_estimation": 260.5 + 154.6 + 244.5,
        "mesh_adaptation": 0.0,
        "postprocessing": 373.3 + 30.2,
    },
}


def _trust_report(passes: tuple[AmrPassSnapshot, ...]) -> PalaceTrustReport:
    """The trust report of the fixture's passes; only ``passes`` feeds the cost records."""
    return PalaceTrustReport(
        run_dir=FIXTURE,
        problem="Electrostatic",
        route="B",
        profile="direct-local",
        completeness="complete",
        latest_source="final",
        selection=PalaceResultSelection(
            final_snapshot_status="readable",
            selected_source="final",
            selected_path=Path("results/palace"),
            selected_pass_index=passes[-1].pass_index,
            reason="final_snapshot",
            integrity="observed_unsealed",
        ),
        failure=None,
        identity={},
        passes=passes,
        amr_tolerance=None,
        amr_max_passes=None,
        durations={},
        cost={},
        provenance={},
        convergence=ConvergenceCheck.not_declared(),
    )


def _fixture_passes() -> tuple[AmrPassSnapshot, ...]:
    collected = collect_amr_passes(FIXTURE, "Electrostatic", None, None)
    assert [snapshot.native_iteration for snapshot in collected.passes] == [
        1,
        2,
        3,
        4,
        5,
        6,
    ]
    return collected.passes


def _by_pass(records: tuple[PassCostRecord, ...]) -> dict[int, PassCostRecord]:
    return {record.native_iteration or 0: record for record in records}


def test_each_pass_splits_its_time_and_memory_by_phase_as_the_log_reports():
    """Every pass of the real run has the nine groups; the seconds and memory are those Palace's log printed."""
    records = _by_pass(_trust_report(_fixture_passes()).pass_cost_records())
    for number, record in records.items():
        assert record.phases is not None
        assert list(record.phases) == GROUPS
        # The phases do not overlap, so they make up the pass, but for the moments between two timers.
        seconds = [
            cost.seconds for cost in record.phases.values() if cost.seconds is not None
        ]
        assert record.elapsed_pass_s is not None
        assert sum(seconds) == pytest.approx(record.elapsed_pass_s, abs=0.03), number
    for number, expected in LOG_SECONDS.items():
        phases = records[number].phases
        assert phases is not None
        for group, seconds in expected.items():
            assert phases[group].seconds == pytest.approx(seconds, abs=0.01), (
                number,
                group,
            )
    for number, expected in LOG_MEMORY_MB.items():
        phases = records[number].phases
        assert phases is not None
        for group, megabytes in expected.items():
            assert phases[group].peak_node_memory_growth_mb == pytest.approx(
                megabytes, abs=0.15
            ), (number, group)


def test_a_phase_that_did_not_run_is_absent_not_zero():
    """No ParaView output and no eigenvalue solve in an Electrostatic run; initialization runs in pass 1 only."""
    records = _by_pass(_trust_report(_fixture_passes()).pass_cost_records())
    first, second = records[1].phases, records[2].phases
    assert first is not None and second is not None
    for group in ("eigenvalue_solve", "field_output", OTHER):
        assert (first[group].seconds, first[group].peak_node_memory_growth_mb) == (
            None,
            None,
        )
    # Pass 1 solves on the input mesh, so no refinement made its mesh.
    assert first["mesh_adaptation"].seconds is None
    # Initialization ran in pass 1 only: pass 2 spent no time on it, and the peak it raised stays.
    assert second["initialization"].seconds is None
    assert second["initialization"].peak_node_memory_growth_mb == pytest.approx(
        first["initialization"].peak_node_memory_growth_mb
    )
    # Adaptation ran before pass 2 and raised no peak: it is present with 0.0 MB.
    assert second["mesh_adaptation"].peak_node_memory_growth_mb == 0.0


def test_each_group_names_the_palace_phases_it_adds():
    """Palace's own phase names stay readable on the record; ``other`` lists every phase no group names."""
    record = _trust_report(_fixture_passes()).pass_cost_records()[0]
    assert record.phases is not None
    assert record.phases["linear_solve"].palace_phases == (
        "LinearSolve",
        "Setup",
        "Preconditioner",
        "CoarseSolve",
    )
    assert record.phases[OTHER].palace_phases == (
        "PROMConstruction",
        "PROMSolve",
        "TimeStepping",
    )
    named = {phase for cost in record.phases.values() for phase in cost.palace_phases}
    palace_json = json.loads(
        (FIXTURE / "results/palace/iteration1/palace.json").read_text()
    )
    assert named == set(palace_json["ElapsedTime"]["Durations"]) - {"Total"}


def test_the_phases_that_later_palace_adds_are_not_other():
    """0.20.0 times the start of MPI and the first guess of a solve apart, and a later one the solves of subdomains."""
    later = {"MPIStartup": 1.0, "InitialGuess": 2.0, "SubdomainSolve": 3.0}
    timers = recorded_phase_timers(
        {
            "ElapsedTime": {"Durations": later, "Counts": dict.fromkeys(later, 1)},
            "PeakNodeMemoryGrowthMegabytes": {"Max": dict.fromkeys(later, 0.0)},
        }
    )
    phases = pass_phase_costs(timers, RUN_START)
    assert phases is not None
    assert {group: cost.seconds for group, cost in phases.items() if cost.seconds} == {
        "initialization": 1.0,
        "linear_solve": 5.0,
    }


def test_a_pass_after_a_missing_one_has_no_time_by_phase_but_keeps_its_memory():
    """Without pass 3, pass 4's time cannot be told from pass 2's timers, and pass 5's still can."""
    passes = tuple(
        snapshot for snapshot in _fixture_passes() if snapshot.native_iteration != 3
    )
    records = _by_pass(_trust_report(passes).pass_cost_records())
    fourth = records[4]
    assert fourth.elapsed_pass_reason == "native_iteration_gap"
    assert fourth.phases is not None
    assert all(cost.seconds is None for cost in fourth.phases.values())
    assert fourth.phases["error_estimation"].peak_node_memory_growth_mb is not None
    fifth = records[5].phases
    assert fifth is not None
    assert fifth["linear_solve"].seconds is not None


def test_the_benchmark_data_carries_the_phases_as_json():
    """``pass_cost_records`` in the benchmark's data are plain dictionaries a notebook can save."""
    record = _trust_report(_fixture_passes()).pass_cost_records()[1]
    payload = json.loads(json.dumps(asdict(record)))
    assert payload["phases"]["mesh_adaptation"] == {
        "seconds": pytest.approx(0.612, abs=0.001),
        "peak_node_memory_growth_mb": 0.0,
        "palace_phases": ["Adaptation", "Rebalancing"],
    }


def _palace_json(**changes: object) -> dict[str, object]:
    """A ``palace.json`` of the shape Palace writes, two phases and the total, with ``changes`` applied."""
    payload: dict[str, object] = {
        "ElapsedTime": {
            "Durations": {"LinearSolve": 2.0, "Estimation": 1.0, "Total": 3.5},
            "Counts": {"LinearSolve": 1, "Estimation": 1, "Total": 1},
        },
        "PeakNodeMemoryGrowthMegabytes": {
            "Max": {"LinearSolve": 10.0, "Estimation": 5.0, "Total": 20.0}
        },
    }
    payload.update(changes)
    return payload


def test_a_phase_no_group_names_goes_to_other():
    """A phase a later Palace adds is kept in ``other``, so no time is left out."""
    payload = _palace_json(
        ElapsedTime={
            "Durations": {"LinearSolve": 2.0, "NewPhase": 0.25, "Total": 3.0},
            "Counts": {"LinearSolve": 1, "NewPhase": 2, "Total": 1},
        },
        PeakNodeMemoryGrowthMegabytes={
            "Max": {"LinearSolve": 10.0, "NewPhase": 1.5, "Total": 12.0}
        },
    )
    phases = pass_phase_costs(recorded_phase_timers(payload), RUN_START)
    assert phases is not None
    assert phases[OTHER].palace_phases == ("NewPhase",)
    assert (phases[OTHER].seconds, phases[OTHER].peak_node_memory_growth_mb) == (
        0.25,
        1.5,
    )
    assert set(phases) == {*PHASE_GROUPS, OTHER}


@pytest.mark.parametrize(
    "changes",
    [
        # The supported release writes all three; a file without the memory block splits nothing.
        {"PeakNodeMemoryGrowthMegabytes": None},
        # The timers of SCGSim's own run-folder test fixtures: the total and one duration, no counts.
        {
            "ElapsedTime": {
                "Counts": {"Total": 1},
                "Durations": {"Total": 2.0, "Solve": 1.0},
            }
        },
        {
            "PeakNodeMemoryGrowthMegabytes": {
                "Max": {"LinearSolve": 10.0, "Total": 20.0}
            }
        },
        {
            "PeakNodeMemoryGrowthMegabytes": {
                "Max": {"LinearSolve": -1.0, "Estimation": 5.0, "Total": 20.0}
            }
        },
        {
            "ElapsedTime": {
                "Durations": {"LinearSolve": 2.0, "Estimation": 1.0, "Total": 3.5},
                "Counts": {"LinearSolve": 1.5, "Estimation": 1, "Total": 1},
            }
        },
        {
            "ElapsedTime": {
                "Durations": {"LinearSolve": True, "Estimation": 1.0, "Total": 3.5},
                "Counts": {"LinearSolve": 1, "Estimation": 1, "Total": 1},
            }
        },
    ],
)
def test_a_palace_json_without_a_complete_split_reports_no_phases(changes):
    """Part of a split is not reported: the pass's ``phases`` is None."""
    timers = recorded_phase_timers(_palace_json(**changes))
    assert timers is None
    assert pass_phase_costs(timers, RUN_START) is None


def test_without_the_start_of_the_pass_no_group_has_seconds():
    """Unknown start timers leave every group's seconds None; the memory so far needs no start."""
    phases = pass_phase_costs(recorded_phase_timers(_palace_json()), None)
    assert phases is not None
    assert phases["linear_solve"].seconds is None
    assert phases["linear_solve"].peak_node_memory_growth_mb == 10.0


# The benchmark's figure of each pass's time by phase: one stacked piece per group with seconds.
PHASE_FIGURE = "Time by phase per AMR pass"
GROUP_LABELS = {
    "initialization": "Initialization",
    "operator_construction": "Operator construction",
    "linear_solve": "Linear solve",
    "eigenvalue_solve": "Eigenvalue solve",
    "error_estimation": "Error estimation",
    "mesh_adaptation": "Mesh adaptation",
    "postprocessing": "Postprocessing",
    "field_output": "Field output",
    "other": "Other",
}


def _phase_figure(report: PalaceTrustReport):
    """The benchmark's time-by-phase figure, or None when the benchmark draws none."""
    figures = [
        figure
        for figure in report.benchmark_pass_figures()
        if figure.layout.title.text == PHASE_FIGURE
    ]
    assert len(figures) <= 1
    return figures[0] if figures else None


def test_the_benchmark_stacks_each_pass_s_recorded_seconds_by_phase():
    """Each piece is one group's seconds in one pass, in the record's order; a group without seconds draws none."""
    report = _trust_report(_fixture_passes())
    figure = _phase_figure(report)
    assert figure is not None
    assert figure.layout.barmode == "stack"
    expected: dict[str, dict[int, float]] = {}
    for group in GROUPS:
        pieces = {
            pass_number(record.pass_index): record.phases[group].seconds
            for record in report.pass_cost_records()
            if record.phases is not None and record.phases[group].seconds is not None
        }
        if pieces:
            expected[GROUP_LABELS[group]] = pieces
    drawn = {
        trace.name: dict(zip(trace.x, trace.y, strict=True)) for trace in figure.data
    }
    assert drawn == expected
    # The real Electrostatic run solves no eigenvalue problem, writes no ParaView files and runs no other phase.
    assert list(drawn) == [
        "Initialization",
        "Operator construction",
        "Linear solve",
        "Error estimation",
        "Mesh adaptation",
        "Postprocessing",
    ]
    # Initialization ran in pass 1 only and no refinement made pass 1's mesh: no piece, not a piece of 0.
    assert list(drawn["Initialization"]) == [1]
    assert 1 not in drawn["Mesh adaptation"]
    assert not figure.layout.annotations


def test_a_pass_without_a_split_draws_no_piece_and_says_why():
    """Pass 2 records no split, so neither it nor pass 3 (its difference from pass 2) has pieces; both say why."""
    passes = list(_fixture_passes())
    passes[1] = replace(passes[1], phase_timers=None)
    figure = _phase_figure(_trust_report(tuple(passes)))
    assert figure is not None
    for trace in figure.data:
        assert 2 not in trace.x and 3 not in trace.x, trace.name
        assert 4 in trace.x or trace.name == "Initialization"
    marks = {
        annotation.x: (annotation.text, annotation.hovertext)
        for annotation in figure.layout.annotations
    }
    assert marks == {
        2: ("not split", "Palace recorded no time by phase for this pass."),
        3: (
            "not split",
            "The time of this pass by phase cannot be told: the pass before it recorded none.",
        ),
    }
    assert list(figure.layout.xaxis.tickvals) == [1, 2, 3, 4, 5, 6]


def test_a_run_without_a_split_draws_no_figure_of_it():
    """When no pass records time by phase there is nothing to stack, and the benchmark leaves the figure out."""
    passes = tuple(
        replace(snapshot, phase_timers=None) for snapshot in _fixture_passes()
    )
    report = _trust_report(passes)
    assert _phase_figure(report) is None
    assert [figure.layout.title.text for figure in report.benchmark_pass_figures()] == [
        "This-pass wall time vs DOFs"
    ]
