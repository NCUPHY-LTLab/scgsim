"""The adaptive sweep of a Palace Driven run, read from its log: how each port's reduced model converged.

Whether Palace's adaptive fast sweep converged is written only to its log, once per AMR pass.  The logs are
the real ones of stock Palace 0.18.1 on the launcher-to-launcher layout (``palace_driven_runs_support``), each
change made to a copy; the run folder's identity checks are stood in for, as in ``test_palace_driven_results``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from palace_driven_runs_support import (
    ADAPTIVE_RUN,
    LOG,
    RESISTOR_ADAPTIVE_RUN,
    UNIFORM_RUN,
    copied_run,
    fixture_result,
)

from scgsim.contracts.palace_run_folder import CONFIG, NATIVE_METADATA


def _rewrite_json(path: Path, change) -> None:
    """Apply ``change`` to the JSON object in ``path`` and write it back."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    change(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_the_adaptive_sampling_of_each_port_is_read_from_the_log(tmp_path):
    """r3's log: 4 samples for each port, at 2, 10, 6.142 and 3.744 GHz; a uniform sweep has none."""
    result = fixture_result(copied_run(ADAPTIVE_RUN, tmp_path)).driven_result()
    assert [(a.excited_port, a.samples, a.error) for a in result.adaptive_sampling] == [
        (1, 4, 1.220e-06),
        (2, 4, 4.566e-06),
    ]
    assert result.adaptive_sampling[0].sampled_frequencies_hz == (
        2e9,
        10e9,
        6.142e9,
        3.744e9,
    )
    uniform = fixture_result(copied_run(UNIFORM_RUN, tmp_path / "uniform"))
    assert uniform.driven_result().adaptive_sampling == ()


def test_the_adaptive_sampling_of_a_single_excitation_is_read_from_the_log(tmp_path):
    """With one excitation Palace prints no "Adding excitation index" line; its one status line is port 1's."""
    root = copied_run(RESISTOR_ADAPTIVE_RUN, tmp_path)
    assert "Adding excitation index" not in (root / LOG).read_text(encoding="utf-8")
    result = fixture_result(root).driven_result()
    assert [
        (a.excited_port, a.samples, a.error, a.sampled_frequencies_hz)
        for a in result.adaptive_sampling
    ] == [(1, 4, 1.425e-06, (2e9, 10e9, 6.109e9, 3.730e9))]


def test_a_single_excitation_that_reached_its_maximum_is_refused_naming_it(tmp_path):
    """A one-port adaptive sweep is checked as a two-port one: "reached maximum" refuses it, naming port 1."""
    root = copied_run(RESISTOR_ADAPTIVE_RUN, tmp_path)
    _rewrite_log(
        root,
        lambda text: text.replace(
            "Adaptive sampling converged with 4 frequency samples:",
            "Adaptive sampling reached maximum 4 frequency samples:",
        ),
    )
    with pytest.raises(
        ValueError,
        match=r"the adaptive sweep with port 1 \(chip/o_lumped_left\) excited",
    ):
        fixture_result(root).driven_result()


@pytest.mark.parametrize("label", [" 0: ", "[1,0]<stdout>:"])
def test_the_sampling_is_read_when_the_launcher_puts_the_rank_before_each_line(
    tmp_path, label
):
    """``srun --label`` and ``mpirun --tag-output`` do; Palace starts some of these lines with a space of its own."""
    root = copied_run(ADAPTIVE_RUN, tmp_path)
    expected = fixture_result(root).driven_result().adaptive_sampling
    _rewrite_log(
        root,
        lambda text: "".join(f"{label}{line}\n" for line in text.splitlines()),
    )
    assert fixture_result(root).driven_result().adaptive_sampling == expected


def _rewrite_log(root: Path, change) -> None:
    path = root / LOG
    path.write_text(change(path.read_text(encoding="utf-8")), encoding="utf-8")


def _first(old: str, new: str):
    """Replace the first occurrence of ``old``: the log record of excitation 1."""

    def change(text: str) -> str:
        assert old in text
        return text.replace(old, new, 1)

    return change


def _second(old: str, new: str):
    """Replace the second occurrence of ``old``: the log line of excitation 2."""

    def change(text: str) -> str:
        first = text.index(old) + len(old)
        return text[:first] + text[first:].replace(old, new, 1)

    return change


def test_a_sweep_that_reached_its_maximum_for_a_port_is_refused_naming_it(tmp_path):
    """The convergence of the adaptive sweep is only in the log: "reached maximum" refuses the run."""
    root = copied_run(ADAPTIVE_RUN, tmp_path)
    _rewrite_log(
        root,
        _second(
            "Adaptive sampling converged with 4 frequency samples:",
            "Adaptive sampling reached maximum 20 frequency samples:",
        ),
    )
    with pytest.raises(ValueError) as refusal:
        fixture_result(root).driven_result()
    message = str(refusal.value)
    assert "the adaptive sweep with port 2 (chip/o_lumped_right) excited" in message
    assert "reached its maximum of 20 frequency samples" in message
    assert "adaptive_max_samples" in message
    assert "Change it in the call to DrivenSim.set_driven" in message


def test_a_list_of_sampled_frequencies_palace_wraps_is_read_whole(tmp_path):
    """Five samples or more: Palace ends the line after a comma and goes on, indented, on the next (issue 307).

    The wrapped lines are as stock Palace 0.18.1 printed them on 2026-11-26 for a port with five samples.
    """
    root = copied_run(ADAPTIVE_RUN, tmp_path)
    _rewrite_log(
        root,
        _first(
            "Adaptive sampling converged with 4 frequency samples:\n"
            " n = 8, error = 1.220e-06, tol = 1.000e-03, memory = 2/2\n"
            " Sampled frequencies (GHz): 2.000e+00, 1.000e+01, 6.142e+00, 3.744e+00\n",
            "Adaptive sampling converged with 5 frequency samples:\n"
            " n = 10, error = 4.207e-05, tol = 1.000e-03, memory = 2/2\n"
            " Sampled frequencies (GHz): 2.000e+00, 1.000e+01, 5.103e+00, 7.899e+00,\n"
            "                            3.115e+00\n",
        ),
    )
    sampling = fixture_result(root).driven_result().adaptive_sampling[0]
    assert sampling.samples == 5
    assert sampling.sampled_frequencies_hz == pytest.approx(
        (2.0e9, 10.0e9, 5.103e9, 7.899e9, 3.115e9), rel=1e-12
    )


def test_a_sweep_with_a_full_solve_reads_back_with_the_samples_palace_logged(tmp_path):
    """A ``Point`` entry with ``AddToPROM`` reads back as a range of full solves, and the log's samples as before.

    The 81-point sweep is written as 2 to 5.9 GHz, a full solve at 6 GHz and 6.1 to 10 GHz, so the frequencies,
    and the rows, are unchanged; a full solve is not also a frequency of a range without it (``DrivenSweep``).
    Palace solves a full-solve frequency right after the two ends, so it is the third sample in the log, as in
    the hanger resonator's run (issue 307).
    """
    root = copied_run(ADAPTIVE_RUN, tmp_path)
    samples = [
        {"Type": "Linear", "MinFreq": 2.0, "MaxFreq": 5.9, "NSample": 40},
        {"Type": "Point", "Freq": [6.0], "AddToPROM": True},
        {"Type": "Linear", "MinFreq": 6.1, "MaxFreq": 10.0, "NSample": 40},
    ]
    _rewrite_json(
        root / CONFIG,
        lambda config: config["Solver"]["Driven"].update(Samples=samples),
    )
    _rewrite_log(
        root,
        _first(
            " Sampled frequencies (GHz): 2.000e+00, 1.000e+01, 6.142e+00, 3.744e+00",
            " Sampled frequencies (GHz): 2.000e+00, 1.000e+01, 6.000e+00, 3.744e+00",
        ),
    )
    result = fixture_result(root).driven_result()
    assert result.sweep["ranges"][1] == {
        "kind": "points",
        "frequencies_hz": [6e9],
        "full_solve": True,
    }
    assert result.sweep["frequency_count"] == len(result.frequencies_hz) == 81
    assert result.adaptive_sampling[0].sampled_frequencies_hz == pytest.approx(
        (2e9, 10e9, 6e9, 3.744e9), rel=1e-12
    )


def test_a_list_shorter_than_its_sample_count_is_refused(tmp_path):
    """The status line counts the samples, so a list missing one is an unreadable record, not fewer samples."""
    root = copied_run(ADAPTIVE_RUN, tmp_path)
    _rewrite_log(
        root,
        _first(
            " Sampled frequencies (GHz): 2.000e+00, 1.000e+01, 6.142e+00, 3.744e+00",
            " Sampled frequencies (GHz): 2.000e+00, 1.000e+01, 6.142e+00",
        ),
    )
    with pytest.raises(
        ValueError, match="does not record how the adaptive sweep converged with port 1"
    ):
        fixture_result(root).driven_result()


def test_a_log_that_does_not_record_a_port_s_sampling_is_refused(tmp_path):
    """Without the status line of a port, whether its sweep converged is unknown, so the run is refused."""
    root = copied_run(ADAPTIVE_RUN, tmp_path)
    _rewrite_log(
        root, _second("Adaptive sampling converged with", "Adaptive sampling done with")
    )
    with pytest.raises(
        ValueError, match="does not record how the adaptive sweep converged with port 2"
    ):
        fixture_result(root).driven_result()


def _next_pass(number: int) -> str:
    """The lines Palace 0.18.1 prints between pass ``number`` and the next (``SolveEstimateMarkRefine``)."""
    return (
        f"\nAdaptive mesh refinement (AMR) iteration {number}:\n"
        " Indicator norm = 1.556e-01, global unknowns = 1433702\n"
        " Max. iterations = 2, tol. = 1.000e-02\n"
        " Marked 1530/204000 elements for refinement (70.00% of the error, θ = 0.70)\n"
        " Nonconforming mesh refinement added 10710 elements (initial = 204000, final = 214710)\n"
        f"\nProceeding with solve/estimate iteration {number + 1}...\n"
    )


def _set_result_pass(root: Path, change) -> None:
    """Apply ``change`` to the ``Problem`` record of the result's ``palace.json``."""
    _rewrite_json(root / NATIVE_METADATA, lambda payload: change(payload["Problem"]))


def test_the_adaptive_sampling_is_the_result_pass_s_not_the_last_the_log_holds(
    tmp_path,
):
    """Each AMR pass prints its sampling again; the result's is that of the pass its ``palace.json`` names.

    r3's solve is printed as three passes, with Palace's lines between them: in pass 1 port 2 reached its
    maximum; pass 2 is r3's solve as printed; pass 3 stopped after port 1 reached its maximum, as a run the
    runner stops during the pass after its result does.  Palace records the pass of the tables beside them,
    ``Problem.Iteration``, so the result of pass 2 is read with pass 2's sampling, whatever the log goes on to.
    """
    root = copied_run(ADAPTIVE_RUN, tmp_path)
    text = (root / LOG).read_text(encoding="utf-8")
    start = text.index("Adding excitation index 1 (1/2):")
    solve = text[start : text.index("\nCompleted 0 iterations")]
    converged = "Adaptive sampling converged with 4 frequency samples:"
    at_maximum = "Adaptive sampling reached maximum 20 frequency samples:"
    second = solve.index(converged, solve.index(converged) + 1)
    first_pass = solve[:second] + solve[second:].replace(converged, at_maximum, 1)
    stopped_pass = solve[: solve.index("Adding excitation index 2 (2/2):")]
    (root / LOG).write_text(
        text[:start]
        + first_pass
        + _next_pass(1)
        + solve
        + _next_pass(2)
        + stopped_pass.replace(converged, at_maximum),
        encoding="utf-8",
    )

    def sampling(iteration: int) -> list[tuple[int, int, float]]:
        _set_result_pass(root, lambda problem: problem.update(Iteration=iteration))
        result = fixture_result(root).driven_result()
        return [(a.excited_port, a.samples, a.error) for a in result.adaptive_sampling]

    assert sampling(2) == [(1, 4, 1.220e-06), (2, 4, 4.566e-06)]
    with pytest.raises(
        ValueError, match=r"port 2 \(chip/o_lumped_right\) excited: reached"
    ):
        sampling(1)
    with pytest.raises(
        ValueError, match=r"port 1 \(chip/o_lumped_left\) excited: reached"
    ):
        sampling(3)
    with pytest.raises(ValueError, match=r"converged with port 1 .* excited in pass 4"):
        sampling(4)
    _set_result_pass(root, lambda problem: problem.pop("Iteration"))
    with pytest.raises(
        ValueError, match=r"results/palace/palace\.json Problem\.Iteration: must be"
    ):
        fixture_result(root).driven_result()
