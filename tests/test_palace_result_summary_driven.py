"""The S-parameters in a summary: a line's delay has the stated sign, on real Palace output, and the size of a sweep.

The runs are the real Palace 0.18.1 ones of ``palace_driven_runs_support``: two launchers joined by a straight
line, with a 50 ohm port behind each.  The drawing gives the length between the ports, so the sign of the phase is
checked against a delay known without Palace.
"""

from __future__ import annotations

import cmath
import json
import math
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import pytest
from palace_driven_runs_support import (
    ADAPTIVE_RUN,
    INDUCTOR_RUN,
    LOG,
    UNIFORM_RUN,
    copied_run,
    fixture_result,
)
from palace_result_summary_support import read_summary

from scgsim.palace import ResolvedPalaceResult
from scgsim.palace.result_summary.summary import result_summary
from scgsim.palace.result_summary.write import summary_bytes
from scgsim.palace.results import driven
from scgsim.palace.results.artifacts import FileHash, recorded_bytes

C_M_PER_S = 299_792_458.0
SILICON_PERMITTIVITY = 11.45
SHEET_TO_SHEET_M = 1500e-6
"""The 900 um line and, on each side, a 150 um taper and a 150 um pad (``scripts/roster_cases.py``)."""


def recorded(result: ResolvedPalaceResult) -> ResolvedPalaceResult:
    """The fixture's result with the identities its kept files do not include, which the summary states."""
    receipt = result.returned_receipt
    return replace(
        result,
        provenance=replace(
            result.provenance,
            handoff_metadata={
                "problem": result.problem,
                "route": result.route,
                "handoff_id": receipt.handoff_id,
                "source_revisions": {"scgsim": version("scgsim")},
            },
            returned_receipt={
                "execution_stage": "solver",
                "solver_invoked": True,
                "status": receipt.status,
                "ending": receipt.ending,
                "output_files": receipt.output_files,
            },
        ),
    )


def written(result: ResolvedPalaceResult, path: Path) -> Path:
    """The summary as a file.  The fixtures keep part of a run folder, which ``write_summary`` reads as a whole."""
    path.write_bytes(summary_bytes(result_summary(result)))
    return path


def summary_of(run: str, tmp_path: Path) -> dict:
    """The checked summary of a fixture run."""
    result = recorded(fixture_result(copied_run(run, tmp_path)))
    return read_summary(written(result, tmp_path / f"{run}.json"), tmp_path)


def transmission(physics: dict) -> tuple[list[float], list[complex]]:
    """The frequencies and S21, read as the file's own ``matrix_axes`` say: into port 1, out of port 2."""
    assert physics["conventions"]["matrix_axes"] == [
        "frequency",
        "output_port",
        "input_port",
    ]
    s21 = [
        complex(real[1][0], imag[1][0])
        for real, imag in zip(physics["s_real"], physics["s_imag"], strict=True)
    ]
    return physics["frequencies_hertz"], s21


@pytest.mark.parametrize("run", [UNIFORM_RUN, ADAPTIVE_RUN])
def test_the_phase_of_a_line_of_known_length_falls_with_frequency(tmp_path, run):
    """With e^(+i omega t) a delay t gives S21 = e^(-i omega t): the phase falls, by the line's own delay.

    The delay of 1.5 mm of coplanar line on silicon is 12.5 ps; the wide pads and the port sheets behind them add
    to it, so it is held within a third.  Conjugated values, those of e^(-i omega t), would give a negative delay.
    """
    physics = summary_of(run, tmp_path)["physics"]
    assert physics["conventions"]["time_dependence"] == "exp(+i*omega*t)"
    frequencies, s21 = transmission(physics)
    # Neighbouring points are less than half a turn apart, so each step's own phase is the change.
    steps = [cmath.phase(b / a) for a, b in zip(s21, s21[1:], strict=False)]
    assert all(step < 0 for step in steps)
    delay_s = -sum(steps) / (2 * math.pi * (frequencies[-1] - frequencies[0]))
    line_s = SHEET_TO_SHEET_M * math.sqrt((1 + SILICON_PERMITTIVITY) / 2) / C_M_PER_S
    assert line_s < delay_s < 4 / 3 * line_s
    # The phase at the first point is that delay too, with no turn or offset between.
    assert cmath.phase(s21[0]) == pytest.approx(
        -2 * math.pi * frequencies[0] * delay_s, rel=0.05
    )


def test_an_inductor_reflects_with_a_positive_imaginary_impedance(tmp_path):
    """The same sign from the reflection: behind the line, 10 nH reads as Z = +i omega L, plus the line's own."""
    physics = summary_of(INDUCTOR_RUN, tmp_path)["physics"]
    (port,) = physics["ports"]
    s11 = complex(physics["s_real"][0][0][0], physics["s_imag"][0][0][0])
    impedance = port["reference_impedance_ohm"] * (1 + s11) / (1 - s11)
    omega = 2 * math.pi * physics["frequencies_hertz"][0]
    assert impedance.imag > omega * 10e-9


@pytest.mark.parametrize("run", [UNIFORM_RUN, ADAPTIVE_RUN])
def test_every_entry_is_the_result_s_at_its_own_ports(tmp_path, run):
    """``s_real[f][i][j]`` and ``s_imag[f][i][j]`` are ``s(i, j)`` at frequency f, both ways through the line."""
    physics = summary_of(run, tmp_path)["physics"]
    driven = fixture_result(copied_run(run, tmp_path / "again")).driven_result()
    assert physics["frequencies_hertz"] == list(driven.frequencies_hz)
    assert [port["id"] for port in physics["ports"]] == [p.name for p in driven.ports]
    for output in (1, 2):
        for excited in (1, 2):
            entry = driven.s(output, excited)
            assert [
                complex(real[output - 1][excited - 1], imag[output - 1][excited - 1])
                for real, imag in zip(physics["s_real"], physics["s_imag"], strict=True)
            ] == list(entry)


def test_a_sweep_that_did_not_converge_gives_no_s_parameters_and_says_which_port(
    tmp_path,
):
    """``driven_result()`` refuses it, so the summary has its reason in place of numbers nobody vouches for."""
    root = copied_run(ADAPTIVE_RUN, tmp_path)
    log = root / LOG
    log.write_text(
        log.read_text(encoding="utf-8").replace(
            "Adaptive sampling converged with 4 frequency samples:",
            "Adaptive sampling reached maximum 4 frequency samples:",
            1,
        ),
        encoding="utf-8",
    )
    result = recorded(fixture_result(root))
    with pytest.raises(ValueError) as refusal:
        result.driven_result()
    summary = read_summary(written(result, tmp_path / "s.json"), tmp_path)
    assert summary["physics"] is None
    assert summary["null_reasons"]["physics"] == str(refusal.value)
    assert "chip/o_lumped_left" in summary["null_reasons"]["physics"]
    assert summary["benchmark"]["solve_time_second"] > 0


def test_only_the_part_of_the_log_that_the_receipt_records_is_read(tmp_path):
    """Only the log says how an adaptive sweep converged.  It can go on after the receipt, and is refused when it changed."""
    root = copied_run(ADAPTIVE_RUN, tmp_path)
    result = recorded(fixture_result(root))
    before, log = result.driven_result(), root / LOG
    returned = log.read_bytes()
    log.write_bytes(returned + returned.replace(b"error = ", b"error = 9"))
    after = result.driven_result()
    assert after.adaptive_sampling == before.adaptive_sampling
    assert after.provenance == before.provenance
    log.write_bytes(b"\n" + returned)
    with pytest.raises(ValueError, match="changed after"):
        result_summary(result)


def test_a_log_is_read_from_the_bytes_that_were_compared(tmp_path, monkeypatch):
    """``driven_result()`` is called at any time after the run was read; the log is spoiled after its one read."""
    root = copied_run(ADAPTIVE_RUN, tmp_path)
    result = recorded(fixture_result(root))
    before = result.driven_result().adaptive_sampling

    def read_then_spoil(
        folder: Path, relative: str, entry: FileHash, *, may_have_grown: bool
    ) -> bytes:
        assert may_have_grown
        content = recorded_bytes(folder, relative, entry)
        (folder / relative).write_text("", encoding="utf-8")
        return content

    monkeypatch.setattr(driven, "recorded_bytes", read_then_spoil)
    assert result.driven_result().adaptive_sampling == before
    assert (root / LOG).read_bytes() == b""


def test_a_sweep_of_4_ports_and_10001_points_has_the_size_the_docs_state(tmp_path):
    """The reference states it so that a page can set its limit: 16 entries, each two numbers, at 10,001 points."""
    summary = summary_of(ADAPTIVE_RUN, tmp_path)
    physics = summary["physics"]
    real = [row[0] for matrix in physics["s_real"] for row in matrix]
    points, ports = 10_001, 4

    def spread(values: list[float], shift: int) -> list[list[list[float]]]:
        """Real digits in every place, none a round number: ``values`` in turn, each a little changed."""
        numbers = (
            values[k % len(values)] * (1 - 1e-6 * (k + shift))
            for k in range(points * ports * ports)
        )
        return [
            [[next(numbers) for _ in range(ports)] for _ in range(ports)]
            for _ in range(points)
        ]

    physics["ports"] = [
        {"id": f"chip/port_{n}", "reference_impedance_ohm": 50.0} for n in range(ports)
    ]
    physics["frequencies_hertz"] = [4e9 + 4e5 * k for k in range(points)]
    physics["s_real"] = spread(real, 0)
    physics["s_imag"] = spread(real, 1)
    size = len(summary_bytes(summary))
    assert json.loads(summary_bytes(summary)) == summary
    assert 6.5e6 < size < 7.5e6, size
    per_entry = size / (points * ports**2)
    assert 41 < per_entry < 46, per_entry
