"""``result.write_summary``: the file of a completed run holds the numbers of the result objects, digit for digit.

Each run is meshed for real with Gmsh and its script runs for real with a stand-in Palace: its tables are
synthetic and say nothing about physics.  What must be equal is each number of the file and the one a script reads
from ``electrostatic_result()``, ``epr_result()``, ``driven_result()``, the convergence check and the run's cost.
"""

from __future__ import annotations

import json
import math
import sys
from importlib.metadata import version
from types import SimpleNamespace

import pytest
from palace_input_package_support import packed
from palace_result_summary_support import read_summary
from palace_stop_support import NEVER_SETTLES, prepared_run, run_of, run_script
from test_palace_input_package_results import solved_run

from scgsim.contracts.palace_run_folder import (
    NATIVE_METADATA,
    OUTPUT_DIR,
    RETURNED_RECEIPT,
    read_json,
)
from scgsim.palace import resolve_palace_result, write_result_summary
from scgsim.palace.result_summary.records import RESULT_SUMMARY_SCHEMA

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)

HERTZ = 1e9  # of Palace's GHz, the factor epr_result() uses


@pytest.fixture(scope="module", params=["Electrostatic", "Eigenmode", "Driven"])
def solved(request, tmp_path_factory) -> SimpleNamespace:
    """A completed run of each problem, prepared from an input package, with its result and its summary."""
    root = tmp_path_factory.mktemp(request.param)
    with pytest.MonkeyPatch.context() as monkeypatch:
        direct = solved_run(request.param, root, monkeypatch)
    package = packed(direct.sim, root / "input.tar.gz")
    plan = package.check().prepare_handoff(
        root / "elsewhere",
        profile="direct-local",
        executable=str(root / "bin" / "palace"),
        resources={"processes": 1, "threads": 1},
    )
    run = run_of(direct, plan)
    assert run_script(run) == 0, run.log
    result = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    path = result.write_summary(root / "summary.json")
    assert path == root / "summary.json"
    return SimpleNamespace(
        problem=request.param,
        run=run,
        result=result,
        package=package,
        path=path,
        summary=read_summary(path, root),
    )


def test_the_source_and_the_palace_are_the_run_s(solved):
    """The ids tie the file to its input package and its handoff; Palace is named by version and content."""
    summary, run = solved.summary, solved.run
    assert summary["schema"] == RESULT_SUMMARY_SCHEMA
    assert summary["scgsim_version"] == version("scgsim")
    assert summary["source"] == {
        "problem": solved.problem,
        "route": "B",
        "handoff_id": run.handoff_id,
        "handoff_scgsim_version": version("scgsim"),
        "input_id": solved.package.input_id,
        "input_scgsim_version": version("scgsim"),
    }
    receipt = read_json(run.root / RETURNED_RECEIPT)
    observed = receipt["runtime_compatibility"]["observed_identity"]
    assert summary["palace"]["version"] == observed["native_git_tag"]
    assert summary["palace"]["executable_sha256"] == observed["executable_sha256"]
    assert summary["run"] == {
        "status": "completed",
        "stage": "solver",
        "solve_started": True,
        "failure": None,
        "null_reasons": {"failure": "the run completed"},
    }


def test_the_benchmark_is_palace_s_own_in_si_units(solved):
    """Seconds as Palace counted them, and its megabytes of 2**20 bytes as bytes."""
    result = solved.result
    assert solved.summary["benchmark"] == {
        "solve_time_second": result.performance.durations["Total"],
        "peak_node_memory_byte": result.cost.peak_node_memory_megabytes["Max"] * 2**20,
        "peak_process_memory_byte": result.cost.peak_memory_megabytes["Max"] * 2**20,
        "process_count": result.cost.mpi_size,
        "threads_per_process": result.cost.openmp_threads,
    }


def test_the_physics_is_the_result_object_s(solved):
    """Every number of the problem's result, compared with ``==``: a rounded or converted digit fails here."""
    physics = solved.summary["physics"]
    {
        "Electrostatic": _check_electrostatic,
        "Eigenmode": _check_eigenmode,
        "Driven": _check_driven,
    }[solved.problem](physics, solved.result)


def _check_electrostatic(physics, result):
    electrostatic = result.electrostatic_result()
    assert [(t["name"], t["net"]) for t in physics["terminals"]] == [
        (t.name, t.net_id) for t in electrostatic.terminals
    ]
    assert physics["reference"] == {
        "nets": list(electrostatic.reference.net_ids),
        "conductors": list(electrostatic.reference.conductor_component_ids),
        "outer_boundary": electrostatic.reference.exterior_boundary,
    }
    assert physics["capacitance_farad"] == _lists(electrostatic.capacitance.values_f)
    applied = electrostatic.surface_correction
    correction = physics["surface_correction"]
    assert correction["record_sha256"] == applied.record_sha256
    assert [s["name"] for s in correction["surfaces"]] == [
        u.name for u in applied.units
    ]
    assert {u.status for u in applied.units} >= {"corrected"}
    for surface, unit in zip(correction["surfaces"], applied.units, strict=True):
        assert (surface["interface"], surface["status"]) == (
            unit.interface_type,
            unit.status,
        )
        assert surface["solved_energy_matrix_farad"] == _lists(
            electrostatic.region_capacitance(unit.region).values_f
        )
        if unit.status == "kept_raw":
            assert surface["factor"] is None
            assert surface["null_reasons"]["factor"] == unit.reason
        else:
            assert surface["factor"] == unit.factor
        if unit.status == "replaced":
            assert surface["corrected_energy_matrix_farad"] is None
            assert (
                surface["null_reasons"]["corrected_energy_matrix_farad"] == unit.reason
            )
        else:
            assert surface["corrected_energy_matrix_farad"] == _lists(
                electrostatic.corrected_capacitance(unit.region).values_f
            )


def _check_eigenmode(physics, result):
    rows = result.epr_result().rows
    assert [m["mode"] for m in physics["modes"]] == [row["mode"] for row in rows]
    for mode, row in zip(physics["modes"], rows, strict=True):
        assert mode["frequency_hertz"] == row["frequency_hz"]
        assert mode["quality_factor"] == (None if math.isinf(row["q"]) else row["q"])
        assert [(j["name"], j["participation"]) for j in mode["junctions"]] == [
            (item["port_name"], item["participation"]) for item in row["junction"]
        ]
        for interface, item in zip(mode["interfaces"], row["surface"], strict=True):
            film = item["assumptions"]
            assert (
                interface["name"],
                interface["interface"],
                interface["participation"],
                interface["film_thickness_meter"],
                interface["film_relative_permittivity"],
                interface["film_loss_tangent"],
            ) == (
                item["name"],
                item["interface_kind"],
                item["participation"],
                film["film_thickness_m"],
                film["film_relative_permittivity"],
                film["loss_tangent"],
            )
        # 0.5 and 1.0 um from the gap edges, and the whole surface.
        assert {i["margin_meter"] for i in mode["interfaces"]} == {0.0, 5e-7, 1e-6}
    assert len(rows) == 2 and rows[0]["junction"] and rows[0]["surface"]


def _check_driven(physics, result):
    driven = result.driven_result()
    assert physics["ports"] == [
        {"id": port.name, "reference_impedance_ohm": port.impedance_ohm}
        for port in driven.ports
    ]
    assert physics["frequencies_hertz"] == list(driven.frequencies_hz)
    s11 = driven.s(1, 1)
    assert physics["s_real"] == [[[value.real]] for value in s11]
    assert physics["s_imag"] == [[[value.imag]] for value in s11]
    assert any(value.imag for value in s11)


def test_the_passes_are_the_report_s_and_the_criteria_the_check_s(solved):
    """Each pass with its mesh, and what each declared criterion read there, in SI units."""
    check, convergence = solved.result.convergence, solved.summary["convergence"]
    assert convergence["verdict"] == check.verdict.state
    assert convergence["converged_at_pass"] == check.verdict.pass_number
    root = solved.run.root / OUTPUT_DIR
    count = len(convergence["passes"])
    assert [item["number"] for item in convergence["passes"]] == list(
        range(1, count + 1)
    )
    problems = [
        read_json(root / f"iteration{n}" / "palace.json")["Problem"]
        for n in range(1, count)
    ]
    last = root / f"iteration{count}" / "palace.json"
    problems.append(
        read_json(last if last.is_file() else solved.run.root / NATIVE_METADATA)[
            "Problem"
        ]
    )
    assert [
        (item["mesh_elements"], item["degrees_of_freedom"])
        for item in convergence["passes"]
    ] == [(p["MeshElements"], p["DegreesOfFreedom"]) for p in problems]
    if check.plan is None:
        assert convergence["criteria"] == []
        assert all(item["tracked"] == [] for item in convergence["passes"])
        return
    _check_criteria(convergence, check)


def _check_criteria(convergence, check):
    factors = {"F": 1.0, "GHz": HERTZ, "1": 1.0}
    units = {"F": "farad", "GHz": "hertz", "1": "dimensionless"}
    for written, criterion in zip(
        convergence["criteria"], check.plan.criteria, strict=True
    ):
        assert (written["name"], written["quantity"], written["test"]) == (
            criterion.name,
            criterion.quantity,
            criterion.test,
        )
        assert written["value_unit"] == units[criterion.unit]
        in_percent = criterion.test == "percent_change"
        assert written["threshold_unit"] == (
            "percent" if in_percent else units[criterion.unit]
        )
        assert written["threshold"] == criterion.threshold * (
            1.0 if in_percent else factors[criterion.unit]
        )
    read = [
        (
            tracked["criterion"],
            value["name"],
            value["value"],
            value["measured"],
            value["holds"],
        )
        for item in convergence["passes"]
        for tracked in item["tracked"]
        for value in tracked["values"]
    ]
    expected = []
    for checked in check.passes:
        for item in checked.criteria:
            factor = factors[item.criterion.unit]
            measured = 1.0 if item.criterion.test == "percent_change" else factor
            expected += [
                (
                    item.criterion.name,
                    value.label,
                    None if value.value is None else value.value * factor,
                    None if value.measured is None else value.measured * measured,
                    value.holds,
                )
                for value in item.values
            ]
    assert read == expected


@pytest.mark.parametrize("problem", ["Electrostatic", "Eigenmode"])
def test_a_tracked_value_is_the_result_s_and_pass_1_has_no_change(problem, tmp_path):
    """The value a criterion reads at the pass of the result is the result's own number, in the same unit."""
    run = prepared_run(tmp_path, problem=problem)
    assert run_script(run) == 0, run.log
    result = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    summary = read_summary(result.write_summary(tmp_path / "s.json"), tmp_path)
    first, *_, last = summary["convergence"]["passes"]
    assert first["tracked"][0]["values"][0]["measured"] is None
    assert first["tracked"][0]["values"][0]["null_reasons"] == {
        "measured": "no pass before it"
    }
    tracked = last["tracked"][0]["values"][0]
    if problem == "Electrostatic":
        assert tracked["value"] == summary["physics"]["capacitance_farad"][0][0]
        assert summary["physics"]["surface_correction"] is None
    else:
        assert tracked["value"] == summary["physics"]["modes"][0]["frequency_hertz"]
        assert summary["convergence"]["criteria"][0]["value_unit"] == "hertz"
    # Prepared from the simulation itself, so there is no input package to name.
    assert summary["source"]["input_id"] is None


# ---- The file ---------------------------------------------------------------------------------------------


def test_the_folder_and_the_result_write_the_same_file(solved, tmp_path):
    """``write_result_summary`` on the folder of a completed run is ``result.write_summary``."""
    path = write_result_summary(
        solved.run.root, tmp_path / "s.json", expected_handoff_id=solved.run.handoff_id
    )
    assert path.read_bytes() == solved.path.read_bytes()


def test_a_summary_over_the_limit_is_refused_with_both_sizes_and_writes_nothing(
    solved, tmp_path
):
    """The size itself is allowed; one byte less is refused, and no file, whole or partial, is left."""
    size = solved.path.stat().st_size
    allowed = solved.result.write_summary(tmp_path / "fits.json", max_bytes=size)
    assert allowed.stat().st_size == size
    folder = tmp_path / "over"
    folder.mkdir()
    with pytest.raises(
        ValueError, match=rf"is {size} bytes, more than the {size - 1} "
    ):
        solved.result.write_summary(folder / "s.json", max_bytes=size - 1)
    assert list(folder.iterdir()) == []


@pytest.mark.parametrize("limit", [0, -1, 1.5, True, "1000"])
def test_a_limit_that_is_no_number_of_bytes_is_refused(solved, tmp_path, limit):
    """Refused before anything is written, naming what was given."""
    with pytest.raises(ValueError, match="must be a whole number of bytes above 0"):
        solved.result.write_summary(tmp_path / "s.json", max_bytes=limit)
    assert list(tmp_path.iterdir()) == []


def test_a_file_that_is_there_is_not_replaced(solved, tmp_path):
    """As the input package's writer: the file stays as it is, and the refusal names it."""
    taken = tmp_path / "s.json"
    taken.write_text("mine", encoding="utf-8")
    with pytest.raises(FileExistsError, match="is not replaced"):
        solved.result.write_summary(taken)
    assert taken.read_text(encoding="utf-8") == "mine"
    assert list(tmp_path.iterdir()) == [taken]


def test_a_link_that_leads_nowhere_is_not_a_free_name(solved, tmp_path):
    """As the input package's writer: the link has the name, and no file is made where it leads."""
    link = tmp_path / "s.json"
    link.symlink_to(tmp_path / "elsewhere.json")
    with pytest.raises(FileExistsError, match="is not replaced"):
        solved.result.write_summary(link)
    assert list(tmp_path.iterdir()) == [link] and link.is_symlink()


def test_a_folder_that_is_not_there_is_refused(solved, tmp_path):
    """The folder is the caller's: it is not made for a path that may be mistyped."""
    with pytest.raises(FileNotFoundError):
        solved.result.write_summary(tmp_path / "missing" / "s.json")


def test_a_name_as_long_as_a_file_system_allows_is_written(solved, tmp_path):
    """255 bytes on most of them: nothing beside the file is named after it."""
    path = tmp_path / f"{'s' * 250}.json"
    assert solved.result.write_summary(path).read_bytes() == solved.path.read_bytes()
    assert list(tmp_path.iterdir()) == [path]


def test_the_file_is_compact_json_with_one_line(solved):
    """No spaces between the parts, which would double an S-matrix, and a newline at the end."""
    text = solved.path.read_text(encoding="utf-8")
    assert text.count("\n") == 1 and text.endswith("}\n")
    compact = json.dumps(solved.summary, ensure_ascii=False, separators=(",", ":"))
    assert text == compact + "\n"


def test_a_run_that_did_not_converge_says_so_beside_its_numbers(tmp_path):
    """Every allowed pass solved and a criterion still fails: a result, ``not_converged``, at the pass limit."""
    run = prepared_run(tmp_path, values=NEVER_SETTLES)
    assert run_script(run) == 0, run.log
    result = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    summary = read_summary(result.write_summary(tmp_path / "s.json"), tmp_path)
    convergence = summary["convergence"]
    assert (convergence["verdict"], convergence["stop_reason"]) == (
        "not_converged",
        "pass_limit_reached",
    )
    assert convergence["passes_allowed"] == len(convergence["passes"]) == 6
    assert convergence["converged_at_pass"] is None
    assert summary["physics"]["capacitance_farad"]


def _lists(matrix) -> list[list[float]]:
    return [list(row) for row in matrix]
