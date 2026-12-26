"""Accepted Palace report-family and notebook display contract."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from scgsim.contracts.palace_convergence import ConvergenceCheck
from scgsim.palace import (
    PalaceResultSelection,
    PalaceTrustReport,
    PhysicsQuantitiesReport,
    ResolvedPalaceResult,
    inspect_run_trustworthiness,
)
from scgsim.palace.reports.surface_figures import surface_ranking_figure
from scgsim.palace.results.inspection_records import (
    AmrPassSnapshot,
    SurfaceEprRecord,
    SurfaceEprSeriesSnapshot,
)
from scgsim.palace.results.surface_readers import SurfaceBinding, SurfaceEprReader
from scgsim.palace.run.returned_receipt import iteration_output_paths


class _Html:
    def __init__(self, data: str) -> None:
        self.data = data


@contextmanager
def _captured_notebook_display():
    displayed: list[object] = []
    package = types.ModuleType("IPython")
    module = types.ModuleType("IPython.display")
    module.HTML = _Html
    module.display = displayed.append
    package.display = module
    with patch.dict(
        sys.modules,
        {"IPython": package, "IPython.display": module},
    ):
        yield displayed


def _surface_snapshot(pass_index: int, source: str) -> SurfaceEprSeriesSnapshot:
    record = SurfaceEprRecord(
        index=1,
        interface_type="MA",
        name="SURFACE_1",
        rows=("ROW_1",),
        face_kinds=("interface",),
        sidewall_edge=None,
        entities=("ENTITY_1",),
        nets=("GROUND",),
        attributes=(7,),
        lineage={"f:1": {"ENTITY_1": 1.0}},
        participation=0.25 + 0.01 * pass_index,
        quality_factor=math.inf,
        loss_tangent=0.0,
    )
    return SurfaceEprSeriesSnapshot(
        pass_index=pass_index,
        source=source,
        series_index=1,
        series_kind="mode",
        records=(record,),
        quality_factor_total=None,
        t1_seconds=None,
        loss_status="unavailable_nonfinite",
    )


def _trust_report(
    *, completeness: str = "complete", latest_source: str = "final"
) -> PalaceTrustReport:
    sources = (
        ("iteration01", "final") if completeness == "complete" else ("iteration01",)
    )
    passes = tuple(
        AmrPassSnapshot(
            pass_index=index,
            source=source,
            path=Path(source),
            frequencies_ghz=(5.0,),
            eig_columns={"Re{f} (GHz)": (5.0,)},
            port_epr=None,
            capacitance_matrix_f=None,
            surface_epr=(_surface_snapshot(index, source),),
            error_indicators={"Norm": 0.1},
            error_norm=0.1,
            degrees_of_freedom=100,
            mesh_elements=50,
            elapsed_total_s=1.0 + index,
            peak_node_memory_mb=10.0,
            native_iteration=index + 1,
        )
        for index, source in enumerate(sources)
    )
    selection = PalaceResultSelection(
        final_snapshot_status="readable" if completeness == "complete" else "missing",
        selected_source=latest_source,
        selected_path=Path(latest_source),
        selected_pass_index=passes[-1].pass_index,
        reason=(
            "final_snapshot"
            if completeness == "complete"
            else "latest_complete_iteration_after_failed_attempt"
        ),
        integrity="receipt_bound"
        if completeness == "complete"
        else "observed_unsealed",
    )
    return PalaceTrustReport(
        run_dir=Path("run"),
        problem="Eigenmode",
        route="A",
        profile="ltlab-slurm",
        completeness=completeness,
        latest_source=latest_source,
        selection=selection,
        failure=None,
        identity={},
        passes=passes,
        amr_tolerance=0.02,
        amr_max_passes=1,
        durations={},
        cost={},
        provenance={},
        convergence=ConvergenceCheck.not_declared(),
    )


def _file_record(root: Path, relative: str) -> dict[str, object]:
    path = root / relative
    if not path.is_file():
        return {"path": relative, "bytes": None, "sha256": None, "present": False}
    return {
        "path": relative,
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "present": True,
    }


def _failed_eigenmode_run(  # noqa: PLR0913 -- one run folder, each switch independent
    root: Path,
    *,
    solver_exit_code: int = 137,
    log_text: str = "solver killed\n",
    include_iteration: bool = True,
    conflicting_final_problem_size: bool = False,
    job_id: str | None = None,
) -> tuple[str, dict[str, object]]:
    metadata = root / "metadata"
    results = root / "results" / "palace"
    logs = root / "logs"
    metadata.mkdir(parents=True)
    results.mkdir(parents=True)
    logs.mkdir()
    (root / "config.json").write_text("{}", encoding="utf-8")
    # As Palace 0.18.1 leaves a run killed during the solve after pass 7: iteration07 holds pass 7, and the
    # top level is that solve under way (eig.csv with its header only), or, when it was killed before the
    # solve wrote anything, links into iteration07 beside a palace.json that already counts the next mesh.
    if not conflicting_final_problem_size:
        (results / "eig.csv").write_text("m,Re{f} (GHz)\n", encoding="utf-8")
    (logs / "palace-1.log").write_text(log_text, encoding="utf-8")
    if include_iteration:
        iteration = results / "iteration07"
        iteration.mkdir()
        (iteration / "eig.csv").write_text(
            "m,Re{f} (GHz)\n1,5.0\n",
            encoding="utf-8",
        )
        (iteration / "palace.json").write_text(
            json.dumps(
                {
                    "Problem": {
                        "DegreesOfFreedom": 100,
                        "MeshElements": 50,
                        "Iteration": 7,
                    },
                    "ElapsedTime": {"Durations": {"Total": 10.0}},
                }
            )
            + "\n",
            encoding="utf-8",
        )
    if conflicting_final_problem_size:
        os.symlink("iteration07/eig.csv", results / "eig.csv")
        (results / "palace.json").write_text(
            json.dumps(
                {
                    "Problem": {
                        "DegreesOfFreedom": 200,
                        "MeshElements": 100,
                        "Iteration": 7,
                    },
                    "ElapsedTime": {"Durations": {"Total": 10.0}},
                }
            )
            + "\n",
            encoding="utf-8",
        )

    handoff_id = "generic-handoff-id"
    input_hashes = [_file_record(root, "config.json")]
    (metadata / "palace_handoff_metadata.json").write_text(
        json.dumps(
            {
                "problem": "Eigenmode",
                "route": "A",
                "profile": "direct-local",
                "handoff_id": handoff_id,
                "status": "prepared",
                "hashes": input_hashes,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    output_paths = [
        "results/palace/eig.csv",
        "results/palace/port-EPR.csv",
        "results/palace/port-I.csv",
        "results/palace/port-V.csv",
        "results/palace/domain-E.csv",
        "results/palace/surface-Q.csv",
        "results/palace/error-indicators.csv",
        "results/palace/palace.json",
        "logs/palace-1.log",
    ]
    if include_iteration:
        output_paths.append("results/palace/iteration07/eig.csv")
        output_paths.append("results/palace/iteration07/palace.json")
    output_files = [_file_record(root, relative) for relative in output_paths]
    receipt: dict[str, object] = {
        "schema": "palace-returned-run-receipt.v2",
        "schema_version": 2,
        "handoff_id": handoff_id,
        "route": "A",
        "problem": "Eigenmode",
        "status": "failed",
        "exit_code": solver_exit_code,
        "solver_exit_code": solver_exit_code,
        "tee_exit_code": 0,
        "ending": "solver_ended",
        "identity_verified": False,
        "input_hashes": input_hashes,
        "output_files": output_files,
        "log": _file_record(root, "logs/palace-1.log"),
        "convergence_decision": None,
    }
    if job_id is not None:
        receipt["job_identity"] = {"job_id": job_id, "job_name": "palace"}
    (metadata / "palace_returned_run_receipt.json").write_text(
        json.dumps(receipt) + "\n",
        encoding="utf-8",
    )
    return handoff_id, receipt


class PalaceReportUxTests(unittest.TestCase):
    """Palacereportuxtests."""

    def test_resolved_display_validates_artifacts_before_theme(self) -> None:
        """Missing handoff files retain precedence over an invalid display theme."""
        with tempfile.TemporaryDirectory() as raw, _captured_notebook_display():
            # These calls must fail before any resolved numerical data is accessed.
            result = object.__new__(ResolvedPalaceResult)
            object.__setattr__(result, "run_dir", Path(raw))
            for show in (
                result.show_run_trustworthiness,
                result.show_all_results,
                result.show_physics_quantities,
                result.show_simulation_benchmark,
            ):
                with self.subTest(method=show.__name__):
                    with self.assertRaises(FileNotFoundError):
                        show(theme="invalid")

    def test_resolved_all_results_loads_notebook_display_before_artifacts(self) -> None:
        """The all-results entry retains its optional notebook import order."""
        result = object.__new__(ResolvedPalaceResult)
        with patch.dict(sys.modules, {"IPython.display": None}):
            with self.assertRaises(ModuleNotFoundError):
                result.show_all_results(theme="invalid")

    def test_surface_ranking_reserves_one_row_per_two_line_label(self) -> None:
        """Surface ranking reserves one row per two line label."""
        records = tuple(
            SurfaceEprRecord(
                index=index,
                interface_type=("MA", "MS", "SA")[index % 3],
                name=f"SURFACE_{index}",
                rows=(f"ROW_{index}",),
                face_kinds=("interface",),
                sidewall_edge=None,
                entities=(f"ENTITY_{index}",),
                nets=("GROUND",),
                attributes=(index,),
                lineage={"f:1": {f"ENTITY_{index}": 1.0}},
                participation=1.0 / index,
                quality_factor=math.inf,
                loss_tangent=0.0,
            )
            for index in range(1, 21)
        )
        snapshot = SurfaceEprSeriesSnapshot(
            pass_index=6,
            source="iteration07",
            series_index=1,
            series_kind="mode",
            records=records,
            quality_factor_total=None,
            t1_seconds=None,
            loss_status="unavailable_nonfinite",
        )

        figure = surface_ranking_figure(snapshot, 20, "light")

        self.assertIsNotNone(figure)
        self.assertEqual(figure.layout.height, 1110)
        self.assertEqual(figure.layout.bargap, 0.38)

    def test_trust_and_physics_render_separate_families(self) -> None:
        """Trust and physics render separate families."""
        trust = _trust_report()
        total = object()
        percentage = object()
        ranking = object()
        trust_figures: list[object] = []
        with (
            patch.object(
                PalaceTrustReport,
                "_convergence_items",
                return_value=["numerical"],
            ),
            patch(
                "scgsim.palace.reports.trust.surface_kind_figures",
                return_value=[total],
            ),
            patch(
                "scgsim.palace.reports.trust.surface_percentage_figure",
                return_value=percentage,
            ),
            patch(
                "scgsim.palace.reports.views.surface_ranking_figure",
                side_effect=AssertionError("trust must not render physics ranking"),
            ),
            patch("scgsim.palace.reports.trust.show_figure", trust_figures.append),
            _captured_notebook_display(),
        ):
            trust._ipython_display_()
        self.assertEqual(trust_figures, [total, percentage])

        physics_figures: list[object] = []
        physics = trust.show_physics_quantities(ranking_limit=1)
        with (
            patch(
                "scgsim.palace.reports.trust.surface_kind_figures",
                side_effect=AssertionError("physics must not redraw convergence"),
            ),
            patch(
                "scgsim.palace.reports.trust.surface_percentage_figure",
                side_effect=AssertionError("physics must not redraw convergence"),
            ),
            patch(
                "scgsim.palace.reports.views.surface_ranking_figure",
                return_value=ranking,
            ),
            patch("scgsim.palace.reports.views.show_figure", physics_figures.append),
            _captured_notebook_display() as displayed,
        ):
            physics._ipython_display_()
        self.assertEqual(physics_figures, [ranking])
        html_output = "".join(
            item.data for item in displayed if isinstance(item, _Html)
        )
        self.assertIn("unavailable / non-finite", html_output)

    def test_failed_parent_keeps_last_complete_iteration_and_receipt(self) -> None:
        """Failed parent keeps last complete iteration and receipt."""
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            handoff_id, receipt = _failed_eigenmode_run(root)
            trust = inspect_run_trustworthiness(root)

        self.assertEqual(trust.completeness, "partial")
        self.assertEqual(trust.latest_source, "iteration07")
        self.assertEqual(trust.selection.final_snapshot_status, "unreadable")
        self.assertEqual(
            trust.selection.reason,
            "latest_complete_iteration_after_failed_attempt",
        )
        self.assertEqual(trust.selection.integrity, "receipt_bound")
        self.assertEqual(trust.selection.selected_pass_index, 6)
        self.assertEqual(
            trust.selection.selected_path,
            Path("results/palace/iteration07"),
        )
        self.assertFalse(trust.selection.selected_path.is_absolute())
        self.assertIsNotNone(trust.failure)
        self.assertEqual(trust.failure.category, "signal_killed")
        self.assertEqual(len(trust.passes), 1)
        self.assertEqual(trust.passes[0].source, "iteration07")
        self.assertEqual(trust.passes[0].path.name, "iteration07")
        self.assertEqual(trust.passes[0].frequencies_ghz, (5.0,))
        self.assertEqual(trust.identity["handoff_id"], handoff_id)
        self.assertEqual(trust.identity["receipt"], "failed, solver_ended / exit 137")
        self.assertEqual(trust.provenance["returned_receipt"], receipt)
        identity_html = trust.identity_html()
        self.assertIn("Run failed", identity_html)
        self.assertIn("Fallback result selected", identity_html)
        self.assertNotIn(str(root), identity_html)
        self.assertIsInstance(trust.show_run_trustworthiness(), PalaceTrustReport)
        self.assertIsInstance(trust.show_physics_quantities(), PhysicsQuantitiesReport)
        benchmark = trust.show_simulation_benchmark().data["performance_metadata"]
        self.assertEqual(benchmark["completeness"], "partial")
        self.assertEqual(benchmark["selection"]["selected_source"], "iteration07")
        self.assertEqual(
            benchmark["selection"]["selected_path"],
            "results/palace/iteration07",
        )
        self.assertNotIn(str(root), json.dumps(benchmark))
        self.assertEqual(benchmark["failure"]["category"], "signal_killed")
        benchmark_surface = trust.show_simulation_benchmark().data
        self.assertEqual(
            benchmark_surface["selected_snapshot"]["source"], "iteration07"
        )
        self.assertIn("attempted_run", benchmark_surface)

    def test_equal_final_physics_with_conflicting_cost_uses_atomic_iteration(
        self,
    ) -> None:
        """Equal final physics with conflicting cost uses atomic iteration."""
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _failed_eigenmode_run(
                root,
                conflicting_final_problem_size=True,
            )
            trust = inspect_run_trustworthiness(root)

        self.assertEqual(trust.selection.final_snapshot_status, "unreadable")
        self.assertEqual(trust.selection.selected_source, "iteration07")
        self.assertEqual(trust.selection.integrity, "receipt_bound")
        self.assertEqual(trust.cost["problem_degrees_of_freedom"], 100)
        self.assertEqual(trust.cost["mesh_elements"], 50)

    def test_hash_verified_slurm_oom_is_classified(self) -> None:
        """Hash verified slurm oom is classified."""
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _failed_eigenmode_run(
                root,
                log_text=(
                    "slurmstepd: error: Detected 1 oom_kill event in StepId=1.0\n"
                ),
                job_id="1",
            )
            trust = inspect_run_trustworthiness(root)

        self.assertIsNotNone(trust.failure)
        self.assertEqual(trust.failure.category, "out_of_memory")
        self.assertEqual(trust.failure.evidence[-1]["marker"], "slurm_out_of_memory")

    def test_another_job_s_oom_is_not_the_cause(self) -> None:
        """A run outside Slurm, or one whose receipt names no job, is not out of memory when some job is."""
        for job_id in ("manual", "10", None):
            with self.subTest(job_id=job_id), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                _failed_eigenmode_run(
                    root,
                    log_text=(
                        "slurmstepd: error: Detected 1 oom_kill event in StepId=1.0\n"
                    ),
                    job_id=job_id,
                )
                trust = inspect_run_trustworthiness(root)
                self.assertEqual(trust.failure.category, "signal_killed")

    def test_non_oom_solver_failure_uses_the_same_fallback(self) -> None:
        """Non oom solver failure uses the same fallback."""
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _failed_eigenmode_run(root, solver_exit_code=2)
            trust = inspect_run_trustworthiness(root)

        self.assertEqual(trust.selection.selected_source, "iteration07")
        self.assertIsNotNone(trust.failure)
        self.assertEqual(trust.failure.category, "solver_error")

    def test_no_complete_iteration_keeps_reports_available(self) -> None:
        """No complete iteration keeps reports available."""
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _failed_eigenmode_run(root, include_iteration=False)
            trust = inspect_run_trustworthiness(root)

        self.assertEqual(trust.selection.reason, "no_complete_snapshot")
        self.assertEqual(trust.selection.integrity, "unavailable")
        self.assertEqual(trust.latest_source, "none")
        self.assertEqual(trust.show_physics_quantities().snapshots, ())
        with _captured_notebook_display() as displayed:
            self.assertIsNone(trust.show_all_results())
        self.assertEqual(len(displayed), 3)

    def test_sealed_iteration_is_receipt_bound_and_tamper_fails(self) -> None:
        """Sealed iteration is receipt bound and tamper fails."""
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _failed_eigenmode_run(root)
            trust = inspect_run_trustworthiness(root)
            self.assertEqual(trust.selection.integrity, "receipt_bound")

            (root / "results/palace/iteration07/eig.csv").write_text(
                "m,Re{f} (GHz)\n1,6.0\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "output hash: mismatch"):
                inspect_run_trustworthiness(root)

    def test_recorder_collects_report_relevant_iteration_files(self) -> None:
        """Recorder collects report relevant iteration files."""
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            iteration = root / "results/palace/iteration07"
            iteration.mkdir(parents=True)
            (iteration / "eig.csv").write_text("m,Re{f} (GHz)\n1,5\n")
            (iteration / "surface-Q.csv").write_text("m,p_surf[1]\n1,0.1\n")
            (iteration / "ignored.txt").write_text("ignored\n")

            config = {"Boundaries": {"Postprocessing": {"Dielectric": [{"Index": 1}]}}}
            paths = iteration_output_paths(root, "Eigenmode", config=config)

        self.assertEqual(
            paths,
            [
                "results/palace/iteration07/eig.csv",
                "results/palace/iteration07/surface-Q.csv",
            ],
        )

    def test_zero_loss_tangent_keeps_participation_and_marks_loss_unavailable(
        self,
    ) -> None:
        """Zero loss tangent keeps participation and marks loss unavailable."""
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "surface-Q.csv"
            path.write_text(
                "m,p_surf[1],Q_surf[1]\n1,0.25,+inf\n",
                encoding="utf-8",
            )
            snapshots = SurfaceEprReader(
                path,
                problem="Eigenmode",
                pass_index=0,
                source="iteration01",
                frequencies_ghz=(5.0,),
                expected_rows=1,
                bindings=(
                    SurfaceBinding(
                        index=1,
                        interface_type="MA",
                        name="SURFACE_1",
                        rows=("ROW_1",),
                        face_kinds=("interface",),
                        sidewall_edge=None,
                        entities=("ENTITY_1",),
                        nets=("GROUND",),
                        attributes=(7,),
                        lineage={"f:1": {"ENTITY_1": 1.0}},
                        loss_tangent=0.0,
                    ),
                ),
                surface_count=1,
            ).read()

        self.assertIsNotNone(snapshots)
        snapshot = snapshots[0]
        self.assertEqual(snapshot.records[0].participation, 0.25)
        self.assertTrue(math.isinf(snapshot.records[0].quality_factor))
        self.assertEqual(snapshot.loss_status, "unavailable_nonfinite")
        self.assertIsNone(snapshot.quality_factor_total)
        self.assertIsNone(snapshot.t1_seconds)


if __name__ == "__main__":
    unittest.main()
