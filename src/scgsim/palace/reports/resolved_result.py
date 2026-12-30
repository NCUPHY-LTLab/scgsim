"""The result a user holds after resolving a returned run: the checked run record with its notebook views.

``resolve_palace_result`` reads and checks the run folder with ``results.resolve`` and returns that record as a
``ResolvedPalaceResult``, whose methods are the views of this stage.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import cast

from scgsim.palace.reports.driven import DrivenPhysicsReport, DrivenTrustReport
from scgsim.palace.reports.plotting import ReportTheme
from scgsim.palace.reports.reports import (
    show_all_results,
    show_physics_quantities,
    show_run_trustworthiness,
    show_simulation_benchmark,
)
from scgsim.palace.reports.trust import PalaceTrustReport
from scgsim.palace.reports.views import (
    PhysicsQuantitiesReport,
    SimulationBenchmarkReport,
)
from scgsim.palace.result_summary.write import write_resolved_summary
from scgsim.palace.results.driven import driven_result
from scgsim.palace.results.driven_records import PalaceDrivenResult
from scgsim.palace.results.eigenmode_fields import EigenmodeFieldSet, eigenmode_fields
from scgsim.palace.results.electrostatic import electrostatic_result
from scgsim.palace.results.electrostatic_fields import (
    ElectrostaticFieldBasis,
    electrostatic_field_basis,
)
from scgsim.palace.results.electrostatic_records import PalaceElectrostaticResult
from scgsim.palace.results.epr import epr_result
from scgsim.palace.results.epr_records import PalaceEprResult
from scgsim.palace.results.folder_at_rest import folder_at_rest
from scgsim.palace.results.resolve import read_resolved_run
from scgsim.palace.results.resolved_records import ResolvedRunData
from scgsim.semantics.surface_correction import SurfaceEprCorrection


def resolve_palace_result(
    run_dir: str | Path, *, expected_handoff_id: str
) -> ResolvedPalaceResult:
    """Validate and resolve a completed Palace manual-handoff run folder."""
    root = Path(run_dir).expanduser().resolve()
    with folder_at_rest(root):
        run = read_resolved_run(root, expected_handoff_id=expected_handoff_id)
    return ResolvedPalaceResult(
        **{field.name: getattr(run, field.name) for field in fields(run)}
    )


@dataclass(frozen=True)
class ResolvedPalaceResult(ResolvedRunData):
    """One checked Palace run folder, with the result it yields and the views a notebook shows of it.

    An Electrostatic run yields ``electrostatic_result()``, an Eigenmode run ``epr_result()``, a Driven run
    ``driven_result()``.  The views show every problem: a Driven run's are a ``DrivenTrustReport`` and a
    ``DrivenPhysicsReport``, with the shared benchmark.
    """

    def electrostatic_result(
        self,
        *,
        palace_iteration: int | None = None,
        surface_correction: SurfaceEprCorrection | None = None,
    ) -> PalaceElectrostaticResult:
        """Detach an Electrostatic run's Maxwell capacitance matrix in farads, over its terminals by name.

        ``electrostatic_result().capacitance["pad", "pad"]`` is C[pad][pad]; ``terminals`` are in Palace's order
        and ``reference`` is what is held at 0 V.  The values are the run's result; ``palace_iteration=N``
        reads adaptive pass N instead.  A Surface-EPR edge correction record set on the plan
        (``GeometryPlan.set_surface_epr_correction``) is sealed in the run folder and applied to the run's
        surface units, beside the solved values; ``surface_correction=read_surface_epr_correction(path)``
        applies the record given instead (``es.surface_correction.origin`` says which).
        """
        return electrostatic_result(
            self,
            palace_iteration=palace_iteration,
            surface_correction=surface_correction,
        )

    def electrostatic_field_basis(
        self, *, palace_iteration: int | None = None
    ) -> ElectrostaticFieldBasis:
        """The saved field of each terminal of an Electrostatic run, per volt, from where its matrix is read.

        ``basis.field({"a": 1.0, "b": -1.0})`` is the field of those terminal voltages on Palace's grid, and
        ``field(...).energy_j()`` its energy; ``gram_f()`` is ∫ ε Eᵢ · Eⱼ per volt, which compares with the
        capacitance matrix.  ``field_status`` says ``"available"`` or why the run has no basis, such as a run
        saved with ``save_fields=0``.  ``palace_iteration=N`` reads adaptive pass N, as ``electrostatic_result``.
        """
        return electrostatic_field_basis(self, palace_iteration=palace_iteration)

    def eigenmode_fields(
        self, *, palace_iteration: int | None = None
    ) -> EigenmodeFieldSet:
        """The saved field of each saved mode of an Eigenmode run, from where its ``eig.csv`` is read.

        ``fields.field(1)`` is mode 1's complex electric field on Palace's grid, at Palace's amplitude and phase;
        ``compare_fields`` aligns it with another field.  ``palace_electric_energy_j[m]`` is Palace's ``E_elec``
        of mode m, the time average from Palace 0.20.0 on: half of ``field(m).energy_j()``.  ``field_status`` says ``"available"`` or why
        the run has none, such as a run saved with ``save=0``.  ``palace_iteration=N`` reads adaptive pass N.
        """
        return eigenmode_fields(self, palace_iteration=palace_iteration)

    def epr_result(self, *, palace_iteration: int | None = None) -> PalaceEprResult:
        """Detach an Eigenmode run's values by mode: frequency, Q and energy participations, with provenance.

        ``epr_result().rows[0]["frequency_hz"]`` and ``["q"]`` are mode 1's frequency and Q; each row's
        ``surface``, ``bulk``, ``junction`` and ``external`` items carry their index-map names.  It reads the
        pass the run stopped at; ``palace_iteration=N`` reads adaptive pass N.
        """
        return epr_result(self, palace_iteration=palace_iteration)

    def driven_result(self) -> PalaceDrivenResult:
        """Detach a Driven run's S-parameters, in the plan's port order, with its Surface EPR and adaptive sampling.

        ``driven_result().s(2, 1)`` is S21 at every swept frequency; ``write_touchstone(path)`` writes the
        ``.s<N>p`` file.  An adaptive sweep whose log says it reached its maximum number of samples is refused.
        """
        return driven_result(self)

    def write_summary(self, path: str | Path, *, max_bytes: int | None = None) -> Path:
        """Write the run's results as one JSON file that a program without SCGSim can read; return its path.

        The file's format is ``scgsim.palace.result-summary.v2``: where the run came from, whether it converged,
        its results in SI units and what it cost, with the numbers of ``electrostatic_result()``,
        ``epr_result()`` or ``driven_result()`` digit for digit.  The run folder is read again, as
        ``resolve_palace_result`` reads it, and must still hold this run.  A file that is there is not replaced.
        ``max_bytes``, a whole number above 0, is the most the file may have: a larger summary is refused with its
        size and nothing is written.  The file is complete when the call returns; on a file system without hard links,
        a program that watches the folder can see it before that.  ``write_result_summary`` writes the summary of a
        run that failed.

        Raises:
            FileExistsError: ``path`` is there already.
            FileNotFoundError: the folder ``path`` goes in, or a returned file of the run, is not there.
            ValueError: the summary is larger than ``max_bytes``, a file of the run changed since it ended or while
                it was read, or the folder holds another run by now.
        """
        return write_resolved_summary(self, path, max_bytes=max_bytes)

    def show_run_trustworthiness(
        self, *, theme: str = "light", show_details: bool = False
    ) -> PalaceTrustReport | DrivenTrustReport:
        """Build the identity and convergence view using the original artifact-validation order."""
        return show_run_trustworthiness(
            self,
            theme=cast(ReportTheme, theme),
            show_details=show_details,
        )

    def show_all_results(
        self,
        *,
        theme: str = "light",
        ranking_limit: int | None = 20,
        show_details: bool = False,
    ) -> None:
        """Display the trust, physics and benchmark views, in the order a reader asks about a run."""
        show_all_results(
            self,
            theme=cast(ReportTheme, theme),
            ranking_limit=ranking_limit,
            show_details=show_details,
        )

    def show_physics_quantities(
        self, *, theme: str = "light", ranking_limit: int | None = 20
    ) -> PhysicsQuantitiesReport | DrivenPhysicsReport:
        """Build the selected physics view from this sealed run without recomputing solver data.

        ``ranking_limit`` caps the surfaces ranked for each mode or excitation; a Driven run's view ranks none.
        """
        return show_physics_quantities(
            self, theme=cast(ReportTheme, theme), ranking_limit=ranking_limit
        )

    def show_simulation_benchmark(
        self,
        *,
        theme: str = "light",
        show_details: bool = False,
    ) -> SimulationBenchmarkReport:
        """Project recorded run cost and timing while retaining complete benchmark metadata."""
        return show_simulation_benchmark(
            self, theme=cast(ReportTheme, theme), show_details=show_details
        )
