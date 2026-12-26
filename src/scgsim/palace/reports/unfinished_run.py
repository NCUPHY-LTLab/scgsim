"""The passes a user holds of a run that did not complete: ended at its time limit, cancelled or failed.

``read_unfinished_run`` checks the folder as ``resolve_palace_result`` checks a completed run's, and refuses a
completed run, as that one refuses this.  So no value of an unfinished run is taken for the run's result: the caller
names the pass each time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from scgsim.contracts.palace_run_folder import RETURNED_RECEIPT
from scgsim.palace.results.driven import driven_result
from scgsim.palace.results.driven_records import PalaceDrivenResult
from scgsim.palace.results.electrostatic import electrostatic_result
from scgsim.palace.results.electrostatic_records import PalaceElectrostaticResult
from scgsim.palace.results.epr import epr_result
from scgsim.palace.results.epr_records import PalaceEprResult
from scgsim.palace.results.finished_passes import FinishedPass, read_finished_passes
from scgsim.palace.results.folder_at_rest import folder_at_rest
from scgsim.palace.results.inspection_records import FailureCategory
from scgsim.palace.results.resolved_records import ResolvedRunData
from scgsim.palace.results.unfinished_run import read_returned_run
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared
from scgsim.semantics.surface_correction import SurfaceEprCorrection

_WHERE_CALL = "the call to read_unfinished_run"


def read_unfinished_run(
    run_dir: str | Path, *, expected_handoff_id: str
) -> UnfinishedPalaceRun:
    """Read the passes that a Palace run finished before it ended at its time limit, was cancelled or failed.

    ``run.finished_passes`` are their numbers, 1 the solve on the prepared mesh, and
    ``run.electrostatic_result(palace_iteration=4)`` the values of pass 4.  ``run.stopped_by`` says why the run
    ended.  A pass that was being solved then is not among them.  A finished pass has all its tables; the S-parameters
    of an adaptive Driven sweep that did not converge are refused all the same (``driven_result``).  Without
    refinement there is one solve, so a run that was ended during it has no finished pass.

    Every file is compared with its SHA-256 in the returned receipt, and the log up to the length it had then.  Palace
    can still write for a moment after the receipt of a run that was told to end.  Of such a run the solve at the top
    level of ``results/palace`` is left out when one of its files changed since; a pass that was there is read in
    ``iteration<k>/`` when Palace has moved all its files there unchanged; and the ``palace.json`` of an
    ``iteration<k>/`` may have been completed, when the receipt has the beginning of it only
    (``docs/reference/specs/execution-profiles.qmd``).  The values of a pass are read from the folder when they are
    asked for, so it has to stay where it is.  A run that was killed before its script could write the receipt has
    nothing to compare with: ``inspect_run_trustworthiness`` shows what its folder holds.

    Raises:
        FileNotFoundError: a file the handoff or the receipt records is missing, or there is no receipt.
        ValueError: the run completed, which ``resolve_palace_result`` reads; the folder is of another handoff; a
            file changed since the run ended, but for those, or while it was read; or an input changed while the run
            ran.
    """
    root = Path(run_dir).expanduser().resolve()
    with folder_at_rest(root):
        run = read_returned_run(
            root, expected_handoff_id=expected_handoff_id, where=_WHERE_CALL
        )
        if isinstance(run, ResolvedRunData):
            raise ValueError(
                Declared(f"run folder {root}", RETURNED_RUN_FOLDER).refusal(
                    "is of a run that completed: read its result with resolve_palace_result"
                )
            )
        if run.failure is None:
            raise FileNotFoundError(
                Declared(
                    f"returned file {RETURNED_RECEIPT}", RETURNED_RUN_FOLDER
                ).refusal(
                    "is missing: the run was not started, has not ended, or was killed before its script could write "
                    "it. Without it nothing says that the files are the ones the run wrote; "
                    "inspect_run_trustworthiness shows what the folder holds"
                )
            )
        return UnfinishedPalaceRun(
            root, run.failure.category, read_finished_passes(run)
        )


@dataclass(frozen=True)
class UnfinishedPalaceRun:
    """A run that did not complete, with the values of each pass it finished.

    An Electrostatic run has ``electrostatic_result``, an Eigenmode run ``epr_result``, a Driven run
    ``driven_result``; each needs the pass to read, ``palace_iteration=N``, one of ``finished_passes``.  The pass is
    read from the run folder at that moment, and its files are compared with the receipt again.
    ``stopped_by`` is why the run ended: ``"time_limit"`` for a Slurm job that reached it, ``"cancelled"`` for a
    run that was told to end before that, and otherwise what failed, such as ``"out_of_memory"``.  It is ``"unknown"``
    for a Slurm job that was told to end when its log does not say by what.
    """

    run_dir: Path
    stopped_by: FailureCategory
    _passes: tuple[FinishedPass, ...] = field(repr=False)

    @property
    def finished_passes(self) -> tuple[int, ...]:
        """The numbers of the passes the run finished, in order; 1 is the solve on the prepared mesh."""
        return tuple(item.number for item in self._passes)

    def electrostatic_result(
        self,
        *,
        palace_iteration: int,
        surface_correction: SurfaceEprCorrection | None = None,
    ) -> PalaceElectrostaticResult:
        """The capacitance matrices of finished pass ``palace_iteration``, as ``resolve_palace_result`` gives a run's."""
        item = self._finished(palace_iteration, "electrostatic_result")
        with folder_at_rest(self.run_dir):
            return electrostatic_result(
                item.read(),
                palace_iteration=_iteration(item),
                surface_correction=surface_correction,
            )

    def epr_result(self, *, palace_iteration: int) -> PalaceEprResult:
        """The modes of finished pass ``palace_iteration``, with their frequencies, Q and participations."""
        item = self._finished(palace_iteration, "epr_result")
        with folder_at_rest(self.run_dir):
            return epr_result(item.read(), palace_iteration=_iteration(item))

    def driven_result(self, *, palace_iteration: int) -> PalaceDrivenResult:
        """The S-parameters of finished pass ``palace_iteration`` over the whole sweep.

        Raises:
            ValueError: the pass is not finished, its adaptive sweep reached its maximum number of samples before it
                converged, or the run's log does not say how the sweep ended.
        """
        item = self._finished(palace_iteration, "driven_result")
        with folder_at_rest(self.run_dir):
            return driven_result(item.read())

    def _finished(self, number: int, call: str) -> FinishedPass:
        """The finished pass ``number``, which ``call`` asks for."""
        for item in self._passes:
            if type(number) is int and item.number == number:
                return item
        raise ValueError(
            Declared(f"palace_iteration={number!r}", f"the call to {call}").refusal(
                f"is not a pass this run finished: it finished {list(self.finished_passes) or 'none'}"
            )
        )


def _iteration(item: FinishedPass) -> int | None:
    """What a result reader is told: the pass in its own folder, or None for the solve at the top level."""
    return None if item.at_top_level else item.number


__all__ = ["UnfinishedPalaceRun", "read_unfinished_run"]
