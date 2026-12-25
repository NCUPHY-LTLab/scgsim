"""Read the Surface-EPR correction record a run folder holds, sealed with the plan the run was prepared with.

An Electrostatic config writes it (``SURFACE_EPR_CORRECTION``) when its plan has a record, and the handoff hashes it
with the other inputs it seals (``SEALED_WHEN_PRESENT``), so the receipt binds it.  ``sealed_correction`` reads it
only as the handoff sealed it.  A run folder without the file, whose handoff seals none, has no sealed record, as
every run prepared before SCGSim sealed one: it reads as None, and the run reads as it did.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from scgsim.contracts.palace_run_folder import (
    HANDOFF_METADATA,
    SURFACE_EPR_CORRECTION,
)
from scgsim.palace.results.resolved_records import ResolvedRunData
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared
from scgsim.semantics.surface_correction_seal import SealedSurfaceCorrection


def sealed_correction(run: ResolvedRunData) -> SealedSurfaceCorrection | None:
    """The correction record sealed in the run folder of ``run``, or None when it holds none.

    Raises:
        ValueError: the file is present but the handoff did not seal it, the handoff seals one the folder
            lacks, it changed since, or it is not a sealed correction record.
    """
    path = run.run_dir / SURFACE_EPR_CORRECTION
    sealed = _sealed_entry(run.provenance.handoff_metadata)
    if sealed is None and not path.is_file():
        return None
    subject = Declared(
        f"{SURFACE_EPR_CORRECTION} in {run.run_dir}", RETURNED_RUN_FOLDER
    )
    if sealed is None:
        raise ValueError(
            subject.refusal(
                f"is not among the inputs {HANDOFF_METADATA} sealed, so it is not the record this run was handed "
                "off with"
            )
        )
    if not path.is_file():
        raise ValueError(
            subject.refusal(f"is missing, and {HANDOFF_METADATA} sealed it")
        )
    # Read once, so that what is applied is what was compared: the folder may be copied over meanwhile.
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sealed.get("sha256"):
        raise ValueError(
            subject.refusal(
                f"changed after the handoff: its SHA-256 is not the one {HANDOFF_METADATA} sealed"
            )
        )
    return SealedSurfaceCorrection.from_payload(json.loads(data))


def _sealed_entry(handoff: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The handoff's hash record of the sealed correction, None when it sealed none."""
    hashes = handoff.get("hashes")
    return next(
        (
            entry
            for entry in (hashes if isinstance(hashes, list) else ())
            if isinstance(entry, Mapping)
            and entry.get("path") == SURFACE_EPR_CORRECTION
        ),
        None,
    )
