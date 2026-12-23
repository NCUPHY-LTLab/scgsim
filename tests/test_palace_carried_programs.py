"""``scripts/carried_programs.json`` holds the SHA-256 of each program a run folder carries.

``scripts/check_release.py`` compares it with the one of the branch a change goes into, and asks for the name of each
changed program in CHANGELOG.md.  A program also carries the text of the contracts it imports, so a change in
``src/scgsim/contracts`` can change it too.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scgsim.contracts.palace_run_folder import (
    CONVERGENCE_RUNNER,
    NODE_CHECK_SCRIPT,
    RECORDER,
)
from scgsim.palace.run import convergence_runner, node_check, returned_receipt
from scgsim.palace.run.standalone_copy import standalone_text

RECORD = Path(__file__).parents[1] / "scripts/carried_programs.json"


def test_the_record_holds_the_programs_a_run_folder_gets():
    """Each program's text, as a handoff writes it into the run folder."""
    written = {
        path: hashlib.sha256(standalone_text(module).encode()).hexdigest()
        for path, module in (
            (NODE_CHECK_SCRIPT, node_check),
            (RECORDER, returned_receipt),
            (CONVERGENCE_RUNNER, convergence_runner),
        )
    }
    assert json.loads(RECORD.read_text("utf-8")) == written, (
        f"a program changed: write these SHA-256 into {RECORD.name}, and name the program in CHANGELOG.md"
    )
