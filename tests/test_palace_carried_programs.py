"""``scripts/carried_programs.json`` holds the SHA-256 of each program a run folder carries.

``scripts/check_release.py`` compares it with the one of the branch a change goes into, and asks for the name of each
changed program in CHANGELOG.md.  A program also carries the text of the contracts it imports, so a change in
``src/scgsim/contracts`` can change it too.
"""

from __future__ import annotations

import json
from pathlib import Path

from palace_stop_support import prepared_run

from scgsim.contracts.palace_run_folder import sha256

RECORD = Path(__file__).parents[1] / "scripts/carried_programs.json"


def test_the_record_holds_the_programs_a_run_folder_gets(tmp_path):
    """A run with a declared convergence and the node check carries every program there is."""
    folder = prepared_run(
        tmp_path, profile="slurm-single-node", declare=True, node_check=True
    ).root
    written = {
        path.relative_to(folder).as_posix(): sha256(path)
        for path in folder.rglob("*.py")
    }
    assert json.loads(RECORD.read_text("utf-8")) == written, (
        f"a program changed: write these SHA-256 into {RECORD.name}, and name the program in CHANGELOG.md"
    )
