"""The programs a run folder carries are the recorded ones, and CHANGELOG.md names each one that changed.

A platform that runs these programs on other computers may admit only the ones whose SHA-256 it knows, so a release
that changes one has to say so.  Each program also carries the text of the contracts it imports, so a change in
``src/scgsim/contracts`` can change it too.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from scgsim.palace.run import convergence_runner, node_check, returned_receipt
from scgsim.palace.run.standalone_copy import standalone_text

FIRST_RECORDED = "4.3.0"
"""The release this record starts with; its section of CHANGELOG.md does not name the programs."""

PROGRAMS = {
    "metadata/node_check.py": (
        node_check,
        {"4.3.0": "403bbaa9a0fe4649908b5dafba935ab10f0ea6c0d91566b17143fc59af0c6188"},
    ),
    "metadata/record_palace_return.py": (
        returned_receipt,
        {"4.3.0": "8a857d21aea9f844211ddbbad08339d3b785175196d184b3f2af90225b09e320"},
    ),
    "metadata/run_palace_until_converged.py": (
        convergence_runner,
        {"4.3.0": "8b5471bb6d48f787b88097400f298d8722a5188f386f237249bbe948208304e3"},
    ),
}
"""Each program with its SHA-256 since the release that changed it, the newest last."""


@pytest.mark.parametrize("program", PROGRAMS)
def test_a_changed_program_is_recorded_with_its_release(program):
    """The program SCGSim writes now is the last one recorded."""
    module, recorded = PROGRAMS[program]
    written = hashlib.sha256(standalone_text(module).encode()).hexdigest()
    assert written == list(recorded.values())[-1], (
        f"{program} changed: name it in this release's section of CHANGELOG.md, "
        f"and add the version with {written!r} to PROGRAMS"
    )


@pytest.mark.parametrize("program", PROGRAMS)
def test_the_changelog_names_every_changed_program(program):
    """The section of each release that changed a program has the program's path."""
    changelog = Path(__file__).parents[1].joinpath("CHANGELOG.md").read_text("utf-8")
    sections = dict(re.findall(r"(?ms)^## (\S+)\n(.*?)(?=^## |\Z)", changelog))
    for version in PROGRAMS[program][1]:
        if version != FIRST_RECORDED:
            assert program in sections.get(version, ""), (
                f"CHANGELOG.md {version} does not name {program}"
            )
