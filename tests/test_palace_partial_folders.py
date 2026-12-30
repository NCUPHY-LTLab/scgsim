"""``inspect_run_trustworthiness`` on a folder of which one file is not there: it reports the passes that are.

Each file of a complete folder is left out in turn.  Three refusals are meant: a folder without its handoff metadata
says of no run what it is, a convergence plan that the handoff sealed cannot be guessed, and where the receipt is
there, every file it records has to be.  And a file that is there has to be the one the run was handed off with.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from palace_returned_folders_support import (
    brought_back,
    returned_driven,
    returned_eigenmode,
    returned_electrostatic,
)
from test_palace_open_element import VALUE

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    CONVERGENCE_PLAN,
    HANDOFF_METADATA,
    MESH_INPUTS,
    MESH_MANIFEST,
    OUTPUT_DIR,
    RETURNED_RECEIPT,
    read_json,
)
from scgsim.palace import inspect_run_trustworthiness

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)

RUNS = {
    "Eigenmode, open element, A": lambda to: returned_eigenmode(
        to, VALUE, None, VALUE, route="A"
    ),
    "Eigenmode, open element, B": lambda to: returned_eigenmode(to, VALUE, None, VALUE),
    "Eigenmode, A": lambda to: returned_eigenmode(to, VALUE, VALUE, route="A"),
    "Eigenmode, B": lambda to: returned_eigenmode(to, VALUE, VALUE),
    "Eigenmode, from a package": lambda to: returned_eigenmode(to, VALUE, package=True),
    "Electrostatic, A": lambda to: returned_electrostatic(to, route="A"),
    "Driven, A": lambda to: returned_driven(to, route="A"),
}
NEEDED = {HANDOFF_METADATA, CONVERGENCE_PLAN}
"""What a folder cannot be read without: the plan only when the handoff sealed one."""


@pytest.fixture(scope="module", params=RUNS)
def root(request, tmp_path_factory) -> Path:
    """The complete folder of each run."""
    return RUNS[request.param](tmp_path_factory.mktemp("run")).root


def passes(folder: Path) -> list[int]:
    """The passes the report of ``folder`` shows; of a Driven run it only says how many there are."""
    report = inspect_run_trustworthiness(folder)
    if report.problem == "Driven":
        return list(range(1, report.passes_recorded + 1))
    return [item.pass_index + 1 for item in report.passes]


def files_of(root: Path) -> list[str]:
    """Every file of the run folder ``root`` but its receipt."""
    paths = [path.relative_to(root) for path in root.rglob("*") if path.is_file()]
    return sorted({path.as_posix() for path in paths} - {RETURNED_RECEIPT})


def test_a_folder_without_its_receipt_is_read_whatever_else_is_not_there(
    root, tmp_path
):
    """A record that is not there costs no pass; a file of a pass costs at most that pass."""
    assert passes(root) == [1, 2, 3]
    absences = [(), (MESH_MANIFEST, CONFIG), *((path,) for path in files_of(root))]
    for k, without in enumerate(absences):
        folder = brought_back(
            root, tmp_path / str(k), without=(RETURNED_RECEIPT, *without)
        )
        if NEEDED & set(without):
            with pytest.raises(FileNotFoundError, match=without[0]):
                passes(folder)
        elif any(path.startswith(OUTPUT_DIR) for path in without):
            assert len(passes(folder)) >= 2, without
        else:
            assert passes(folder) == [1, 2, 3], without


def test_a_file_the_receipt_records_has_to_be_there(root, tmp_path):
    """The refusal names it and where it is recorded; any other absence costs nothing."""
    receipt = read_json(root / RETURNED_RECEIPT)
    recorded = {
        item["path"]
        for item in (*receipt["input_hashes"], *receipt["output_files"])
        if item.get("present", True)
    } | {receipt["log"]["path"]}
    for k, path in enumerate(files_of(root)):
        folder = brought_back(root, tmp_path / str(k), without=(path,))
        if path in recorded:
            with pytest.raises(FileNotFoundError, match=rf"{path}: is missing, and "):
                passes(folder)
        elif path == HANDOFF_METADATA:
            with pytest.raises(FileNotFoundError, match=path):
                passes(folder)
        else:
            assert passes(folder) == [1, 2, 3], path


def test_an_input_that_is_there_has_to_be_the_one_of_the_run(root, tmp_path):
    """One byte more is another file, though it says the same.  The mesh is compared only where a receipt is."""
    sealed = [item["path"] for item in read_json(root / HANDOFF_METADATA)["hashes"]]
    for k, path in enumerate(sealed):
        folder = brought_back(root, tmp_path / str(k), without=())
        with (folder / path).open("ab") as file:
            file.write(b"\n")
        another = f"{path} in .* is not the one this run was handed off with"
        with pytest.raises(ValueError, match=another):
            passes(folder)
        (folder / RETURNED_RECEIPT).unlink()
        if path in MESH_INPUTS:
            assert passes(folder) == [1, 2, 3]
        else:
            with pytest.raises(ValueError, match=another):
                passes(folder)
