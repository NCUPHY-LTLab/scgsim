"""The field manifest: the ParaView field files a Palace run saved, by output folder, collection and cycle.

Palace 0.18.1 writes the fields of each solve its config saves (``Solver.<Problem>.Save``, with
``Problem.OutputFormats.Paraview`` on, Palace's default) under ``paraview/`` of the output folder, in MFEM's
ParaView layout (``PostOperator::WriteParaviewFields``, ``CeedParaViewDataCollection::Save``)::

    paraview/<collection>/<collection>.pvd               the cycles, one DataSet each, in the order written
    paraview/<collection>/Cycle<NNNNNN>/data.pvtu        one cycle: its arrays and its pieces
    paraview/<collection>/Cycle<NNNNNN>/proc<RRRRRR>.vtu one piece per MPI rank

A problem writes two collections: the domain (``electrostatic``, ``eigenmode``) and its boundary
(``electrostatic_boundary``, ...).  An Electrostatic solve writes the cycle numbered by the terminal's
``Index``; an Eigenmode solve the cycle numbered by its mode, 1, 2, ...  After the last solve Palace writes one
more cycle in the domain collection, the final one: the mesh partition (cell array ``Rank``) and the error
indicator, and no point field.  With ``SaveAdaptIterations`` the ``paraview/`` of each adaptive pass moves into
its ``iteration<N>`` folder, as the tables do.

The recorder writes this manifest after the solve when the config saves fields: one entry per output folder,
in it one per collection, in it one per cycle, each cycle with its kind (``CYCLE_KINDS``), its series index
(the terminal ``Index`` or mode number; none for the final cycle) and the path, size and SHA-256 of its
``.pvtu`` and of every piece the ``.pvtu`` names.  The receipt records the manifest alone, so resolving a run
hashes one small file however large the fields are; a reader hashes a field file again when it opens it.

The manifest records what is there and never refuses: a collection whose files cannot be read is recorded
with the reason (``error``), and a file a ``.pvtu`` names but that is missing is recorded as not present.
A reader decides what it needs from that.
"""

import re
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from typing import Any, Literal, TypedDict

from scgsim.contracts.palace_run_folder import (
    FileRecord,
    confined_path,
    record_for_path,
)

FIELD_MANIFEST_SCHEMA = "scgsim.palace.field-manifest.v1"
"""The manifest the recorder writes; a reader refuses any other schema."""

PARAVIEW_DIR = "paraview"
"""The folder of an output folder that holds Palace's ParaView collections."""

CycleKind = Literal["excitation", "mode", "final"]
"""``excitation``: an Electrostatic solve, one terminal at its excitation voltage.  ``mode``: an Eigenmode solve.
``final``: the cycle Palace writes after the last solve, the mesh partition and error indicator."""
CYCLE_KINDS: tuple[CycleKind, ...] = ("excitation", "mode", "final")

_SOLVE_KINDS: dict[str, CycleKind] = {
    "Electrostatic": "excitation",
    "Eigenmode": "mode",
}
"""The kind of a solve's cycle, by problem: the problems whose config can save fields."""

FINAL_CELL_ARRAY = "Rank"
"""The cell array only the final cycle has: Palace's ``WriteParaviewFieldsFinal`` writes each cell's MPI rank."""

_CYCLE_FOLDER = re.compile(r"^Cycle(\d+)$")


class FieldCycle(TypedDict):
    """One cycle of a collection: what it holds and its files, as the ``.pvd`` and its ``.pvtu`` name them."""

    cycle: int
    timestep: str
    kind: CycleKind
    series_index: int | None
    point_arrays: list[str]
    cell_arrays: list[str]
    pvtu: FileRecord
    pieces: list[FileRecord]


class FieldCollection(TypedDict):
    """One ParaView collection of an output folder; ``error`` says why its cycles could not be read, else None."""

    name: str
    pvd: FileRecord
    cycles: list[FieldCycle]
    error: str | None


class FieldFolder(TypedDict):
    """One output folder (``results/palace`` or one ``iteration<N>`` in it) and its collections.

    ``error`` says why its ``paraview`` folder could not be listed, else None.
    """

    folder: str
    collections: list[FieldCollection]
    error: str | None


class FieldManifest(TypedDict):
    """The field manifest of one run."""

    schema: str
    handoff_id: str
    problem: str
    folders: list[FieldFolder]


def writes_paraview_fields(config: dict[str, Any]) -> bool:
    """Whether ``config`` saves the fields of an Electrostatic or Eigenmode solve as ParaView files.

    Its ``Solver.<Problem>.Save`` is a positive count and ``Problem.OutputFormats.Paraview`` is not false (Palace
    writes ParaView files by default).  SCGSim writes no ``Save`` for Driven, so a Driven config saves none.
    """
    problem = config.get("Problem")
    solver = config.get("Solver")
    if not isinstance(problem, dict) or not isinstance(solver, dict):
        return False
    if problem.get("Type") not in ("Electrostatic", "Eigenmode"):
        return False
    block = solver.get(problem["Type"])
    save = block.get("Save", 0) if isinstance(block, dict) else 0
    formats = problem.get("OutputFormats", {})
    paraview = formats.get("Paraview", True) if isinstance(formats, dict) else True
    return (
        isinstance(save, int)
        and not isinstance(save, bool)
        and save > 0
        and paraview is not False
    )


def field_manifest(
    root: Path, folders: list[str], *, handoff_id: str, problem: str
) -> FieldManifest:
    """The manifest of the ParaView files in each of ``folders``, relative to run folder ``root``, in their order."""
    return {
        "schema": FIELD_MANIFEST_SCHEMA,
        "handoff_id": handoff_id,
        "problem": problem,
        "folders": [_folder(root, folder, problem) for folder in folders],
    }


def _folder(root: Path, folder: str, problem: str) -> FieldFolder:
    """One output folder's collections; a ``paraview`` folder that cannot be listed is its error."""
    try:
        return {
            "folder": folder,
            "collections": _collections(root, folder, problem),
            "error": None,
        }
    except (OSError, ValueError) as error:
        return {
            "folder": folder,
            "collections": [],
            "error": f"{type(error).__name__}: {error}",
        }


def _collections(root: Path, folder: str, problem: str) -> list[FieldCollection]:
    """Each collection folder under ``<folder>/paraview``, by name; none when Palace wrote no ParaView file there."""
    paraview = f"{folder}/{PARAVIEW_DIR}"
    directory = confined_path(root, paraview)
    if not directory.is_dir():
        return []
    names = sorted(path.name for path in directory.iterdir() if path.is_dir())
    return [_collection(root, f"{paraview}/{name}", name, problem) for name in names]


def _collection(root: Path, relative: str, name: str, problem: str) -> FieldCollection:
    """One collection: its ``<name>.pvd`` and each cycle it lists; a file that cannot be read is the error."""
    pvd = record_for_path(root, f"{relative}/{name}.pvd")
    collection: FieldCollection = {
        "name": name,
        "pvd": pvd,
        "cycles": [],
        "error": None,
    }
    if not pvd["present"]:
        collection["error"] = f"{pvd['path']} is missing"
        return collection
    try:
        collection["cycles"] = [
            _cycle(root, relative, dataset, problem)
            for dataset in _datasets(confined_path(root, pvd["path"]))
        ]
    except (OSError, ValueError, ElementTree.ParseError) as error:
        collection["error"] = f"{type(error).__name__}: {error}"
    return collection


def _datasets(pvd: Path) -> list[tuple[str, str]]:
    """The ``(timestep, file)`` of each ``DataSet`` of a ``.pvd``, in the order Palace wrote them."""
    tree = ElementTree.parse(pvd)
    datasets = tree.getroot().findall("./Collection/DataSet")
    return [(item.get("timestep", ""), item.get("file", "")) for item in datasets]


def _cycle(
    root: Path, collection: str, dataset: tuple[str, str], problem: str
) -> FieldCycle:
    """One cycle: its number from its folder, its kind from its arrays, and its ``.pvtu`` and pieces."""
    timestep, file = dataset
    pvtu_relative = f"{collection}/{file}"
    match = _CYCLE_FOLDER.match(Path(file).parent.name)
    if match is None:
        raise ValueError(f"DataSet file {file!r} is not in a Cycle<N> folder")
    number = int(match.group(1))
    pvtu = record_for_path(root, pvtu_relative)
    point_arrays: list[str] = []
    cell_arrays: list[str] = []
    pieces: list[FileRecord] = []
    if pvtu["present"]:
        grid = ElementTree.parse(confined_path(root, pvtu_relative)).getroot()
        point_arrays = _array_names(grid, "PPointData")
        cell_arrays = _array_names(grid, "PCellData")
        folder = Path(pvtu_relative).parent.as_posix()
        pieces = [
            record_for_path(root, f"{folder}/{piece.get('Source', '')}")
            for piece in grid.findall("./PUnstructuredGrid/Piece")
        ]
    final = FINAL_CELL_ARRAY in cell_arrays
    if not final and problem not in _SOLVE_KINDS:
        raise ValueError(f"a {problem} run saves no field SCGSim records")
    return {
        "cycle": number,
        "timestep": timestep,
        "kind": "final" if final else _SOLVE_KINDS[problem],
        "series_index": None if final else number,
        "point_arrays": point_arrays,
        "cell_arrays": cell_arrays,
        "pvtu": pvtu,
        "pieces": pieces,
    }


def _array_names(grid: ElementTree.Element, section: str) -> list[str]:
    """The names of the arrays a ``.pvtu`` declares in ``section`` (``PPointData`` or ``PCellData``)."""
    return [
        item.get("Name", "")
        for item in grid.findall(f"./PUnstructuredGrid/{section}/PDataArray")
    ]
