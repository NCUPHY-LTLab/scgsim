"""The mesh a returned run solved at one adaptive pass, found from Palace's own records, never from a file name.

Pass 1 is the solve on the run's own mesh input, as the handoff sealed it.  Before each later solve Palace
writes the refined mesh, then solves on it: with ``SaveAdaptMesh`` the mesh of pass k is the ``palace.meshgz``
(``palace.mesh`` without zlib) beside the tables of pass k, in ``iteration<k>/`` or, for the last pass, at the
top of ``results/palace``.  A saved mesh is the mesh of pass k only when the ``palace.json`` beside it records
``Problem.Iteration`` k and ``SavedAdaptedMesh`` with as many cells as ``Problem.MeshElements``, the attributes
of the mesh manifest, and the receipt binds both files.  A solve that fails after the mesh is written leaves a
mesh one pass ahead of the tables; that run is not completed, and its pass does not record the mesh's cells.

The refinement may be nonconforming or conforming.  Palace 0.18.1 takes a nonconforming mesh as the result of an
earlier refinement and skips its mesh preparation.  A conforming one, and ``palace.msh`` of pass 1, it prepares as a
new input: it cuts the mesh open at the conductor sheets of the run's grounds that are not open yet, and first halves
cells where such a sheet is about one cell wide.  In Eigenmode every conductor counts as a ground; a terminal of
Electrostatic is not cut.  A conforming mesh is saved with what its run cut, so a run solves on its very cells unless
a conductor is a ground now at which that mesh is not cut open, which ``write_config()`` refuses
(``input_package.reused_grounds``).  On ``palace.msh`` of Route A the cells can be more or fewer, when a narrow sheet is
a ground in one of the two runs and a terminal in the other.  A run on a refined mesh that reports other cells than
the mesh has did not solve on that file, so it is no source.

``pass_mesh`` reads only; ``reuse_mesh()`` copies what it finds into a new run folder.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scgsim.contracts.palace_convergence import returned_passes
from scgsim.contracts.palace_run_folder import (
    ADAPTED_MESH_SUFFIXES,
    MESH,
    NATIVE_METADATA_NAME,
    OUTPUT_DIR,
    mesh_input,
    sha256,
)
from scgsim.palace.results.resolved_records import ResolvedRunData
from scgsim.palace.results.result_folder import (
    output_record,
    receipt_bound_bytes,
    receipt_bound_file,
)
from scgsim.palace.run.archive import RETURNED_RUN_FOLDER
from scgsim.refusal import Declared, found_text

_WHERE_PASS = "the pass_number given to reuse_mesh"
_WHERE_RETURNED_RUN = (
    "the run whose mesh is reused: run it again with set_numerical(save_adapt_mesh=True), with "
    "save_adapt_iterations left as it is, or reuse a pass it saved"
)
_WHERE_FIRST_RUN = "the run whose mesh is reused: reuse the mesh of the run it came from, which its metadata/reused_mesh.json names"


@dataclass(frozen=True)
class PassMesh:
    """The mesh one pass of a returned run solved, and the bytes the run returned it with.

    ``relative`` is its path in the returned run folder.  ``mesh_elements`` and ``palace_git_tag`` are the
    pass's ``palace.json``: the cells it solved on and the Palace that wrote it; for pass 1 on ``palace.msh`` of a run
    that kept no pass folders, no cells and the tag of the run.
    """

    number: int
    relative: str
    path: Path
    bytes: int
    sha256: str
    mesh_elements: int | None
    palace_git_tag: str | None


def pass_mesh(run: ResolvedRunData, pass_number: int) -> PassMesh:
    """The mesh ``run`` solved at pass ``pass_number``, checked against the records Palace wrote beside it.

    Raises:
        TypeError: ``pass_number`` is not an integer.
        ValueError: it is not a pass the run solved, the run saved no mesh of it, the mesh and the pass's
            ``palace.json`` disagree, or a file is missing or changed since the receipt recorded it.
    """
    if type(pass_number) is not int:
        raise TypeError(
            Declared("reuse_mesh", _WHERE_PASS).expected(
                "pass_number", "an integer, the pass whose mesh to reuse", pass_number
            )
        )
    if pass_number == 1:
        return _input_mesh(run)
    folder = _solved_pass_folder(run, pass_number)
    palace_json = _pass_record(run, folder, pass_number)
    _require_manifest_attributes(run, palace_json, folder)
    relative = _saved_mesh(run, folder, pass_number)
    path, recorded = receipt_bound_file(run, relative)
    return PassMesh(
        number=pass_number,
        relative=relative,
        path=path,
        bytes=recorded["bytes"],
        sha256=recorded["sha256"],
        mesh_elements=palace_json["Problem"]["MeshElements"],
        palace_git_tag=_git_tag(palace_json),
    )


def _input_mesh(run: ResolvedRunData) -> PassMesh:
    """Pass 1: the run's own mesh input, with the bytes the handoff sealed.

    A mesh Palace refined is one the run must have solved on as it is (``_require_cells_of_reused_mesh``).
    """
    relative = mesh_input(run.provenance.reused_mesh)
    sealed = next(
        (
            entry
            for entry in run.returned_receipt.input_hashes
            if entry.get("path") == relative
        ),
        None,
    )
    path = run.run_dir / relative
    if (
        sealed is None
        or not path.is_file()
        or path.stat().st_size != sealed.get("bytes")
        or sha256(path) != sealed.get("sha256")
    ):
        raise ValueError(
            Declared(
                f"the mesh input {relative} of {run.run_dir}", RETURNED_RUN_FOLDER
            ).refusal("is missing or changed since the handoff sealed it")
        )
    first = _first_pass_record(run)
    if relative != MESH:
        # A run does not refine a mesh it reuses, so the record at the top of its results is of its first pass.
        first = first if first is not None else run.provenance.palace_json
        _require_cells_of_reused_mesh(run, first["Problem"]["MeshElements"])
    return PassMesh(
        number=1,
        relative=relative,
        path=path,
        bytes=sealed["bytes"],
        sha256=sealed["sha256"],
        mesh_elements=None if first is None else first["Problem"]["MeshElements"],
        palace_git_tag=_git_tag(
            first if first is not None else run.provenance.palace_json
        ),
    )


def _require_cells_of_reused_mesh(run: ResolvedRunData, solved: int) -> None:
    """Refuse a run on a mesh Palace refined that ``solved`` on another number of cells than the mesh has.

    Its own reused-mesh record has the cells of the mesh.  Palace cut some of them as it read the mesh, so the file is
    not the mesh the run solved on.  The result of the run is right for the cells it reports.  A record from before
    SCGSim 5.2 can have None: such a mesh is one of nonconforming refinement, which Palace does not cut.
    """
    record = run.provenance.reused_mesh
    held = None if record is None else record["source"]["mesh_elements"]
    if held is not None and solved != held:
        raise ValueError(
            Declared(f"pass 1 of {run.run_dir}", _WHERE_FIRST_RUN).refusal(
                f"solved on {solved} cells, and the mesh it reused has {held}: its mesh file is not the mesh it "
                "solved on"
            )
        )


def _first_pass_record(run: ResolvedRunData) -> dict[str, Any] | None:
    """The ``palace.json`` of pass 1 when the run kept it, receipt-bound; None when it kept no pass folders."""
    passes = returned_passes(run.run_dir / OUTPUT_DIR).passes
    folder = next(
        (
            item.path
            for item in passes
            if item.number == 1 and item.identity_problem is None
        ),
        None,
    )
    if folder is None:
        return None
    return _pass_record(run, folder, 1)


def _solved_pass_folder(run: ResolvedRunData, pass_number: int) -> Path:
    """The folder of solved pass ``pass_number``, as ``returned_passes`` establishes it from Palace's records."""
    passes = [
        item
        for item in returned_passes(run.run_dir / OUTPUT_DIR).passes
        if item.identity_problem is None
    ]
    folder = next((item.path for item in passes if item.number == pass_number), None)
    if folder is None:
        solved = sorted({1, *(item.number for item in passes)})
        raise ValueError(
            Declared(f"pass {pass_number}", _WHERE_PASS).refusal(
                f"is not a pass {run.run_dir} returned solved; its solved passes are {solved}"
            )
        )
    return folder


def _pass_record(
    run: ResolvedRunData, folder: Path, pass_number: int
) -> dict[str, Any]:
    """The receipt-bound ``palace.json`` of pass ``pass_number``; it records that pass and the cells it solved on."""
    relative = (folder / NATIVE_METADATA_NAME).relative_to(run.run_dir).as_posix()
    payload = json.loads(receipt_bound_bytes(run, relative))
    problem = payload.get("Problem")
    if (
        not isinstance(problem, Mapping)
        or problem.get("Iteration") != pass_number
        or type(problem.get("MeshElements")) is not int
    ):
        raise ValueError(
            Declared(relative, RETURNED_RUN_FOLDER).refusal(
                f"does not record pass {pass_number} and its cells: "
                + found_text(problem)
            )
        )
    return payload


def _require_manifest_attributes(
    run: ResolvedRunData, palace_json: Mapping[str, Any], folder: Path
) -> None:
    """The saved mesh has as many cells as the pass solved, and the attributes of the run's mesh manifest.

    ``SavedAdaptedMesh`` is what Palace wrote about the mesh file it saved; ``Problem.MeshElements`` is the mesh
    the pass solved on.  Equal counts tie the file to the pass, and equal attributes to the config's bindings.
    """
    relative = (folder / NATIVE_METADATA_NAME).relative_to(run.run_dir).as_posix()
    saved = palace_json.get("SavedAdaptedMesh")
    if not isinstance(saved, Mapping):
        raise ValueError(
            Declared(relative, _WHERE_RETURNED_RUN).refusal(
                "records no SavedAdaptedMesh: Palace saved no mesh of this pass"
            )
        )
    cells = saved.get("Cells")
    solved = palace_json["Problem"]["MeshElements"]
    counted = sum(cells.values()) if isinstance(cells, Mapping) else None
    if counted != solved:
        raise ValueError(
            Declared(relative, _WHERE_RETURNED_RUN).refusal(
                f"records a saved mesh of {counted} cells and a solve on {solved}: the mesh beside it is not "
                "the one this pass solved"
            )
        )
    expected = _manifest_attributes(run.provenance.mesh_manifest)
    observed = {
        "DomainAttributes": sorted(saved.get("DomainAttributes") or ()),
        "BoundaryAttributes": sorted(saved.get("BoundaryAttributes") or ()),
    }
    if observed != expected:
        raise ValueError(
            Declared(relative, _WHERE_RETURNED_RUN).refusal(
                "records a saved mesh whose attributes are not the mesh manifest's: "
                + found_text(observed, expected)
            )
        )


def _manifest_attributes(manifest: Mapping[str, Any]) -> dict[str, list[int]]:
    """The volume and surface attributes of the mesh manifest, as ``SavedAdaptedMesh`` lists them."""
    groups = [
        entry for entry in manifest.get("groups", ()) if isinstance(entry, Mapping)
    ]
    return {
        "DomainAttributes": sorted(
            attribute
            for entry in groups
            if entry.get("dimension") == 3
            for attribute in entry.get("attributes", ())
        ),
        "BoundaryAttributes": sorted(
            attribute
            for entry in groups
            if entry.get("dimension") == 2
            for attribute in entry.get("attributes", ())
        ),
    }


def _saved_mesh(run: ResolvedRunData, folder: Path, pass_number: int) -> str:
    """The one adapted mesh the receipt records beside the tables of pass ``pass_number``."""
    stem = Path(run.provenance.config["Model"]["Mesh"]).stem
    candidates = [
        (folder / f"{stem}{suffix}").relative_to(run.run_dir).as_posix()
        for suffix in ADAPTED_MESH_SUFFIXES
    ]
    recorded = [
        relative
        for relative in candidates
        if (record := output_record(run, relative)) is not None
        and record.get("present") is True
    ]
    if len(recorded) != 1:
        raise ValueError(
            Declared(
                f"the saved mesh of pass {pass_number}", _WHERE_RETURNED_RUN
            ).refusal(
                f"must be one of {candidates} as the receipt records it; found {recorded}"
            )
        )
    return recorded[0]


def _git_tag(palace_json: Mapping[str, Any]) -> str | None:
    """The Palace revision a ``palace.json`` records, None when it records none."""
    tag = palace_json.get("GitTag")
    return tag if isinstance(tag, str) else None


__all__ = ["PassMesh", "pass_mesh"]
