"""The mesh Palace saves after conforming refinement: as the source of ``reuse_mesh``, and as an input package has it.

Its file is MFEM's of any conforming mesh, which has the solved elements alone.  ``cut_mesh`` writes one of a model for
the runs, whose solve is a stand-in; the fixture is one MFEM refined and wrote.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest
from palace_input_package_support import Packed, change_json, repacked
from palace_reuse_mesh_support import (
    CELLS,
    eigenmode_child,
    electrostatic_child,
    one_pass,
    returned_electrostatic_run,
    returned_run,
    run_handoff,
)
from palace_saved_mesh_support import compressed, cut_mesh

from scgsim.contracts.palace_run_folder import MESH_MANIFEST, REUSED_MESH_RECORD, sha256
from scgsim.palace.input_package.mesh_file import mesh_contents

MORE_CELLS = CELLS[2] + 3
"""What a first pass solves on when Palace cut three elements at a conductor sheet as it read the mesh."""

posix = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)


def read(mesh: bytes, size: int = 1 << 20):
    """What ``mesh`` holds, read in blocks of ``size`` bytes."""
    blocks = (mesh[start : start + size] for start in range(0, len(mesh), size))
    return mesh_contents("palace.mesh", blocks)


# ---- The file ------------------------------------------------------------------------------------------------


def test_a_mesh_mfem_cut_is_read():
    """Second-order elements that MFEM refined conformingly on three ranks and wrote as Palace does."""
    path = Path(__file__).parent / "fixtures" / "mfem_conforming_second_order.meshgz"
    packed = path.read_bytes()
    found = mesh_contents("palace.meshgz", iter([packed]))
    assert (found.tetrahedra, found.order, found.cut) == (74, 2, True)
    of_volumes = [
        g.elements for (dimension, _), g in found.groups.items() if dimension == 3
    ]
    assert sum(of_volumes) == 74
    for size in (50, 1000):
        again = read(gzip.decompress(packed), size)
        assert (again.tetrahedra, again.groups) == (found.tetrahedra, found.groups)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("tetrahedra", [1, 2, 9, 40])
def test_the_parts_of_a_cut_mesh_are_counted(tetrahedra, order):
    """Each element is solved, and a surface has the triangles it has now."""
    found = read(cut_mesh(tetrahedra, order=order), 100)
    assert (found.tetrahedra, found.order, found.cut) == (tetrahedra, order, True)
    surface = found.groups[2, 2].elements
    assert (surface > 4) == (tetrahedra > 1)
    assert len(found.surfaces.triangles) == surface


CUT = cut_mesh(9)


def _rows(mesh: bytes, section: bytes) -> list[bytes]:
    """The rows of ``section``, without their number."""
    return mesh.split(b"\n" + section + b"\n")[1].split(b"\n\n")[0].split(b"\n")[1:]


def _with_boundary(rows: list[bytes]) -> bytes:
    """``CUT`` with these triangles, and their number."""
    old = _rows(CUT, b"boundary")
    return CUT.replace(
        b"\n".join([b"boundary", b"%d" % len(old), *old]),
        b"\n".join([b"boundary", b"%d" % len(rows), *rows]),
    )


TRIANGLES = _rows(CUT, b"boundary")
CORNERS = _rows(CUT, b"elements")[0]


@pytest.mark.parametrize(
    "changed",
    [
        CUT.replace(b"MFEM mesh v1.0", b"MFEM mesh v1.2"),
        CUT.replace(b"\ndimension\n", b"\n# by someone\ndimension\n"),
        CUT.replace(b"elements\n9\n", b"elements\n10\n"),
        CUT.replace(b"elements\n9\n", b"elements\n999999999\n"),
        # An element of another kind, one turned inside out, and one that names a node twice.
        CUT.replace(CORNERS, CORNERS.replace(b" 4 ", b" 5 ", 1)),
        CUT.replace(
            CORNERS, b" ".join([*CORNERS.split()[:3], *CORNERS.split()[:2:-1]])
        ),
        CUT.replace(CORNERS, b" ".join([*CORNERS.split()[:5], CORNERS.split()[4]])),
        _with_boundary([*TRIANGLES, TRIANGLES[0]]),
        _with_boundary(TRIANGLES[:-1]),
        CUT.replace(b"\nvertices\n", b"\nvertices\n1"),
        CUT.replace(b"H1_3D_P1", b"H1_3D_P2"),
        CUT.replace(b"H1_3D_P1", b"Anything"),
        CUT + b"0 0 0\n",
        CUT + b"\nmfem_mesh_end\n",
        CUT[: CUT.rindex(b"\n", 0, -1) + 1],
    ],
    ids=[
        "another format",
        "a comment more",
        "an element less than stated",
        "too many elements",
        "a pyramid",
        "an element turned inside out",
        "an element that names a node twice",
        "a triangle twice",
        "a triangle less",
        "another number of corners",
        "nodes of another order",
        "nodes of an unknown kind",
        "a node more",
        "another end",
        "a node less",
    ],
)
def test_a_cut_mesh_that_could_be_read_otherwise_is_refused(changed):
    """What Palace would solve on is counted, or the file is not taken, whatever blocks it comes in."""
    assert changed != CUT
    for size in (50, 1 << 20):
        with pytest.raises(ValueError, match=r"^(does not|has|ends|states|names)"):
            read(changed, size)


# ---- Runs on one -----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def parents(tmp_path_factory):
    """A returned three-pass run of each problem that refined conformingly, by the name of the problem."""
    with pytest.MonkeyPatch.context() as patch:
        yield {
            name: returned(patch, tmp_path_factory.mktemp(name), amr_nonconformal=False)
            for name, returned in (
                ("Eigenmode", returned_run),
                ("Electrostatic", returned_electrostatic_run),
            )
        }


def _solve_with_more_cells(solve: Path, counts, run_dir) -> None:
    """A one-pass solve on ``MORE_CELLS`` elements, as when Palace cuts some while it reads the mesh."""
    one_pass(solve, counts, run_dir)
    metadata = solve / "palace.json"
    payload = json.loads(metadata.read_text(encoding="utf-8"))
    payload["Problem"]["MeshElements"] = MORE_CELLS
    metadata.write_text(json.dumps(payload), encoding="utf-8")


@posix
@pytest.mark.parametrize(
    "run",
    [
        ("Eigenmode", eigenmode_child, 2),
        ("Eigenmode", electrostatic_child, 3),
        ("Electrostatic", electrostatic_child, 2),
        ("Electrostatic", electrostatic_child, 3),
    ],
)
def test_a_run_solves_the_mesh_of_conforming_refinement(
    parents, monkeypatch, tmp_path, run
):
    """The run holds the very mesh, and its result is read though Palace solved on more elements than the file has."""
    source, child, pass_number = run
    sim = child(monkeypatch, tmp_path / "child")
    mesh = sim.reuse_mesh(parents[source].result, pass_number=pass_number)
    solved = run_handoff(sim, tmp_path, _solve_with_more_cells)
    record = solved.result.provenance.reused_mesh
    assert record["mesh"]["sha256"] == sha256(mesh)
    assert record["source"]["mesh_elements"] == CELLS[pass_number]
    assert solved.result.cost.mesh_elements == MORE_CELLS
    assert solved.result.status == "completed"


@posix
def test_an_input_package_carries_a_mesh_of_conforming_refinement(
    parents, monkeypatch, tmp_path
):
    """Its mesh is counted and compared with the records; a mesh with other groups is refused."""
    sim = electrostatic_child(monkeypatch, tmp_path / "child")
    sim.reuse_mesh(parents["Electrostatic"].result, pass_number=2)
    archive = tmp_path / "input.tar.gz"
    child = run_handoff(sim, tmp_path, one_pass, package=archive)
    package = Packed(archive, child.result.source_input["input_id"])
    assert package.check().size.mesh_tetrahedra == CELLS[2]
    # Pass 2 is solved on the elements of the mesh it saved, so another number is a problem of the record.
    for cells in (CELLS[2] - 1, MORE_CELLS):
        change = change_json(
            REUSED_MESH_RECORD,
            lambda record, cells=cells: record["source"].update(mesh_elements=cells),
        )
        assert repacked(package, tmp_path, change).problems() == [
            (REUSED_MESH_RECORD, "inconsistent_records")
        ]
    other = compressed(cut_mesh(CELLS[2]))
    problems = repacked(
        package, tmp_path, lambda files: files.update({"palace.meshgz": other})
    ).problems()
    assert (MESH_MANIFEST, "inconsistent_records") in problems


@posix
def test_the_first_pass_on_a_cut_mesh_can_have_more_elements_than_its_file(
    parents, monkeypatch, tmp_path
):
    """A run on such a mesh is itself a source: its package states the elements its first pass solved."""
    sim = electrostatic_child(monkeypatch, tmp_path / "child")
    sim.reuse_mesh(parents["Electrostatic"].result, pass_number=2)
    child = run_handoff(sim, tmp_path, _solve_with_more_cells)
    again = electrostatic_child(monkeypatch, tmp_path / "again")
    again.reuse_mesh(child.result, pass_number=1)
    archive = tmp_path / "again.tar.gz"
    run = run_handoff(again, tmp_path, one_pass, package=archive)
    package = Packed(archive, run.result.source_input["input_id"])
    assert package.check().size.mesh_tetrahedra == CELLS[2]
    assert run.result.provenance.reused_mesh["source"]["mesh_elements"] == MORE_CELLS
    fewer = change_json(
        REUSED_MESH_RECORD,
        lambda record: record["source"].update(mesh_elements=CELLS[2] - 1),
    )
    assert repacked(package, tmp_path, fewer).problems() == [
        (REUSED_MESH_RECORD, "inconsistent_records")
    ]
