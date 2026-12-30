"""The mesh Palace saves after conforming refinement: as the source of ``reuse_mesh``, and as an input package has it.

Its file is MFEM's of any conforming mesh, which has the solved elements alone.  ``cut_mesh`` writes one of a model for
the runs, whose solve is a stand-in; the fixture is one MFEM refined and wrote.
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from palace_input_package_support import (
    Packed,
    change_json,
    packed,
    repacked,
)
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

from scgsim.contracts.palace_run_folder import (
    MESH_MANIFEST,
    REUSED_MESH_RECORD,
    sha256,
)
from scgsim.palace.input_package import mesh_file
from scgsim.palace.input_package.mesh_file import mesh_contents
from scgsim.palace.results.pass_mesh import pass_mesh
from scgsim.palace.simulation import reuse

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


@pytest.mark.parametrize("order", [1, 2])
def test_a_mesh_cut_open_at_a_sheet_is_read(order):
    """Palace 0.18.1 cut it at each grounded sheet, whose triangles are there for the elements of each side then.

    The cut doubles the nodes inside the sheet and not those on its edge, and both sheets have the same elements.
    """
    regions = [
        {"dimension": 3, "attribute": 1, "element_count": 6},
        *(
            {"dimension": 2, "attribute": attribute, "element_count": count}
            for attribute, count in ((2, 6), (3, 6), (4, 6))
        ),
    ]
    found = {
        cut: read(cut_mesh(30, regions, order=order, sheets={3: cut, 4: False}), 100)
        for cut in (True, False)
    }
    assert [found[cut].groups[2, 3].elements for cut in (True, False)] == [12, 6]
    assert found[True].groups[2, 4].elements == 6
    of_cut, of_uncut = (_sheet_nodes(found[cut], 3) for cut in (True, False))
    assert (
        len(of_uncut) == 6
    )  # The two tips, a and c on the edge; b and the middle of the first tip and b inside.
    assert sorted(of_cut.values()) == [1] * 4 + [2] * 2
    assert set(of_cut) == set(of_uncut)


def _sheet_nodes(contents, attribute: int) -> Counter:
    """How many nodes the triangles of a surface have at each place."""
    places, triangles = contents.surfaces
    nodes = np.unique(triangles[triangles[:, 0] == attribute, 1:])
    return Counter(tuple(place) for place in places[nodes].tolist())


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


def test_a_mesh_with_more_elements_than_can_be_read_is_refused(monkeypatch):
    """The number is stated in the file, so it is refused before the elements are read."""
    monkeypatch.setattr(mesh_file, "_MOST_ELEMENTS", 8)
    with pytest.raises(ValueError, match="at most 8 can be read"):
        read(CUT)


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
def test_a_run_that_solved_on_more_cells_than_its_mesh_has_is_no_source(
    parents, monkeypatch, tmp_path
):
    """The file is not the mesh it solved on: ``reuse_mesh`` says so with both numbers, and a package cannot state it.

    Its own result is read, as ``test_a_run_solves_the_mesh_of_conforming_refinement`` shows.
    """
    sim = electrostatic_child(monkeypatch, tmp_path / "child")
    sim.reuse_mesh(parents["Electrostatic"].result, pass_number=2)
    child = run_handoff(sim, tmp_path, _solve_with_more_cells)
    again = electrostatic_child(monkeypatch, tmp_path / "again")
    with pytest.raises(ValueError, match="reuse the mesh of the run it came") as found:
        again.reuse_mesh(child.result, pass_number=1)
    assert f"solved on {MORE_CELLS} cells" in str(found.value)
    assert f"the mesh it reused has {CELLS[2]}" in str(found.value)
    assert not (tmp_path / "again").exists()

    same = electrostatic_child(monkeypatch, tmp_path / "same")
    same.reuse_mesh(parents["Electrostatic"].result, pass_number=2)
    child = run_handoff(same, tmp_path, one_pass)
    again.reuse_mesh(child.result, pass_number=1)
    again.write_config()
    package = packed(again, tmp_path / "again.tar.gz")
    package.check()
    for cells in (CELLS[2] - 1, MORE_CELLS, None):
        other = change_json(
            REUSED_MESH_RECORD,
            lambda record, cells=cells: record["source"].update(mesh_elements=cells),
        )
        assert repacked(package, tmp_path, other).problems() == [
            (REUSED_MESH_RECORD, "inconsistent_records")
        ]


# ---- Other grounds -----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sheets(tmp_path_factory):
    """Returned three-pass runs on Route A, by the problem and whether they refined conformingly.

    In Electrostatic the electrode is the ground and the pad the terminal.
    """
    with pytest.MonkeyPatch.context() as patch:
        yield {
            ("Electrostatic", conforming): returned_electrostatic_run(
                patch,
                tmp_path_factory.mktemp("sheets"),
                amr_nonconformal=not conforming,
                route="A",
                grounds=("electrode",),
            )
            for conforming in (True, False)
        } | {
            ("Eigenmode", True): returned_run(
                patch,
                tmp_path_factory.mktemp("sheets"),
                amr_nonconformal=False,
                route="A",
            )
        }


def child_with_grounds(monkeypatch, folder: Path, *grounds: str):
    """A simulation on Route A with these grounds, the other Nets its terminals."""
    return electrostatic_child(monkeypatch, folder, route="A", grounds=grounds)


@posix
@pytest.mark.parametrize(
    ("source", "conforming", "pass_number"),
    [
        ("Electrostatic", True, 1),
        ("Electrostatic", True, 2),
        ("Electrostatic", True, 3),
        ("Electrostatic", False, 2),
        ("Eigenmode", True, 2),
    ],
)
@pytest.mark.parametrize("grounds", [("electrode",), ("pad",), ()])
def test_a_reused_mesh_takes_any_grounds(  # noqa: PLR0913 -- the fixtures and the case
    sheets, monkeypatch, tmp_path, source, conforming, pass_number, grounds
):
    """Palace solves on the cells of the file whatever the conductors are, and the check of a package has no other rule."""
    sim = child_with_grounds(monkeypatch, tmp_path / "child", *grounds)
    sim.reuse_mesh(sheets[source, conforming].result, pass_number=pass_number)
    sim.write_config()
    packed(sim, tmp_path / "input.tar.gz").check()


@posix
@pytest.mark.parametrize("conforming", [True, False])
def test_a_run_whose_record_has_no_number_of_cells_is_no_source(
    sheets, monkeypatch, tmp_path, conforming
):
    """An earlier SCGSim could write such a record of a refined mesh; nothing then says that the run solved on it."""
    child = child_with_grounds(monkeypatch, tmp_path / "child", "electrode")
    with monkeypatch.context() as earlier:
        earlier.setattr(
            reuse,
            "pass_mesh",
            lambda *given: replace(pass_mesh(*given), mesh_elements=None),
        )
        source = sheets["Electrostatic", conforming].result
        child.reuse_mesh(source, pass_number=2)
    result = run_handoff(child, tmp_path, one_pass).result
    again = child_with_grounds(monkeypatch, tmp_path / "again", "electrode")
    with pytest.raises(ValueError, match="reuse the mesh of the run it came") as found:
        again.reuse_mesh(result, pass_number=1)
    assert "a number its record does not state" in str(found.value)
