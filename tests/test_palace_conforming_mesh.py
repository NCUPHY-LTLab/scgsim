"""The mesh Palace saves after conforming refinement: as the source of ``reuse_mesh``, and as an input package has it.

Its file is MFEM's of any conforming mesh, which has the solved elements alone.  ``cut_mesh`` writes one of a model for
the runs, whose solve is a stand-in; the fixture is one MFEM refined and wrote.
"""

from __future__ import annotations

import gzip
import hashlib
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
    files_of,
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
    CONFIG,
    INDEX_MAP,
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
def test_a_mesh_shows_where_palace_cut_it_open(order):
    """At a sheet Palace cut, each triangle is there for the elements of each side; at another one it is there once.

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
    assert found[True].uncut == {4}
    assert found[False].uncut == {3, 4}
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


# ---- A new ground ------------------------------------------------------------------------------------------------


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


def child_with_grounds(monkeypatch, folder: Path, *grounds: str, route: str = "A"):
    """A simulation on Route A with these grounds, the other Nets its terminals."""
    return electrostatic_child(monkeypatch, folder, route=route, grounds=grounds)


@posix
@pytest.mark.parametrize("pass_number", [2, 3])
def test_a_terminal_that_becomes_a_ground_is_refused(
    sheets, monkeypatch, tmp_path, pass_number
):
    """Palace would cut the mesh again at its sheet: the refusal names it, the reason and the ways out."""
    sim = child_with_grounds(monkeypatch, tmp_path / "child", "pad")
    sim.reuse_mesh(sheets["Electrostatic", True].result, pass_number=pass_number)
    with pytest.raises(ValueError, match="Palace cuts such a mesh again") as refusal:
        sim.write_config()
    said = str(refusal.value)
    assert "'chip/pad_0000' (Net 'pad')" in said
    assert "electrode" not in said
    for way_out in ("keep it a terminal", "amr_nonconformal=True", "mesh() the new"):
        assert way_out in said
    assert not (tmp_path / "child" / CONFIG).exists()
    # The mesh stays: with the pad as terminal again the same simulation goes on.
    sim.ground_net_ids.clear()
    sim.add_terminal("pad", net_id="pad")
    sim.write_config()


@posix
def test_a_conductor_the_policy_grounds_is_refused_too(sheets, monkeypatch, tmp_path):
    """The rule reads the grounds of the config, not the calls that made them."""
    sim = child_with_grounds(monkeypatch, tmp_path / "child")
    sim.terminals[:] = [item for item in sim.terminals if item.name == "electrode"]
    sim.set_electrostatic(unassigned_conductor_policy="ground")
    sim.reuse_mesh(sheets["Electrostatic", True].result, pass_number=2)
    with pytest.raises(ValueError, match=r"Net 'pad'.*are grounds here"):
        sim.write_config()


@posix
@pytest.mark.parametrize(
    ("source", "conforming", "pass_number", "grounds"),
    [
        ("Electrostatic", True, 2, ("electrode",)),
        ("Electrostatic", True, 2, ()),
        ("Electrostatic", True, 1, ("pad",)),
        ("Electrostatic", False, 2, ("pad",)),
        ("Eigenmode", True, 2, ("pad",)),
    ],
    ids=[
        "the same ground",
        "a ground that is a terminal now",
        "palace.msh",
        "nonconforming refinement",
        "an Eigenmode run",
    ],
)
def test_other_grounds_are_accepted(  # noqa: PLR0913 -- the fixtures and the case
    sheets, monkeypatch, tmp_path, source, conforming, pass_number, grounds
):
    """Palace cuts these meshes nowhere again, or prepares the file for each run anyway."""
    sim = child_with_grounds(monkeypatch, tmp_path / "child", *grounds)
    sim.reuse_mesh(sheets[source, conforming].result, pass_number=pass_number)
    assert sim.write_config().is_file()


@posix
def test_the_outer_faces_can_become_grounds(sheets, monkeypatch, tmp_path):
    """They are no sheet inside the model, so Palace does not cut there."""
    sim = child_with_grounds(monkeypatch, tmp_path / "child", "electrode")
    sim.set_electrostatic(
        unassigned_conductor_policy="error", exterior_boundary_policy="ground"
    )
    sim.reuse_mesh(sheets["Electrostatic", True].result, pass_number=2)
    assert sim.write_config().is_file()


@posix
def test_on_route_b_a_terminal_can_become_a_ground(parents, monkeypatch, tmp_path):
    """Its conductors are volumes that are left out, with nothing to cut."""
    sim = child_with_grounds(monkeypatch, tmp_path / "child", "pad", route="B")
    sim.reuse_mesh(parents["Electrostatic"].result, pass_number=2)
    assert sim.write_config().is_file()


@posix
@pytest.mark.parametrize(
    ("first", "accepted"),
    [("Electrostatic", False), ("Eigenmode", True)],
)
def test_a_run_that_reused_such_a_mesh_gives_it_with_the_same_rule(
    sheets, monkeypatch, tmp_path, first, accepted
):
    """Its pass 1 is that mesh, and what counts is where the mesh is cut open, not the settings or grounds of the run.

    The pad is a terminal of the run between.  An Eigenmode run before it had cut the mesh there, so it can be a
    ground again, in ``write_config()`` and in a package.
    """
    middle = child_with_grounds(monkeypatch, tmp_path / "middle", "electrode")
    middle.set_numerical(amr_max_passes=0, amr_nonconformal=True)
    middle.reuse_mesh(sheets[first, True].result, pass_number=2)
    source = run_handoff(middle, tmp_path, one_pass).result
    same = child_with_grounds(monkeypatch, tmp_path / "same", "electrode")
    same.reuse_mesh(source, pass_number=1)
    assert same.write_config().is_file()
    other = child_with_grounds(monkeypatch, tmp_path / "other", "pad")
    other.reuse_mesh(source, pass_number=1)
    if accepted:
        other.write_config()
        packed(other, tmp_path / "input.tar.gz").check()
    else:
        with pytest.raises(ValueError, match="Palace cuts such a mesh again"):
            other.write_config()


@posix
def test_a_reused_mesh_that_is_no_whole_mesh_is_refused(sheets, monkeypatch, tmp_path):
    """``write_config()`` says which file it is, and that it is not the one that was copied, though it is no mesh."""
    sim = child_with_grounds(monkeypatch, tmp_path / "child", "electrode")
    mesh = sim.reuse_mesh(sheets["Electrostatic", True].result, pass_number=2)
    whole = mesh.read_bytes()
    # Without its end, without the end of the header, and not compressed.
    for spoiled in (whole[:-40], whole[:8], gzip.decompress(whole)):
        mesh.write_bytes(spoiled)
        with pytest.raises(
            ValueError, match=r"palace\.meshgz.* not the one that was copied"
        ):
            sim.write_config()


@posix
@pytest.mark.parametrize(
    "source",
    [("Eigenmode", True), ("Electrostatic", False)],
    ids=["cut at every conductor", "nonconforming refinement"],
)
def test_the_grounds_are_judged_in_the_mesh_that_was_copied(
    sheets, monkeypatch, tmp_path, source
):
    """The mesh of another run would pass, for Palace cuts it nowhere again; the one of the record would not."""
    sim = child_with_grounds(monkeypatch, tmp_path / "child", "pad")
    mesh = sim.reuse_mesh(sheets["Electrostatic", True].result, pass_number=2)
    other = child_with_grounds(monkeypatch, tmp_path / "other", "pad")
    another = other.reuse_mesh(sheets[source].result, pass_number=2)
    assert another.name == mesh.name
    other.write_config()
    mesh.write_bytes(another.read_bytes())
    with pytest.raises(ValueError, match="is not the one that was copied") as found:
        sim.write_config()
    assert "reuse the mesh again in a new one" in str(found.value)
    assert not (tmp_path / "child" / CONFIG).exists()


@posix
def test_only_a_mesh_whose_grounds_are_judged_has_to_be_small_enough_to_read(
    sheets, monkeypatch, tmp_path
):
    """The check of a package reads every mesh; ``write_config()`` only one of conforming refinement."""
    sims = {}
    for conforming in (True, False):
        folder = tmp_path / str(conforming)
        sims[conforming] = child_with_grounds(monkeypatch, folder, "electrode")
        source = sheets["Electrostatic", conforming].result
        sims[conforming].reuse_mesh(source, pass_number=2)
    sims[False].write_config()
    package = packed(sims[False], tmp_path / "input.tar.gz")
    package.check()
    monkeypatch.setattr(mesh_file, "_MOST_ELEMENTS", 10)
    assert sims[False].write_config().is_file()
    (problem,) = package.refusal().problems
    assert "at most 10 can be read" in problem["message"]
    with pytest.raises(ValueError, match="at most 10 can be read") as found:
        sims[True].write_config()
    assert "amr_nonconformal=True" in str(found.value)


# ---- A new ground in a package ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def grounded_packages(sheets, parents, tmp_path_factory) -> dict[str, Packed]:
    """Packages on pass 2 of a run, by what the run was; the pad is the ground, but of the first the electrode."""
    found = {}
    with pytest.MonkeyPatch.context() as patch:
        for name, run, ground, route in (
            ("pad is not cut", sheets["Electrostatic", True], "electrode", "A"),
            ("nonconforming", sheets["Electrostatic", False], "pad", "A"),
            ("every conductor is cut", sheets["Eigenmode", True], "pad", "A"),
            ("no sheets", parents["Electrostatic"], "pad", "B"),
        ):
            folder = tmp_path_factory.mktemp("package")
            sim = child_with_grounds(patch, folder / "child", ground, route=route)
            sim.reuse_mesh(run.result, pass_number=2)
            sim.write_config()
            found[name] = packed(sim, folder / "input.tar.gz")
        folder = tmp_path_factory.mktemp("package")
        modes = eigenmode_child(patch, folder / "child")
        modes.set_route("A")
        modes.reuse_mesh(sheets["Eigenmode", True].result, pass_number=2)
        modes.write_config()
        found["modes"] = packed(modes, folder / "input.tar.gz")
    return found


@posix
@pytest.mark.parametrize(
    "name",
    [
        "pad is not cut",
        "nonconforming",
        "every conductor is cut",
        "no sheets",
        "modes",
    ],
)
def test_a_package_with_a_ground_that_adds_no_cell_is_accepted(grounded_packages, name):
    """The rule is the one of ``write_config()``, which wrote them."""
    grounded_packages[name].check()


def _refused_for_the_pad(package: Packed) -> None:
    (problem,) = package.refusal().problems
    assert (problem["path"], problem["code"]) == (
        REUSED_MESH_RECORD,
        "inconsistent_records",
    )
    assert "'chip/pad_0000' (Net 'pad')" in problem["message"]
    assert "cuts such a mesh again at a new ground" in problem["message"]


@posix
def test_a_package_whose_records_all_say_the_pad_is_a_ground_is_refused(
    grounded_packages, tmp_path
):
    """The mesh is not cut open at the pad, whatever the config, the index map and the record of the mesh say.

    The record names an Eigenmode run here, in which every conductor is a ground.
    """
    other = files_of(grounded_packages["every conductor is cut"])

    def change(files):
        files.update({path: other[path] for path in (CONFIG, INDEX_MAP)})
        change_json(
            REUSED_MESH_RECORD,
            lambda record: record["source"].update(problem="Eigenmode"),
        )(files)

    package = grounded_packages["pad is not cut"]
    _refused_for_the_pad(repacked(package, tmp_path, change))


@posix
def test_an_eigenmode_package_on_a_mesh_with_an_uncut_conductor_is_refused(
    grounded_packages, tmp_path
):
    """Every conductor is a ground in Eigenmode, and its record can only name an Eigenmode run."""
    mesh = files_of(grounded_packages["pad is not cut"])["palace.meshgz"]
    stated = {"bytes": len(mesh), "sha256": hashlib.sha256(mesh).hexdigest()}

    def of_mesh(record):
        record["mesh"].update(stated)
        record["source"]["mesh"].update(stated)

    def change(files):
        files["palace.meshgz"] = mesh
        change_json(REUSED_MESH_RECORD, of_mesh)(files)

    _refused_for_the_pad(repacked(grounded_packages["modes"], tmp_path, change))
