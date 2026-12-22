"""How the check counts the nodes and tetrahedra of a mesh file, and which files it does not take as a mesh.

``palace.msh`` is the text Gmsh writes for ``mesh()``; ``palace.meshgz`` and ``palace.mesh`` are meshes Palace saved
(``palace_saved_mesh_support``).
"""

from __future__ import annotations

import gzip

import pytest
from palace_convergence_support import ONE_TETRAHEDRON
from palace_saved_mesh_support import conforming_mesh, nonconforming_mesh

from scgsim.palace.input_package.mesh_file import MeshCounts, mesh_counts


def blocks(data: bytes, size: int):
    """``data`` in blocks of ``size`` bytes."""
    return (data[start : start + size] for start in range(0, len(data), size))


# ---- The mesh SCGSim built ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("2.2 0 8", "4.1 0 8"),
        ("2.2 0 8", "2.2 1 8"),
        ("$Nodes\n4\n", "$Nodes\n3\n"),
        ("$Nodes\n4\n", "$Nodes\n4 \n"),
        ("$Elements\n2\n", "$Elements\n1\n"),
        # Two elements on one line, which a reader of words sees and one of lines does not.
        ("1 2 3\n2 4 2", "1 2 3 2 4 2"),
        ("2 4 2 2 2 1 2 3 4", "2 4 2 2 2 1 2 3 4 5"),
        ("2 4 2 2 2 1 2 3 4", "2 5 2 2 2 1 2 3 4 1 2 3 4"),
        ("$EndElements\n", "$EndElements\n$Elements\n0\n$EndElements\n"),
        ("$EndNodes\n", "$EndNodes\nmore\n"),
        ("$EndElements\n", "$EndElements"),
        ("$EndElements\n", ""),
    ],
)
def test_a_mesh_that_could_be_counted_otherwise_is_refused(old, new):
    """The counts are what Palace reads, so only the text mesh() writes is taken, whatever blocks it comes in."""
    good = ONE_TETRAHEDRON.encode()
    changed = ONE_TETRAHEDRON.replace(old, new, 1).encode()
    assert changed != good
    for size in (1, 7, 1 << 20):
        assert mesh_counts("palace.msh", blocks(good, size)) == MeshCounts(4, 1)
        with pytest.raises(ValueError, match=r"^(does not|has|ends)"):
            mesh_counts("palace.msh", blocks(changed, size))


def test_a_mesh_of_second_order_is_counted():
    """Its triangles have 6 nodes and its tetrahedra 10, under codes of their own."""
    second = ONE_TETRAHEDRON.replace("1 2 2 1 1 1 2 3", "1 9 2 1 1 1 2 3 1 2 3")
    second = second.replace("2 4 2 2 2 1 2 3 4", "2 11 2 2 2 1 2 3 4 1 2 3 4 1 2")
    found = mesh_counts("palace.msh", blocks(second.encode(), 1 << 20))
    assert found == MeshCounts(4, 1)


# ---- A mesh Palace saved --------------------------------------------------------------------------------


@pytest.mark.parametrize("tetrahedra", [1, 8, 1000])
@pytest.mark.parametrize("size", [100, 1 << 20])
def test_a_saved_mesh_counts_the_elements_that_are_solved(tetrahedra, size):
    """Of a refined mesh the elements that were refined are not solved themselves; both MFEM formats are counted."""
    meshes = [nonconforming_mesh(tetrahedra)]
    meshes += [
        conforming_mesh(tetrahedra, version) for version in ("v1.0", "v1.2", "v1.3")
    ]
    for text in meshes:
        expected = MeshCounts(None, tetrahedra)
        assert mesh_counts("palace.mesh", blocks(text, size)) == expected
        packed = gzip.compress(text)
        assert mesh_counts("palace.meshgz", blocks(packed, size)) == expected


REFINED = nonconforming_mesh(15)
"""One element, refined into eight, of which the first is refined into eight again."""


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # The number of elements is not the one stated, in either direction, or there is none.
        (b"elements\n17\n", b"elements\n16\n"),
        (b"elements\n17\n", b"elements\n18\n"),
        (b"elements\n17\n", b"elements\n0\n"),
        (b"elements\n17\n", b"elements\n99999999999\n"),
        # Another format, version, dimension or order of the head.
        (b"MFEM NC mesh v1.0", b"MFEM NC mesh v1.1"),
        (b"MFEM NC mesh v1.0", b"MFEM mesh v1.1"),
        (b"MFEM NC mesh v1.0", b"MFEM mesh v1.0"),
        (b"MFEM NC mesh v1.0", b"MFEM NURBS mesh v1.0"),
        (b"dimension\n3", b"dimension\n2"),
        (b"rank\n0", b"rank\n1"),
        (b"\nelements", b"\nboundary\n0\nelements"),
        # A row of another geometry or refinement, or two rows on one line.
        (b"\n0 1 4 0 0 1 2 3\n", b"\n0 1 5 0 0 1 2 3 4 5 6 7\n"),
        (b"\n0 1 4 0 0 1 2 3\n", b"\n0 1 4 0 0 1 2 3 4\n"),
        (b"\n0 1 4 0 0 1 2 3\n", b"\n1 1 4 0 0 1 2 3\n"),
        (b"\n0 1 4 0 0 1 2 3\n0 1", b"\n0 1 4 0 0 1 2 3 0 1"),
        (b"-1 1 4 7 1 2", b"-1 1 4 3 1 2"),
        # A child that is not there, or that two elements name, which would be solved twice.
        (b"-1 1 4 7 9 10", b"-1 1 4 7 17 10"),
        (b"-1 1 4 7 9 10", b"-1 1 4 7 8 10"),
        (b"-1 1 4 7 9 10", b"-1 1 4 7 10 10"),
        # The end is missing.
        (REFINED[REFINED.index(b"\n\n# attr geom nodes") :], b""),
        (REFINED[REFINED.index(b"\n\n# attr geom nodes") :], b"\n"),
    ],
)
def test_a_saved_mesh_that_could_be_counted_otherwise_is_refused(old, new):
    """What Palace would solve on is counted, or the file is not taken, whatever blocks it comes in."""
    assert old in REFINED
    changed = REFINED.replace(old, new, 1)
    for size in (50, 1 << 20):
        with pytest.raises(ValueError, match=r"^(does not|has|ends|states|refines)"):
            mesh_counts("palace.mesh", blocks(changed, size))


def test_an_unused_place_in_a_refined_mesh_is_not_counted():
    """MFEM keeps the place of an element it removed, as a row without a geometry."""
    text = REFINED.replace(b"elements\n17\n", b"elements\n18\n")
    text = text.replace(b"\n\n# attr", b"\n0 1 -1\n\n# attr")
    assert mesh_counts("palace.mesh", blocks(text, 100)) == MeshCounts(None, 15)


def test_a_mesh_without_a_tetrahedron_is_refused():
    """There would be nothing to solve on."""
    surface = ONE_TETRAHEDRON.replace(
        "$Elements\n2\n1 2 2 1 1 1 2 3\n2 4 2 2 2 1 2 3 4\n",
        "$Elements\n1\n1 2 2 1 1 1 2 3\n",
    ).encode()
    unused = REFINED[: REFINED.index(b"17\n")] + b"1\n0 1 -1\n\nmfem_mesh_end\n"
    for name, text in (("palace.msh", surface), ("palace.mesh", unused)):
        with pytest.raises(ValueError, match="holds no tetrahedron"):
            mesh_counts(name, blocks(text, 1 << 20))


def test_a_compressed_mesh_is_one_whole_gzip_file():
    """MFEM reads what follows the first member too, so nothing may; nor is a file taken by its name alone."""
    whole = gzip.compress(REFINED)
    for data in (
        whole + b"x",
        whole + gzip.compress(REFINED),
        whole[:-1],
        whole[:60],
        b"",
        REFINED,
    ):
        for size in (len(whole), 40, 1 << 20):
            with pytest.raises(
                ValueError, match=r"^(holds bytes|ends before|is not a)"
            ):
                mesh_counts("palace.meshgz", blocks(data, size))
    with pytest.raises(ValueError, match="does not start as a mesh Palace saves"):
        mesh_counts("palace.mesh", blocks(whole + b"\n", 1 << 20))
