"""What the check reads in a mesh file, and which files it does not take as a mesh.

``palace.msh`` is the text Gmsh writes for ``mesh()``; ``palace.meshgz`` and ``palace.mesh`` are meshes Palace saved
(``palace_saved_mesh_support``).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from palace_saved_mesh_support import (
    MEMBER_HEAD,
    OTHER_HEADS,
    SAVED_END,
    SPOILED,
    compressed,
    member,
    refined_mesh,
)

from scgsim.palace.input_package.mesh_file import (
    MeshContents,
    MeshGroup,
    mesh_contents,
)


def blocks(data: bytes, size: int):
    """``data`` in blocks of ``size`` bytes."""
    return (data[start : start + size] for start in range(0, len(data), size))


# ---- The mesh SCGSim built ------------------------------------------------------------------------------

BUILT = """$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
2
2 1 "face"
3 2 "volume"
$EndPhysicalNames
$Nodes
4
1 0 0 0
2 1 0 0
3 0 1 0
4 0 0 1
$EndNodes
$Elements
2
1 2 2 1 7 1 2 3
2 4 2 2 9 1 2 3 4
$EndElements
"""
"""A mesh file as Gmsh writes it: 4 nodes, 1 triangle, 1 tetrahedron."""
FACE, VOLUME = (
    MeshGroup(1, "face", frozenset({7})),
    MeshGroup(1, "volume", frozenset({9})),
)
BUILT_CONTENTS = MeshContents(4, 1, {(2, 1): FACE, (3, 2): VOLUME})


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("2.2 0 8", "4.1 0 8"),
        ("2.2 0 8\n", "2.2 0 8\nby someone, in a folder\n"),
        ("2.2 0 8", "2.2 1 8"),
        ("$Nodes\n4\n", "$Nodes\n3\n"),
        ("$Nodes\n4\n", "$Nodes\n4 \n"),
        ("$Elements\n2\n", "$Elements\n1\n"),
        ("$PhysicalNames\n2\n", "$PhysicalNames\n3\n"),
        ('3 2 "volume"', '2 1 "volume"'),
        ('3 2 "volume"', '1 2 "volume"'),
        # Two elements on one line, which a reader of words sees and one of lines does not.
        ("1 2 3\n2 4 2", "1 2 3 2 4 2"),
        ("2 4 2 2 9 1 2 3 4", "2 4 2 2 9 1 2 3 4 5"),
        ("2 4 2 2 9 1 2 3 4", "2 5 2 2 9 1 2 3 4 1 2 3 4"),
        # Elements of two orders, of which Palace would take the higher for all.
        ("2 4 2 2 9 1 2 3 4", "2 11 2 2 9 1 2 3 4 1 2 3 4 1 2"),
        # A node without its number and three finite coordinates, or with the number of another.
        ("2 1 0 0\n", "2 1 0\n"),
        ("2 1 0 0\n", "2 1 0 0 0\n"),
        ("2 1 0 0\n", "2 1 0 0.0.0\n"),
        ("2 1 0 0\n", "2 1 0 e\n"),
        ("2 1 0 0\n", "2 1 0 nan\n"),
        ("2 1 0 0\n", "2 1 0 -inf\n"),
        ("2 1 0 0\n", "2 1 0 1e999\n"),
        ("2 1 0 0\n", "\n"),
        ("2 1 0 0\n", "x 1 0 0\n"),
        ("2 1 0 0\n", "3 1 0 0\n"),
        ("4 0 0 1\n", "5 0 0 1\n"),
        # An element that names a node the file does not have.
        ("1 2 2 1 7 1 2 3\n", "1 2 2 1 7 1 2 5\n"),
        ("2 4 2 2 9 1 2 3 4\n", "2 4 2 2 9 1 2 3 5\n"),
        ("2 4 2 2 9 1 2 3 4\n", "2 4 2 2 9 0 2 3 4\n"),
        ("2 4 2 2 9 1 2 3 4\n", "2 4 2 2 9 1 2 3 40\n"),
        ("$EndElements\n", "$EndElements\n$Elements\n0\n$EndElements\n"),
        ("$EndNodes\n", "$EndNodes\nmore\n"),
        ("$EndElements\n", "$EndElements"),
        ("$EndElements\n", ""),
    ],
)
def test_a_mesh_that_could_be_read_otherwise_is_refused(old, new):
    """The contents are what Palace reads, so only the text mesh() writes is taken, whatever blocks it comes in."""
    good = BUILT.encode()
    changed = BUILT.replace(old, new, 1).encode()
    assert changed != good
    for size in (1, 7, 1 << 20):
        assert mesh_contents("palace.msh", blocks(good, size)) == BUILT_CONTENTS
        with pytest.raises(ValueError, match=r"^(does not|has|ends)"):
            mesh_contents("palace.msh", blocks(changed, size))


def test_a_mesh_of_second_order_is_counted():
    """Its triangles have 6 nodes and its tetrahedra 10, under codes of their own."""
    second = BUILT.replace("1 2 2 1 7 1 2 3", "1 9 2 1 7 1 2 3 1 2 3")
    second = second.replace("2 4 2 2 9 1 2 3 4", "2 11 2 2 9 1 2 3 4 1 2 3 4 1 2")
    found = mesh_contents("palace.msh", blocks(second.encode(), 1 << 20))
    assert found == BUILT_CONTENTS._replace(order=2)


def test_a_group_has_the_elements_and_entities_of_its_dimension_and_attribute():
    """A name without elements, elements without a name and an entity in two groups are all there to compare."""
    text = BUILT.replace('2\n2 1 "face"', '3\n2 1 "face"\n2 5 "empty"')
    text = text.replace(
        "$Elements\n2\n", "$Elements\n4\n3 2 2 1 8 1 2 3\n4 2 2 3 7 1 2 3\n"
    )
    assert mesh_contents("palace.msh", blocks(text.encode(), 100)).groups == {
        (2, 1): MeshGroup(2, "face", frozenset({7, 8})),
        (2, 3): MeshGroup(1, None, frozenset({7})),
        (2, 5): MeshGroup(0, "empty"),
        (3, 2): VOLUME,
    }


def test_a_coordinate_is_any_finite_number():
    """Gmsh writes the shortest text of each: whole numbers, fractions and powers of ten, of either sign."""
    text = BUILT.replace("2 1 0 0\n", "2 -1.5e-3 +2. .5E2\n")
    assert mesh_contents("palace.msh", blocks(text.encode(), 100)) == BUILT_CONTENTS


@pytest.mark.parametrize("nodes", [7, 10, 199, 1000])
def test_an_element_names_nodes_up_to_the_last_one(nodes):
    """The number of nodes has any digits, and each node from 1 to the last one can be a corner."""
    rows = "".join(f"{number} {number} 0 0\n" for number in range(1, nodes + 1))
    text = BUILT.replace(
        "$Nodes\n4\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 1\n", f"$Nodes\n{nodes}\n{rows}"
    )
    corners = [f"{number} 1 2 3" for number in range(1, nodes + 1)]
    elements = "".join(
        f"{number} 4 2 2 9 {each}\n" for number, each in enumerate(corners, 1)
    )
    start = text.index("$Elements\n")
    whole = f"{text[:start]}$Elements\n{nodes}\n{elements}$EndElements\n"
    found = mesh_contents("palace.msh", blocks(whole.encode(), 100))
    assert (found.nodes, found.tetrahedra) == (nodes, nodes)
    for wrong in (nodes + 1, 10 * nodes, 0):
        other = whole.replace(f" 9 {nodes} 1 2 3\n", f" 9 {wrong} 1 2 3\n")
        with pytest.raises(ValueError, match="names a node it does not have"):
            mesh_contents("palace.msh", blocks(other.encode(), 1 << 20))


# ---- A mesh Palace saved --------------------------------------------------------------------------------


@pytest.mark.parametrize("tetrahedra", [1, 8, 1002])
@pytest.mark.parametrize("size", [100, 1 << 20])
def test_a_saved_mesh_counts_the_elements_that_are_solved(tetrahedra, size):
    """Of a refined mesh the elements that were refined are not solved; before that there was one, with one surface."""
    text = refined_mesh(tetrahedra)
    expected = MeshContents(
        None, tetrahedra, {(3, 1): MeshGroup(1), (2, 2): MeshGroup(1)}
    )
    assert mesh_contents("palace.mesh", blocks(text, size)) == expected
    for packed in (member(text), compressed(text)):
        assert mesh_contents("palace.meshgz", blocks(packed, size)) == expected


REFINED = refined_mesh(15)
"""One element, refined into eight, of which the first is refined into eight again."""
NODES = REFINED.index(b"\n# mesh curvature")
PARENTS = REFINED.index(b"\n# vert_id")
BOUNDARY = REFINED.index(b"\n# attr geom nodes")
SOLVED = b"\n0 1 4 0 4 1 7 8\n"
"""The first element that is solved: the second of the eight."""


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # The number of elements is not the one stated, in either direction, or there is none.
        (b"elements\n17\n", b"elements\n16\n"),
        (b"elements\n17\n", b"elements\n18\n"),
        (b"elements\n17\n", b"elements\n0\n"),
        (b"elements\n17\n", b"elements\n999999999\n"),
        (b"elements\n17\n", b"elements\n99999999999\n"),
        # Another format, version, dimension or order of the head.
        (b"MFEM NC mesh v1.0", b"MFEM NC mesh v1.1"),
        (b"MFEM NC mesh v1.0", b"MFEM mesh v1.0"),
        (b"MFEM NC mesh v1.0", b"MFEM NURBS mesh v1.0"),
        (b"dimension\n3", b"dimension\n2"),
        (b"rank\n0", b"rank\n1"),
        (b"\nelements", b"\nboundary\n0\nelements"),
        # A row of another geometry or refinement, or two rows on one line.
        (SOLVED, b"\n0 1 5 0 4 1 7 8 0 1 2 3\n"),
        (SOLVED, SOLVED[:-1] + b" 5\n"),
        (SOLVED, b"\n1" + SOLVED[2:]),
        (SOLVED, SOLVED[:-1] + b" "),
        (b"-1 1 4 7 1 2", b"-1 1 4 3 1 2"),
        # A child that is not there, or that two elements name, which would be solved twice, or itself.
        (b"-1 1 4 7 9 10", b"-1 1 4 7 17 10"),
        (b"-1 1 4 7 9 10", b"-1 1 4 7 8 10"),
        (b"-1 1 4 7 9 10", b"-1 1 4 7 10 10"),
        (b"-1 1 4 7 9 10", b"-1 1 4 7 1 10"),
        # The other sections hold what they state, in their order.
        (b"boundary\n4\n", b"boundary\n5\n"),
        (b"boundary\n4\n", b"boundary\n3\n"),
        (b"boundary\n4\n", b"boundary\n61\n"),
        (b"\n2 2 1 7 8\n", b"\n2 3 1 7 8 2\n"),
        (b"vertex_parents\n12\n", b"vertex_parents\n13\n"),
        (b"\n4 0 1\n", b"\n4 0\n"),
        (b"VDim: 3", b"VDim: 2"),
        (b"Ordering: 1", b"Ordering: 0"),
        # A node without three finite coordinates.
        (b"\n3 0 0.5\n", b"\n3 0 one\n"),
        (b"\n3 0 0.5\n", b"\n3 0\n"),
        (b"\n3 0 0.5\n", b"\n3 0 0.5 0\n"),
        (b"\n3 0 0.5\n", b"\n3 0 e\n"),
        (b"\n3 0 0.5\n", b"\n3 0 1e999\n"),
        # Fewer or more nodes than the elements have, or the number of one that is not there.
        (b"\n3 0 0.5\n", b"\n"),
        (b"\n3 0 0.5\n", b"\n3 0 0.5\n1 1 1\n"),
        (SOLVED, b"\n0 1 4 0 4 16 7 8\n"),
        (SOLVED, b"\n0 1 4 0 4 9999999999 7 8\n"),
        (b"\n2 2 1 7 8\n", b"\n2 2 1 7 16\n"),
        (b"\n4 0 1\n", b"\n4 0 16\n"),
        (b"nodes\nFinite", b"coordinates\nFinite"),
        # The file is cut short, or does not end where the mesh does.
        (REFINED[BOUNDARY:], b""),
        (REFINED[PARENTS:], b""),
        (REFINED[NODES:], b""),
        (REFINED[NODES:], SAVED_END.encode()),
        (REFINED[BOUNDARY:NODES], b""),
        (REFINED[PARENTS:NODES], b""),
        (SAVED_END.encode(), b""),
        (SAVED_END.encode(), b"\n"),
        (SAVED_END.encode(), SAVED_END.encode() + b"more\n"),
    ],
)
def test_a_saved_mesh_that_could_be_read_otherwise_is_refused(old, new):
    """What Palace would solve on is counted, or the file is not taken, whatever blocks it comes in."""
    assert old in REFINED
    require_refused(REFINED.replace(old, new, 1))


def require_refused(changed: bytes) -> None:
    """The mesh ``changed`` is refused with a reason, whatever blocks it comes in."""
    for size in (50, 1 << 20):
        with pytest.raises(
            ValueError, match=r"^(does not|has|ends|states|refines|names|gives)"
        ):
            mesh_contents("palace.mesh", blocks(changed, size))


@pytest.mark.parametrize("spoil", SPOILED.values(), ids=SPOILED)
def test_nothing_in_a_saved_mesh_is_passed_over(spoil):
    """Text MFEM does not write, and numbers that do not fit the elements, which it reads without a word."""
    require_refused(spoil(REFINED))


@pytest.mark.parametrize("order", [1, 2])
def test_a_saved_mesh_has_the_nodes_of_its_order(order):
    """Second-order elements have one on each edge too, and an edge beside smaller elements is one of its own."""
    text = refined_mesh(15, order=order)
    assert mesh_contents("palace.mesh", blocks(text, 100)).order == order
    for wrong in (
        text.replace(b"\n1 0 0.5\n", b"\n"),
        text.replace(b"P%d" % order, b"P3"),
    ):
        with pytest.raises(ValueError, match="has the coordinates of [0-9]+ nodes"):
            mesh_contents("palace.mesh", blocks(wrong, 100))


def test_a_mesh_mfem_wrote_is_read():
    """Two second-order elements, of which MFEM 4.10 refined the first, so the face between them has smaller ones.

    MFEM wrote the file without MPI and so without the ``rank`` that Palace writes.
    """
    path = Path(__file__).parent / "fixtures" / "mfem_second_order.mesh"
    text = path.read_text(encoding="ascii").encode()
    text = text.replace(b"dimension\n3\n", b"dimension\n3\n\nrank\n0\n")
    assert mesh_contents("palace.mesh", blocks(text, 1 << 20)) == MeshContents(
        nodes=None,
        tetrahedra=9,
        groups={
            (3, 1): MeshGroup(1),
            (3, 2): MeshGroup(1),
            (2, 3): MeshGroup(6),
            (2, 4): MeshGroup(1),
        },
        order=2,
    )
    for spoil in (
        "a part of a surface missing",
        "a node between two others not stated",
    ):
        require_refused(SPOILED[spoil](text))
    # MFEM takes the four smaller triangles and passes over the large one, whatever it says.
    large = b"\n4 2 1 3 2\n"
    assert text.count(large) == 1
    require_refused(text.replace(large, b"\n5 2 1 3 2\n"))


def test_elements_refined_without_an_end_are_refused():
    """Two elements that are each a part of the other are never solved, however well the rest fits."""
    loop = b"-1 1 4 7 18 19 20 21 22 23 24 25\n-1 1 4 7 17 26 27 28 29 30 31 32\n"
    rows = loop + b"0 1 4 0 4 1 7 8\n" * 14
    text = REFINED[:BOUNDARY].replace(b"elements\n17\n", b"elements\n33\n") + rows
    with pytest.raises(ValueError, match="refines an element into itself"):
        mesh_contents("palace.mesh", blocks(text + REFINED[BOUNDARY:], 1 << 20))


def test_a_mesh_without_a_tetrahedron_is_refused():
    """There would be nothing to solve on."""
    surface = BUILT.replace("$Elements\n2\n", "$Elements\n1\n")
    surface = surface.replace("2 4 2 2 9 1 2 3 4\n", "").encode()
    with pytest.raises(ValueError, match="holds no tetrahedron"):
        mesh_contents("palace.msh", blocks(surface, 1 << 20))


def test_a_compressed_mesh_is_read_to_the_end_of_its_compression():
    """Each member ends with a checksum and the length of its text; nor is a file taken by its name alone."""
    whole, one = compressed(REFINED), member(REFINED)
    for data in (
        # The trailer of the last member is cut short or missing, and so is a member or two.
        whole[:-1],
        whole[:-8],
        whole[: -len(member(b""))][:-1],
        whole[: -len(member(b"")) + 5],
        one[:-8],
        member(REFINED.removesuffix(SAVED_END.encode())),
        whole[:60],
        # The text does not have the checksum the trailer states.
        one[:-8] + bytes(8),
        # Something follows the mesh.
        whole + b"x",
        whole + one,
        whole + member(b"") * 16,
        b"",
        REFINED,
    ):
        for size in (len(whole), 40, 1 << 20):
            with pytest.raises(ValueError, match=r"^(does not|ends|is not a|is comp)"):
                mesh_contents("palace.meshgz", blocks(data, size))
    with pytest.raises(ValueError, match="does not start as a mesh Palace refined"):
        mesh_contents("palace.mesh", blocks(whole + b"\n", 1 << 20))


@pytest.mark.parametrize("head", OTHER_HEADS.values(), ids=OTHER_HEADS)
def test_a_part_of_a_compressed_mesh_holds_only_its_text(head):
    """Any of the three parts could carry more than its text in its header, which no reader of the text sees."""
    end = SAVED_END.encode()
    parts = [REFINED.removesuffix(end), end, b""]
    for place in range(3):
        data = b"".join(
            member(text, head) if number == place else member(text)
            for number, text in enumerate(parts)
        )
        for size in (3, 1 << 20):
            with pytest.raises(ValueError, match="no file name, time or comment"):
                mesh_contents("palace.meshgz", blocks(data, size))


@pytest.mark.parametrize("size", [1, 9, 10, 11, 1 << 20])
def test_a_compressed_mesh_comes_in_any_blocks(size):
    """The head of a part can be cut in two; zlib marks it with the system, 3 on Linux and 19 on macOS."""
    for system in (b"\x03", b"\x13"):
        data = compressed(REFINED).replace(MEMBER_HEAD, MEMBER_HEAD[:-1] + system)
        assert mesh_contents("palace.meshgz", blocks(data, size)).tetrahedra == 15
