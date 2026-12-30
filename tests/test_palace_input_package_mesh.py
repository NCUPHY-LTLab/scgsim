"""What the check reads in a mesh file, and which files it does not take as a mesh.

``palace.msh`` is the text Gmsh writes for ``mesh()``; ``palace.meshgz`` and ``palace.mesh`` are meshes Palace saved
(``palace_saved_mesh_support``).
"""

from __future__ import annotations

import tracemalloc
from math import sqrt
from pathlib import Path

import numpy as np
import pytest
from palace_mesh_file_support import mesh_text
from palace_saved_mesh_support import (
    MEMBER_HEAD,
    OTHER_HEADS,
    SAVED_END,
    SPOILED,
    SPOILED_FIRST,
    by_processes,
    compressed,
    compressed_by,
    exchanged,
    member,
    refined_mesh,
)

from scgsim.palace.input_package.mesh_file import (
    Box,
    MeshContents,
    MeshGroup,
    MeshSurfaces,
    mesh_contents,
)
from scgsim.palace.input_package.packed_mesh import unpacked


def counted(contents: MeshContents) -> tuple:
    """The solved elements, the elements of each group before refinement, and the order of them."""
    groups = {key: group.elements for key, group in contents.groups.items()}
    return contents.tetrahedra, groups, contents.order


def whole(contents: MeshContents) -> tuple:
    """All of ``contents``, with its surfaces and its box as lists, which compare as one value."""
    arrays = (*contents.surfaces, *contents.box)
    return *contents._replace(surfaces=None, box=None), *map(np.ndarray.tolist, arrays)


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
5
1 2 2 1 7 1 2 3
2 2 2 1 7 1 2 4
3 2 2 1 7 1 3 4
4 2 2 1 7 2 3 4
5 4 2 2 9 1 2 3 4
$EndElements
"""
"""A mesh file as Gmsh writes it: 4 nodes, 1 tetrahedron and its 4 faces."""
FACE, VOLUME = (
    MeshGroup(4, "face", frozenset({7})),
    MeshGroup(1, "volume", frozenset({9})),
)
LENGTHS = {
    "unit": "um",
    "interpretation": "primary-corner chords, not curved edge lengths",
    "count": 6,
    "minimum": 1.0,
    "maximum": pytest.approx(sqrt(2), rel=1e-15),
    "mean": pytest.approx((1 + sqrt(2)) / 2, rel=1e-15),
}
"""The edges of the tetrahedron: three along the axes, and three across."""


def region(dimension: int, attribute: int, code: str, group: MeshGroup, lengths: dict):
    """What the statistics say of one physical group."""
    return {
        "dimension": dimension,
        "attribute": attribute,
        "name": group.name,
        "element_count": group.elements,
        "element_types": {code: group.elements},
        "corner_chord_edge_lengths": lengths,
    }


def element_types(*types: tuple[int, str, int, int, int, int]) -> list[dict]:
    """The statistics' list of element types, each with these six values and as many corners as its shape has."""
    fields = ("code", "name", "dimension", "order", "nodes_per_element", "count")
    return [
        {**dict(zip(fields, values, strict=True)), "primary_nodes": values[2] + 1}
        for values in types
    ]


BUILT_STATISTICS = {
    "node_count": 4,
    "element_count": 5,
    "element_types": element_types(
        (2, "Triangle 3", 2, 1, 3, 4), (4, "Tetrahedron 4", 3, 1, 4, 1)
    ),
    "physical_regions": [
        region(2, 1, "2", FACE, LENGTHS),
        region(3, 2, "4", VOLUME, LENGTHS),
    ],
    "tetrahedral_topology": {"vertices": 4, "edges": 6, "faces": 4, "tetrahedra": 1},
    "corner_chord_edge_lengths": LENGTHS,
}
BUILT_PLACES = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], dtype=float)
BUILT_CONTENTS = MeshContents(
    4,
    1,
    {(2, 1): FACE, (3, 2): VOLUME},
    1,
    MeshSurfaces(
        BUILT_PLACES,
        np.array([(1, 0, 1, 2), (1, 0, 1, 3), (1, 0, 2, 3), (1, 1, 2, 3)]),
    ),
    BUILT_STATISTICS,
    Box(np.zeros(3), np.ones(3)),
)


def test_the_statistics_count_a_shared_corner_edge_and_face_once():
    """Two tetrahedra with one face in common, each in a group of its own, of the second order.

    A node between two corners is a node and no corner, and lengths go from corner to corner.
    """
    places = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]
    corners = [(0, 1, 2, 3), (4, 3, 2, 1)]
    middles: dict[tuple[int, ...], int] = {}

    def nodes(element: tuple[int, ...], edges: list[tuple[int, int]]) -> str:
        found = [middle(element[a], element[b]) for a, b in edges]
        return " ".join(str(node + 1) for node in (*element, *found))

    def middle(first: int, second: int) -> int:
        edge = min(first, second), max(first, second)
        if edge not in middles:
            middles[edge] = len(places)
            ends = zip(places[first], places[second], strict=True)
            places.append(tuple((a + b) / 2 for a, b in ends))
        return middles[edge]

    faces = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (4, 3, 2), (4, 3, 1), (4, 2, 1)]
    rows = [f"9 2 1 7 {nodes(face, [(0, 1), (1, 2), (0, 2)])}" for face in faces]
    edges = [(0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)]
    rows += [
        f"11 2 {group} 9 {nodes(element, edges)}"
        for group, element in enumerate(corners, 1)
    ]
    text = "\n".join(
        [
            "$MeshFormat\n2.2 0 8\n$EndMeshFormat",
            '$PhysicalNames\n3\n2 1 "face"\n3 1 "one"\n3 2 "two"\n$EndPhysicalNames',
            f"$Nodes\n{len(places)}",
            *(f"{n} {x} {y} {z}" for n, (x, y, z) in enumerate(places, 1)),
            f"$EndNodes\n$Elements\n{len(rows)}",
            *(f"{n} {row}" for n, row in enumerate(rows, 1)),
            "$EndElements\n",
        ]
    )
    statistics = mesh_contents("palace.msh", blocks(text.encode(), 100)).statistics
    assert statistics["tetrahedral_topology"] == {
        "vertices": 5,
        "edges": 9,
        "faces": 7,
        "tetrahedra": 2,
    }
    assert statistics["node_count"] == 14
    assert statistics["element_types"] == element_types(
        (9, "Triangle 6", 2, 2, 6, 6), (11, "Tetrahedron 10", 3, 2, 10, 2)
    )
    # The edges from the fifth node are as long as the ones across: 3 of 1 and 6 of the root of 2.
    chords = [
        found["corner_chord_edge_lengths"] for found in statistics["physical_regions"]
    ]
    assert [found["count"] for found in chords] == [9, 6, 6]
    assert [found["minimum"] for found in chords] == pytest.approx([1, 1, sqrt(2)])
    whole = statistics["corner_chord_edge_lengths"]
    assert whole["count"] == 9
    assert whole["mean"] == pytest.approx((3 + 6 * sqrt(2)) / 9)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("2.2 0 8", "4.1 0 8"),
        ("2.2 0 8\n", "2.2 0 8\nby someone, in a folder\n"),
        ("2.2 0 8", "2.2 1 8"),
        ("$Nodes\n4\n", "$Nodes\n3\n"),
        ("$Nodes\n4\n", "$Nodes\n4 \n"),
        ("$Elements\n5\n", "$Elements\n4\n"),
        ("$PhysicalNames\n2\n", "$PhysicalNames\n3\n"),
        ('3 2 "volume"', '2 1 "volume"'),
        ('3 2 "volume"', '1 2 "volume"'),
        # Two elements on one line, which a reader of words sees and one of lines does not.
        ("2 3 4\n5 4 2", "2 3 4 5 4 2"),
        ("5 4 2 2 9 1 2 3 4", "5 4 2 2 9 1 2 3 4 5"),
        ("5 4 2 2 9 1 2 3 4", "5 5 2 2 9 1 2 3 4 1 2 3 4"),
        # Elements of two orders, of which Palace would take the higher for all.
        ("5 4 2 2 9 1 2 3 4", "5 11 2 2 9 1 2 3 4 1 2 3 4 1 2"),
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
        ("5 4 2 2 9 1 2 3 4\n", "5 4 2 2 9 1 2 3 5\n"),
        ("5 4 2 2 9 1 2 3 4\n", "5 4 2 2 9 0 2 3 4\n"),
        ("5 4 2 2 9 1 2 3 4\n", "5 4 2 2 9 1 2 3 40\n"),
        # An element that names a node twice, which has no volume or no area.
        ("5 4 2 2 9 1 2 3 4\n", "5 4 2 2 9 1 2 3 3\n"),
        ("4 2 2 1 7 2 3 4\n", "4 2 2 1 7 2 3 3\n"),
        # A tetrahedron before a triangle, which Gmsh does not write.
        (
            "4 2 2 1 7 2 3 4\n5 4 2 2 9 1 2 3 4\n",
            "4 4 2 2 9 1 2 3 4\n5 2 2 1 7 2 3 4\n",
        ),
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
        found = mesh_contents("palace.msh", blocks(good, size))
        assert whole(found) == whole(BUILT_CONTENTS)
        with pytest.raises(ValueError, match=r"^(does not|has|ends)"):
            mesh_contents("palace.msh", blocks(changed, size))


def second_order(tetrahedron: str = "1 2 3 4 5 6 7 8 9 10") -> bytes:
    """``BUILT`` of second order, with a node on each edge: a triangle has 6 and a tetrahedron 10."""
    middles = "".join(f"{node} 0.5 0 0\n" for node in range(5, 11))
    text = BUILT.replace("$Nodes\n4\n", "$Nodes\n10\n")
    text = text.replace("$EndNodes", f"{middles}$EndNodes").replace(
        " 2 2 1 7", " 9 2 1 7"
    )
    for corners, edges in (("1 2 3", "5 6 7"), ("1 2 4", "5 10 8")):
        text = text.replace(f" 7 {corners}\n", f" 7 {corners} {edges}\n")
    for corners, edges in (("1 3 4", "7 9 8"), ("2 3 4", "6 9 10")):
        text = text.replace(f" 7 {corners}\n", f" 7 {corners} {edges}\n")
    return text.replace("5 4 2 2 9 1 2 3 4", f"5 11 2 2 9 {tetrahedron}").encode()


def test_a_mesh_of_second_order_is_counted():
    """Its elements have codes of their own, and each of their nodes is another one, not only the corners.

    With the nodes of two edges exchanged, MFEM would read a tetrahedron of another shape than its faces have.
    """
    found = mesh_contents("palace.msh", blocks(second_order(), 1 << 20))
    types = element_types(
        (9, "Triangle 6", 2, 2, 6, 4), (11, "Tetrahedron 10", 3, 2, 10, 1)
    )
    regions = [region(2, 1, "9", FACE, LENGTHS), region(3, 2, "11", VOLUME, LENGTHS)]
    # Its corners, and what is counted of them, are those of the straight one.
    statistics = {
        **BUILT_STATISTICS,
        "node_count": 10,
        "element_types": types,
        "physical_regions": regions,
    }
    expected = BUILT_CONTENTS._replace(
        nodes=10,
        order=2,
        surfaces=BUILT_CONTENTS.surfaces._replace(places=found.surfaces.places),
        statistics=statistics,
    )
    assert whole(found) == whole(expected)
    assert (found.surfaces.places[:4] == BUILT_PLACES).all()
    assert len(found.surfaces.places) == 10
    for twice in (
        "1 2 3 4 5 6 7 8 9 9",
        "1 2 3 3 5 6 7 8 9 10",
        "1 2 3 4 1 6 7 8 9 10",
    ):
        with pytest.raises(ValueError, match="names a node twice"):
            mesh_contents("palace.msh", blocks(second_order(twice), 1 << 20))
    exchanged_nodes = second_order("1 2 3 4 5 6 7 8 10 9")
    with pytest.raises(ValueError, match="so the mesh is cut open or overlaps"):
        mesh_contents("palace.msh", blocks(exchanged_nodes, 1 << 20))


PAIR = {
    "face 1 2 3": "2 2 1 7 1 2 3",
    "face 1 2 4": "2 2 1 7 1 2 4",
    "face 1 3 4": "2 2 1 7 1 3 4",
    "face 2 3 5": "2 2 1 7 2 3 5",
    "face 2 4 5": "2 2 1 7 2 4 5",
    "face 3 4 5": "2 2 1 7 3 4 5",
    "first": "4 2 2 9 1 2 3 4",
    "second": "4 2 2 9 2 3 4 5",
}
"""The elements of a mesh of two tetrahedra, which have the face 2 3 4 in common."""


@pytest.mark.parametrize("size", [1, 60, 1 << 20])
def test_a_face_is_on_a_surface_or_between_two_elements(size):
    """A face with neither is one where the mesh is cut open, however the rows are divided into blocks."""
    head = BUILT[: BUILT.index("$Elements")].replace("$Nodes\n4\n", "$Nodes\n5\n")
    head = head.replace("$EndNodes", "5 1 1 1\n$EndNodes")

    def read(elements: dict[str, str], head: str = head) -> MeshContents:
        rows = "".join(f"{n} {row}\n" for n, row in enumerate(elements.values(), 1))
        text = f"{head}$Elements\n{len(elements)}\n{rows}$EndElements\n"
        return mesh_contents("palace.msh", blocks(text.encode(), size))

    # The face between the two can be on a surface as well; and MFEM turns an element round that is inside out.
    for good in (
        PAIR,
        {"face 2 3 4": "2 2 1 8 2 3 4", **PAIR},
        PAIR | {"second": "4 2 2 9 3 2 4 5"},
    ):
        assert read(good).tetrahedra == 2
    cut = {
        "face 2 4 5": "2 2 1 7 2 6 5",
        "face 3 4 5": "2 2 1 7 3 6 5",
        "second": "4 2 2 9 2 3 6 5",
    }
    # Node 6 is at the place of node 4.
    six = head.replace("$Nodes\n5\n", "$Nodes\n6\n")
    six = six.replace("$EndNodes", "6 0 0 1\n$EndNodes")
    for changed in (cut, {"second": cut["second"]}, {"face 2 3 5": "2 2 1 7 2 3 4"}):
        with pytest.raises(ValueError, match="so the mesh is cut open or overlaps"):
            read(PAIR | changed, six if "second" in changed else head)


def test_a_group_has_the_elements_and_entities_of_its_dimension_and_attribute():
    """A name without elements, elements without a name and an entity in two groups are all there to compare."""
    text = BUILT.replace('2\n2 1 "face"', '3\n2 1 "face"\n2 5 "empty"')
    text = text.replace("2 2 2 1 7", "2 2 2 1 8").replace("3 2 2 1 7", "3 2 2 3 7")
    assert mesh_contents("palace.msh", blocks(text.encode(), 100)).groups == {
        (2, 1): MeshGroup(3, "face", frozenset({7, 8})),
        (2, 3): MeshGroup(1, None, frozenset({7})),
        (2, 5): MeshGroup(0, "empty"),
        (3, 2): VOLUME,
    }


def test_a_coordinate_is_any_finite_number():
    """Gmsh writes the shortest text of each: whole numbers, fractions and powers of ten, of either sign."""
    text = BUILT.replace("2 1 0 0\n", "2 -1.5e-3 +2. .5E2\n")
    statistics = mesh_contents("palace.msh", blocks(text.encode(), 100)).statistics
    longest = sqrt(1.5e-3**2 + 2**2 + 50**2)
    assert statistics["corner_chord_edge_lengths"]["maximum"] == pytest.approx(longest)


@pytest.mark.parametrize("elements", [2, 4, 40, 400])
def test_the_elements_name_each_node_and_no_other(elements):
    """The number of nodes has any digits.  A node no element names is one another node has taken the place of."""
    nodes, volumes, surfaces = 5 * elements // 2, [(2, 9)] * elements, [(1, 7)] * 3
    text = mesh_text(['2 1 "face"', '3 2 "volume"'], volumes, surfaces * elements)
    found = mesh_contents("palace.msh", blocks(text.encode(), 100))
    assert (found.nodes, found.tetrahedra) == (nodes, elements)
    head, start, rows = text.partition("$Elements\n")
    for other, reason in (
        (nodes + 1, "names a node it does not have"),
        (10 * nodes, "names a node it does not have"),
        (0, "names a node it does not have"),
        (1, "has a node that no tetrahedron names"),
    ):
        changed = head + start + rows.replace(f" {nodes} ", f" {other} ")
        with pytest.raises(ValueError, match=reason):
            mesh_contents("palace.msh", blocks(changed.encode(), 1 << 20))


# ---- A mesh Palace saved --------------------------------------------------------------------------------


@pytest.mark.parametrize("tetrahedra", [1, 8, 1002])
@pytest.mark.parametrize("size", [100, 1 << 20])
def test_a_saved_mesh_counts_the_elements_that_are_solved(tetrahedra, size):
    """Of a refined mesh the elements that were refined are not solved; before that there was one, with its 4 faces."""
    text = refined_mesh(tetrahedra)
    expected = tetrahedra, {(3, 1): 1, (2, 2): 4}, 1
    found = mesh_contents("palace.mesh", blocks(text, size))
    assert counted(found) == expected
    for packed in (member(text), compressed(text)):
        assert whole(mesh_contents("palace.meshgz", blocks(packed, size))) == whole(
            found
        )


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("tetrahedra", [2, 9, 16, 100])
def test_the_mesh_the_processes_of_palace_write_holds_the_same(tetrahedra, order):
    """From 0.20.0 Palace writes the file, and up to 0.18.1 MFEM did.  The mesh is the same, also when nothing was
    refined and in however many parts it is compressed."""
    text = refined_mesh(tetrahedra, TWO, order=order)
    expected = whole(mesh_contents("palace.mesh", blocks(text, 1 << 20)))
    other = by_processes(text)
    assert other != text
    for size in (100, 1 << 20):
        found = mesh_contents("palace.mesh", blocks(other, size))
        assert whole(found) == expected
    for processes in (1, 8, 64):
        packed = compressed_by(processes, other)
        found = mesh_contents("palace.meshgz", blocks(packed, 1000))
        assert whole(found) == expected


@pytest.mark.parametrize("order", [1, 2])
def test_a_saved_mesh_can_number_its_nodes_in_any_way(order):
    """A few nodes with numbers near the largest there can be take no more memory than the first few numbers."""
    regions = [
        {"dimension": 3, "attribute": 1, "element_count": 20},
        {"dimension": 2, "attribute": 2, "element_count": 60},
    ]
    most = 2**31 - 1
    text = refined_mesh(97, regions, order=order)
    sparse = refined_mesh(
        97,
        regions,
        order=order,
        number_of=lambda node: most - 10_000_019 * (200 - node),
    )
    assert len(sparse) > len(text)
    tracemalloc.start()
    found = mesh_contents("palace.mesh", blocks(sparse, 1 << 20))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert whole(found) == whole(mesh_contents("palace.mesh", blocks(text, 1 << 20)))
    assert peak < 20e6


def test_the_surfaces_of_a_saved_mesh_are_the_ones_before_refinement():
    """The four faces of the first element with its corners, and not with the nodes refinement made between them."""
    found = mesh_contents("palace.mesh", blocks(refined_mesh(15), 100)).surfaces
    assert found.places[:4].tolist() == BUILT_PLACES.tolist()
    faces = [[2, 0, 1, 2], [2, 0, 1, 3], [2, 0, 2, 3], [2, 1, 2, 3]]
    assert found.triangles.tolist() == faces


REFINED = refined_mesh(15)
"""One element, refined into eight, of which the first is refined into eight again."""
NODES = REFINED.index(b"\n# mesh curvature")
PARENTS = REFINED.index(b"\n# vert_id")
BOUNDARY = REFINED.index(b"\n# attr geom nodes")
TWO = [
    {"dimension": 3, "attribute": 1, "element_count": 2},
    {"dimension": 2, "attribute": 2, "element_count": 6},
]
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
        (b"boundary\n25\n", b"boundary\n26\n"),
        (b"boundary\n25\n", b"boundary\n24\n"),
        (b"boundary\n25\n", b"boundary\n61\n"),
        (b"\n2 2 1 7 8\n", b"\n2 3 1 7 8 2\n"),
        (b"vertex_parents\n12\n", b"vertex_parents\n13\n"),
        (b"\n4 0 1\n", b"\n4 0\n"),
        (b"VDim: 3", b"VDim: 2"),
        (b"Ordering: 1", b"Ordering: 0"),
        # A node without three finite coordinates.
        (b"\n0 0 1\n", b"\n0 0 one\n"),
        (b"\n0 0 1\n", b"\n0 0\n"),
        (b"\n0 0 1\n", b"\n0 0 1 0\n"),
        (b"\n0 0 1\n", b"\n0 0 e\n"),
        (b"\n0 0 1\n", b"\n0 0 1e999\n"),
        # Fewer or more nodes than the elements have, or the number of one that is not there.
        (b"\n0 0 1\n", b"\n"),
        (b"\n0 0 1\n", b"\n0 0 1\n1 1 1\n"),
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


BY_PROCESSES = by_processes(refined_mesh(16, TWO))
"""Two elements in the form of Palace 0.20.0; both are refined."""
MIXED = "one release of Palace"


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        # Neither MFEM nor Palace writes a file that is partly in the form of the other.
        (b"\n0 1 4 7 2 ", b"\n-1 1 4 7 2 ", MIXED),
        (b"\n# root element orientation\nroot_state\n2\n0\n0\n", b"", MIXED),
        (b"\n# root element", b"\n# by someone", MIXED),
        # One orientation for each first element, and of a tetrahedron it is 0.
        (b"root_state\n2\n0\n0\n", b"root_state\n1\n0\n", "orientation of 1 el"),
        (b"root_state\n2\n0\n0\n", b"root_state\n3\n0\n0\n0\n", "orientation of 3 el"),
        (b"root_state\n2\n0\n0\n", b"root_state\n2\n0\n", "the orientation 0"),
        (b"root_state\n2\n0\n0\n", b"root_state\n2\n0\n5\n", "the orientation 0"),
        (b"root_state\n2\n0\n0\n", b"root_state\n2\n0\n00\n", "the orientation 0"),
    ],
)
def test_a_mesh_of_two_writers_is_refused(old, new, reason):
    """The marks, the orientations and the count of the nodes between two others are all of one release or the other."""
    assert mesh_contents("palace.mesh", blocks(BY_PROCESSES, 1 << 20)).tetrahedra == 16
    changed = BY_PROCESSES.replace(old, new, 1)
    assert changed != BY_PROCESSES
    for size in (50, 1 << 20):
        with pytest.raises(ValueError, match=reason):
            mesh_contents("palace.mesh", blocks(changed, size))


def test_a_mesh_without_nodes_between_two_others_says_so_in_one_form_only():
    """Palace states that there are none, and MFEM leaves the section out."""
    none = b"\n# vert_id p1 p2\nvertex_parents\n0\n"
    of_mfem = refined_mesh(2, TWO)
    of_palace = by_processes(of_mfem)
    nodes = b"\n# mesh curvature"
    for changed in (
        of_mfem.replace(nodes, none + nodes),
        of_palace.replace(none, b""),
    ):
        with pytest.raises(ValueError, match=MIXED):
            mesh_contents("palace.mesh", blocks(changed, 1 << 20))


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
    require_refused(spoil(by_processes(REFINED)))


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("spoil", SPOILED_FIRST.values(), ids=SPOILED_FIRST)
def test_the_elements_of_a_saved_mesh_are_a_mesh(spoil, order):
    """Two elements with a face in common, of which the first is refined and the other one is spoiled."""
    text = refined_mesh(9, TWO, order=order)
    found = mesh_contents("palace.mesh", blocks(text, 1 << 20))
    assert counted(found) == (9, {(3, 1): 2, (2, 2): 6}, order)
    require_refused(spoil(text))


def test_the_nodes_of_a_saved_mesh_are_in_the_order_of_its_elements():
    """MFEM hands out the coordinates as it goes through the elements, so their order has to be the right one."""
    four = [{**TWO[0], "element_count": 4}, {**TWO[1], "element_count": 12}]
    text = refined_mesh(18, four)
    assert mesh_contents("palace.mesh", blocks(text, 1 << 20)).tetrahedra == 18
    with pytest.raises(ValueError, match="not in the middle of the two"):
        mesh_contents("palace.mesh", blocks(exchanged(text), 1 << 20))


def test_a_node_refinement_made_is_in_no_element_there_was_before():
    """The nodes from before the refinement come first in the file, which is how their places are found."""
    text = refined_mesh(9, TWO)
    for row in (b" 4 3 2 1\n", b" 4 2 1\n", b" 4 3 1\n", b" 4 3 2\n"):
        assert text.count(row) == 1
        text = text.replace(row, b" 5" + row[2:])
    with pytest.raises(ValueError, match="before refinement that refinement made"):
        mesh_contents("palace.mesh", blocks(text, 1 << 20))


@pytest.mark.parametrize("order", [1, 2])
def test_a_saved_mesh_has_the_nodes_of_its_order(order):
    """Second-order elements have one on each edge too, and an edge beside smaller elements is one of its own."""
    text = refined_mesh(15, order=order)
    assert mesh_contents("palace.mesh", blocks(text, 100)).order == order
    for wrong in (
        text.replace(b"\n0 0 1\n", b"\n"),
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
    found = mesh_contents("palace.mesh", blocks(text, 1 << 20))
    assert counted(found) == (9, {(3, 1): 1, (3, 2): 1, (2, 3): 6, (2, 4): 1}, 2)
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
    surface = BUILT.replace("$Elements\n5\n", "$Elements\n4\n")
    surface = surface.replace("5 4 2 2 9 1 2 3 4\n", "").encode()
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
        b"",
        REFINED,
    ):
        for size in (len(whole), 40, 1 << 20):
            with pytest.raises(ValueError, match=r"^(does not|ends|is not a)"):
                mesh_contents("palace.meshgz", blocks(data, size))
    with pytest.raises(ValueError, match="does not start as a mesh Palace refined"):
        mesh_contents("palace.mesh", blocks(whole + b"\n", 1 << 20))


def test_the_text_of_a_compressed_mesh_is_limited_and_not_its_parts():
    """A small file can hold a text without an end, in one part or in many; parts without text add nothing."""
    zeros = member(bytes(1000))
    for packed in (zeros * 5, member(bytes(5000)), (zeros + member(b"") * 100) * 5):
        assert b"".join(unpacked(blocks(packed, 100), 5000)) == bytes(5000)
        with pytest.raises(ValueError, match="more than the 4,999 bytes"):
            list(unpacked(blocks(packed, 100), 4999))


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


# ---- Both -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "text"),
    [
        pytest.param("palace.msh", BUILT.encode(), id="built"),
        pytest.param("palace.msh", second_order(), id="built, order 2"),
        pytest.param("palace.mesh", REFINED, id="saved"),
        pytest.param("palace.mesh", BY_PROCESSES, id="saved by processes"),
    ],
)
def test_no_line_of_a_mesh_can_be_left_out_or_be_there_twice(name, text):
    """The version of the format is a line like the others, also when nothing stands in its place."""
    lines = text.splitlines(keepends=True)
    accepted = []
    for number, line in enumerate(lines):
        for instead in ([line], [], [line, line]):
            changed = b"".join([*lines[:number], *instead, *lines[number + 1 :]])
            try:
                mesh_contents(name, iter([changed]))
            except ValueError:
                continue
            accepted.append((number, instead))
    assert accepted == [(number, [line]) for number, line in enumerate(lines)]
