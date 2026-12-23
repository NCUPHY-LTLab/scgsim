"""What ``check_input_package`` refuses, and the refusal as data.

Each package is one the simulations of ``palace_convergence_support`` wrote, changed in one way
(``palace_input_package_support``).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import tarfile

import pytest
from palace_input_package_support import (
    PROBLEMS,
    RECORD,
    SETTINGS,
    Packed,
    change_json,
    drop,
    files_of,
    gzipped,
    input_id_of,
    packed,
    put,
    repacked,
    simulation,
    state_contents,
    tarred,
)

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    CONVERGENCE_PLAN,
    INDEX_MAP,
    MESH_MANIFEST,
    NUMERICAL_CONTROLS,
    PORT_INFORMATION,
    SURFACE_EPR_CORRECTION,
    canonical_json,
)
from scgsim.palace import InputPackageError, check_input_package
from scgsim.palace.input_package import archive as archive_module
from scgsim.palace.input_package.archive import GZIP_HEADER

SIDECAR = "geometry/semantic_geometry_route_b.sidecar.json"


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    """The package of each problem, of which each test changes a copy."""
    root = tmp_path_factory.mktemp("packages")
    return {
        problem: packed(simulation(problem, root / problem), root / f"{problem}.tar.gz")
        for problem in PROBLEMS
    }


@pytest.mark.parametrize(
    "moved",
    [
        pytest.param(lambda x, y, z: (-y, x, z), id="turned"),
        pytest.param(lambda x, y, z: (x + 1.0, y, z), id="beside"),
    ],
)
def test_a_mesh_elsewhere_than_its_geometry_is_refused(packages, tmp_path, moved):
    """Groups, elements and edge lengths are the same, and the config has the port's direction from the geometry."""

    def move_mesh(files: dict) -> None:
        head, start, rest = files["palace.msh"].decode().partition("$Nodes\n")
        count, *rows = rest.partition("$EndNodes")[0].splitlines()
        nodes = [row.split() for row in rows]
        places = [moved(*map(float, place)) for _, *place in nodes]
        rows = [
            f"{number} {x:.16g} {y:.16g} {z:.16g}\n"
            for (number, *_), (x, y, z) in zip(nodes, places, strict=True)
        ]
        end = rest[rest.index("$EndNodes") :]
        text = head + start + count + "\n" + "".join(rows) + end
        files["palace.msh"] = text.encode()
        state_contents(files)

    (problem,) = repacked(packages["Driven"], tmp_path, move_mesh).refusal().problems
    assert (problem["path"], problem["code"]) == (MESH_MANIFEST, "inconsistent_records")
    assert "its triangles in the mesh have no corner at " in problem["message"]


# ---- What the check refuses -----------------------------------------------------------------------------


SCRIPT = b"#!/bin/sh\ntouch /tmp/mark\n"


@pytest.mark.parametrize(
    ("change", "path", "code"),
    [
        (put("run_palace.sh", SCRIPT), "run_palace.sh", "unexpected_file"),
        (put("config.json.sh", SCRIPT), "config.json.sh", "unexpected_file"),
        (
            put("metadata/other.json"),
            "metadata/other.json",
            "unexpected_file",
        ),
        (put(PORT_INFORMATION), PORT_INFORMATION, "unexpected_file"),
        (put("../escaped"), "../escaped", "unexpected_file"),
        (put("/tmp/absolute"), "/tmp/absolute", "unexpected_file"),
        (drop(INDEX_MAP), INDEX_MAP, "missing_file"),
        (drop("palace.msh"), "palace.msh", "missing_file"),
        # A script under an allowed name.
        (put(CONFIG, SCRIPT), CONFIG, "invalid_json"),
        (put("palace.msh", SCRIPT), "palace.msh", "not_a_mesh"),
        (put(NUMERICAL_CONTROLS, SCRIPT), NUMERICAL_CONTROLS, "invalid_json"),
        (put(INDEX_MAP, b"[]"), INDEX_MAP, "invalid_json"),
        (put(INDEX_MAP, b'{"a": 1, "a": 2}'), INDEX_MAP, "invalid_json"),
        (put(INDEX_MAP, b'{"a":' * 100_000), INDEX_MAP, "invalid_json"),
    ],
)
def test_a_file_that_does_not_belong_is_refused_by_name(
    packages, tmp_path, change, path, code
):
    """The record lists each changed file as it is, so only the check of names and content can refuse it."""
    package = repacked(packages["Electrostatic"], tmp_path, change)
    assert (path, code) in package.problems()


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (rb"(\n2 \S+ \S+) \S+\n", rb"\1 x\n"),
        (rb"(\n2 \S+ \S+) \S+\n", rb"\1\n"),
        (rb"(\n2 \S+ \S+) \S+\n", rb"\1 1e999\n"),
        (rb" 1 2 3 4\n", rb" 1 2 3 9999\n"),
        # A line Palace passes over, and an element of another order than the rest.
        (rb"\n2.2 0 8\n", rb"\n2.2 0 8\nby someone, in a folder\n"),
        (
            rb"(\n\d+) 4 (2 \d+ \d+ 1 2 3 4)\n",
            rb"\1 11 \2 5 6 7 8 9 10\n",
        ),
    ],
    ids=["text", "two numbers", "too large", "no such node", "a line", "its order"],
)
def test_a_mesh_as_mesh_does_not_write_it_is_refused(packages, tmp_path, old, new):
    """Every record still counts as many nodes and elements; the job would fail, solve on another mesh or carry text."""

    def change(files: dict) -> None:
        text, found = re.subn(old, new, files["palace.msh"], count=1)
        assert found == 1
        files["palace.msh"] = text

    package = repacked(packages["Driven"], tmp_path, change)
    assert package.problems() == [("palace.msh", "not_a_mesh")]


@pytest.mark.parametrize(
    "renamed",
    [
        {b" 1 2 3 4\n": b" 1 2 3 3\n"},
        {b" 17 1 3 4\n": b" 17 1 3 3\n"},
        # The second element has no face in common with the first any more.
        {
            b" 5 4 3 2\n": b" 5 39 3 2\n",
            b" 5 4 2\n": b" 5 39 2\n",
            b" 5 4 3\n": b" 5 39 3\n",
        },
    ],
    ids=["a tetrahedron without volume", "a triangle without area", "a cut"],
)
def test_elements_that_make_no_mesh_are_refused(packages, tmp_path, renamed):
    """Each row is one Gmsh could write and every record counts as many; only the elements together are no mesh.

    The first two name a node twice.  Palace would solve the third as two bodies, and only warn.
    """

    def change(files: dict) -> None:
        for old, new in renamed.items():
            assert files["palace.msh"].count(old) == 1
            files["palace.msh"] = files["palace.msh"].replace(old, new)

    package = repacked(packages["Driven"], tmp_path, change)
    assert package.problems() == [("palace.msh", "not_a_mesh")]


def test_a_file_that_is_not_as_listed_is_refused_by_name(packages, tmp_path):
    """A changed, a missing and an added file, with the record as it was, are found in one pass."""
    original = packages["Driven"]
    files = files_of(original)
    # A mesh with as many bytes, so only its hash tells.
    files["palace.msh"] = re.sub(
        rb"(\n1 \S+ \S+ \S*)\d\n", rb"\g<1>7\n", files["palace.msh"], count=1
    )
    del files[INDEX_MAP]
    files["notes.txt"] = b"hello"
    archive = tmp_path / "changed.tar.gz"
    tarred(archive, files)
    assert sorted(Packed(archive, original.input_id).problems()) == [
        (INDEX_MAP, "missing_file"),
        ("notes.txt", "unexpected_file"),
        ("palace.msh", "changed_file"),
    ]


def test_the_files_in_another_order_are_refused(packages, tmp_path):
    """So one input package is one sequence of bytes; another program that packs the files has its own order."""
    original = packages["Driven"]
    files = files_of(original)
    archive = tmp_path / "changed.tar.gz"
    moved = tarfile.TarInfo("palace.msh")
    moved.size = len(files["palace.msh"])
    del files["palace.msh"]
    tarred(archive, files)
    content = gzip.decompress(archive.read_bytes())
    first = 512 + -(-len(files[RECORD]) // 512) * 512  # The record and its header.
    mesh = files_of(original)["palace.msh"]
    entry = moved.tobuf(tarfile.GNU_FORMAT) + mesh + bytes(-len(mesh) % 512)
    archive.write_bytes(gzipped(content[:first] + entry + content[first:]))
    changed = Packed(archive, original.input_id)
    assert changed.problems() == [("", "unreadable_archive")]
    assert "in the order of their names" in str(changed.refusal())


def test_another_package_than_the_expected_one_is_refused(packages):
    """Two whole packages given with each other's id, and an id that is none, which is the caller's mistake."""
    swapped = Packed(packages["Driven"].archive, packages["Eigenmode"].input_id)
    assert swapped.problems() == [("", "input_id_mismatch")]
    for wrong in ("", "A" * 64, packages["Driven"].input_id + "\n", None):
        with pytest.raises(ValueError, match="must be the input_id") as refusal:
            check_input_package(packages["Driven"].archive, expected_input_id=wrong)
        assert not isinstance(refusal.value, InputPackageError)
    with pytest.raises(ValueError, match="must be a positive integer"):
        packages["Driven"].check(max_problems=0)


def test_nothing_more_is_read_of_another_package(packages, tmp_path):
    """It is not the package that was approved, so what else is wrong with it is no answer to whoever sent it."""
    original = packages["Driven"]
    broken = tmp_path / "broken.tar.gz"
    broken.write_bytes(original.archive.read_bytes()[:-100])
    assert Packed(broken, original.input_id).problems() != []
    another = Packed(broken, packages["Eigenmode"].input_id)
    assert another.problems() == [("", "input_id_mismatch")]
    assert another.refusal().problem_count == 1


def member(name: str, **fields) -> tarfile.TarInfo:
    """One archive entry with ``fields`` that SCGSim does not write."""
    entry = tarfile.TarInfo(name)
    for field, value in fields.items():
        setattr(entry, field, value)
    return entry


@pytest.mark.parametrize(
    ("extra", "code"),
    [
        (member("link", type=tarfile.SYMTYPE, linkname="/etc/passwd"), None),
        (member("link", type=tarfile.LNKTYPE, linkname=CONFIG), None),
        (member("pipe", type=tarfile.FIFOTYPE), None),
        (member("device", type=tarfile.CHRTYPE), None),
        (member("metadata", type=tarfile.DIRTYPE), None),
        (member(".", type=tarfile.DIRTYPE), None),
        (member("owned", uname="someone"), None),
        (member("x" * 300), None),  # Written with an extended header before it.
        (member("/tmp/absolute"), "unexpected_file"),
        (member("metadata/../../escaped"), "unexpected_file"),
        (member("./config.json"), "unexpected_file"),
        (member(CONFIG), "duplicate_file"),
        (member(RECORD), "duplicate_file"),
    ],
)
def test_an_archive_with_anything_but_its_plain_files_is_refused(
    packages, tmp_path, extra, code
):
    """A link, a device, a folder, a path that leaves the folder or a name twice; nothing is written to find out.

    The list of the record names files only, so the input id would not cover a folder.
    """
    files = files_of(packages["Electrostatic"])
    archive = tmp_path / "package.tar.gz"
    tarred(archive, files, (extra,))
    problems = Packed(archive, input_id_of(files)).problems()
    assert {found for _, found in problems} <= {
        code or "not_a_plain_file",
        "unexpected_file",
    }
    assert (code or "not_a_plain_file") in {found for _, found in problems}
    assert list(tmp_path.iterdir()) == [archive]


@pytest.mark.parametrize("name", ["notes.txt", "palace.msh"])
def test_what_is_refused_is_not_read_through_when_it_is_large(packages, tmp_path, name):
    """A header can state any size, and what follows it can be packed into a small part of that.

    Here nothing follows it, which the check would find if it read on.
    """
    original = packages["Driven"]
    files = files_of(original)
    archive = tmp_path / "large.tar.gz"
    tarred(archive, {path: files[path] for path in files if path != "palace.msh"})
    whole = gzip.decompress(archive.read_bytes()).rstrip(b"\0")
    whole += bytes(-len(whole) % tarfile.BLOCKSIZE)
    header = member(name, size=1 << 40, mode=0o644).tobuf(tarfile.GNU_FORMAT)
    archive.write_bytes(gzipped(whole + header))
    code = "changed_file" if name == "palace.msh" else "unexpected_file"
    large = Packed(archive, original.input_id)
    assert large.problems() == [(name, code), ("", "unreadable_archive")]
    assert "what is refused in it has 1,099,511,627,776 bytes" in str(large.refusal())


def test_a_mesh_is_not_read_through_once_it_is_refused(packages, tmp_path):
    """Its header agrees with the record, and its first line says it is no mesh; what is left is read up to a limit."""

    def no_mesh(files: dict) -> None:
        files["palace.msh"] = b"no mesh\n" + bytes(
            archive_module.RECORDS_LIMIT + (1 << 21)
        )

    refused = repacked(packages["Driven"], tmp_path, no_mesh)
    assert refused.problems() == [
        ("palace.msh", "not_a_mesh"),
        ("", "unreadable_archive"),
    ]


def test_bytes_that_are_no_complete_archive_are_refused(packages, tmp_path):
    """Cut off, another format, bytes after the end or between the files, or not a package at all."""
    whole = packages["Eigenmode"].archive.read_bytes()
    text = gzip.decompress(whole)
    config = text.index(b"config.json\0")
    size = int(text[config + 124 : config + 135], 8)
    padding = config + 512 + size
    assert text[padding] == 0
    cases = {
        "unreadable_archive": [
            whole[:4000],
            whole[:-1],
            whole[:-8] + bytes(8),
            whole + b"more",
            # Another gzip member, which a reader takes for more of the archive: with files, or with nothing.
            whole + gzipped(text),
            whole + gzipped(b""),
            # Two empty blocks end it, no fewer and nothing more.
            gzipped(text[:-1024]),
            gzipped(text[:-512]),
            gzipped(text + b"\0"),
            gzipped(text + bytes(512)),
            gzipped(text + b"more"),
            gzipped(text[:padding] + b"x" + text[padding + 1 :]),
            b"text",
            b"",
        ],
        "not_an_input_package": [gzipped(bytes(1024))],
    }
    archive = tmp_path / "package.tar.gz"
    for code, contents in cases.items():
        for content in contents:
            archive.write_bytes(content)
            found = Packed(archive, packages["Eigenmode"].input_id).problems()
            assert found[-1] == ("", code), content[:20]


def test_a_gzip_header_that_says_more_is_refused(packages, tmp_path):
    """A name, a comment, another field or a time would reach the reader with an id that does not cover it."""
    whole = packages["Driven"].archive.read_bytes()
    head, rest = whole[:10], whole[10:]
    assert head == GZIP_HEADER
    archive = tmp_path / "package.tar.gz"
    for flag, field in {
        0x04: b"\x04\0more",
        0x08: b"/home/someone/study.tar\0",
        0x10: b"a comment\0",
    }.items():
        archive.write_bytes(head[:3] + bytes([flag]) + head[4:] + field + rest)
        assert gzip.decompress(archive.read_bytes()) == gzip.decompress(whole)
        package = Packed(archive, packages["Driven"].input_id)
        assert package.problems() == [("", "unreadable_archive")]
    for place in (4, 8, 9):  # The time, the extra flags and the operating system.
        archive.write_bytes(head[:place] + b"\x01" + head[place + 1 :] + rest)
        assert package.problems() == [("", "unreadable_archive")]
    archive.write_bytes(whole)
    package.check()


def test_the_archive_of_a_handoff_is_not_taken_and_says_what_to_write(tmp_path):
    """``prepare_handoff()`` archives scripts too, so its archive of any version is not an input package."""
    sim = simulation("Electrostatic", tmp_path / "model")
    plan = sim.prepare_handoff(**SETTINGS)
    refusal = Packed(plan.archive_path, plan.handoff_id).refusal()
    assert [item["code"] for item in refusal.problems] == ["not_an_input_package"]
    assert "sim.write_input_package()" in str(refusal)


CONFIG_VALUES = [
    ("Model", "Mesh", "/data/other.msh"),
    ("Model", "Mesh", "../palace.msh"),
    ("Model", "Mesh", None),
    ("Model", "Partitioning", "/data/partitioning"),
    ("Model", "Partitioning", "word"),
    ("Model", "Partitioning", None),
    ("Problem", "Output", "/data/results"),
    ("Problem", "Output", "results/palace/../.."),
    ("Problem", "Output", None),
    ("Model", "Refinement", {"UniformLevels": 2, "MaxIts": 0}),
    ("Model", "Refinement", {"UniformLevels": False, "MaxIts": 0}),
    ("Model", "Refinement", {"UniformLevels": 0, "MaxIts": 0, "Boxes": []}),
    ("Model", "Refinement", {"UniformLevels": 0, "MaxIts": -1}),
    ("Model", "Refinement", {"UniformLevels": 0}),
    ("Solver", "Order", True),
    ("Solver", "Order", 0),
    ("Solver", "Backend", "/cpu/self"),
    ("Solver", "Backend", None),
    ("Solver", "Linear", "/etc/passwd"),
    ("Solver", "Linear", {"Type": "../elsewhere"}),
    ("Solver", "Linear", {"Nested": ["word", "$(touch mark)"]}),
    ("Solver", "Linear", {"/etc/passwd": 1}),
    ("Solver", "Extra", 1),
    ("Solver", "Electrostatic", {"Save": 0}),
    ("Solver", "Driven", {"Samples": [{"Type": "Linear", "SaveStep": 1}]}),
    ("Solver", "Driven", {"Samples": [{"Type": None}]}),
    ("Solver", "Driven", {"Samples": {"Type": "Linear"}}),
    ("Boundaries", "LumpedPort", [{"Index": 1, "Rs": 0.1}]),
    ("Boundaries", "Absorbing", {"Attributes": [1]}),
    ("Domains", "Postprocessing", {"Energy": [], "Probe": [{"Index": 1}]}),
    ("Solver", "Device", "x" * 65),
    ("Solver", "Device", "CPU\n"),
]


@pytest.mark.parametrize(("section", "key", "value"), CONFIG_VALUES)
def test_a_config_that_names_another_file_or_hides_work_is_refused(
    packages, tmp_path, section, key, value
):
    """The two files have one allowed value, a key SCGSim does not write is refused, and no other text is a path.

    Nor may the config ask for more than the model summary shows: a finer first mesh, or no number at all.
    """

    def change(config: dict) -> None:
        config[section][key] = value

    package = repacked(packages["Driven"], tmp_path, change_json(CONFIG, change))
    problems = package.refusal().problems
    assert {item["code"] for item in problems} == {"not_allowed_value"}
    assert all(
        item["path"].startswith(f"config.json#/{section}/{key}") for item in problems
    )


@pytest.mark.parametrize(
    ("path", "change", "found"),
    [
        (RECORD, lambda r: r.update(schema="v0"), (f"{RECORD}#/schema", "unsupported_version")),
        (
            RECORD,
            lambda r: r.update(config_schema="1-6-0"),
            (f"{RECORD}#/config_schema", "unsupported_version"),
        ),
        (RECORD, lambda r: r.update(more=1), (RECORD, "invalid_record")),
        (RECORD, lambda r: r.update(problem="Magnetostatic"), (f"{RECORD}#/problem", "invalid_record")),
        (RECORD, lambda r: r.update(problem=["Driven"]), (f"{RECORD}#/problem", "invalid_record")),
        (RECORD, lambda r: r.update(route="C"), (f"{RECORD}#/route", "invalid_record")),
        (
            RECORD,
            lambda r: r.update(scgsim_version="4.3.0; rm"),
            (f"{RECORD}#/scgsim_version", "invalid_record"),
        ),
        (RECORD, lambda r: r["files"].reverse(), (f"{RECORD}#/files", "invalid_record")),
        (
            RECORD,
            lambda r: r["files"].append(r["files"][-1]),
            (f"{RECORD}#/files", "invalid_record"),
        ),
        (MESH_MANIFEST, lambda r: r.update(schema_version=1), (f"{MESH_MANIFEST}#/schema_version", "unsupported_version")),
        (INDEX_MAP, lambda r: r.update(schema_version=True), (f"{INDEX_MAP}#/schema_version", "unsupported_version")),
        (CONVERGENCE_PLAN, lambda r: r.update(schema_version=1), (f"{CONVERGENCE_PLAN}#/schema_version", "unsupported_version")),
        (SIDECAR, lambda r: r.update(schema="older"), (f"{SIDECAR}#/schema", "unsupported_version")),
        # Records that do not describe one model.
        (SIDECAR, lambda r: r.update(more=1), (SIDECAR, "inconsistent_records")),
        (MESH_MANIFEST, lambda r: r.update(mesh_file="other.msh"), (MESH_MANIFEST, "inconsistent_records")),
        (MESH_MANIFEST, lambda r: r["meshing"]["mesher"].update(geometry_order=2), (MESH_MANIFEST, "inconsistent_records")),
        (MESH_MANIFEST, lambda r: r.update(groups=7), (MESH_MANIFEST, None)),
        (CONFIG, lambda r: r["Problem"].update(Type="Driven"), (CONFIG, "inconsistent_records")),
        (INDEX_MAP, lambda r: r["entries"].pop(), (INDEX_MAP, "inconsistent_records")),
        (
            CONVERGENCE_PLAN,
            lambda r: r["criteria"][0]["values"][0].update(table="data.csv"),
            (CONVERGENCE_PLAN, "inconsistent_records"),
        ),
        (SURFACE_EPR_CORRECTION, None, (f"{SURFACE_EPR_CORRECTION}#/schema_version", "unsupported_version")),
    ],
)  # fmt: skip
def test_a_record_of_another_version_form_or_model_is_refused(
    packages, tmp_path, path, change, found
):
    """Each is refused with the place it is at, before a result would be read from it."""
    package = repacked(
        packages["Electrostatic"],
        tmp_path,
        put(path) if change is None else change_json(path, change),
    )
    problems = package.problems()
    if found[1] is None:
        assert problems
    else:
        assert found in problems


def test_the_record_has_one_form(packages, tmp_path):
    """Whoever hashes and parses the file sees what the check saw: no spaces, no key twice, no NaN, no line end."""
    text = files_of(packages["Driven"])[RECORD]
    record = json.loads(text)
    reordered = json.dumps(
        dict(reversed(record.items())), separators=(",", ":")
    ).encode()
    for other, code in (
        (json.dumps(record, sort_keys=True).encode(), "invalid_record"),
        (reordered, "invalid_record"),
        (text + b"\n", "invalid_record"),
        (text.replace(b'"mesh_nodes":1050', b'"mesh_nodes":105e1'), "invalid_record"),
        (text.replace(b'"mesh_nodes":1050', b'"mesh_nodes":NaN'), "invalid_json"),
        (text.replace(b"{", b'{"problem":"Eigenmode",', 1), "invalid_json"),
    ):
        assert other != text
        package = repacked(packages["Driven"], tmp_path, put(RECORD, other))
        assert package.problems() == [(RECORD, code)]


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (lambda r: r["size"].update(mesh_nodes=3), "size"),
        (lambda r: r["size"].update(mesh_tetrahedra=1.0), "size"),
        (lambda r: r["size"].update(mesh_bytes=0), "size"),
        (lambda r: r["size"].update(max_refinement_passes=0), "size"),
        (lambda r: r["size"].pop("finite_element_order"), "size"),
        (lambda r: r.update(size=None), "size"),
        (lambda r: r.update(convergence=None), "convergence"),
        (
            lambda r: r["convergence"]["criteria"][0].update(limit=0.001),
            "convergence",
        ),
    ],
)
def test_a_summary_the_files_do_not_give_is_refused(packages, tmp_path, change, field):
    """An approver who reads only the record is shown what will be solved, or the package does not pass."""
    package = repacked(packages["Electrostatic"], tmp_path, change_json(RECORD, change))
    assert package.problems() == [(f"{RECORD}#/{field}", "summary_mismatch")]


def test_a_number_too_large_to_compute_with_is_a_problem_as_any_other(
    packages, tmp_path
):
    """JSON takes a whole number of thousands of digits, which is no float; the refusal still names the file."""
    package = repacked(
        packages["Electrostatic"],
        tmp_path,
        change_json(
            CONVERGENCE_PLAN,
            lambda record: record["criteria"][0].update(threshold=10**4000),
        ),
    )
    assert package.problems() == [(CONVERGENCE_PLAN, "inconsistent_records")]


def test_the_name_of_a_criterion_can_be_shown(packages, tmp_path):
    """It is the sender's text, shown to the person who approves."""
    for name in ("C\x1b[31m", "C\u202e"):
        package = repacked(
            packages["Electrostatic"],
            tmp_path,
            change_json(
                CONVERGENCE_PLAN, lambda r, n=name: r["criteria"][0].update(label=n)
            ),
        )
        assert package.problems() == [(CONVERGENCE_PLAN, "inconsistent_records")]


# ---- The refusal as data --------------------------------------------------------------------------------


def test_every_problem_is_listed_once_up_to_the_limit(packages, tmp_path):
    """All files and config values are looked at; the count is of all of them, and the text shows the first."""

    def change(files: dict) -> None:
        for number in range(30):
            files[f"extra/{number:02}.txt"] = b""
        change_json(CONFIG, lambda c: c["Model"].update(Partitioning="p"))(files)
        change_json(CONFIG, lambda c: c["Solver"].update(Backend="b"))(files)
        files[INDEX_MAP] = SCRIPT

    package = repacked(packages["Driven"], tmp_path, change)
    error = package.refusal()
    assert isinstance(error, ValueError)
    assert (len(error.problems), error.problem_count) == (20, 33)
    everything = package.refusal(max_problems=100).problems
    assert everything[:20] == error.problems
    assert {item["path"] for item in everything[30:]} == {
        INDEX_MAP,
        "config.json#/Model/Partitioning",
        "config.json#/Solver/Backend",
    }
    assert "33 problems" in str(error)
    assert "extra/00.txt" in str(error)
    assert "and 28 more" in str(error)


def test_untrusted_text_is_escaped_and_shortened_in_a_problem(packages, tmp_path):
    """Each item is JSON of at most 3,000 bytes with nothing in it that a terminal or a database would act on."""
    name = "\x1b[31m\x00\udcff\u202e\u7db2" * 5
    long = '"\\' * 40_000

    def change(files: dict) -> None:
        files[name] = b""
        files["b" * 90] = b""
        change_json(CONFIG, lambda c: c["Solver"].update({long: long, name: name}))(
            files
        )

    package = packages["Driven"]
    files = files_of(package)
    change(files)
    # The record lists none of them, so each entry is unexpected; the config is read for its values.
    record = json.loads(files[RECORD])
    for row in record["files"]:
        if row["path"] == CONFIG:
            row.update(
                bytes=len(files[CONFIG]),
                sha256=hashlib.sha256(files[CONFIG]).hexdigest(),
            )
    files[RECORD] = canonical_json(record)
    archive = tmp_path / "package.tar.gz"
    tarred(archive, files)
    error = Packed(archive, input_id_of(files)).refusal()
    assert error.problem_count >= 4
    for item in error.problems:
        assert set(item) == {"path", "code", "message", "ids"}
        text = json.dumps(item)
        assert len(text.encode("ascii")) <= 3000
        for part in (item["path"], item["message"]):
            assert part.isprintable()
            assert part.isascii()
    assert any("(shortened)" in item["path"] for item in error.problems)
    assert str(error).replace("\n", "").isprintable()


def test_records_too_large_to_read_are_refused_by_their_header(
    packages, tmp_path, monkeypatch
):
    """The size in the header is compared before the bytes are read, over all JSON records together.

    The package's own record is one of them: the others alone would fit.
    """
    package = packages["Electrostatic"]
    files = files_of(package)
    together = sum(len(data) for path, data in files.items() if path != "palace.msh")
    limit = "scgsim.palace.input_package.check.RECORDS_LIMIT"
    monkeypatch.setattr(limit, together)
    package.check()
    monkeypatch.setattr(limit, together - 1)
    assert [code for _, code in package.problems()] == ["too_large"]
    assert f"would have {together:,} bytes" in str(package.refusal())
    monkeypatch.undo()

    # The record and the header agree on the size of the config, and nothing follows them.
    record = json.loads(files[RECORD])
    (config,) = (file for file in record["files"] if file["path"] == CONFIG)
    config["bytes"] = 1 << 40
    record = canonical_json(record)
    header = member(CONFIG, size=1 << 40, mode=0o644).tobuf(tarfile.GNU_FORMAT)
    tarred(tmp_path / "large.tar.gz", {RECORD: record})
    whole = gzip.decompress((tmp_path / "large.tar.gz").read_bytes())
    (tmp_path / "large.tar.gz").write_bytes(gzipped(whole[:-1024] + header))
    large = Packed(tmp_path / "large.tar.gz", input_id_of({RECORD: record}))
    assert large.problems() == [(CONFIG, "too_large")]
    monkeypatch.setattr(archive_module, "RECORDS_LIMIT", 100)
    assert package.problems() == [(RECORD, "too_large")]
