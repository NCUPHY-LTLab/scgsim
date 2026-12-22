"""What ``check_input_package`` refuses, and the refusal as data.

Each package is one the simulations of ``palace_convergence_support`` wrote, changed in one way
(``palace_input_package_support``).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import tarfile

import pytest
from palace_convergence_support import ONE_TETRAHEDRON
from palace_input_package_support import (
    PROBLEMS,
    RECORD,
    Packed,
    change_json,
    drop,
    files_of,
    input_id_of,
    packed,
    put,
    repacked,
    simulation,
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
from scgsim.palace.input_package.mesh_file import MeshCounts, mesh_counts

SIDECAR = "geometry/semantic_geometry_route_b.sidecar.json"
SETTINGS = {
    "profile": "direct-local",
    "executable": "palace",
    "resources": {"processes": 2},
}


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    """The package of each problem, of which each test changes a copy."""
    root = tmp_path_factory.mktemp("packages")
    return {
        problem: packed(simulation(problem, root / problem), root / f"{problem}.tar.gz")
        for problem in PROBLEMS
    }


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


def test_a_file_that_is_not_as_listed_is_refused_by_name(packages, tmp_path):
    """A changed, a missing and an added file, with the record as it was, are found in one pass."""
    original = packages["Driven"]
    files = files_of(original)
    files["palace.msh"] = files["palace.msh"].replace(b"4 0 0 1", b"4 0 0 9")
    del files[INDEX_MAP]
    files["notes.txt"] = b"hello"
    archive = tmp_path / "changed.tar.gz"
    tarred(archive, files)
    assert sorted(Packed(archive, original.input_id).problems()) == [
        (INDEX_MAP, "missing_file"),
        ("notes.txt", "unexpected_file"),
        ("palace.msh", "changed_file"),
    ]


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
    """A link, a device, a folder, a path that leaves the folder or a name twice; nothing is written to find out."""
    files = files_of(packages["Electrostatic"])
    archive = tmp_path / "package.tar.gz"
    tarred(archive, files, (extra, extra))
    problems = Packed(archive, input_id_of(files)).problems()
    assert {found for _, found in problems} <= {
        code or "not_a_plain_file",
        "unexpected_file",
    }
    assert (code or "not_a_plain_file") in {found for _, found in problems}
    # The second one is found too: a folder at the root given twice is not lost.
    assert len(problems) >= 2
    assert list(tmp_path.iterdir()) == [archive]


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
            whole + b"more",
            gzip.compress(text[:-1024]),
            gzip.compress(text + b"more"),
            gzip.compress(text[:padding] + b"x" + text[padding + 1 :]),
            b"text",
            b"",
        ],
        "not_an_input_package": [gzip.compress(bytes(1024))],
    }
    archive = tmp_path / "package.tar.gz"
    for code, contents in cases.items():
        for content in contents:
            archive.write_bytes(content)
            found = Packed(archive, packages["Eigenmode"].input_id).problems()
            assert found[-1] == ("", code), content[:20]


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
    ("Solver", "Device", "x" * 65),
    ("Solver", "Device", "CPU\n"),
]


@pytest.mark.parametrize(("section", "key", "value"), CONFIG_VALUES)
def test_a_config_that_names_another_file_or_hides_work_is_refused(
    packages, tmp_path, section, key, value
):
    """The two files have one allowed value, two keys are never there, null included, and no other text is a path.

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
        (MESH_MANIFEST, lambda r: r.update(groups=7), (MESH_MANIFEST, None)),
        (CONFIG, lambda r: r["Problem"].update(Type="Driven"), (CONFIG, "inconsistent_records")),
        (INDEX_MAP, lambda r: r["entries"].pop(), (INDEX_MAP, "inconsistent_records")),
        (
            CONVERGENCE_PLAN,
            lambda r: r["criteria"][0]["values"][0].update(table="../../data.csv"),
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
        (text.replace(b'"mesh_nodes":4', b'"mesh_nodes":4e0'), "invalid_record"),
        (text.replace(b'"mesh_nodes":4', b'"mesh_nodes":NaN'), "invalid_json"),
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


def test_the_summary_counts_the_mesh_and_not_what_a_record_says_of_it(
    packages, tmp_path
):
    """Other numbers in the mesh manifest change nothing in the summary, so they cannot hide a large mesh."""

    def forge(manifest: dict) -> None:
        manifest["meshing"]["statistics"]["tetrahedral_topology"]["tetrahedra"] = 7

    package = repacked(
        packages["Eigenmode"], tmp_path, change_json(MESH_MANIFEST, forge)
    )
    assert package.check().size == packages["Eigenmode"].check().size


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


def blocks(data: bytes, size: int):
    """``data`` in blocks of ``size`` bytes."""
    return (data[start : start + size] for start in range(0, len(data), size))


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
    for name in ("C\x1b[31m", "C" * 201, "C\u202e"):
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
    """The size in the header is compared before the bytes are read, over all JSON records together."""
    package = packages["Electrostatic"]
    sizes = {path: len(data) for path, data in files_of(package).items()}
    del sizes[RECORD], sizes["palace.msh"]
    monkeypatch.setattr(
        "scgsim.palace.input_package.check.RECORDS_LIMIT", sum(sizes.values()) - 1
    )
    assert [code for _, code in package.problems()] == ["too_large"]
    monkeypatch.setattr(archive_module, "RECORDS_LIMIT", 100)
    assert package.problems() == [(RECORD, "too_large")]
