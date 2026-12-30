"""The lumped-port rows, index entries and port sheets of a run agree, by one rule for every reader (issue #459).

An open element of an Eigenmode run has a sheet, and neither row nor entry; any other difference is a lost or a
changed record.  Each reader with the three records is given the same changes: the inspection of a folder without a
receipt, whose hashes would refuse them first, the check of a resolved result, and the check of an input package.
"""

from __future__ import annotations

import copy
import json
import sys
from collections.abc import Callable
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from palace_input_package_support import SETTINGS, little_memory, packed, repacked
from palace_mesh_file_support import without_gmsh
from palace_returned_folders_support import brought_back, driven_sim, returned_eigenmode
from test_palace_open_element import VALUE

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    INDEX_MAP,
    MESH_MANIFEST,
    RETURNED_RECEIPT,
    canonical_json,
    read_json,
)
from scgsim.palace import inspect_run_trustworthiness
from scgsim.palace.config.config import build_driven_config
from scgsim.palace.results.resolve import check_index_and_config

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)

PORTS = "Boundaries.LumpedPort"
RECORDS = (CONFIG, INDEX_MAP, MESH_MANIFEST)
FAR = 10**12
"""A number no simulation gives; whoever lists the numbers up to it needs more memory than there is."""
Change = Callable[[dict[str, Any]], None]


# ---- The runs and what is changed in them ----------------------------------------------------------------------


def with_package(run: SimpleNamespace) -> SimpleNamespace:
    """``run`` and the input package its simulation writes."""
    package = packed(run.sim, run.sim.output_dir.parent / "package.tar.gz")
    return SimpleNamespace(**vars(run), package=package)


@pytest.fixture(scope="module")
def middle_open(tmp_path_factory) -> SimpleNamespace:
    """An Eigenmode run with P2 of three open."""
    folder = tmp_path_factory.mktemp("middle")
    return with_package(returned_eigenmode(folder, VALUE, None, VALUE))


@pytest.fixture(scope="module")
def last_open(tmp_path_factory) -> SimpleNamespace:
    """An Eigenmode run with P3 of three open."""
    folder = tmp_path_factory.mktemp("last")
    return with_package(returned_eigenmode(folder, VALUE, VALUE, None))


@pytest.fixture(scope="module")
def driven(tmp_path_factory) -> SimpleNamespace:
    """A Driven simulation of three ports with its handoff, which nothing has solved."""
    sim = driven_sim(tmp_path_factory.mktemp("driven"), ports=3)
    with pytest.MonkeyPatch.context() as patch:
        without_gmsh(patch)
        sim.mesh()
        sim.write_config()
    handoff = sim.prepare_handoff(**SETTINGS)
    return with_package(SimpleNamespace(root=handoff.run_dir, sim=sim, result=None))


@pytest.fixture(params=["middle_open", "last_open", "driven"])
def run(request) -> SimpleNamespace:
    """Each of the three."""
    return request.getfixturevalue(request.param)


class Fact(SimpleNamespace):
    """Where a record states the ports: its list, how an item of it is known to be a port, and the keys of its facts."""


FACTS = {
    CONFIG: Fact(
        items=lambda record: record["Boundaries"]["LumpedPort"],
        number="Index",
        attributes="Attributes",
        is_port=lambda _: True,
    ),
    INDEX_MAP: Fact(
        items=lambda record: record["entries"],
        number="index",
        attributes="attributes",
        is_port=lambda item: item["section"] == PORTS,
    ),
    MESH_MANIFEST: Fact(
        items=lambda record: record["groups"],
        number="port_index",
        attributes="attributes",
        is_port=lambda item: item["section"] == "port_surfaces",
    ),
}


def ports_in(records: dict[str, Any], path: str) -> dict[int, dict[str, Any]]:
    """The ports the record at ``path`` states, by number."""
    fact = FACTS[path]
    return {
        item[fact.number]: item
        for item in fact.items(records[path])
        if fact.is_port(item)
    }


def renumber(old: int, new: int):
    """Give the port ``old`` the number ``new``."""

    def change(records, path) -> None:
        ports_in(records, path)[old][FACTS[path].number] = new

    return change


def swap(one: int, other: int):
    """Give two ports each other's number."""

    def change(records, path) -> None:
        found = ports_in(records, path)
        key = FACTS[path].number
        found[one][key], found[other][key] = other, one

    return change


def move(number: int, onto: int):
    """Give the port the attributes of the sheet ``onto``."""

    def change(records, path) -> None:
        attributes = ports_in(records, MESH_MANIFEST)[onto]["attributes"]
        ports_in(records, path)[number][FACTS[path].attributes] = list(attributes)

    return change


def rename(number: int):
    """Give the port another physical name, which the config does not state."""

    def change(records, path) -> None:
        port = ports_in(records, path)[number]
        if path == INDEX_MAP:
            port["physical_names"] = ["PORT::another"]
            port["metadata"]["port_sheet_id"] = "another"
        else:
            port["group"] = "PORT::another"

    return change


def lose(number: int):
    """Take the port away."""

    def change(records, path) -> None:
        port = ports_in(records, path)[number]
        items = FACTS[path].items(records[path])
        items[:] = [item for item in items if item is not port]

    return change


def repeat(number: int):
    """State the port twice."""

    def change(records, path) -> None:
        FACTS[path].items(records[path]).append(
            copy.deepcopy(ports_in(records, path)[number])
        )

    return change


def changing(change, *paths: str) -> Change:
    """The ``change`` made in the records at ``paths``."""

    def changed(records: dict[str, Any]) -> None:
        for path in paths:
            change(records, path)

    return changed


# ---- Each reader -----------------------------------------------------------------------------------------------


def inspected(run, folder: Path, change: Change, *, without: tuple[str, ...] = ()):
    """The report of the folder of ``run`` without its receipt, changed, and ``without`` some records."""
    receipt = (RETURNED_RECEIPT,) if (run.root / RETURNED_RECEIPT).exists() else ()
    return inspect_run_trustworthiness(
        brought_back(
            run.root,
            folder,
            change=change,
            records=RECORDS,
            without=(*receipt, *without),
        )
    )


def check_resolved(run, change: Change) -> None:
    """The check of a resolved result on the changed records; the hashes of a run folder would refuse them first."""
    records = {path: read_json(run.root / path) for path in RECORDS}
    change(records)
    identity = {
        "route": "B",
        "problem": records[CONFIG]["Problem"]["Type"],
        "route_a_thin_film": None,
    }
    check_index_and_config(
        SimpleNamespace(
            config=records[CONFIG],
            index_map=records[INDEX_MAP],
            mesh_manifest=records[MESH_MANIFEST],
            run_metadata=identity,
            handoff_metadata=identity,
            reused_mesh=None,
        ),
        route="B",
        problem=identity["problem"],
    )


def changed_package(run, folder: Path, change: Change):
    """The package of ``run`` with its records changed."""

    def changed(files) -> None:
        records = {path: json.loads(files[path]) for path in RECORDS}
        change(records)
        files.update({path: canonical_json(record) for path, record in records.items()})

    return repacked(run.package, folder, changed)


def refused_by(run, folder: Path, change: Change) -> set[str]:
    """The readers that refuse the change."""
    refused = set()
    for name, read in {
        "inspection": lambda: inspected(run, folder / "folder", change),
        "resolved": lambda: check_resolved(run, change),
        "package": lambda: changed_package(run, folder, change).check(),
    }.items():
        try:
            with little_memory():
                read()
        except ValueError:  # InputPackageError is one.
            refused.add(name)
    return refused


EVERY = {"inspection", "resolved", "package"}


# ---- One fact changed in one record, or in two of the three ---------------------------------------------------


def test_the_records_as_written_are_accepted(run, tmp_path):
    """Each reader takes them, so what it refuses below is the change."""
    assert refused_by(run, tmp_path, lambda _: None) == set()


ONE_OR_TWO = [*combinations(RECORDS, 1), *combinations(RECORDS, 2)]


def closed(run) -> list[int]:
    """The numbers of the ports with a row."""
    return [
        row["Index"] for row in read_json(run.root / CONFIG)["Boundaries"]["LumpedPort"]
    ]


@pytest.mark.parametrize(
    "paths", ONE_OR_TWO, ids=lambda p: "+".join(Path(x).stem for x in p)
)
@pytest.mark.parametrize(
    "name", ["renumbered", "far away", "swapped", "moved", "repeated"]
)
def test_a_changed_port_is_refused_by_every_reader(run, tmp_path, name, paths):
    """The record that still states the port as it was refuses it."""
    first, last = closed(run)[0], closed(run)[-1]
    free = next(number for number in (1, 2, 3, 4) if number not in closed(run))
    change = {
        "renumbered": renumber(last, free),
        "far away": renumber(last, FAR),
        "swapped": swap(first, last),
        "moved": move(last, first if free == 4 else free),
        "repeated": repeat(last),
    }[name]
    assert refused_by(run, tmp_path, changing(change, *paths)) == EVERY


@pytest.mark.parametrize("position", [0, -1], ids=["first", "last"])
@pytest.mark.parametrize(
    "paths", ONE_OR_TWO, ids=lambda p: "+".join(Path(x).stem for x in p)
)
def test_a_lost_port_is_refused_unless_it_reads_as_open(run, tmp_path, position, paths):
    """Without row and entry an Eigenmode port reads as open; only a package says more: its port information."""
    change = changing(lose(closed(run)[position]), *paths)
    reads_as_open = run.result is not None and paths == (CONFIG, INDEX_MAP)
    assert refused_by(run, tmp_path, change) == (
        {"package"} if reads_as_open else EVERY
    )


@pytest.mark.parametrize(
    ("paths", "readers"),
    [
        ((INDEX_MAP,), EVERY),
        ((MESH_MANIFEST,), EVERY),
        # The config states no physical name; the geometry sidecar of a package does.
        ((INDEX_MAP, MESH_MANIFEST), {"package"}),
    ],
)
def test_another_physical_name_is_refused(run, tmp_path, paths, readers):
    """The index map and the mesh manifest name the group of each sheet."""
    change = changing(rename(closed(run)[-1]), *paths)
    assert refused_by(run, tmp_path, change) == readers


@pytest.mark.parametrize("path", [INDEX_MAP, MESH_MANIFEST])
@pytest.mark.parametrize("key", ["host_entity_ids", "adjacent_volumes"])
def test_another_neighbour_of_the_sheet_is_refused(run, tmp_path, path, key):
    """Both records state the conductors the sheet lands on and the volumes beside it."""

    def change(records) -> None:
        port = ports_in(records, path)[closed(run)[-1]]
        facts = port["metadata"] if path == INDEX_MAP else port
        facts[key] = [*facts[key][:-1], "another"]

    assert refused_by(run, tmp_path, change) == EVERY


# ---- The sheets of open elements --------------------------------------------------------------------------------


def number_a_volume(number: int) -> Change:
    """Give a volume of the mesh manifest a ``port_index``: it is no sheet all the same."""

    def change(records) -> None:
        groups = records[MESH_MANIFEST]["groups"]
        next(g for g in groups if g["dimension"] == 3)["port_index"] = number

    return change


@pytest.mark.parametrize("volume", [False, True])
def test_a_gap_without_a_sheet_is_refused(middle_open, tmp_path, volume):
    """A volume with the number is no sheet."""

    def change(records) -> None:
        changing(lose(2), MESH_MANIFEST)(records)
        if volume:
            number_a_volume(2)(records)

    assert refused_by(middle_open, tmp_path, change) == EVERY


def test_the_config_is_compared_without_a_mesh_manifest(middle_open, tmp_path):
    """A lost entry shows in the config alone; without either record nothing says that the number is lost."""
    lost = changing(lose(1), INDEX_MAP)
    with pytest.raises(
        ValueError, match="must have the numbers of the LumpedPort rows"
    ):
        inspected(middle_open, tmp_path / "config", lost, without=(MESH_MANIFEST,))
    report = inspected(
        middle_open, tmp_path / "neither", lost, without=(MESH_MANIFEST, CONFIG)
    )
    assert len(report.passes) == 3


def test_a_number_far_away_is_no_burden_without_a_mesh_manifest(middle_open, tmp_path):
    """The inspection reports the passes: nothing there says that the number is wrong, and nothing lists up to it."""
    change = changing(renumber(3, FAR), CONFIG, INDEX_MAP)
    with little_memory():
        report = inspected(
            middle_open, tmp_path / "run", change, without=(MESH_MANIFEST,)
        )
    assert len(report.passes) == 3


@pytest.mark.parametrize("number", [2, 3])
@pytest.mark.parametrize("without", [(), (CONFIG,)])
def test_a_driven_sheet_without_a_port_is_refused(driven, tmp_path, number, without):
    """Driven takes no open element, so its mesh alone shows that the port is lost."""
    with pytest.raises(ValueError, match="1..N|numbers of the"):
        inspected(
            driven,
            tmp_path / "run",
            changing(lose(number), INDEX_MAP, CONFIG),
            without=without,
        )


# ---- The Driven config ---------------------------------------------------------------------------------------


def test_a_driven_config_refuses_an_open_binding(driven):
    """Called by itself, below ``DrivenSim``: the config would only miss the row of the open element."""
    sim = driven.sim
    ports = list(sim._resolved_ports)  # noqa: SLF001 -- the bindings of mesh()
    common = sim._start_config()  # noqa: SLF001 -- what write_config() gives it
    assert build_driven_config(common, ports=ports, sweep=sim.sweep).index_entries
    ports[1] = replace(ports[1], circuit={}, excited=False)
    with pytest.raises(ValueError, match=r"open elements \['P2 chip/P2'\]"):
        build_driven_config(common, ports=ports, sweep=sim.sweep)
