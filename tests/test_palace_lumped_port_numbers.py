"""The numbers of the lumped-port entries against the config and the mesh, one rule for every reader (issue #459).

An open element of an Eigenmode run leaves a gap in the numbers; any other missing or added number is a lost or a
foreign record.  Most cases have ``P1`` and ``P3`` with a value and ``P2`` open.
"""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from palace_input_package_support import change_json, little_memory, packed, repacked
from palace_mesh_file_support import without_gmsh
from palace_reuse_mesh_support import returned_run
from test_palace_open_element import SHEETS, VALUE, eigenmode, plan_of

from scgsim.contracts.palace_run_folder import (
    CONFIG,
    HANDOFF_METADATA,
    INDEX_MAP,
    MESH_MANIFEST,
    OUTPUT_DIR,
    read_json,
)
from scgsim.geometry import LumpedPort
from scgsim.palace import DrivenSim, Points, inspect_run_trustworthiness
from scgsim.palace.config.config import build_driven_config
from scgsim.palace.results.index_contract import validate_lumped_port_numbers
from scgsim.palace.results.resolve import check_index_and_config

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)

PORTS = "Boundaries.LumpedPort"
FAR = 10**12
"""A number no simulation gives; whoever lists the numbers up to it needs more memory than there is."""


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A returned run with ``P2`` open."""
    with pytest.MonkeyPatch.context() as patch:
        return returned_run(
            patch, tmp_path_factory.mktemp("run"), plan=plan_of(VALUE, None, VALUE)
        )


@pytest.fixture(scope="module")
def driven_sim(tmp_path_factory) -> DrivenSim:
    """A Driven simulation with three ports, meshed and with its config."""
    plan = plan_of(VALUE)
    plan.set_lumped_elements(
        [LumpedPort(sheet, reference_net="pad", impedance_ohm=50.0) for sheet in SHEETS]
    )
    sim = DrivenSim()
    sim.set_plan(plan.prepare())
    sim.set_output_dir(tmp_path_factory.mktemp("driven") / "run")
    sim.set_driven([Points([5e9])])
    sim.set_numerical(amr_max_passes=0)
    with pytest.MonkeyPatch.context() as patch:
        without_gmsh(patch)
        sim.mesh()
        sim.write_config()
    return sim


def lose_entry(number: int):
    """Take the index entry of ``number`` away."""

    def change(records) -> None:
        records[INDEX_MAP]["entries"] = [
            entry
            for entry in records[INDEX_MAP]["entries"]
            if (entry["section"], entry["index"]) != (PORTS, number)
        ]

    return change


def lose_row(number: int):
    """Take the ``LumpedPort`` row of ``number`` away."""

    def change(records) -> None:
        boundaries = records[CONFIG]["Boundaries"]
        boundaries["LumpedPort"] = [
            row for row in boundaries["LumpedPort"] if row["Index"] != number
        ]

    return change


def lose_sheet(number: int):
    """Take the port sheet of ``number`` out of the mesh manifest."""

    def change(records) -> None:
        manifest = records[MESH_MANIFEST]
        manifest["groups"] = [
            group for group in manifest["groups"] if group.get("port_index") != number
        ]

    return change


def number_a_volume(number: int):
    """Give a volume of the mesh manifest a ``port_index``: it is no sheet all the same."""

    def change(records) -> None:
        volume = next(
            g for g in records[MESH_MANIFEST]["groups"] if g["dimension"] == 3
        )
        volume["port_index"] = number

    return change


def renumber(old: int, new: int):
    """Give the element ``old`` the number ``new`` in the index map and in the config."""

    def change(records) -> None:
        for entry in records[INDEX_MAP]["entries"]:
            if (entry["section"], entry["index"]) == (PORTS, old):
                entry["index"] = new
        for row in records[CONFIG]["Boundaries"]["LumpedPort"]:
            if row["Index"] == old:
                row["Index"] = new

    return change


def partly_returned(run, folder: Path, *changes, without: tuple[str, ...] = ()) -> Path:
    """A folder with the passes and the records of ``run`` but the receipt, changed, and ``without`` some of them."""
    root = run.handoff.run_dir
    records = {
        path: read_json(root / path)
        for path in (HANDOFF_METADATA, INDEX_MAP, MESH_MANIFEST, CONFIG)
    }
    for change in changes:
        change(records)
    for path, record in records.items():
        if path not in without:
            (folder / path).parent.mkdir(parents=True, exist_ok=True)
            (folder / path).write_text(json.dumps(record), encoding="utf-8")
    shutil.copytree(root / OUTPUT_DIR, folder / OUTPUT_DIR, dirs_exist_ok=True)
    return folder


# ---- A returned folder ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "without", [(), (MESH_MANIFEST,), (CONFIG,), (MESH_MANIFEST, CONFIG)]
)
def test_a_partly_returned_folder_with_an_open_element_is_inspected(
    run, tmp_path, without
):
    """Its passes are reported whichever record is not there yet, as they are from the complete folder."""
    whole = inspect_run_trustworthiness(run.handoff.run_dir)
    report = inspect_run_trustworthiness(
        partly_returned(run, tmp_path / "run", without=without)
    )
    assert len(whole.passes) == 3
    assert [item.pass_index for item in report.passes] == [
        item.pass_index for item in whole.passes
    ]


REFUSED = {
    "a missing last entry": ([lose_entry(3)], r"\[1\].*\[1, 3\]"),
    "a missing first entry": ([lose_entry(1)], r"\[3\].*\[1, 3\]"),
    "an extra entry": ([lose_row(3)], r"\[1, 3\].*\[1\]"),
    "no sheet of the gap": ([lose_sheet(2)], r"port sheets .*1\.\.N.*\[1, 3\]"),
    "a volume with the number of the gap": (
        [lose_sheet(2), number_a_volume(2)],
        r"port sheets .*1\.\.N.*\[1, 3\]",
    ),
    "a number without a sheet": ([renumber(3, 4)], r"numbers \[4\].*no port sheet"),
    "a volume with the number of an entry": (
        [renumber(3, 4), number_a_volume(4)],
        r"numbers \[4\].*no port sheet",
    ),
    "a number far away": ([renumber(3, FAR)], rf"numbers \[{FAR}\].*no port sheet"),
}
"""What is changed in the records, and what the refusal says."""


@pytest.mark.parametrize("case", REFUSED)
def test_a_number_no_open_element_explains_is_refused(run, tmp_path, case):
    """By the inspection of a folder and by the check of a resolved result, without listing up to the number."""
    changes, message = REFUSED[case]
    folder = partly_returned(run, tmp_path / "run", *changes)
    with little_memory(), pytest.raises(ValueError, match=message):
        inspect_run_trustworthiness(folder)
    provenance = run.result.provenance
    records = replace(
        provenance,
        index_map=read_json(folder / INDEX_MAP),
        mesh_manifest=read_json(folder / MESH_MANIFEST),
        config=read_json(folder / CONFIG),
    )
    check_index_and_config(provenance, route="B", problem="Eigenmode")
    with little_memory(), pytest.raises(ValueError, match=message):
        check_index_and_config(records, route="B", problem="Eigenmode")


def test_the_config_is_compared_without_a_mesh_manifest(run, tmp_path):
    """A lost entry shows in the config alone; without either record nothing says that the number is lost."""
    lost = [lose_entry(1)]
    with pytest.raises(
        ValueError, match="must have the numbers of the LumpedPort rows"
    ):
        inspect_run_trustworthiness(
            partly_returned(run, tmp_path / "config", *lost, without=(MESH_MANIFEST,))
        )
    folder = partly_returned(
        run, tmp_path / "neither", *lost, without=(MESH_MANIFEST, CONFIG)
    )
    assert len(inspect_run_trustworthiness(folder).passes) == 3


def test_a_number_far_away_is_no_burden_without_a_mesh_manifest(run, tmp_path):
    """The inspection reports the passes: nothing there says that the number is wrong, and nothing lists up to it."""
    folder = partly_returned(
        run, tmp_path / "run", renumber(3, FAR), without=(MESH_MANIFEST,)
    )
    with little_memory():
        assert len(inspect_run_trustworthiness(folder).passes) == 3


@pytest.mark.parametrize("number", [2, 3])
def test_a_driven_run_has_no_open_element(driven_sim, number):
    """A missing entry is a lost one though the mesh has its sheet, and with or without its row."""
    records = {
        path: read_json(driven_sim.output_dir / path)
        for path in (INDEX_MAP, MESH_MANIFEST, CONFIG)
    }

    def check(*, config: bool = True) -> None:
        validate_lumped_port_numbers(
            records[INDEX_MAP],
            "Driven",
            mesh_manifest=records[MESH_MANIFEST],
            config=records[CONFIG] if config else None,
        )

    check()
    check(config=False)
    lose_entry(number)(records)
    with pytest.raises(
        ValueError, match="must have the numbers of the LumpedPort rows"
    ):
        check()
    if number == 2:
        lose_row(2)(records)
        for config in (True, False):
            with pytest.raises(ValueError, match=r"must be numbered 1\.\.N.*\[1, 3\]"):
                check(config=config)


# ---- An input package ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("number", [2, FAR])
def test_a_package_with_a_number_without_its_sheet_is_refused(
    monkeypatch, tmp_path, number
):
    """The number of the open element and one far away, which the check does not list up to."""
    without_gmsh(monkeypatch)
    sim = eigenmode(plan_of(VALUE, None, VALUE), tmp_path / "run")
    sim.mesh()
    sim.write_config()
    package = packed(sim, tmp_path / "model.tar.gz")
    package.check()

    def change(files) -> None:
        records = {path: json.loads(files[path]) for path in (INDEX_MAP, CONFIG)}
        renumber(3, number)(records)
        for path, record in records.items():
            change_json(path, lambda old, record=record: old.update(record))(files)

    with little_memory():
        problems = repacked(package, tmp_path, change).problems()
    assert (CONFIG, "inconsistent_records") in problems
    assert (INDEX_MAP, "inconsistent_records") in problems


# ---- The Driven config ---------------------------------------------------------------------------------------


def test_a_driven_config_refuses_an_open_binding(driven_sim):
    """Called by itself, below ``DrivenSim``: the config would only miss the row of the open element."""
    ports = list(driven_sim._resolved_ports)  # noqa: SLF001 -- the bindings of mesh()
    common = driven_sim._start_config()  # noqa: SLF001 -- what write_config() gives it
    sweep = driven_sim.sweep
    assert len(build_driven_config(common, ports=ports, sweep=sweep).index_entries) > 3
    ports[1] = replace(ports[1], circuit={}, excited=False)
    with pytest.raises(ValueError, match=r"open elements \['P2 chip/P2'\]"):
        build_driven_config(common, ports=ports, sweep=sweep)
