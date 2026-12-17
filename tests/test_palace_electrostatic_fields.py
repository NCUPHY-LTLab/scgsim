"""The field basis of a returned Electrostatic run, its field manifest, and the saved-field controls.

The run folders are those ``write_config()`` and ``prepare_handoff()`` write for a real Route B SGB build with
two terminals, ``pad`` (Index 1) and ``plane`` (Index 2) (``palace_convergence_support``), prepared with
``save_fields="all"``.  The run script, the recorder and the convergence runner run for real; the ``palace``
they start is the stand-in of ``palace_stand_in_solver``.  Every ParaView file here is synthetic, written by
``palace_field_fixtures`` in the layout and encodings of Palace 0.18.1: it is not Palace output and says nothing
about physics.  Each terminal's synthetic field per volt is linear in x, so every energy below has a closed
form, and the two terminals are excited at different voltages (Palace excites all at one), so a field divided by
the wrong terminal's voltage shows.

The tests of the cells a field is integrated on (``tetra_cells``) build their grids in memory, a flat cell's
nodes rounded to Float32 as Palace stores them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from palace_convergence_support import electrostatic
from palace_field_fixtures import (
    CELLS,
    cell_nodes,
    field,
    linear_product,
    write_collections,
)
from palace_stop_support import prepared_run, rewrite_json, run_script

from scgsim.contracts.palace_field_manifest import FIELD_MANIFEST_SCHEMA
from scgsim.contracts.palace_run_folder import (
    CONFIG,
    FIELD_MANIFEST,
    RETURNED_RECEIPT,
    read_json,
)
from scgsim.palace import (
    ElectrostaticFieldBasis,
    ElectrostaticSim,
    FieldMap,
    resolve_palace_result,
)
from scgsim.palace.results.electrostatic_fields import electrostatic_field_basis
from scgsim.palace.results.field_map import VACUUM_PERMITTIVITY_F_PER_M
from scgsim.palace.results.tetra_cells import tetra_cells

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)

_EXCITATION_V = {1: 19.4, 2: 7.0}
_TWO_PASSES = [(100.0, 300.0), (101.0, 300.06)]
_PASS_SCALE = {1: 0.5, 2: 1.0}
"""Each pass's fields are its scale times the fields per volt times V_inc, so a field of the wrong pass shows."""


def _run(root: Path, *, save_fields="all", skip=(), fields=True):
    """A two-pass run whose passes save synthetic fields; returned and resolved, with its material rows."""
    run = prepared_run(root, declare=False, values=_TWO_PASSES, save_fields=save_fields)
    rows = read_json(run.root / CONFIG)["Domains"]["Materials"]
    attributes = (rows[0]["Attributes"][0], rows[-1]["Attributes"][0])
    for number in (1, 2):
        folder = root / "solve" / f"pass{number}"
        (folder / "terminal-V.csv").write_text(
            "i,V_inc[i] (V)\n"
            + "".join(f"{i},{v}\n" for i, v in _EXCITATION_V.items()),
            encoding="utf-8",
        )
        if fields:
            write_collections(
                folder, _EXCITATION_V, attributes, scale=_PASS_SCALE[number], skip=skip
            )
    assert run_script(run) == 0
    result = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    permittivity = {
        attribute: row["Permittivity"] * VACUUM_PERMITTIVITY_F_PER_M
        for row in rows
        for attribute in row["Attributes"]
    }
    return result, [permittivity[attributes[0]], permittivity[attributes[1]]]


@pytest.fixture(scope="module")
def returned(tmp_path_factory):
    """The run with every terminal's field saved, its basis, and the permittivity of each rank's cells."""
    result, permittivity = _run(tmp_path_factory.mktemp("fields"))
    return result, result.electrostatic_field_basis(), permittivity


def _expected_gram(permittivity, scale: float = 1.0) -> np.ndarray:
    """∫ ε Eᵢ · Eⱼ of the synthetic per-volt fields in farads, from the closed form, cell by cell."""
    gram = np.zeros((2, 2))
    for i in (1, 2):
        for j in (1, 2):
            gram[i - 1, j - 1] = sum(
                epsilon
                * scale**2
                * linear_product(
                    corners,
                    lambda points, k=i: field(k, points),
                    lambda points, k=j: field(k, points),
                )
                * 1e-18
                for epsilon, cells in zip(permittivity, CELLS, strict=True)
                for corners in cells
            )
    return gram


# ---- Saving the fields ---------------------------------------------------------------------------------------


def test_save_fields_all_saves_every_terminal_with_paraview_on(returned):
    """``save_fields="all"`` writes ``Save`` as the number of terminals and ParaView output on."""
    result, _, _ = returned
    config = result.provenance.config
    assert config["Solver"]["Electrostatic"]["Save"] == 2
    assert config["Problem"]["OutputFormats"]["Paraview"] is True


def test_a_partial_save_is_refused(tmp_path):
    """Saving the first terminal's field and not the second's is no basis, and ``write_config`` says so."""
    with pytest.raises(ValueError, match="only the first 1 of the 2 terminals"):
        prepared_run(tmp_path, declare=False, values=_TWO_PASSES, save_fields=1)


def test_saved_fields_with_paraview_off_are_refused(tmp_path):
    """A saved field Palace would write in no ParaView file is refused, not written as a config."""
    sim = electrostatic(tmp_path / "model")
    sim.set_electrostatic(save_fields="all")
    sim.set_numerical(output_paraview=False)
    with pytest.raises(ValueError, match="saved fields need ParaView output"):
        sim.write_config()


def test_save_fields_takes_all_or_a_count():
    """Another text than ``"all"`` is refused when it is set."""
    with pytest.raises(ValueError, match="must be 0, 'all' or a number of terminals"):
        ElectrostaticSim().set_electrostatic(save_fields="every")


# ---- The manifest the recorder writes -------------------------------------------------------------------------


def test_the_receipt_records_the_manifest_and_no_field_file(returned):
    """The receipt records the manifest as one more output; the field files are recorded in the manifest only."""
    result, _, _ = returned
    receipt = read_json(result.run_dir / RETURNED_RECEIPT)
    paths = [record["path"] for record in receipt["output_files"]]
    assert FIELD_MANIFEST in paths
    assert not [path for path in paths if "/paraview/" in path]


def test_the_manifest_records_each_folder_collection_and_cycle(returned):
    """One entry per output folder, collection and cycle, each cycle with its kind, Index and hashed files."""
    result, _, _ = returned
    manifest = read_json(result.run_dir / FIELD_MANIFEST)
    assert manifest["schema"] == FIELD_MANIFEST_SCHEMA
    assert manifest["handoff_id"] == result.returned_receipt.handoff_id
    assert [entry["folder"] for entry in manifest["folders"]] == [
        "results/palace",
        "results/palace/iteration1",
    ]
    for entry in manifest["folders"]:
        collections = {item["name"]: item for item in entry["collections"]}
        assert sorted(collections) == ["electrostatic", "electrostatic_boundary"]
        domain = collections["electrostatic"]["cycles"]
        assert [(c["cycle"], c["kind"], c["series_index"]) for c in domain] == [
            (1, "excitation", 1),
            (2, "excitation", 2),
            (3, "final", None),
        ]
        boundary = collections["electrostatic_boundary"]["cycles"]
        assert [c["kind"] for c in boundary] == ["excitation", "excitation"]
        for cycle in domain:
            assert len(cycle["pieces"]) == 2
            for record in (cycle["pvtu"], *cycle["pieces"]):
                path = result.run_dir / record["path"]
                assert record["present"] is True
                assert record["bytes"] == path.stat().st_size
                assert path.parent.name == f"Cycle{cycle['cycle']:06d}"
        assert domain[0]["point_arrays"] == ["E", "V"]
        assert "Rank" in domain[-1]["cell_arrays"]


def test_a_run_saving_no_field_writes_no_manifest(tmp_path):
    """``save_fields=0``: no manifest, no receipt record of one, and a basis absent for that reason."""
    result, _ = _run(tmp_path, save_fields=0, fields=False)
    assert not (result.run_dir / FIELD_MANIFEST).exists()
    basis = result.electrostatic_field_basis()
    assert basis.field_status.startswith("absent: the run saved no field")
    assert basis.saved is None
    with pytest.raises(ValueError, match="the run saved no field"):
        basis.field({"pad": 1.0, "plane": 0.0})


# ---- The basis ------------------------------------------------------------------------------------------------


def test_the_basis_is_the_runs_terminals_and_excitation_voltages(returned):
    """The same terminals as ``electrostatic_result()``, V_inc by Index from ``terminal-V``, and its provenance."""
    result, basis, _ = returned
    assert isinstance(basis, ElectrostaticFieldBasis)
    assert basis.field_status == "available"
    assert basis.terminals == result.electrostatic_result().terminals
    assert dict(basis.excitation_v) == {"pad": 19.4, "plane": 7.0}
    provenance = basis.provenance
    receipt = {
        item["path"]: item
        for item in read_json(result.run_dir / RETURNED_RECEIPT)["output_files"]
    }
    assert provenance["source"] == "verified_final_palace_fields"
    assert provenance["result_folder"] == "results/palace"
    assert [item["path"] for item in provenance["output_files"]] == [
        "results/palace/terminal-C.csv",
        "results/palace/terminal-V.csv",
        "results/palace/palace.json",
    ]
    assert provenance["field_manifest_sha256"] == receipt[FIELD_MANIFEST]["sha256"]
    assert [item["path"] for item in provenance["field_files"]] == [
        f"results/palace/paraview/electrostatic/Cycle{index:06d}/proc{rank:06d}.vtu"
        for index in (1, 2)
        for rank in (0, 1)
    ]


def test_the_field_is_the_voltage_weighted_sum_per_volt(returned):
    """``field(v)`` is Σ vᵢ Eᵢ / V_inc,i on Palace's own nodes, its potential the same sum of the potentials."""
    _, basis, _ = returned
    result = basis.field({"pad": 1.0, "plane": -0.5})
    assert isinstance(result, FieldMap)
    points = result.grid.points
    expected = 1.0 * field(1, points) - 0.5 * field(2, points)
    assert result.electric_field_v_per_m == pytest.approx(expected, rel=1e-6, abs=1e-6)
    assert result.grid.points.shape == (30, 3)
    assert not np.iscomplexobj(result.electric_field_v_per_m)


@pytest.mark.parametrize(
    "voltages",
    [
        {"pad": 1.0, "plane": -1.0},
        {"pad": 1.0, "plane": 0.0},
        {"pad": 0.0, "plane": 1.0},
        {"pad": 1.0 + 0.5j, "plane": -0.25j},
    ],
)
def test_the_field_energy_is_half_the_gram_form(returned, voltages):
    """½ ∫ ε |E|² of ``field(v)`` is ½ vᴴ G v with G from the closed form, for real and complex voltages."""
    _, basis, permittivity = returned
    gram = _expected_gram(permittivity)
    vector = np.array([voltages["pad"], voltages["plane"]])
    expected = 0.5 * float(np.real(np.conj(vector) @ gram @ vector))
    assert basis.field(voltages).energy_j() == pytest.approx(expected, rel=1e-6)


def test_the_gram_matrix_is_the_closed_form_in_either_order(returned):
    """``gram_f()`` is ∫ ε Eᵢ · Eⱼ per volt over the cells; ``order`` permutes its rows and columns."""
    _, basis, permittivity = returned
    gram = _expected_gram(permittivity)
    assert basis.gram_f() == pytest.approx(gram, rel=1e-6)
    assert basis.gram_f(order=["plane", "pad"]) == pytest.approx(
        gram[::-1, ::-1], rel=1e-6
    )


def test_a_chosen_pass_reads_its_own_fields(returned):
    """``palace_iteration=1`` reads ``iteration1``'s fields, which are half the final pass's."""
    result, _, permittivity = returned
    basis = result.electrostatic_field_basis(palace_iteration=1)
    assert basis.provenance["result_folder"] == "results/palace/iteration1"
    assert basis.provenance["source"] == "verified_iteration_palace_fields"
    assert basis.gram_f() == pytest.approx(
        _expected_gram(permittivity, scale=0.5), rel=1e-6
    )


def test_capacitive_energy_needs_no_cp(returned):
    """½ Re(vᴴ C v) from the Maxwell matrix, for a run without Cp."""
    result, _, _ = returned
    es = result.electrostatic_result()
    assert es.cp_status.startswith("absent: ")
    voltages = {"pad": 1.0 + 1.0j, "plane": -0.5}
    vector = np.array([1.0 + 1.0j, -0.5])
    expected = 0.5 * float(
        np.real(np.conj(vector) @ es.capacitance.matrix_f() @ vector)
    )
    assert es.capacitive_energy_j(voltages) == pytest.approx(expected, rel=1e-12)


# ---- Refusals -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("voltages", "match"),
    [
        ({"pad": 1.0}, r"missing \['plane'\]: a terminal left out is not taken as 0 V"),
        ({"pad": 1.0, "plane": 0.0, "ghost": 1.0}, r"unknown \['ghost'\]"),
        ({"pad": float("nan"), "plane": 0.0}, "must be finite real or complex numbers"),
        ([1.0, 0.0], "must map each terminal name to its voltage"),
    ],
)
def test_the_field_refuses_missing_or_incomplete_voltages(returned, voltages, match):
    """The voltage rules of ``energies()``: every terminal, finite, by name; the refusal names ``field``."""
    _, basis, _ = returned
    with pytest.raises(ValueError, match=match) as error:
        basis.field(voltages)
    assert "ElectrostaticFieldBasis.field" in str(error.value)
    es = returned[0].electrostatic_result()
    with pytest.raises(ValueError, match=match):
        es.capacitive_energy_j(voltages)


def test_a_handoff_without_a_manifest_reads_as_absent(tmp_path):
    """A receipt that records no manifest, as one written before SCGSim recorded fields: absent, refused on use."""
    run = prepared_run(tmp_path, declare=False, values=_TWO_PASSES, save_fields="all")
    assert run_script(run) == 0
    rewrite_json(
        run.root / RETURNED_RECEIPT,
        lambda receipt: receipt.update(
            output_files=[
                record
                for record in receipt["output_files"]
                if record["path"] != FIELD_MANIFEST
            ]
        ),
    )
    result = resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
    basis = result.electrostatic_field_basis()
    assert basis.field_status.startswith(
        "absent: the run's receipt records no field manifest"
    )
    assert basis.provenance["field_manifest_sha256"] is None
    with pytest.raises(ValueError, match="records no field manifest"):
        basis.gram_f()


def test_a_changed_manifest_is_refused(tmp_path):
    """A manifest whose bytes are not the receipt's record is refused when the basis is read."""
    result, _ = _run(tmp_path)
    manifest = result.run_dir / FIELD_MANIFEST
    payload = json.loads(manifest.read_text())
    payload["folders"].reverse()
    manifest.write_text(json.dumps(payload))
    with pytest.raises(
        ValueError, match="palace_field_manifest.json: is missing or changed"
    ):
        result.electrostatic_field_basis()


def test_a_changed_field_file_is_refused_when_opened(tmp_path):
    """A piece whose bytes are not the manifest's record is refused by the call that opens it."""
    result, _ = _run(tmp_path)
    basis = result.electrostatic_field_basis()
    piece = result.run_dir / basis.provenance["field_files"][-1]["path"]
    piece.write_bytes(piece.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=r"proc000001\.vtu: is missing or changed"):
        basis.field({"pad": 1.0, "plane": 0.0})


def test_a_missing_cycle_reads_as_absent_and_is_refused(tmp_path):
    """A manifest without terminal ``plane``'s cycle gives no basis; ``field`` says which terminal."""
    result, _ = _run(tmp_path, skip=(2,))
    basis = result.electrostatic_field_basis()
    assert "0 excitation cycles of terminal 'plane' (Index 2)" in basis.field_status
    with pytest.raises(ValueError, match="terminal 'plane'"):
        basis.field({"pad": 1.0, "plane": 0.0})


# ---- The field map --------------------------------------------------------------------------------------------


def test_the_field_map_writes_a_vtu_outside_the_run_folder(returned, tmp_path):
    """``write`` refuses the run folder and writes Palace's grid with E and V, real and imaginary parts apart."""
    pyvista = pytest.importorskip("pyvista")
    result, basis, _ = returned
    complex_map = basis.field({"pad": 1.0j, "plane": 1.0})
    with pytest.raises(ValueError, match="outside the run folder"):
        complex_map.write(result.run_dir / "field.vtu")
    written = pyvista.read(complex_map.write(tmp_path / "out" / "field.vtu"))
    assert written.n_cells == 3
    assert sorted(written.point_data) == ["E_imag", "E_real", "V_imag", "V_real"]
    assert np.asarray(written.point_data["E_imag"]) == pytest.approx(
        np.imag(complex_map.electric_field_v_per_m)
    )
    assert list(written.cell_data["attribute"]) == list(complex_map.grid.attributes)


# ---- The cells a field is integrated on -----------------------------------------------------------------------

_FLOAT32_STEP_UM = 2.0**-14
"""The spacing of Float32 numbers from 512 to 1024: the flat cell's coordinates, in µm, lie there."""


def _order_two_cells(points, connectivity, where):
    """``tetra_cells`` of order-2 Lagrange cells, 10 nodes each, with ``points`` in µm."""
    count = len(connectivity) // 10
    return tetra_cells(
        points,
        connectivity,
        np.arange(1, count + 1) * 10,
        np.full(count, 71, dtype=np.uint8),
        1e-6,
        where,
    )


def test_a_curved_cell_is_not_integrated():
    """A node off its straight lattice point is refused, with how far off it is: the rule is exact only on straight cells."""
    points = cell_nodes(CELLS[0][0])
    points[4] += (0.0, 0.0, 0.25)
    with pytest.raises(
        ValueError,
        match=r"has 1 cells whose nodes are not at the lattice points of a straight cell .*: cell 0 by 0\.25 ",
    ):
        _order_two_cells(points, np.arange(10), "a curved cell")


@pytest.mark.parametrize("position", [0, 1])
def test_a_flat_straight_cell_is_integrated_exactly(position):
    """A straight cell as flat as AMR makes them, first in the grid or among others, is integrated exactly.

    The flat cell is 100 nm long with a shortest edge of 0.36 nm, at 10³ µm, its corners Float32 numbers.  Its
    fourth corner is one Float32 step, 0.06 nm, above the face of the other three, so a node between it and
    another corner is half a step off a Float32 number and Palace stores it rounded: by a whole lattice step
    in the cell's own reference coordinates, so the cell's own rounding would read it in another node order.
    """
    steps = np.array([(0, 0, 0), (1638, 0, 0), (819, 1311, 0), (822, 1316, 1)])
    corners = [1000.0 + np.array(cell) / 16 for cell in (CELLS[0][0], CELLS[1][0])]
    corners.insert(position, 1000.0 + steps * _FLOAT32_STEP_UM)
    exact = np.vstack([cell_nodes(cell) for cell in corners])
    stored = exact.astype(np.float32).astype(float)
    flat_nodes = slice(10 * position, 10 * position + 10)
    assert np.abs(stored[flat_nodes] - exact[flat_nodes]).max() == _FLOAT32_STEP_UM / 2
    cells = _order_two_cells(stored, np.arange(30), "a flat cell")
    values = field(1, exact)
    expected = [
        linear_product(cell, lambda p: field(1, p), lambda p: field(1, p)) * 1e-18
        for cell in corners
    ]
    assert cells.cell_products(values, values) == pytest.approx(expected, rel=1e-9)


def test_a_cell_listing_its_nodes_in_another_order_is_not_integrated():
    """A cell listing two of its edge middles the other way round is refused, named with how far they are off.

    The first cell is the better shaped, so its node order is the grid's; the second's middles of edges 0-1
    and 2-0, at (2, 0, 0) and (0, 1, 0), are each 2 model units off the other's place.
    """
    points = np.vstack([cell_nodes(CELLS[1][0]), cell_nodes(CELLS[0][0])])
    connectivity = np.arange(20)
    connectivity[[14, 16]] = connectivity[[16, 14]]
    with pytest.raises(
        ValueError,
        match=r"has 1 cells .* in the node order of its best-shaped cell 0: cell 1 by 2 \(tolerance [0-9.e+-]+\), "
        "in model units",
    ):
        _order_two_cells(points, connectivity, "two cells")


def test_only_an_electrostatic_run_has_a_field_basis():
    """Anything but a resolved Electrostatic run is refused, and the refusal names this call."""
    with pytest.raises(
        TypeError,
        match="electrostatic_field_basis requires a resolved Palace Electrostatic run",
    ):
        electrostatic_field_basis(object())
