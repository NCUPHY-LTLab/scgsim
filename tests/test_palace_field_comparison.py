"""An Eigenmode run's mode fields, field samplings, and two fields compared at one sampling.

The run folders are those ``write_config()`` and ``prepare_handoff()`` write for a real Route B SGB build
(``palace_convergence_support``): an Electrostatic run with terminals ``pad`` (Index 1) and ``plane`` (Index 2),
prepared with ``save_fields="all"``, and an Eigenmode run of two modes prepared with ``save=2``.  The run script,
the recorder and the convergence runner run for real; the ``palace`` they start is the stand-in of
``palace_stand_in_solver``.  Every ParaView file here is synthetic, written by ``palace_field_fixtures`` in the
layout and encodings of Palace 0.18.1: it is not Palace output and says nothing about physics.

The synthetic fields are linear in x on straight order-2 cells, so every energy, phase and sample below has a
closed form.  Mode 1 is terminal ``pad``'s field per volt times −2.5 e^(0.7i): aligned, it must equal the
aligned Electrostatic field of the pad at 1 V, with phase 0.7 and sign −1.  Mode 2 is
e^(−0.4i) (F₂ + 0.5i F₁), whose real and imaginary parts no single phase aligns, so its residual imaginary
energy share is not 0.
"""

from __future__ import annotations

import cmath
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from palace_field_fixtures import (
    CELLS,
    cell_nodes,
    field,
    linear_product,
    write_collections,
    write_mode_collections,
)
from palace_stop_support import prepared_run, run_script

from scgsim.contracts.palace_field_manifest import FIELD_MANIFEST_SCHEMA
from scgsim.contracts.palace_run_folder import (
    CONFIG,
    FIELD_MANIFEST,
    RETURNED_RECEIPT,
    read_json,
)
from scgsim.palace import (
    EigenmodeFieldSet,
    FieldComparison,
    FieldMap,
    FieldSampling,
    compare_fields,
    resolve_palace_result,
)
from scgsim.palace.results.eigenmode_fields import eigenmode_fields
from scgsim.palace.results.field_comparison import COMPARISON_SCHEMA
from scgsim.palace.results.field_map import VACUUM_PERMITTIVITY_F_PER_M
from scgsim.palace.results.tetra_cells import tetra_cells

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the run script is a POSIX shell script"
)

_EXCITATION_V = {1: 19.4, 2: 7.0}
_PASS_SCALE = {1: 0.5, 2: 1.0}
"""Each pass's fields are its scale times the final pass's, so a field of the wrong pass shows."""
_THETA_1, _THETA_2 = 0.7, -0.4
_C1 = -2.5 * cmath.exp(1j * _THETA_1)
_ALPHA = 0.5


def _mode_1(points: np.ndarray) -> np.ndarray:
    """Mode 1: terminal ``pad``'s field per volt, negated, scaled and turned by 0.7 rad."""
    return _C1 * field(1, points)


def _mode_2(points: np.ndarray) -> np.ndarray:
    """Mode 2: e^(−0.4i) (F₂ + 0.5i F₁), not real under any one phase."""
    return cmath.exp(1j * _THETA_2) * (
        field(2, points) + 1j * _ALPHA * field(1, points)
    )


def _attributes(root: Path) -> tuple[int, int]:
    """The attributes of the config's first and last material rows: rank 0's cells and rank 1's."""
    rows = read_json(root / CONFIG)["Domains"]["Materials"]
    return rows[0]["Attributes"][0], rows[-1]["Attributes"][0]


def _permittivity(result) -> list[float]:
    """The permittivity of each rank's cells, from the run's config."""
    rows = result.provenance.config["Domains"]["Materials"]
    by_attribute = {
        attribute: row["Permittivity"] * VACUUM_PERMITTIVITY_F_PER_M
        for row in rows
        for attribute in row["Attributes"]
    }
    return [
        by_attribute[rows[0]["Attributes"][0]],
        by_attribute[rows[-1]["Attributes"][0]],
    ]


def _electrostatic_run(root: Path):
    """A two-pass Electrostatic run saving every terminal's synthetic field, returned and resolved."""
    run = prepared_run(
        root, declare=False, values=[(100.0, 300.0), (101.0, 300.06)], save_fields="all"
    )
    for number in (1, 2):
        folder = root / "solve" / f"pass{number}"
        (folder / "terminal-V.csv").write_text(
            "i,V_inc[i] (V)\n"
            + "".join(f"{i},{v}\n" for i, v in _EXCITATION_V.items()),
            encoding="utf-8",
        )
        write_collections(
            folder, _EXCITATION_V, _attributes(run.root), scale=_PASS_SCALE[number]
        )
    assert run_script(run) == 0
    return resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)


def _eigenmode_run(root: Path, *, save: int = 2, skip: tuple[int, ...] = ()):
    """A two-pass Eigenmode run of two modes saving ``save`` of them, returned and resolved."""
    run = prepared_run(
        root,
        problem="Eigenmode",
        declare=False,
        values=[(5.0, 7.0), (5.2, 7.1)],
        save_fields=save,
    )
    for number in (1, 2):
        scale = _PASS_SCALE[number]
        if save:
            write_mode_collections(
                root / "solve" / f"pass{number}",
                {
                    1: lambda points, s=scale: s * _mode_1(points),
                    2: lambda points, s=scale: s * _mode_2(points),
                },
                _attributes(run.root),
                skip=skip,
            )
    assert run_script(run) == 0
    return resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)


@pytest.fixture(scope="module")
def returned(tmp_path_factory):
    """Both runs, the pad's field at 1 V, the mode fields, and each rank's permittivity."""
    es = _electrostatic_run(tmp_path_factory.mktemp("es"))
    eig = _eigenmode_run(tmp_path_factory.mktemp("eig"))
    return {
        "es": es,
        "eig": eig,
        "reference": es.electrostatic_field_basis().field({"pad": 1.0, "plane": 0.0}),
        "modes": eig.eigenmode_fields(),
        "permittivity": _permittivity(eig),
    }


def _gram(permittivity, first, second) -> float:
    """∫ ε first · second over the synthetic grid, in F·(V/m)², from the closed form, cell by cell."""
    return sum(
        epsilon * linear_product(corners, first, second) * 1e-18
        for epsilon, cells in zip(permittivity, CELLS, strict=True)
        for corners in cells
    )


def _closed_forms(permittivity) -> dict[str, float]:
    """The Gram entries of the per-volt fields F₁ and F₂."""
    f1 = lambda points: field(1, points)  # noqa: E731 -- a field passed by name to the closed form
    f2 = lambda points: field(2, points)  # noqa: E731
    return {
        "11": _gram(permittivity, f1, f1),
        "22": _gram(permittivity, f2, f2),
        "12": _gram(permittivity, f1, f2),
    }


# ---- The mode fields ------------------------------------------------------------------------------------------


def test_the_manifest_records_each_mode_cycle(returned):
    """``save=2`` records cycles 1 and 2 as modes 1 and 2, then the final cycle, with E_real and E_imag."""
    result = returned["eig"]
    manifest = read_json(result.run_dir / FIELD_MANIFEST)
    assert manifest["schema"] == FIELD_MANIFEST_SCHEMA
    assert manifest["problem"] == "Eigenmode"
    for entry in manifest["folders"]:
        collections = {item["name"]: item for item in entry["collections"]}
        assert sorted(collections) == ["eigenmode", "eigenmode_boundary"]
        domain = collections["eigenmode"]["cycles"]
        assert [(c["cycle"], c["kind"], c["series_index"]) for c in domain] == [
            (1, "mode", 1),
            (2, "mode", 2),
            (3, "final", None),
        ]
        assert domain[0]["point_arrays"] == ["E_real", "E_imag", "B_real", "B_imag"]
    receipt = read_json(result.run_dir / RETURNED_RECEIPT)
    assert FIELD_MANIFEST in [record["path"] for record in receipt["output_files"]]


def test_the_field_set_is_the_saved_modes_with_palaces_energies(returned):
    """Modes 1 and 2, Palace's E_elec of each from ``domain-E``, and the provenance of the result's files."""
    modes = returned["modes"]
    assert isinstance(modes, EigenmodeFieldSet)
    assert modes.field_status == "available"
    assert modes.modes == (1, 2)
    assert dict(modes.palace_electric_energy_j) == {1: 1e-20, 2: 1e-20}
    provenance = modes.provenance
    assert provenance["problem"] == "Eigenmode"
    assert provenance["source"] == "verified_final_palace_fields"
    assert [item["path"] for item in provenance["output_files"]] == [
        "results/palace/eig.csv",
        "results/palace/domain-E.csv",
        "results/palace/palace.json",
    ]
    assert [item["path"] for item in provenance["field_files"]] == [
        f"results/palace/paraview/eigenmode/Cycle{mode:06d}/proc{rank:06d}.vtu"
        for mode in (1, 2)
        for rank in (0, 1)
    ]


def test_a_mode_field_is_its_complex_field_and_energy(returned):
    """``field(m)`` is E_real + i E_imag at Palace's nodes; its energy is ½ ∫ ε |E|² in closed form."""
    modes, gram = returned["modes"], _closed_forms(returned["permittivity"])
    first = modes.field(1)
    assert isinstance(first, FieldMap)
    assert (first.mode, first.voltages_v, first.potential_v) == (1, None, None)
    expected = _mode_1(first.grid.points)
    assert first.electric_field_v_per_m == pytest.approx(expected, rel=1e-6, abs=1e-6)
    assert first.energy_j() == pytest.approx(0.5 * abs(_C1) ** 2 * gram["11"], rel=1e-6)
    second = modes.field(2).energy_j()
    assert second == pytest.approx(
        0.5 * (gram["22"] + _ALPHA**2 * gram["11"]), rel=1e-6
    )


def test_a_chosen_pass_reads_its_own_mode_fields(returned):
    """``palace_iteration=1`` reads ``iteration1``'s fields, half the final pass's."""
    modes = returned["eig"].eigenmode_fields(palace_iteration=1)
    assert modes.provenance["result_folder"] == "results/palace/iteration1"
    final = returned["modes"].field(1).energy_j()
    assert modes.field(1).energy_j() == pytest.approx(0.25 * final, rel=1e-6)


def test_a_mode_that_was_not_saved_is_refused(returned):
    """Only a saved mode's number is a field: 3 is refused, and so is a mode given as a float."""
    with pytest.raises(ValueError, match=r"must be a saved mode's number m"):
        returned["modes"].field(3)
    with pytest.raises(ValueError, match=r"must be a saved mode's number m"):
        returned["modes"].field(1.0)


def test_a_run_saving_no_mode_has_no_fields(tmp_path):
    """``save=0``: no manifest, a set absent for that reason, and ``field`` refused with it."""
    result = _eigenmode_run(tmp_path, save=0)
    assert not (result.run_dir / FIELD_MANIFEST).exists()
    modes = result.eigenmode_fields()
    assert modes.field_status.startswith("absent: the run saved no field")
    assert modes.modes == ()
    with pytest.raises(ValueError, match="the run saved no field"):
        modes.field(1)


def test_a_missing_mode_cycle_reads_as_absent(tmp_path):
    """A manifest without mode 2's cycle gives no field set, and says which mode."""
    modes = _eigenmode_run(tmp_path, skip=(2,)).eigenmode_fields()
    assert "0 mode cycles of mode 2" in modes.field_status


def test_only_an_eigenmode_run_has_mode_fields(returned):
    """An Electrostatic run is refused, and the refusal names where its fields are."""
    with pytest.raises(TypeError, match="electrostatic_field_basis"):
        returned["es"].eigenmode_fields()
    with pytest.raises(
        TypeError, match="eigenmode_fields requires a resolved Palace Eigenmode run"
    ):
        eigenmode_fields(object())


def test_a_field_map_is_of_voltages_or_of_a_mode(returned):
    """A field map with both, or neither, of voltages and a mode is refused."""
    reference = returned["reference"]
    with pytest.raises(ValueError, match="never both nor neither"):
        FieldMap(
            grid=reference.grid,
            electric_field_v_per_m=reference.electric_field_v_per_m,
            permittivity_f_per_m=reference.permittivity_f_per_m,
            run_dir=reference.run_dir,
            provenance=reference.provenance,
        )


# ---- Samplings ------------------------------------------------------------------------------------------------


def test_a_line_and_a_plane_lay_out_their_points():
    """A line includes both ends; a plane's point i * nv + j is at origin + i/(nu−1) u + j/(nv−1) v."""
    line = FieldSampling.line((0.0, 0.0, 1.0), (2.0, 0.0, 1.0), count=3)
    assert line.points_um.tolist() == [[0, 0, 1], [1, 0, 1], [2, 0, 1]]
    assert line.shape == (3,)
    plane = FieldSampling.plane((0, 0, 0), (2, 0, 0), (0, 4, 0), counts=(3, 2))
    assert plane.shape == (3, 2)
    assert plane.points_um[1 * 2 + 1].tolist() == [1.0, 4.0, 0.0]
    assert len(plane.points_um) == 6
    with pytest.raises(ValueError):
        plane.points_um[0, 0] = 5.0


def test_the_digest_is_the_definition_alone():
    """One definition in any numeric form has one digest; another point, count or kind has another."""
    first = FieldSampling.line((0, 0, 1), (2, 0, 1), count=3)
    same = FieldSampling.line(
        np.array([-0.0, 0.0, 1.0]), [2.0, 0.0, 1.0], count=np.int64(3).item()
    )
    assert first.digest == same.digest
    assert len(first.digest) == 64
    assert dict(first.definition) == {
        "start_um": [0.0, 0.0, 1.0],
        "end_um": [2.0, 0.0, 1.0],
        "count": 3,
    }
    others = (
        FieldSampling.line((0, 0, 1), (2, 0, 1), count=4),
        FieldSampling.line((0, 0, 1), (2, 0, 1.5), count=3),
        FieldSampling.points([(0, 0, 1), (1, 0, 1), (2, 0, 1)]),
    )
    assert len({first.digest, *(item.digest for item in others)}) == 4
    record = first.record()
    assert record["digest"] == first.digest
    assert record["count"] == 3
    assert json.loads(json.dumps(record)) == record


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: FieldSampling.points([]), "one or more"),
        (lambda: FieldSampling.points([(0, 0)]), "three finite numbers"),
        (lambda: FieldSampling.points([(0, 0, math.nan)]), "three finite numbers"),
        (
            lambda: FieldSampling.line((0, 0, 0), (0, 0, 0), count=3),
            "must be two points",
        ),
        (lambda: FieldSampling.line((0, 0, 0), (1, 0, 0), count=1), "at least 2"),
        (lambda: FieldSampling.line((0, 0, 0), (1, 0, 0), count=True), "at least 2"),
        (
            lambda: FieldSampling.plane((0, 0, 0), (1, 0, 0), (2, 0, 0), counts=(2, 2)),
            "parallel",
        ),
        (
            lambda: FieldSampling.plane((0, 0, 0), (1, 0, 0), (0, 1, 0), counts=(2,)),
            r"\(nu, nv\)",
        ),
        (lambda: FieldSampling("sphere", {}), "points, a line or a plane"),
    ],
)
def test_a_sampling_that_is_no_set_of_points_is_refused(build, match):
    """Each refusal says what the sampling must be."""
    with pytest.raises(ValueError, match=match):
        build()


# ---- Sampling a field on its own grid -------------------------------------------------------------------------


def test_samples_are_the_cells_own_field_with_their_attribute(returned):
    """Inside one cell a sample is the field there, exactly; the attribute is that cell's."""
    reference = returned["reference"]
    points = np.array(
        [[0.2, 0.2, 0.2], [1.0, 0.4, 0.3], [2.0, 2.0, 2.25], [3.5, 1.2, 0.3]]
    )
    samples = reference.sample(FieldSampling.points(points))
    assert samples.status.tolist() == ["inside"] * 4
    assert samples.electric_field_v_per_m == pytest.approx(field(1, points), rel=1e-6)
    rank_0, rank_1 = _attributes(returned["es"].run_dir)
    assert samples.attribute.tolist() == [rank_0, rank_0, rank_1, rank_0]
    assert samples.source["voltages_v"] == {"pad": [1.0, 0.0], "plane": [0.0, 0.0]}
    assert samples.source["mode"] is None


def test_a_point_on_a_shared_face_or_outside_has_no_value(returned):
    """A point two cells hold is ``shared``; one on a cell's outer face is ``inside``; one in none ``outside``."""
    samples = (
        returned["modes"]
        .field(1)
        .sample(
            FieldSampling.points([(2.0, 1.0, 0.0), (1.0, 0.5, 0.0), (10.0, 10.0, 10.0)])
        )
    )
    assert samples.status.tolist() == ["shared", "inside", "outside"]
    assert samples.attribute.tolist()[0::2] == [0, 0]
    values = samples.electric_field_v_per_m
    assert np.all(np.isnan(values[0])) and np.all(np.isnan(values[2]))
    assert values[1] == pytest.approx(_mode_1(np.array([[1.0, 0.5, 0.0]]))[0], rel=1e-6)
    assert samples.source["mode"] == 1


def test_a_point_is_located_by_its_distance_to_each_face():
    """Two cells sharing a face: a point on it is in both, one just past it in one, one far past it in none."""
    corners = np.array(
        [
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 0, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 1, 1),
        ],
        dtype=float,
    )
    cells = tetra_cells(
        corners,
        np.arange(8),
        np.array([4, 8]),
        np.array([10, 10], dtype=np.uint8),
        1e-6,
        "two cells",
    )
    located = cells.locate(
        np.array(
            [
                (1 / 3, 1 / 3, 1 / 3),
                (0.1, 0.1, 0.1),
                (0.5, 0.5, 0.5),
                (2.0, 2.0, 2.0),
                (-1e-3, 0.2, 0.2),
            ]
        )
    )
    assert located.holding.tolist() == [2, 1, 1, 0, 0]
    assert located.cell.tolist() == [-1, 0, 1, -1, -1]


def test_an_order_two_cell_gives_a_quadratic_field_exactly():
    """A field of degree 2, Palace's highest on an order-2 cell, is its own interpolant: exact anywhere inside."""
    nodes = cell_nodes(CELLS[0][0])

    def quadratic(points):
        x, y, z = points.T
        return np.column_stack([x * y + z, y**2 - 2 * x * z + 1, 3 * z**2 - x])

    cells = tetra_cells(
        nodes,
        np.arange(10),
        np.array([10]),
        np.array([71], dtype=np.uint8),
        1e-6,
        "one cell",
    )
    inside = np.array([[0.3, 0.2, 0.4], [1.5, 0.3, 0.6], [0.5, 1.2, 0.2]])
    located = cells.locate(inside)
    assert located.holding.tolist() == [1, 1, 1]
    assert cells.values_at(quadratic(nodes), located) == pytest.approx(
        quadratic(inside), rel=1e-12
    )


# ---- Comparison -----------------------------------------------------------------------------------------------


_SAMPLING = FieldSampling.plane(
    (0.1, 0.1, 0.1), (1.0, 0.0, 0.0), (0.0, 0.5, 0.0), counts=(3, 3)
)


def test_a_mode_that_is_the_reference_turned_and_negated_aligns_onto_it(returned):
    """Mode 1 is −2.5 e^(0.7i) times the pad's field: aligned, the two sample alike, φ = 0.7 and the sign −1."""
    comparison = compare_fields(
        returned["reference"], returned["modes"].field(1), _SAMPLING
    )
    assert isinstance(comparison, FieldComparison)
    reference = comparison.reference.electric_field_v_per_m
    candidate = comparison.candidate.electric_field_v_per_m
    assert np.all(comparison.reference.inside) and np.all(comparison.candidate.inside)
    assert np.real(candidate) == pytest.approx(reference, rel=1e-6)
    assert np.abs(np.imag(candidate)).max() < 1e-6 * np.abs(reference).max()
    alignment = comparison.alignment
    assert alignment["candidate"]["phase_rad"] == pytest.approx(_THETA_1, abs=1e-6)
    assert alignment["candidate"]["sign"] == -1
    assert alignment["candidate"]["residual_imaginary_energy_share"] == pytest.approx(
        0.0, abs=1e-12
    )
    assert alignment["reference"]["phase_rad"] == 0.0
    assert alignment["sign_overlap"] < 0.0
    assert alignment["samples_inside_both"] == 9


def test_each_field_is_scaled_to_one_joule(returned):
    """The scale is 1 / √W of each field's own energy, and the aligned samples are the raw ones times it."""
    gram = _closed_forms(returned["permittivity"])
    reference = returned["reference"]
    comparison = compare_fields(reference, returned["modes"].field(1), _SAMPLING)
    alignment = comparison.alignment
    assert alignment["reference"]["electric_energy_j"] == pytest.approx(
        0.5 * gram["11"], rel=1e-6
    )
    assert alignment["candidate"]["electric_energy_j"] == pytest.approx(
        0.5 * abs(_C1) ** 2 * gram["11"], rel=1e-6
    )
    scale = alignment["reference"]["scale"]
    assert scale == pytest.approx(1.0 / math.sqrt(0.5 * gram["11"]), rel=1e-6)
    raw = reference.sample(_SAMPLING).electric_field_v_per_m
    assert comparison.reference.electric_field_v_per_m == pytest.approx(
        scale * raw, rel=1e-12
    )


def test_the_phase_and_residual_of_a_field_no_phase_makes_real(returned):
    """Mode 2: φ = ½ arg ∫ ε E · E and the residual share (S − |P|) / 2S, from the closed form."""
    gram = _closed_forms(returned["permittivity"])
    pairing = cmath.exp(2j * _THETA_2) * (
        gram["22"] - _ALPHA**2 * gram["11"] + 2j * _ALPHA * gram["12"]
    )
    total = gram["22"] + _ALPHA**2 * gram["11"]
    comparison = compare_fields(
        returned["reference"], returned["modes"].field(2), _SAMPLING
    )
    candidate = comparison.alignment["candidate"]
    assert candidate["phase_rad"] == pytest.approx(0.5 * cmath.phase(pairing), abs=1e-6)
    assert candidate["residual_imaginary_energy_share"] == pytest.approx(
        (total - abs(pairing)) / (2 * total), rel=1e-6
    )
    assert candidate["residual_imaginary_energy_share"] > 1e-3


def test_the_manifest_records_both_runs_the_sampling_and_the_versions(returned):
    """Both handoffs and field manifests, the voltages and the mode, the sampling's digest, and the versions."""
    comparison = compare_fields(
        returned["reference"], returned["modes"].field(1), _SAMPLING
    )
    manifest = comparison.manifest
    assert manifest["schema"] == COMPARISON_SCHEMA
    receipts = {
        name: read_json(returned[name].run_dir / RETURNED_RECEIPT)
        for name in ("es", "eig")
    }
    for role, name in (("reference", "es"), ("candidate", "eig")):
        source = manifest[role]
        assert source["handoff_id"] == receipts[name]["handoff_id"]
        manifest_record = next(
            item
            for item in receipts[name]["output_files"]
            if item["path"] == FIELD_MANIFEST
        )
        assert source["field_manifest_sha256"] == manifest_record["sha256"]
        assert source["result_folder"] == "results/palace"
    assert manifest["reference"]["voltages_v"] == {
        "pad": [1.0, 0.0],
        "plane": [0.0, 0.0],
    }
    assert manifest["candidate"]["mode"] == 1
    assert manifest["sampling"]["digest"] == _SAMPLING.digest
    assert manifest["samples"]["candidate"] == {"inside": 9, "shared": 0, "outside": 0}
    assert set(manifest["versions"]) == {"scgsim", "numpy"}
    assert json.loads(json.dumps(manifest)) == manifest


def test_a_comparison_with_no_point_inside_both_is_refused(returned):
    """Without a point inside both grids no sign can be chosen, and the refusal says how many each had."""
    outside = FieldSampling.points([(10.0, 10.0, 10.0), (2.0, 1.0, 0.0)])
    with pytest.raises(ValueError, match="none in both"):
        compare_fields(returned["reference"], returned["modes"].field(1), outside)


def test_a_comparison_refuses_other_inputs_and_options(returned):
    """Fields that are not field maps, other options, and a field without energy are refused."""
    reference, mode = returned["reference"], returned["modes"].field(1)
    with pytest.raises(TypeError, match="must be a FieldMap"):
        compare_fields(reference, mode.electric_field_v_per_m, _SAMPLING)
    with pytest.raises(ValueError, match="normalization and phase"):
        compare_fields(reference, mode, _SAMPLING, normalization="peak")
    with pytest.raises(ValueError, match="normalization and phase"):
        compare_fields(reference, mode, _SAMPLING, phase="palace")
    zero = returned["es"].electrostatic_field_basis().field({"pad": 0.0, "plane": 0.0})
    with pytest.raises(ValueError, match="positive electric energy"):
        compare_fields(zero, mode, _SAMPLING)
