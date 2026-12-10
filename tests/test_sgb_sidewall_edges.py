"""A conductor's metal-air side walls as SGB writes them: one group on a gap edge, one on no gap edge (#336).

The model is the real pad in ground of ``sgb_inputs.gds_pad_in_ground`` on Route B: a 100 um die whose ground has a
40 um cutout around a 20 um pad, 0.2 um thick.  The ground's outer perimeter (400 um) lies on the die edge, its inner
perimeter (160 um) around the cutout on a gap edge.  With vacuum beyond the die in x and y, the faces on the die edge
are metal-air side walls; with none, they are the model's boundary.  The bands are those of a type-level MA request,
so every conductor's top is banded and its gap edges are measured.
"""

from __future__ import annotations

import json

import pytest
from sgb_inputs import gds_pad_in_ground

from scgsim.geometry.sgb.bands.requests import InsetRequest, InterfaceSurfaces
from scgsim.geometry.sgb.build import build_sgb_geometry

MA_BANDS = (InsetRequest("ma", InterfaceSurfaces("MA"), (0.5, 1.0)),)


def _side_walls(tmp_path, *, vacuum_padding, insets=MA_BANDS):
    """Each metal-air side-wall group of the sidecar: its ``sidewall_edge``, face count and length along the edge."""
    effective = gds_pad_in_ground(tmp_path, vacuum_padding=vacuum_padding)
    artifacts = build_sgb_geometry(
        effective.build_input,
        effective.representation,
        route="B",
        insets=insets,
        output_dir=tmp_path / "sgb",
    )
    sidecar = json.loads(artifacts.sidecar.read_text(encoding="utf-8"))
    walls: dict[str, tuple[str | None, int, float]] = {}
    for face in sidecar["face"].values():
        name = face["group"]
        group = sidecar["group"][name]
        if (group["interface_type"], group["face_kind"]) != ("MA", "sidewall"):
            continue
        bottom, top = face["z_um"]
        _, count, length = walls.get(name, (None, 0, 0.0))
        walls[name] = (
            group["sidewall_edge"],
            count + 1,
            length + face["area_um2"] / (top - bottom),
        )
    rows = {
        row_id: sidecar["group"][row["group"]]["sidewall_edge"]
        for row_id, row in sidecar["surface_epr_row"].items()
        if row_id in walls
    }
    assert rows == {name: edge for name, (edge, _, _) in walls.items()}
    return walls


def test_with_vacuum_beyond_the_die_the_ground_has_a_gap_row_and_a_no_gap_row(tmp_path):
    """The cutout faces stay ``MA::ground__sidewall``; the die-edge faces are ``MA::ground__sidewall__no_gap``."""
    walls = _side_walls(tmp_path, vacuum_padding=(20.0, 20.0, 20.0))
    ground = {name: value for name, value in walls.items() if "pad" not in name}
    assert sorted(ground) == [
        "MA::ground_0000__sidewall",
        "MA::ground_0000__sidewall__no_gap",
    ]
    edge, count, length = ground["MA::ground_0000__sidewall"]
    assert (edge, count, length) == ("gap", 6, pytest.approx(160.0))
    edge, count, length = ground["MA::ground_0000__sidewall__no_gap"]
    assert (edge, count, length) == ("no_gap", 5, pytest.approx(400.0))
    edge, _, length = walls["MA::pad__sidewall"]
    assert (edge, length) == ("gap", pytest.approx(80.0))
    assert "MA::pad__sidewall__no_gap" not in walls


def test_without_vacuum_beyond_the_die_there_is_one_gap_row(tmp_path):
    """The die-edge faces are the model's boundary, no metal-air face: no row on no gap edge is written."""
    walls = _side_walls(tmp_path, vacuum_padding=(0.0, 0.0, 20.0))
    assert {name: (edge, count) for name, (edge, count, _) in walls.items()} == {
        "MA::ground_0000__sidewall": ("gap", 6),
        "MA::pad__sidewall": ("gap", 6),
    }


def test_a_conductor_with_no_banded_face_keeps_one_row_that_says_nothing_of_gap_edges(
    tmp_path,
):
    """Without bands SGB measured no gap edge: each conductor's side walls are one row, ``sidewall_edge`` null."""
    walls = _side_walls(tmp_path, vacuum_padding=(20.0, 20.0, 20.0), insets=())
    assert {name: (edge, count) for name, (edge, count, _) in walls.items()} == {
        "MA::ground_0000__sidewall": (None, 11),
        "MA::pad__sidewall": (None, 6),
    }
