"""A sliver above a 0.1 um ground wall is raised in its own round; the repair loop no longer stalls on it.

The layout is invented for this test: a 240 x 500 um die whose 0.1 um ground plane holds a 120 um pocket with a
pad, and three CPW lines (10 um strip, 6 um gaps) that end open below the pocket, on Route B with bands on every
surface and the 1 mm benchmark vacuum.  Gmsh leaves one sliver in each mesh of it: a wall triangle of the ground
with a vacuum node above the wall, almost in its plane.  Refining around the sliver only moved it, to another
wall, in each of the next two rounds, so the loop stopped as stalled (issue #352); moving that vacuum node
raises it in the first mesh.  Meshing takes about 17 s, so the test is slow.

Where Gmsh puts that node depends on the Gmsh version and the sizes, measured here with Gmsh 4.15.2 and
``scgsim.meshing.features/3``.  If a change stops this layout from leaving a sliver, the assertion on
``bad_before_moves`` fails: the case no longer tests the moves, so find a layout that does rather than drop it.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import gdstk
import pytest
from sgb_inputs import EffectiveInput, physical_layer
from test_sgb_band_labels import all_interface_insets

pytest.importorskip("gmsh", reason="the meshing module needs Gmsh (extra: palace)")

from scgsim.geometry import (  # noqa: E402
    ApproximationProfile,
    build_gds_stack_geometry_input,
    interpret_physical_geometry,
)
from scgsim.geometry.models.input import VacuumRegionSpec  # noqa: E402
from scgsim.geometry.sgb.build import build_sgb_geometry  # noqa: E402
from scgsim.geometry.source.vacuum import apply_vacuum_region_to_stack  # noqa: E402
from scgsim.meshing import mesh_sgb  # noqa: E402

pytestmark = pytest.mark.slow

THRESHOLD = 0.01
METAL_UM = 0.1
DIE_UM = (240.0, 500.0)
POCKET_UM = 120.0
LINE_X_UM = (60.0, 120.0, 180.0)
STRIP_UM, GAP_UM = 10.0, 6.0
# The lines stop this far below the pocket; each strip ends one gap before its cut, an open end.
LINE_CLEARANCE_UM = 20.0
SUBSTRATE_UM = 500.0
# The benchmark vacuum beside and above the die: its 1 mm height sets the coarse size that leaves the slivers.
VACUUM_PADDING_UM = (250.0, 250.0, 1000.0)


def lines_and_pocket(directory: Path) -> EffectiveInput:
    """The effective input of the die: ground (Net G), the pad in its pocket (Net P) and the line strips (Net F)."""
    library = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = library.new_cell("TOP")
    width, height = DIE_UM
    cx, cy, half = width / 2, height / 2, POCKET_UM / 2
    line_end = cy - half - LINE_CLEARANCE_UM
    cuts = [gdstk.rectangle((cx - half, cy - half), (cx + half, cy + half))]
    strips = []
    for x in LINE_X_UM:
        cuts.append(
            gdstk.rectangle(
                (x - STRIP_UM / 2 - GAP_UM, 0), (x + STRIP_UM / 2 + GAP_UM, line_end)
            )
        )
        strips.append(
            gdstk.rectangle(
                (x - STRIP_UM / 2, 0), (x + STRIP_UM / 2, line_end - GAP_UM)
            )
        )
    die = gdstk.rectangle((0, 0), (width, height))
    for polygon in gdstk.boolean(die, cuts, "not", precision=1e-9):
        cell.add(_on_layer(polygon, 1))
    cell.add(
        _on_layer(
            gdstk.rectangle(
                (cx - half / 2, cy - half / 4), (cx + half / 2, cy + half / 4)
            ),
            2,
        )
    )
    for strip in strips:
        cell.add(_on_layer(strip, 3))
    gds = directory / "lines_and_pocket.gds"
    library.write_gds(gds, timestamp=datetime(2000, 1, 1))
    stack = {
        "layers": [
            _metal("ground", 1, "G", route_ab_fused_selector_mode=True),
            _metal("pad", 2, "P"),
            _metal("line", 3, "F"),
        ],
        "solution_regions": {
            "substrate": {
                "material_id": "Si",
                "geometry": {
                    "z_um": -SUBSTRATE_UM,
                    "thickness_um": SUBSTRATE_UM,
                    "domain_bounds_um": {
                        "x_min_um": 0,
                        "x_max_um": width,
                        "y_min_um": 0,
                        "y_max_um": height,
                    },
                },
            }
        },
        "materials": {
            "Al": {"kind": "conductor"},
            "Si": {"kind": "dielectric", "permittivity": 11.45},
        },
        "metadata": {"top_cell_name": "TOP", "port_sheet_source_layers": []},
    }
    stack = dict(
        apply_vacuum_region_to_stack(
            stack, VacuumRegionSpec.from_padding(VACUUM_PADDING_UM)
        )
    )
    stack_file = directory / "lines_and_pocket.json"
    stack_file.write_text(json.dumps(stack, default=list), encoding="utf-8")
    source = build_gds_stack_geometry_input(gds_file=gds, stack_file=stack_file)
    effective, _, plan = interpret_physical_geometry(
        source,
        json.loads(stack_file.read_text(encoding="utf-8")),
        ApproximationProfile("solid", "v1", {}),
    )
    return EffectiveInput(effective, plan.context)


def _on_layer(polygon: gdstk.Polygon, layer: int) -> gdstk.Polygon:
    polygon.layer = layer
    return polygon


def _metal(name: str, layer: int, net: str, **geometry: object) -> dict[str, object]:
    """A 0.1 um film on the substrate top, attached at its lower face, as the PDK declares its metal."""
    return {
        "semantic_id": name,
        "role": "conductor",
        "material_id": "Al",
        "layer": layer,
        "datatype": 0,
        "net_id": net,
        "geometry": {"z_um": 0, "thickness_um": METAL_UM, **geometry},
        "metadata": {
            "logical_layer_id": "metal",
            **physical_layer(name, METAL_UM, "lower"),
        },
    }


def test_a_sliver_above_a_thin_ground_wall_is_raised_in_the_first_mesh(tmp_path):
    """The first mesh has a sliver below the threshold; moving one free node delivers it clean, with no refinement."""
    effective = lines_and_pocket(tmp_path)
    artifacts = build_sgb_geometry(
        effective.build_input,
        effective.representation,
        route="B",
        insets=all_interface_insets(effective, "B", ("substrate", "VACUUM_REGION")),
        output_dir=tmp_path,
    )

    report = mesh_sgb(
        artifacts.xao, artifacts.sidecar, tmp_path / "mesh", threshold=THRESHOLD
    ).report

    assert (report["stop"], report["rounds"]) == ("clean", 0)
    (first,) = report["history"]
    assert first["bad_before_moves"] >= 1
    assert first["moved_nodes"] >= 1
    assert first["bad_count"] == 0
    assert report["mesh"]["min_quality"] >= THRESHOLD
