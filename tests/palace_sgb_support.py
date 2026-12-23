"""Builders for the Palace-on-SGB tests: real sidecars, and meshes made by the two stages of ``mesh()``.

A sidecar is built by SGB itself (it needs neither Gmsh nor a solver), so the file-only tests of groups,
insets and configs run on real v2 sidecars of Routes A and B.  ``mesh_run`` goes the whole way to
``palace.msh`` and needs Gmsh.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sgb_inputs import EffectiveInput, gds_pad_in_ground, thin_film_pair

from scgsim.contracts.sgb_sidecar import read_sidecar
from scgsim.geometry.sgb import build_sgb_geometry
from scgsim.geometry.sgb.bands.requests import InsetRequest
from scgsim.geometry.source.surface_epr_specs import normalize_surface_epr_specs
from scgsim.palace.config.surface_epr import build_surface_epr_postprocessing
from scgsim.palace.mesh.build import (
    MeshBuildResult,
    build_route_geometry,
    mesh_route_geometry,
)
from scgsim.palace.mesh.controls import MeshControls
from scgsim.palace.source.layout_ports import GeometryBuildRequest
from scgsim.palace.source.surface_epr import SurfaceEprSpecs

MATERIALS = {
    "Si": {"kind": "dielectric", "permittivity": 11.45, "loss_tangent": 0.0},
    "vacuum": {"kind": "vacuum", "permittivity": 1.0, "loss_tangent": 0.0},
    "air": {"kind": "vacuum", "permittivity": 1.0, "loss_tangent": 0.0},
}
FILM = {"film_thickness_m": 2e-9, "permittivity": 4, "loss_tangent": 0.0}


def effective_input(route: str, directory: Path) -> EffectiveInput:
    """The pad-in-ground input for Route B, the thin-film pair (two sheets and a port) for Route A."""
    return gds_pad_in_ground(directory) if route == "B" else thin_film_pair()


def sidecar_of(
    effective: EffectiveInput,
    route: str,
    directory: Path,
    insets: tuple[InsetRequest, ...] = (),
) -> dict[str, Any]:
    """The decoded sidecar of one SGB build of ``effective``."""
    artifacts = build_sgb_geometry(
        effective.build_input,
        effective.representation,
        route=route,
        insets=insets,
        output_dir=directory / f"sgb_{route}",
    )
    return read_sidecar(artifacts.sidecar)


def _film_specs(margins: Mapping[str, list[float] | None]) -> dict[str, dict[str, Any]]:
    return {
        kind: {**FILM, **({"inset_margins_um": m} if m else {})}
        for kind, m in margins.items()
    }


def surface_epr_specs(**margins: list[float] | None) -> dict[str, dict[str, Any]]:
    """Normalized Surface-EPR specs for the interface types named, e.g. ``MA=[0.5, 1.0], SA=None``."""
    return normalize_surface_epr_specs(_film_specs(margins), materials={})


def surface_epr_spec_records(**margins: list[float] | None) -> SurfaceEprSpecs:
    """The specs of ``surface_epr_specs`` as a simulation holds them, for the config builders."""
    return SurfaceEprSpecs.of_normalized(surface_epr_specs(**margins))


def lower_surface_epr(
    groups: Mapping[str, Any], specs: Mapping[str, Mapping[str, Any]], **options: Any
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The ``Dielectric`` rows of ``specs`` (a spec mapping) and their index entries as the index map holds them."""
    built = build_surface_epr_postprocessing(
        groups,
        SurfaceEprSpecs.of_normalized(normalize_surface_epr_specs(specs, materials={})),
        **options,
    )
    return built.rows, [entry.to_payload() for entry in built.entries]


def mesh_run(  # noqa: PLR0913 -- a test builder with independent switches
    effective: EffectiveInput,
    route: str,
    directory: Path,
    *,
    specs: Mapping[str, Mapping[str, Any]] | None = None,
    gds: Path | None = None,
    **controls: Any,
) -> MeshBuildResult:
    """Build the geometry of ``effective`` and mesh it into ``directory / "run"``, as ``mesh()`` does.

    The sources are written as a plan's are, from GDS bytes paired with the stack: Route B the GDS
    ``gds_pad_in_ground`` wrote (or ``gds``), Route A stand-in bytes with the thin-film provenance of a stack.
    ``controls`` are the keywords of ``set_mesh``.
    """
    if route == "B":
        source = (gds or directory / "pad_in_ground.gds").read_bytes()
        metadata: dict[str, Any] = {}
    else:
        source = b"x"
        digest = hashlib.sha256(source).hexdigest()
        metadata = {
            "route_a_thin_film": {
                "schema_version": 1,
                "variant": "substrate_face",
                "display_label": "A_PRIME",
                "source_stack": {"sha256": digest, "revision": f"sha256:{digest}"},
            },
        }
    stack = {
        "materials": {},
        "metadata": {
            "gds_sha256": hashlib.sha256(source).hexdigest(),
            "top_cell_name": "TOP",
            **metadata,
        },
    }
    request = GeometryBuildRequest(
        stack=stack,
        route=route,
        gds_bytes=source,
        geometry_input=effective.build_input,
        representation=effective.representation,
        surface_epr_specs=specs,
    )
    geometry = build_route_geometry(request, output_dir=directory / "run")
    return mesh_route_geometry(geometry, MeshControls().updated(**controls))


def physical_groups_of(
    groups: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> list[tuple[int, int, str, list[int]]]:
    """The physical groups ``palace.msh`` has for ``groups``: each volume attribute in 3D, each surface one in 2D.

    Each is its dimension, attribute, name and the tags of the geometry entities it lies on.
    """
    volumes = [
        (3, attribute, record["group"], record["tags"])
        for record in groups["volumes"].values()
        for attribute in record["attributes"]
    ]
    surfaces = [
        (2, part["attribute"], part["name"], part["tags"])
        for section in ("boundary_surfaces", "port_surfaces")
        for record in groups[section].values()
        for part in record["parts"]
    ]
    return volumes + surfaces


def regions_of(
    groups: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    """The physical groups of ``groups`` as the Gmsh read-back states them, of a mesh with one element per entity.

    A test that stands in for ``mesh()`` records them in the mesh manifest.
    """
    return [
        {
            "dimension": dimension,
            "attribute": attribute,
            "name": name,
            "element_count": len(tags),
        }
        for dimension, attribute, name, tags in physical_groups_of(groups)
    ]
