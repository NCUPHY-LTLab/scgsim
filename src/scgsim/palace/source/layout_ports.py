"""The geometry request of a Palace simulation: its lumped ports resolved and its geometry input prepared.

``layout_geometry_request`` is everything before the SGB build.  For a problem whose layout sheets are
lumped ports (Eigenmode, Driven) it binds each of the plan's lumped elements to its authored sheet, then prepares the
geometry input with exactly the sheets requested; for a problem with no lumped ports (Electrostatic) it
prepares the plan's geometry input with every authored sheet: first those of the lumped elements, numbered and cut
to their rectangle as Eigenmode does, then the others as authored.  So a plan whose every sheet carries an element
is one model in both problems, with one identity.  In every problem the sheets of the plan's lumped elements are marked as
lumped sheets, so the bands beside them are measured from their edges (#359, #361).  The vacuum and the
Surface-EPR specs are the plan's, read from its snapshot.  The simulation core builds its model from it in
``mesh()`` and in ``simulation_drc``, and ``input_summary()`` summarises the same prepared input, so the summary
shows the vacuum, ports and conductors the model is built from.  The request holds no simulation state: the
simulation passes its settings in, and ``mesh()`` keeps the materials the preparation returns.  A port's circuit and
excitation are carried through unread; the geometry reads only the sheet, its target layer and its direction.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from scgsim.contracts.palace_run_folder import BUILD_INPUT_SCHEMA
from scgsim.geometry.models.input import GeometryBuildInput
from scgsim.geometry.models.regions import LUMPED_SHEET_KEY
from scgsim.geometry.models.representation import RepresentationContext
from scgsim.geometry.source.plan_snapshot import GeometryPlanSnapshot
from scgsim.geometry.source.port_sheets import with_port_sheet_metadata
from scgsim.refusal import Declared, found_text
from scgsim.semantics.snapshot import canonical_sha256

from .ports import LayoutPortBinding, RequestedPort
from .surface_epr import SurfaceEprSpecs
from .workflow import GeometrySettings, prepare_mesh_input

_WHERE_LUMPED_ELEMENTS = "the call to GeometryPlan.set_lumped_elements"

_WHERE_PLAN_PORTS = "the GeometryPlan's port sheets"


@dataclass(frozen=True)
class GeometryBuildRequest:
    """What the SGB geometry build of one run reads (``mesh.build.build_route_geometry``), as prepared here.

    ``stack`` is the prepared stack and ``gds_bytes`` the plan's GDS it is paired with; ``geometry_input``
    is the prepared geometry input and ``representation`` its representation context.  ``route`` is the
    Surface-EPR representation and ``surface_epr_specs`` the normalized specs as the build reads them, a
    mapping by interface type, None when the plan has none.
    """

    stack: Mapping[str, Any]
    route: str
    gds_bytes: bytes
    geometry_input: GeometryBuildInput
    representation: RepresentationContext
    surface_epr_specs: Mapping[str, Mapping[str, Any]] | None

    def written_stack(self) -> Mapping[str, Any]:
        """The prepared stack as the run folder holds it (``geometry/design.stack.json``), its port sheets a list."""
        return with_port_sheet_metadata(self.stack, ())

    def identity(self) -> dict[str, Any]:
        """What the build reads, as the mesh manifest records it (``build_input``): the route and two SHA-256.

        The prepared stack holds the layout's GDS digest, the layers and their materials, the Nets, the vacuum
        region, the port sheets and the approximation profile; the Surface-EPR specs hold the films and their
        inset margins.  The lumped elements' R, L and C are in neither, so a plan that changes only those
        values has the identity of the plan its mesh was built from (``reuse_mesh``).  Eigenmode and Electrostatic
        have one identity for a plan whose every authored sheet carries an element.
        """
        return {
            "schema": BUILD_INPUT_SCHEMA,
            "route": self.route,
            "stack_sha256": canonical_sha256(self.written_stack()),
            "surface_epr_specs_sha256": None
            if self.surface_epr_specs is None
            else canonical_sha256(self.surface_epr_specs),
        }

    def sheets_without_element(self) -> list[str]:
        """The authored sheets this model cuts that carry no lumped element: some of Electrostatic's, else none."""
        return [
            str(region.metadata["source_name"])
            for region in self.geometry_input.port_sheet_regions
            if not region.metadata.get(LUMPED_SHEET_KEY)
        ]


@dataclass(frozen=True)
class LayoutGeometryRequest:
    """The resolved ports, the request of the SGB geometry build, and the materials the preparation found.

    ``mesh()`` and the modeling check both build from ``source``, and ``input_summary()`` summarises its
    prepared ``geometry_input`` and ``stack``; ``materials`` is None when the preparation left the
    simulation's materials as they were.
    """

    ports: list[LayoutPortBinding]
    source: GeometryBuildRequest
    materials: dict[str, Mapping[str, Any]] | None


def layout_geometry_request(
    *,
    plan: GeometryPlanSnapshot,
    ports: list[RequestedPort] | None,
    settings: GeometrySettings,
) -> LayoutGeometryRequest:
    """Resolve ``ports`` to the plan's authored sheets and prepare the plan's own geometry input and stack.

    ``ports`` is None for a problem with no lumped ports: the model cuts every authored sheet, and binds none.
    """
    resolved, source_records = (
        ([], _every_sheet(plan)) if ports is None else _resolve_plan_ports(plan, ports)
    )
    prepared = prepare_mesh_input(
        stack=plan.stack,
        build_input=plan.geometry_input,
        settings=settings,
        port_sheet_source_layers=source_records,
        lumped_sheet_ids={record.port_sheet_id for record in plan.lumped_elements},
    )
    specs = SurfaceEprSpecs.of_plan(plan)
    return LayoutGeometryRequest(
        resolved,
        GeometryBuildRequest(
            stack=prepared.stack,
            route=settings.route,
            gds_bytes=plan.gds_bytes,
            geometry_input=prepared.geometry_input,
            representation=prepared.physical_plan.context,
            surface_epr_specs=None if specs is None else specs.to_payload(),
        ),
        prepared.materials,
    )


def _every_sheet(plan: GeometryPlanSnapshot) -> list[dict[str, Any]]:
    """Every authored sheet of ``plan`` with its number: the lumped elements' by theirs, then the others as authored."""
    authored = plan.stack["metadata"].get("port_sheet_source_layers", ())
    number = {record.name: record.number for record in plan.lumped_elements}
    # The sort is stable, so the sheets without an element keep the order the layout authors them in.
    ordered = sorted(authored, key=lambda sheet: number.get(sheet["name"], math.inf))
    return [
        {**sheet, "port_index": index} for index, sheet in enumerate(ordered, start=1)
    ]


def _resolve_plan_ports(
    plan: GeometryPlanSnapshot, ports: list[RequestedPort]
) -> tuple[list[LayoutPortBinding], list[dict[str, Any]]]:
    """Bind each requested port, in request order, to the plan's authored sheet of its name and target layer.

    The request order is the Palace index order: the n-th port requested is ``P<n>``.
    """
    available_records = plan.stack["metadata"].get("port_sheet_source_layers", ())
    available = {record["name"]: record for record in available_records}
    if len(available) != len(available_records):
        raise ValueError(
            Declared(
                "GeometryPlan port names must be unique", _WHERE_PLAN_PORTS
            ).refusal(
                found_text(
                    sorted(
                        name
                        for name in available
                        if [r["name"] for r in available_records].count(name) > 1
                    )
                )
            )
        )
    resolved: list[LayoutPortBinding] = []
    source_records: list[dict[str, Any]] = []
    for requested in ports:
        record = available.get(requested.name)
        if record is None or record["target_layer"] != requested.layer:
            raise ValueError(
                Declared("GeometryPlan", _WHERE_LUMPED_ELEMENTS).refusal(
                    f"has no matching authored port {requested.name!r}"
                )
            )
        resolved.append(
            LayoutPortBinding(
                index=len(resolved) + 1,
                name=requested.name,
                target_layer=requested.layer,
                source_layer=f"{record['layer']}/{record['datatype']}",
                direction=tuple(record["direction"]),
                circuit=requested.circuit,
                excited=requested.excited,
                reverses_direction=requested.reverses_direction,
                open_circuit=requested.open_circuit,
            )
        )
        source_records.append({**record, "port_index": len(resolved)})
    return resolved, source_records


__all__ = [
    "GeometryBuildRequest",
    "LayoutGeometryRequest",
    "layout_geometry_request",
]
