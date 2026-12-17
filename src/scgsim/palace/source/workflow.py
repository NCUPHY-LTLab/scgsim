"""The preparation of a plan's geometry input under the simulation's geometry settings.

The simulation holds the settings and the lifecycle; this module takes them as ``GeometrySettings`` and
holds no state.  The vacuum and the Surface-EPR specs are the plan's, already in the snapshot.  It applies
the settings in a fixed order: port sheets, solution regions, authored ports, the physical interpretation of
the route.  The route rule is here too: ``set_route`` and ``simulation_drc``
both state a route setting, and ``checked_route_setting`` checks it for either, naming the call it was given in.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from scgsim.geometry.interpretation.physical import interpret_physical_geometry
from scgsim.geometry.models.input import GeometryBuildInput
from scgsim.geometry.models.physical import (
    ApproximationProfile,
    PhysicalRepresentationPlan,
)
from scgsim.geometry.source.lumped_elements import with_lumped_sheets
from scgsim.geometry.source.port_sheets import with_port_sheet_metadata
from scgsim.geometry.source.validation import has_vacuum_solution_region
from scgsim.refusal import Declared, found_text, internal
from scgsim.semantics.snapshot import canonical_sha256, to_plain

from .ports import with_rectangular_ports

_WHERE_VACUUM = "the GeometryPlan"


@dataclass(frozen=True)
class RouteCall:
    """The call that states a route setting, which a refusal of that setting names.

    ``name`` is the call (``set_route``, ``simulation_drc`` or the simulation class a constructor call
    names); ``route_argument`` spells how it takes the route, with ``{route}`` standing for the route as
    Python writes it.
    """

    name: str
    route_argument: str

    @property
    def where(self) -> str:
        """Where a refused route setting is changed: this call."""
        return f"the call to {self.name}"

    def with_route(self, route: str) -> str:
        """This call, spelled with ``route``."""
        return f"{self.name}({self.route_argument.format(route=repr(route))})"


SET_ROUTE = RouteCall("set_route", "{route}")
SIMULATION_DRC = RouteCall("simulation_drc", "..., route={route}")


@dataclass(frozen=True)
class GeometrySettings:
    """The simulation settings the geometry preparation and build read, as the simulation holds them.

    ``route`` is how the conductors are modelled (``"A"`` thin-film sheets, ``"B"`` 3D conductors), with
    the ``approximation_profile`` given to ``set_route``, None for the route's default profile.
    """

    route: str
    approximation_profile: ApproximationProfile | None


@dataclass(frozen=True)
class PreparedMeshInput:
    """Values prepared before a simulation builds a mesh."""

    stack: Mapping[str, Any]
    materials: dict[str, Mapping[str, Any]] | None
    geometry_input: GeometryBuildInput
    physical_plan: PhysicalRepresentationPlan


def prepare_mesh_input(
    *,
    stack: Mapping[str, Any],
    build_input: GeometryBuildInput,
    settings: GeometrySettings,
    port_sheet_source_layers: Sequence[Mapping[str, Any]] | None = None,
    lumped_sheet_ids: Collection[str] = (),
) -> PreparedMeshInput:
    """Prepare a stack and geometry input for the build: ports and the route's interpretation, in that order.

    ``port_sheet_source_layers`` lists the authored sheets cut as lumped ports, None for a problem with none.
    ``lumped_sheet_ids`` names the lumped sheets: the sheets that carry a lumped element of the plan.
    """
    route = settings.route
    prepared_stack = _stack_with_ports(stack, port_sheet_source_layers)
    build_input = _select_authored_ports(build_input, port_sheet_source_layers)
    build_input = _with_rectangular_sheets(
        build_input, port_sheet_source_layers, lumped_sheet_ids
    )
    approximation_profile = route_profile(route, settings.approximation_profile)
    effective_input, effective_stack, plan = interpret_physical_geometry(
        build_input, prepared_stack, approximation_profile
    )
    prepared_stack = effective_stack
    if not has_vacuum_solution_region(effective_input):
        raise ValueError(
            Declared("the model", _WHERE_VACUUM).refusal(
                "has no vacuum region: the plan declares none; call plan.set_vacuum_region(...) before prepare()"
            )
        )
    if route == "A":
        prepared_stack["metadata"]["route_a_thin_film"] = _route_a_thin_film(
            stack, approximation_profile
        )
    materials = _stack_material_records(prepared_stack)
    return PreparedMeshInput(
        stack=prepared_stack,
        materials=materials,
        geometry_input=effective_input,
        physical_plan=plan,
    )


def _with_rectangular_sheets(
    build_input: GeometryBuildInput,
    port_sheet_source_layers: Sequence[Mapping[str, Any]] | None,
    lumped_sheet_ids: Collection[str],
) -> GeometryBuildInput:
    """The input with the sheets the physical interpretation cuts to their central rectangle, lumped sheets marked.

    A problem with lumped ports (Eigenmode, Driven) cuts every selected sheet, since each is a Lumped Port or
    RLC, which Palace needs as a rectangle.  A problem with none (Electrostatic) cuts its lumped sheets the same
    way and leaves its other sheets as authored: each rectangle stays open, and both problems build the same metal
    and measure the bands beside a lumped sheet from the same sheet edges (#358, #359, #361).
    """
    marked = with_lumped_sheets(build_input, lumped_sheet_ids)
    if port_sheet_source_layers is not None:
        return with_rectangular_ports(marked)
    return with_rectangular_ports(marked, lumped_sheet_ids)


def _stack_with_ports(
    stack: Mapping[str, Any],
    port_sheet_source_layers: Sequence[Mapping[str, Any]] | None,
) -> Mapping[str, Any]:
    """The stack with exactly its lumped-port sheets recorded in the metadata; as given for a problem with none."""
    if port_sheet_source_layers is None:
        return stack
    cleared = {
        **stack,
        "metadata": {**stack.get("metadata", {}), "port_sheet_source_layers": []},
    }
    return with_port_sheet_metadata(cleared, port_sheet_source_layers)


def _route_a_thin_film(
    stack: Mapping[str, Any], approximation_profile: ApproximationProfile
) -> dict[str, Any]:
    """The Route A thin-film identity: the approximation's variant and the hash of the authored stack."""
    source_hash = canonical_sha256(to_plain(stack))
    return {
        "schema_version": 1,
        "variant": approximation_profile.name,
        "display_label": "A_PRIME"
        if approximation_profile.name == "substrate_face"
        else "A",
        "source_stack": {
            "revision": f"sha256:{source_hash}",
            "sha256": source_hash,
        },
    }


def _stack_material_records(
    prepared_stack: Mapping[str, Any],
) -> dict[str, Mapping[str, Any]] | None:
    """The prepared stack's material records by id, None when the stack has no materials mapping."""
    prepared_materials = prepared_stack.get("materials")
    if not isinstance(prepared_materials, Mapping):
        return None
    return {
        str(material_id): dict(material)
        for material_id, material in prepared_materials.items()
        if isinstance(material, Mapping)
    }


def _select_authored_ports(
    build_input: GeometryBuildInput,
    port_sheet_source_layers: Sequence[Mapping[str, Any]] | None,
) -> GeometryBuildInput:
    """Keep exact source identities while assigning request-order port indices."""
    if port_sheet_source_layers is not None:
        selected = []
        for source_index, record in enumerate(port_sheet_source_layers):
            matches = tuple(
                region
                for region in build_input.port_sheet_regions
                if region.metadata.get("source_name") == record["name"]
            )
            if not matches:
                raise ValueError(
                    internal(
                        f"normalized source has no authored port {record['name']!r}"
                    )
                )
            selected.extend(
                replace(
                    region,
                    metadata={
                        **region.metadata,
                        "source_index": source_index,
                        "port_index": record["port_index"],
                    },
                )
                for region in matches
            )
        build_input = replace(
            build_input,
            port_sheet_regions=tuple(selected),
            metadata={
                **build_input.metadata,
                "port_sheet_source_layers": list(port_sheet_source_layers),
            },
        )
    return build_input


def checked_route_setting(
    route: Any, approximation_profile: Any, call: RouteCall
) -> tuple[Literal["A", "B"], ApproximationProfile | None]:
    """The route setting ``call`` states, checked: ``route`` as ``"A"`` or ``"B"``, and the profile as given.

    Whether a profile suits the route depends on the plan's films, so SGB's route check refuses a
    mismatch when the geometry is built; this check refuses only what no plan can use.

    Raises:
        ValueError: ``route`` is not ``"A"`` or ``"B"``.
        TypeError: ``approximation_profile`` is neither None nor an ``ApproximationProfile``.
    """
    chosen = _checked_route(route, call)
    if approximation_profile is not None and not isinstance(
        approximation_profile, ApproximationProfile
    ):
        raise TypeError(
            Declared(
                "approximation_profile must be an ApproximationProfile: pass "
                f"{call.name}(..., approximation_profile=ApproximationProfile(name, 'v1', parameters))",
                call.where,
            ).refusal(found_text(type(approximation_profile).__name__))
        )
    return chosen, approximation_profile


def _checked_route(route: Any, call: RouteCall) -> Literal["A", "B"]:
    """``route`` as ``"A"`` or ``"B"``; any other route is refused with the two a Palace simulation takes."""
    chosen = route.strip().upper() if isinstance(route, str) else route
    if chosen == "A" or chosen == "B":
        return chosen
    if chosen == "C":
        raise ValueError(
            Declared("Route C", call.where).refusal(
                "is not a Palace route: SGB builds Route C for backends that keep conductor volumes. "
                f"Call {call.with_route('A')} or {call.with_route('B')}"
            )
        )
    raise ValueError(
        Declared(f"Unknown route {route!r}", call.where).refusal(
            f"call {call.with_route('A')} for films as zero-thickness sheets or "
            f"{call.with_route('B')} for 3D conductors"
        )
    )


def route_profile(
    route: str, approximation_profile: ApproximationProfile | None
) -> ApproximationProfile:
    """The approximation profile the preparation interprets the plan with.

    The given profile is used as given.  Without one, each route has its default: Route A lowers the films
    with ``thin_film`` and Route B keeps the conductors finite with the identity profile ``route_b``.
    The preparation and ``input_summary()`` both call this for the profile they use, so the two agree.
    """
    if approximation_profile is None:
        name = "thin_film" if route == "A" else "route_b"
        return ApproximationProfile(name, "v1", {})
    return approximation_profile


__all__ = [
    "SET_ROUTE",
    "SIMULATION_DRC",
    "GeometrySettings",
    "PreparedMeshInput",
    "RouteCall",
    "checked_route_setting",
    "prepare_mesh_input",
    "route_profile",
]
